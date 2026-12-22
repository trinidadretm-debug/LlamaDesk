//! Benchmarks cortos sobre el motor cargado (prompt ~2000 tokens + 128 generados) y
//! optimizadores que prueban variantes y se quedan con la más rápida:
//! - "moe":     3–4 valores de --n-cpu-moe alrededor del óptimo
//! - "threads": 3–4 valores de -t
//! - "engines": el mismo modelo en ik_llama.cpp y en llama.cpp oficial

use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter};

use crate::db::Db;
use crate::engine::args_builder::LoadParams;
use crate::engine::sidecar::{EngineManager, EnginePrefs};
use crate::engine::EngineKind;
use crate::error::{AppError, AppResult};
use crate::loader;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchResult {
    pub label: String,
    pub gen_tps: f64,
    pub prompt_tps: f64,
    /// Segundos de un uso típico (leer 2000 tokens y escribir 400): decide el ganador.
    pub seconds: f64,
    pub ok: bool,
    pub error: Option<String>,
}

impl BenchResult {
    fn ok(label: &str, gen_tps: f64, prompt_tps: f64) -> Self {
        let seconds = 2000.0 / prompt_tps.max(0.1) + 400.0 / gen_tps.max(0.1);
        Self { label: label.into(), gen_tps, prompt_tps, seconds: (seconds * 10.0).round() / 10.0, ok: true, error: None }
    }
    fn failed(label: &str, e: impl ToString) -> Self {
        Self { label: label.into(), gen_tps: 0.0, prompt_tps: 0.0, seconds: 0.0, ok: false, error: Some(e.to_string()) }
    }
}

/// La opción más rápida en conjunto, no solo escribiendo.
fn best_of(results: &[BenchResult]) -> Option<usize> {
    results.iter().enumerate().filter(|(_, r)| r.ok).min_by(|a, b| a.1.seconds.total_cmp(&b.1.seconds)).map(|(i, _)| i)
}

/// Mide la velocidad del modelo cargado.
pub async fn run_once(engine: &EngineManager) -> AppResult<(f64, f64)> {
    let base = engine.base_url().ok_or_else(|| AppError::msg("No hay ningún modelo cargado."))?;
    // ~2000 tokens de prompt variados (sin caché para medir el procesamiento real).
    let mut prompt = String::from("Resume el siguiente texto en una frase.\n\n");
    let words = ["modelo", "lenguaje", "memoria", "contexto", "tarjeta", "gráfica", "procesador", "velocidad", "tokens", "capas", "expertos", "atención"];
    for i in 0..1700 {
        prompt.push_str(words[(i * 7 + i / 3) % words.len()]);
        prompt.push(if i % 13 == 12 { '.' } else { ' ' });
    }
    let body = json!({ "prompt": prompt, "n_predict": 128, "cache_prompt": false, "temperature": 0.0, "ignore_eos": true, "stream": false });
    let r = engine
        .http()
        .post(format!("{base}/completion"))
        .json(&body)
        .timeout(Duration::from_secs(600))
        .send()
        .await?;
    let v: Value = r.json().await?;
    let t = &v["timings"];
    let gen_tps = t["predicted_per_second"].as_f64().unwrap_or(0.0);
    let pp = t["prompt_per_second"].as_f64().unwrap_or(0.0);
    if gen_tps <= 0.0 {
        return Err(AppError::msg(format!("El motor no devolvió tiempos: {}", v.get("error").map(|e| e.to_string()).unwrap_or_default())));
    }
    Ok(((gen_tps * 10.0).round() / 10.0, pp.round()))
}

/// La primera petición tras cargar es más lenta (inicialización de CUDA, páginas frías): se descarta.
async fn warm_and_run(engine: &EngineManager) -> AppResult<(f64, f64)> {
    run_once(engine).await?;
    run_once(engine).await
}

pub async fn optimize(app: &AppHandle, db: &Arc<Db>, engine: &Arc<EngineManager>, kind: &str) -> AppResult<Vec<BenchResult>> {
    let _use = engine.usage().read_owned().await;
    let (params, prefs) = engine.last_load().ok_or_else(|| AppError::msg("Carga primero un modelo."))?;
    let info = loader::model_info(db, &params.model);
    let mut variants: Vec<(String, LoadParams, EnginePrefs)> = Vec::new();
    match kind {
        "moe" => {
            let info = info.as_ref().filter(|i| i.is_moe()).ok_or_else(|| AppError::msg("El modelo cargado no es MoE."))?;
            let cur = params.n_cpu_moe.unwrap_or(0) as i64;
            let n = info.block_count as i64;
            let mut seen = std::collections::BTreeSet::new();
            for d in [-2i64, 0, 2, 4] {
                let k = (cur + d).clamp(0, n);
                if seen.insert(k) {
                    let mut p = params.clone();
                    p.n_cpu_moe = Some(k as u32).filter(|k| *k > 0);
                    p.gpu_layers = if p.gpu_layers == "auto" { "all".into() } else { p.gpu_layers };
                    variants.push((format!("--n-cpu-moe {k}"), p, prefs));
                }
            }
        }
        "threads" => {
            let topo = crate::perf::cpu_topology();
            let base = params.threads.unwrap_or(topo.physical);
            let mut seen = std::collections::BTreeSet::new();
            for t in [base.saturating_sub(2), base, base + 2, topo.logical] {
                let t = t.clamp(1, topo.logical);
                if seen.insert(t) {
                    let mut p = params.clone();
                    p.threads = Some(t);
                    variants.push((format!("-t {t}"), p, prefs));
                }
            }
        }
        "engines" => {
            for k in [EngineKind::Ik, EngineKind::Official] {
                let pr = EnginePrefs { engine: k, backend: prefs.backend };
                variants.push((k.label().to_string(), params.clone(), pr));
                // Con expertos en RAM, un micro-batch mayor acelera mucho la lectura en llama.cpp oficial.
                if k == EngineKind::Official && info.as_ref().is_some_and(|i| i.is_moe()) && params.ubatch.unwrap_or(512) < 2048 {
                    let p = LoadParams { ubatch: Some(2048), batch: Some(params.batch.unwrap_or(2048).max(2048)), ..params.clone() };
                    variants.push((format!("{} · -ub 2048", k.label()), p, pr));
                }
            }
        }
        _ => return Err(AppError::msg("Tipo de prueba desconocido")),
    }

    let total = variants.len();
    let mut results = Vec::new();
    for (i, (label, p, pr)) in variants.iter().enumerate() {
        let _ = app.emit("bench://progress", json!({ "step": i + 1, "total": total, "label": label }));
        let r = match engine.load(p.clone(), *pr).await {
            Ok(st) if st.engine == Some(pr.engine) || kind != "engines" => match warm_and_run(engine).await {
                Ok((g, pp)) => BenchResult::ok(label, g, pp),
                Err(e) => BenchResult::failed(label, e),
            },
            Ok(_) => BenchResult::failed(label, "Este motor no pudo cargar el modelo"),
            Err(e) => BenchResult::failed(label, e),
        };
        results.push(r);
    }

    // Quedarse con el más rápido y guardarlo en el perfil del modelo.
    let best = best_of(&results);
    let (bp, bprefs) = match best {
        Some(i) => (variants[i].1.clone(), variants[i].2),
        None => (params.clone(), prefs),
    };
    let mut profile = loader::load_profile(db, &params.model);
    match kind {
        "engines" => {
            profile.engine = Some(bprefs.engine);
            let mut saved = profile.params.clone().unwrap_or_else(|| bp.clone());
            saved.ubatch = bp.ubatch;
            saved.batch = bp.batch;
            profile.params = Some(saved);
            for r in &results {
                profile.bench.insert(r.label.clone(), r.gen_tps);
            }
        }
        "moe" => {
            let mut saved = bp.clone();
            saved.gpu_layers = "all".into();
            profile.params = Some(saved);
        }
        _ => {
            let mut saved = profile.params.clone().unwrap_or_else(|| bp.clone());
            saved.threads = bp.threads;
            profile.params = Some(saved);
        }
    }
    loader::save_profile(db, &params.model, &profile)?;
    let _ = app.emit("bench://progress", json!({ "step": total, "total": total, "label": "Recargando la mejor opción…" }));
    engine.load(bp, bprefs).await?;
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gana_el_mas_rapido_en_conjunto() {
        // Medido con Qwen4-35B-A3B: ik escribe más rápido, el oficial lee tres veces más deprisa.
        let r = [BenchResult::ok("ik", 30.0, 372.0), BenchResult::ok("oficial", 25.0, 1100.0), BenchResult::failed("x", "no carga")];
        assert_eq!(best_of(&r), Some(1));
        // Si leen igual, decide la escritura.
        assert_eq!(best_of(&[BenchResult::ok("a", 60.0, 900.0), BenchResult::ok("b", 97.0, 900.0)]), Some(1));
        assert_eq!(best_of(&[BenchResult::failed("x", "no")]), None);
    }
}
