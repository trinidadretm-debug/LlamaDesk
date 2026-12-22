//! Carga inteligente (sección 7.1): parámetros del perfil del modelo o de Ultron,
//! reparto automático GPU/RAM con verificación real y reintentos ante falta de memoria,
//! y guardado del reparto ganador en el perfil del modelo.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::db::Db;
use crate::engine::args_builder::LoadParams;
use crate::engine::health::Failure;
use crate::engine::sidecar::{EngineManager, EnginePrefs, EngineState};
use crate::engine::{Backend, EngineKind};
use crate::error::{AppError, AppResult};
use crate::estimator::{self, EstimateInput, MB};
use crate::gguf::{self, model_info::ModelInfo};
use crate::settings::{self, AppSettings};
use crate::telemetry::Telemetry;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SplitRecord {
    /// true = funcionó el ajuste automático propio del motor (--fit / -ngl auto).
    pub engine_fit: bool,
    pub gpu_layers: Option<String>,
    pub n_cpu_moe: Option<u32>,
    pub cpu_moe: bool,
}

/// Perfil por modelo: últimos ajustes de carga y muestreo, motor y repartos que funcionaron.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelProfile {
    pub params: Option<LoadParams>,
    pub sampling: Option<Value>,
    pub engine: Option<EngineKind>,
    pub backend: Option<Backend>,
    /// Cargar sin proyector de visión (ahorra VRAM).
    pub no_vision: bool,
    /// clave "ctx|kvK|kvV|GPU" → reparto ganador
    pub splits: BTreeMap<String, SplitRecord>,
    /// Ganador del comparador de motores (tok/s por motor).
    pub bench: BTreeMap<String, f64>,
}

pub fn profile_key(model: &str) -> String {
    format!("profile:{}", model.to_lowercase())
}

pub fn load_profile(db: &Db, model: &str) -> ModelProfile {
    db.get_setting(&profile_key(model)).ok().flatten().and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default()
}

/// Una sola vez: pasa a llama.cpp oficial las instalaciones que tenían ik_llama.cpp por defecto.
/// En MoE sube el micro-batch y olvida los repartos medidos con ik (se vuelven a ajustar solos).
/// Después el usuario puede elegir ik y se respeta.
pub fn migrate_default_engine(db: &Db) -> AppResult<()> {
    const DONE: &str = "migration:official_default";
    if db.get_setting(DONE)?.is_some() {
        return Ok(());
    }
    if db.get_setting("app")?.is_some() {
        let mut cfg = AppSettings::load(db)?;
        cfg.engine = EngineKind::Official;
        cfg.save(db)?;
    }
    let keys: Vec<String> = db.with_conn(|c| c.prepare("SELECT key FROM settings WHERE key LIKE 'profile:%'")?.query_map([], |r| r.get(0))?.collect())?;
    for k in keys {
        let Some(mut p) = db.get_setting(&k)?.and_then(|v| serde_json::from_value::<ModelProfile>(v).ok()) else { continue };
        if p.engine == Some(EngineKind::Ik) {
            p.engine = None;
        }
        p.splits.clear();
        if let Some(l) = p.params.as_mut().filter(|l| l.ubatch == Some(1024)) {
            l.ubatch = Some(2048);
        }
        db.set_setting(&k, &serde_json::to_value(p)?)?;
    }
    db.set_setting(DONE, &Value::Bool(true))
}

pub fn save_profile(db: &Db, model: &str, p: &ModelProfile) -> AppResult<()> {
    db.set_setting(&profile_key(model), &serde_json::to_value(p)?)
}

/// Proyector emparejado (registro de descargas) o el mejor de la carpeta.
pub fn find_mmproj(db: &Db, model: &str) -> Option<String> {
    let paired: Option<String> = db
        .with_conn(|c| {
            use rusqlite::OptionalExtension;
            c.query_row("SELECT mmproj_path FROM mmproj_pairs WHERE lower(model_path)=lower(?1)", [model], |r| r.get(0)).optional()
        })
        .ok()
        .flatten();
    if let Some(p) = paired.filter(|p| Path::new(p).is_file()) {
        return Some(p);
    }
    let path = Path::new(model);
    let name = path.file_stem().and_then(|f| f.to_str()).unwrap_or("");
    path.parent().and_then(|d| crate::models::pick_mmproj(d, name)).map(|p| p.to_string_lossy().into_owned())
}

pub struct HwView {
    pub vram_total: u64,
    pub vram_used_others: u64,
    pub ram_available: u64,
    pub gpu_name: String,
}

pub fn hw_view(tel: &Telemetry, engine: &EngineManager) -> HwView {
    // Lectura fresca: con la ventana oculta la telemetría no se actualiza.
    tel.read_hw(&engine.pids());
    let snap = tel.snapshot();
    let g = snap.gpus.first();
    // La VRAM del modelo cargado ahora se liberará al cambiarlo: no cuenta como "de otros".
    let mine = tel.process_vram(&engine.pids());
    HwView {
        vram_total: g.map(|g| g.vram_total).unwrap_or(0),
        vram_used_others: g.map(|g| g.vram_used.saturating_sub(mine)).unwrap_or(0),
        // Igual con la RAM que ocupa el modelo cargado.
        ram_available: (snap.ram_available + snap.engine_ram).min(snap.ram_total),
        gpu_name: g.map(|g| g.name.clone()).unwrap_or_default(),
    }
}

pub fn estimate_input(cfg: &AppSettings, hw: &HwView, p: &LoadParams, mmproj_bytes: u64) -> EstimateInput {
    EstimateInput {
        ctx: p.ctx_size.filter(|c| *c > 0).unwrap_or(8192) as u64,
        cache_type_k: p.cache_type_k.clone().unwrap_or_else(|| "f16".into()),
        cache_type_v: p.cache_type_v.clone().unwrap_or_else(|| "f16".into()),
        ubatch: p.ubatch.unwrap_or(512) as u64,
        mmproj_bytes,
        vram_total: if p.gpu_layers == "0" { 0 } else { hw.vram_total },
        vram_used_others: hw.vram_used_others,
        ram_available: hw.ram_available,
        margin: cfg.vram_margin_mb * MB,
        gpu_bw_gbs: cfg.gpu_bw_gbs.unwrap_or_else(|| estimator::gpu_bandwidth(&hw.gpu_name)),
        ram_bw_gbs: cfg.ram_bw_gbs,
        parallel: p.parallel.unwrap_or(1) as u64,
    }
}

pub fn model_info(db: &Db, model: &str) -> Option<ModelInfo> {
    gguf::local_info(db, Path::new(model)).ok()
}

/// Parámetros de partida: explícitos › perfil del modelo › Ultron (con el mayor contexto que quepa).
pub fn initial_params(db: &Db, cfg: &AppSettings, hw: &HwView, model: &str, info: Option<&ModelInfo>, no_vision: bool) -> LoadParams {
    let profile = load_profile(db, model);
    if let Some(mut p) = profile.params {
        p.model = model.to_string();
        if no_vision || profile.no_vision {
            p.mmproj = None;
        } else if p.mmproj.as_ref().is_none_or(|m| {
            let name = Path::new(model).file_stem().and_then(|f| f.to_str()).unwrap_or("");
            !Path::new(m).is_file() || !crate::models::mmproj_fits(Path::new(m), name)
        }) {
            p.mmproj = find_mmproj(db, model);
        }
        return p;
    }
    let moe = info.map(|i| i.is_moe()).unwrap_or_else(|| settings::looks_moe(model));
    let mmproj = if no_vision { None } else { find_mmproj(db, model) };
    let mut p = settings::ultron_load_params(model, mmproj.clone(), moe);
    if let Some(i) = info {
        let mm = mmproj.as_ref().and_then(|m| std::fs::metadata(m).ok()).map(|m| m.len()).unwrap_or(0);
        let inp = estimate_input(cfg, hw, &p, mm);
        let max = settings::ultron_ctx_max();
        let ctx = estimator::best_context(i, &inp, 8192, max);
        p.ctx_size = Some(ctx as u32);
    }
    p
}

fn split_key(p: &LoadParams, hw: &HwView) -> String {
    format!(
        "{}|{}|{}|{}",
        p.ctx_size.unwrap_or(0),
        p.cache_type_k.as_deref().unwrap_or("f16"),
        p.cache_type_v.as_deref().unwrap_or("f16"),
        hw.gpu_name
    )
}

/// Aplica el plan del estimador (capas en GPU o expertos MoE a RAM).
fn apply_plan(p: &mut LoadParams, info: &ModelInfo, cfg: &AppSettings, hw: &HwView) {
    let mm = p.mmproj.as_ref().and_then(|m| std::fs::metadata(m).ok()).map(|m| m.len()).unwrap_or(0);
    let e = estimator::estimate(info, &estimate_input(cfg, hw, p, mm));
    match e.fit {
        estimator::Fit::Gpu => {
            p.gpu_layers = "all".into();
            p.n_cpu_moe = None;
            p.cpu_moe = false;
        }
        _ => {
            p.gpu_layers = e.gpu_layers.to_string();
            p.n_cpu_moe = e.n_cpu_moe.filter(|k| *k > 0);
            p.cpu_moe = false;
        }
    }
}

/// ¿Cargar directamente con todas las capas en GPU en vez de usar el ajuste del motor?
/// Un reparto propio ya guardado (p. ej. tras quedarse sin memoria) siempre se respeta.
fn skip_engine_fit(rec: Option<&SplitRecord>, fits_gpu: bool) -> bool {
    fits_gpu && rec.is_none_or(|r| r.engine_fit)
}

pub struct LoadOptions {
    pub model: String,
    /// Slots paralelos forzados (modo servidor).
    pub parallel: Option<u32>,
    pub params: Option<LoadParams>,
    pub engine: Option<EngineKind>,
    pub backend: Option<Backend>,
    pub no_vision: bool,
    /// Contexto solo para esta carga (contexto automático); el del perfil no cambia.
    pub ctx: Option<u32>,
}

pub async fn smart_load(db: &Db, tel: &Telemetry, engine: &Arc<EngineManager>, opts: LoadOptions) -> AppResult<EngineState> {
    let cfg = AppSettings::load(db)?;
    let model = opts.model.clone();
    let info = model_info(db, &model);
    let hw = hw_view(tel, engine);
    let mut profile = load_profile(db, &model);
    let mut p = match opts.params.clone() {
        Some(p) => LoadParams { model: model.clone(), ..p },
        None => initial_params(db, &cfg, &hw, &model, info.as_ref(), opts.no_vision),
    };

    // Los slots del modo servidor valen solo para esta carga: en el perfil quedan los del usuario
    // (si se guardaran, el chat se quedaría con el contexto dividido).
    let user_parallel = p.parallel;
    let user_ctx = p.ctx_size;
    if opts.ctx.is_some() {
        p.ctx_size = opts.ctx;
    }
    if let Some(n) = opts.parallel {
        p.parallel = Some(n.max(1));
    }

    // Motor: el elegido para esta carga › el del perfil del modelo › el general (oficial por defecto).
    let mut prefs = EnginePrefs {
        engine: opts.engine.or(profile.engine).unwrap_or(cfg.engine),
        backend: opts.backend.or(profile.backend).or(cfg.backend),
    };
    if let Some(i) = &info {
        if i.ik_only {
            prefs.engine = EngineKind::Ik;
        }
    }

    let mode = cfg.split_mode.as_str();
    match mode {
        "cpu" => {
            prefs.backend = Some(Backend::Cpu);
            p.gpu_layers = "0".into();
        }
        "gpu" => {
            p.gpu_layers = "all".into();
            p.n_cpu_moe = None;
            p.cpu_moe = false;
        }
        _ => {}
    }

    let auto = mode == "auto" && opts.params.is_none() && prefs.backend != Some(Backend::Cpu);
    let key = split_key(&p, &hw);
    let mut used_engine_fit = false;
    if auto {
        // Si cabe entero, todas las capas a la GPU: el --fit de ik_llama.cpp es demasiado prudente y
        // dejaba pesos y KV en RAM (medido con gemma-4 E4B: 34 tok/s con --fit, 62 sin él).
        let mm = p.mmproj.as_ref().and_then(|m| std::fs::metadata(m).ok()).map(|m| m.len()).unwrap_or(0);
        let fits_gpu = info.as_ref().is_some_and(|i| estimator::estimate(i, &estimate_input(&cfg, &hw, &p, mm)).fit == estimator::Fit::Gpu);
        match profile.splits.get(&key) {
            rec if skip_engine_fit(rec, fits_gpu) => {
                p.gpu_layers = "all".into();
                p.n_cpu_moe = None;
                p.cpu_moe = false;
            }
            Some(rec) if rec.engine_fit => {
                p.gpu_layers = "auto".into();
                used_engine_fit = true;
            }
            Some(rec) => {
                p.gpu_layers = rec.gpu_layers.clone().unwrap_or_else(|| "all".into());
                p.n_cpu_moe = rec.n_cpu_moe;
                p.cpu_moe = rec.cpu_moe;
            }
            None => {
                // Primer intento: el ajuste automático del propio motor.
                p.gpu_layers = "auto".into();
                p.n_cpu_moe = None;
                used_engine_fit = true;
            }
        }
    }

    let mut attempt = 0;
    let result = loop {
        attempt += 1;
        match engine.load(p.clone(), prefs).await {
            // Con poca VRAM el ajuste del motor puede mandar capas enteras a la CPU. En MoE rinde más
            // tener todas en la GPU y todos los expertos en RAM (Qwen4-35B a 128K: 9,8 → 21,3 tok/s).
            Ok(st) if auto && used_engine_fit && st.layers_on_cpu && info.as_ref().is_some_and(|i| i.is_moe()) => {
                engine_log(engine, "El reparto automático dejó capas en la CPU: se prueba con todas en la GPU y los expertos en RAM.");
                let fit = p.clone();
                p.gpu_layers = "all".into();
                p.n_cpu_moe = None;
                p.cpu_moe = true;
                match engine.load(p.clone(), prefs).await {
                    Ok(better) => {
                        used_engine_fit = false;
                        break Ok(better);
                    }
                    Err(_) => {
                        p = fit;
                        break engine.load(p.clone(), prefs).await;
                    }
                }
            }
            Ok(st) => break Ok(st),
            Err(e) => {
                let oom = engine.last_failure() == Some(Failure::OutOfMemory);
                if !(auto && oom) || attempt >= 6 {
                    break Err(e);
                }
                let Some(info) = &info else { break Err(e) };
                if used_engine_fit {
                    // El ajuste del motor no bastó: usar el plan propio.
                    used_engine_fit = false;
                    apply_plan(&mut p, info, &cfg, &hw);
                } else if info.is_moe() {
                    let n = info.block_count;
                    let k = p.n_cpu_moe.unwrap_or(0) + 2;
                    if k >= n {
                        p.n_cpu_moe = None;
                        p.cpu_moe = true;
                        let ngl = p.gpu_layers.parse::<u32>().unwrap_or(n).saturating_sub(2);
                        p.gpu_layers = ngl.to_string();
                    } else {
                        p.n_cpu_moe = Some(k);
                    }
                } else {
                    let ngl = p.gpu_layers.parse::<u32>().unwrap_or(info.block_count).saturating_sub(2);
                    p.gpu_layers = ngl.to_string();
                }
                engine_log(engine, &format!("Memoria insuficiente: reintento {attempt}/6 con -ngl {} {}", p.gpu_layers, p.n_cpu_moe.map(|k| format!("--n-cpu-moe {k}")).unwrap_or_default()));
            }
        }
    };

    let st = result.map_err(|e| {
        if engine.last_failure() == Some(Failure::OutOfMemory) {
            AppError::msg(format!("{e} Sugerencia: reduce el contexto (p. ej. a 8K) o usa una cuantización menor (Q4_K_M)."))
        } else {
            e
        }
    })?;

    // Guardar en el perfil: parámetros, motor que funcionó y reparto ganador.
    if auto {
        profile.splits.insert(
            key,
            SplitRecord { engine_fit: used_engine_fit, gpu_layers: Some(p.gpu_layers.clone()), n_cpu_moe: p.n_cpu_moe, cpu_moe: p.cpu_moe },
        );
    }
    let mut saved = p.clone();
    saved.parallel = user_parallel;
    saved.ctx_size = user_ctx;
    if auto {
        // En el perfil se guarda "automático": el reparto va en `splits`.
        saved.gpu_layers = "auto".into();
        saved.n_cpu_moe = None;
        saved.cpu_moe = false;
    }
    profile.params = Some(saved);
    if let Some(k) = st.engine {
        if k != prefs.engine {
            // El motor preferido no sirvió para este modelo: recordarlo.
            profile.engine = Some(k);
        }
    }
    save_profile(db, &model, &profile)?;
    if engine.is_main() {
        AppSettings::remember_model(db, &model)?;
    }
    Ok(st)
}

fn engine_log(engine: &EngineManager, msg: &str) {
    engine.push_log(msg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_usa_fit_si_cabe_en_gpu() {
        let fit = SplitRecord { engine_fit: true, ..Default::default() };
        let propio = SplitRecord { gpu_layers: Some("40".into()), ..Default::default() };
        assert!(skip_engine_fit(None, true));
        assert!(skip_engine_fit(Some(&fit), true));
        assert!(!skip_engine_fit(Some(&propio), true), "respeta el reparto que ya funcionó");
        assert!(!skip_engine_fit(None, false));
    }

    #[test]
    fn migra_a_oficial_una_sola_vez() {
        let f = std::env::temp_dir().join(format!("llamadesk-mig-{}.db", crate::db::now()));
        {
            let db = Db::open(&f).unwrap();
            AppSettings { engine: EngineKind::Ik, ..Default::default() }.save(&db).unwrap();
            let mut p = ModelProfile { engine: Some(EngineKind::Ik), ..Default::default() };
            p.params = Some(LoadParams { ubatch: Some(1024), ctx_size: Some(32768), ..Default::default() });
            save_profile(&db, "m.gguf", &p).unwrap();
            migrate_default_engine(&db).unwrap();
            let q = load_profile(&db, "m.gguf");
            assert_eq!(AppSettings::load(&db).unwrap().engine, EngineKind::Official);
            assert_eq!((q.engine, q.params.as_ref().unwrap().ubatch, q.params.as_ref().unwrap().ctx_size), (None, Some(2048), Some(32768)));
            // Si luego el usuario elige ik, no se le cambia otra vez.
            AppSettings { engine: EngineKind::Ik, ..Default::default() }.save(&db).unwrap();
            migrate_default_engine(&db).unwrap();
            assert_eq!(AppSettings::load(&db).unwrap().engine, EngineKind::Ik);
        }
        let _ = std::fs::remove_file(f);
    }
}
