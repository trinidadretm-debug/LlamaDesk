//! Métricas del motor: `/metrics` (Prometheus) y `/slots` (tokens generados en vivo).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use serde_json::Value;

#[derive(Debug, Clone, Default, serde::Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct InferenceSample {
    /// tok/s de generación en vivo (diferencia de tokens decodificados entre lecturas).
    pub gen_tps: Option<f32>,
    pub busy: bool,
    pub kv_usage: Option<f32>,
    pub requests_processing: Option<f32>,
    pub prompt_tps_avg: Option<f32>,
    pub gen_tps_avg: Option<f32>,
    pub tokens_predicted_total: Option<f64>,
    pub tokens_prompt_total: Option<f64>,
    /// Tokens que ocupa la conversación en curso (o la última), venga del chat o de un agente externo.
    pub ctx_used: Option<u64>,
    /// Última velocidad de generación medida: evita huecos entre respuestas cortas.
    pub last_gen_tps: Option<f32>,
    /// Velocidad de lectura y tiempo hasta el primer token de la última petición.
    pub prompt_tps: Option<f32>,
    pub ttft_ms: Option<u64>,
}

/// Conversación más larga entre los slots. llama.cpp: `n_prompt_tokens` ya incluye lo generado; ik: `n_past`.
fn ctx_used(slots: &Value) -> Option<u64> {
    slots.as_array()?.iter().filter_map(|s| s.get("n_prompt_tokens").or_else(|| s.get("n_past")).and_then(Value::as_u64)).max().filter(|n| *n > 0)
}

pub fn parse_prometheus(text: &str) -> HashMap<String, f64> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let k = it.next()?;
            let v: f64 = it.next()?.parse().ok()?;
            let k = k.split('{').next().unwrap_or(k).trim_start_matches("llamacpp:").to_string();
            Some((k, v))
        })
        .collect()
}

#[derive(Default)]
pub struct InferenceReader {
    /// Motor (URL) al que pertenecen los datos guardados.
    base: String,
    last_decoded: Option<(u64, Instant)>,
    /// (tokens, segundos) de lectura acumulados.
    last_prompt: Option<(f64, f64)>,
    ctx_used: Option<u64>,
    last_gen_tps: Option<f32>,
    prompt_tps: Option<f32>,
    ttft_ms: Option<u64>,
}

impl InferenceReader {
    /// Los contadores avanzan al terminar de leer cada petición: la diferencia es la última.
    fn note_prompt(&mut self, tokens: f64, secs: f64) {
        match self.last_prompt {
            Some((t, s)) if tokens > t && secs > s => {
                self.prompt_tps = Some(((tokens - t) / (secs - s)) as f32);
                self.ttft_ms = Some(((secs - s) * 1000.0) as u64);
            }
            // Recién abierto el panel: la media desde que se cargó el modelo.
            None if tokens > 0.0 && secs > 0.0 => self.prompt_tps = Some((tokens / secs) as f32),
            _ => {}
        }
        self.last_prompt = Some((tokens, secs));
    }

    pub async fn sample(&mut self, http: &reqwest::Client, base: &str) -> InferenceSample {
        if self.base != base {
            *self = Self { base: base.to_string(), ..Default::default() };
        }
        let mut s = InferenceSample::default();
        if let Ok(r) = http.get(format!("{base}/metrics")).timeout(Duration::from_millis(800)).send().await {
            if let Ok(t) = r.text().await {
                let m = parse_prometheus(&t);
                s.kv_usage = m.get("kv_cache_usage_ratio").map(|v| *v as f32);
                s.requests_processing = m.get("requests_processing").map(|v| *v as f32);
                s.prompt_tps_avg = m.get("prompt_tokens_seconds").map(|v| *v as f32);
                s.gen_tps_avg = m.get("predicted_tokens_seconds").map(|v| *v as f32);
                s.tokens_predicted_total = m.get("tokens_predicted_total").copied();
                s.tokens_prompt_total = m.get("prompt_tokens_total").copied();
                if let (Some(t), Some(sec)) = (s.tokens_prompt_total, m.get("prompt_seconds_total")) {
                    self.note_prompt(t, *sec);
                }
                s.busy = s.requests_processing.unwrap_or(0.0) > 0.0;
            }
        }
        // /slots: tokens decodificados por slot para la velocidad instantánea.
        if let Ok(r) = http.get(format!("{base}/slots")).timeout(Duration::from_millis(800)).send().await {
            if let Ok(v) = r.json::<Value>().await {
                // Al terminar, algunos motores vacían el slot: se conserva el último dato.
                self.ctx_used = ctx_used(&v).or(self.ctx_used);
                let mut decoded = 0u64;
                let mut processing = false;
                for slot in v.as_array().into_iter().flatten() {
                    // llama.cpp: "is_processing"; ik_llama.cpp: "state" (0 = libre).
                    processing |= slot.get("is_processing").and_then(Value::as_bool).unwrap_or(false)
                        || slot.get("state").and_then(Value::as_u64).is_some_and(|s| s != 0);
                    decoded += slot
                        .pointer("/next_token/0/n_decoded")
                        .or_else(|| slot.pointer("/next_token/n_decoded"))
                        .or_else(|| slot.get("n_decoded"))
                        .and_then(Value::as_u64)
                        .unwrap_or(0);
                }
                s.busy |= processing;
                let now = Instant::now();
                if let Some((prev, t)) = self.last_decoded {
                    let dt = now.duration_since(t).as_secs_f32();
                    if processing && decoded > prev && prev > 0 && dt > 0.05 {
                        s.gen_tps = Some(((decoded - prev) as f32 / dt * 10.0).round() / 10.0);
                        self.last_gen_tps = s.gen_tps;
                    }
                }
                self.last_decoded = Some((decoded, now));
            }
        }
        if !s.busy {
            self.last_decoded = None;
        }
        s.ctx_used = self.ctx_used;
        s.last_gen_tps = self.last_gen_tps;
        s.prompt_tps = self.prompt_tps;
        s.ttft_ms = self.ttft_ms;
        s
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn contexto_en_uso() {
        // Forma real de /slots con Claude Code conectado.
        assert_eq!(super::ctx_used(&json!([{ "n_prompt_tokens": 46009, "n_prompt_tokens_cache": 44112 }])), Some(46009));
        assert_eq!(super::ctx_used(&json!([{ "n_past": 300 }, { "n_past": 1200 }])), Some(1200));
        assert_eq!(super::ctx_used(&json!([{ "n_prompt_tokens": 0 }])), None);
        assert_eq!(super::ctx_used(&json!({ "error": "x" })), None);
    }

    #[test]
    fn lectura_y_primer_token() {
        let mut r = super::InferenceReader::default();
        r.note_prompt(1000.0, 2.0);
        assert_eq!((r.prompt_tps, r.ttft_ms), (Some(500.0), None));
        r.note_prompt(1600.0, 2.5);
        assert_eq!((r.prompt_tps, r.ttft_ms), (Some(1200.0), Some(500)));
        // Sin peticiones nuevas se mantiene la última.
        r.note_prompt(1600.0, 2.5);
        assert_eq!((r.prompt_tps, r.ttft_ms), (Some(1200.0), Some(500)));
    }

    #[test]
    fn prometheus() {
        let m = super::parse_prometheus("# HELP x\nllamacpp:kv_cache_usage_ratio 0.25\nllamacpp:requests_processing{a=\"b\"} 1\n");
        assert_eq!(m["kv_cache_usage_ratio"], 0.25);
        assert_eq!(m["requests_processing"], 1.0);
    }
}
