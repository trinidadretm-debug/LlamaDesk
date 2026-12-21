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
    last_decoded: Option<(u64, Instant)>,
}

impl InferenceReader {
    pub async fn sample(&mut self, http: &reqwest::Client, base: &str) -> InferenceSample {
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
                s.busy = s.requests_processing.unwrap_or(0.0) > 0.0;
            }
        }
        // /slots: tokens decodificados por slot para la velocidad instantánea.
        if let Ok(r) = http.get(format!("{base}/slots")).timeout(Duration::from_millis(800)).send().await {
            if let Ok(v) = r.json::<Value>().await {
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
                    if processing && decoded >= prev && dt > 0.05 {
                        s.gen_tps = Some(((decoded - prev) as f32 / dt * 10.0).round() / 10.0);
                    }
                }
                self.last_decoded = Some((decoded, now));
            }
        }
        if !s.busy {
            self.last_decoded = None;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn prometheus() {
        let m = super::parse_prometheus("# HELP x\nllamacpp:kv_cache_usage_ratio 0.25\nllamacpp:requests_processing{a=\"b\"} 1\n");
        assert_eq!(m["kv_cache_usage_ratio"], 0.25);
        assert_eq!(m["requests_processing"], 1.0);
    }
}
