//! Ajustes de la app (en SQLite) y perfil "Ultron" (profiles/ultron.json).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::db::Db;
use crate::engine::args_builder::{IkOptions, LoadParams};
use crate::engine::{Backend, EngineKind};
use crate::error::AppResult;

pub const ULTRON_PROFILE: &str = include_str!("../../profiles/ultron.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ToolSettings {
    pub enabled: bool,
    pub web_search: bool,
    pub fetch_url: bool,
    pub date_time: bool,
    pub max_rounds: u32,
    /// "duckduckgo" (sin clave) | "tavily" | "brave"
    pub search_provider: String,
    pub tavily_key: Option<String>,
    pub brave_key: Option<String>,
}

impl Default for ToolSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            web_search: true,
            fetch_url: true,
            date_time: true,
            max_rounds: 6,
            search_provider: "duckduckgo".into(),
            tavily_key: None,
            brave_key: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AppSettings {
    pub model_dirs: Vec<String>,
    /// Motor general (por defecto llama.cpp oficial).
    pub engine: EngineKind,
    /// None = automático.
    pub backend: Option<Backend>,
    pub last_model: Option<String>,
    /// Carpeta donde se guardan las descargas (cualquier unidad). Se escanea también.
    pub download_dir: String,
    /// Intervalo de telemetría con la ventana activa (ms).
    pub telemetry_interval_ms: u64,
    /// Reparto GPU/RAM: "auto" | "gpu" | "manual" | "cpu".
    pub split_mode: String,
    /// El contexto crece y se reduce solo según lo que necesite cada conversación.
    pub auto_context: bool,
    /// Margen de seguridad de VRAM (MB).
    pub vram_margin_mb: u64,
    /// Ancho de banda de la GPU (GB/s); None = por el nombre de la GPU.
    pub gpu_bw_gbs: Option<f64>,
    /// Ancho de banda de la RAM (GB/s) para estimar tok/s.
    pub ram_bw_gbs: f64,
    /// Proyector de visión preferido al descargar: "f16" | "bf16" | "q8_0" | "ask".
    pub mmproj_pref: String,
    /// Descargas simultáneas y límite de velocidad (KB/s, 0 = sin límite).
    pub max_downloads: u32,
    pub speed_limit_kbps: u64,
    /// Rendimiento (sección 8.5).
    pub perf_mode: bool,
    pub ui_low_priority: bool,
    pub numa: bool,
    pub tool_rounds_hint: Option<u32>,
    pub tools: ToolSettings,
    pub image: crate::tools::image::ImageSettings,
    /// Parámetros de muestreo por defecto (JSON estilo OpenAI/llama-server).
    pub sampling: Value,
}

fn ultron() -> Value {
    serde_json::from_str(ULTRON_PROFILE).unwrap_or(Value::Null)
}

impl Default for AppSettings {
    fn default() -> Self {
        let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
        let mut model_dirs = vec![home.join("LlamaDesk").join("models").to_string_lossy().into_owned()];
        // Reutilizar modelos ya descargados con LM Studio si existen.
        let lms = home.join(".lmstudio").join("models");
        if lms.is_dir() {
            model_dirs.push(lms.to_string_lossy().into_owned());
        }
        let p = ultron();
        let mut sampling = p.get("sampling").cloned().unwrap_or(Value::Null);
        if let Some(o) = sampling.as_object_mut() {
            o.remove("useModelDefaults");
        }
        Self {
            download_dir: model_dirs[0].clone(),
            telemetry_interval_ms: 1000,
            split_mode: "auto".into(),
            auto_context: true,
            vram_margin_mb: 500,
            gpu_bw_gbs: None,
            ram_bw_gbs: 50.0,
            mmproj_pref: "f16".into(),
            max_downloads: 2,
            speed_limit_kbps: 0,
            perf_mode: false,
            ui_low_priority: true,
            numa: false,
            tool_rounds_hint: None,
            model_dirs,
            engine: EngineKind::Official,
            backend: None,
            last_model: None,
            tools: ToolSettings::default(),
            image: Default::default(),
            sampling,
        }
    }
}

impl AppSettings {
    pub fn load(db: &Db) -> AppResult<Self> {
        Ok(match db.get_setting("app")? {
            Some(v) => serde_json::from_value(v.clone()).unwrap_or_else(|_| Self::salvage(v)),
            None => Self::default(),
        })
    }

    /// Si un valor guardado no se entiende, se descarta solo ese y no toda la configuración.
    fn salvage(saved: Value) -> Self {
        let mut good = serde_json::Map::new();
        for (k, v) in saved.as_object().cloned().unwrap_or_default() {
            good.insert(k.clone(), v);
            if serde_json::from_value::<Self>(Value::Object(good.clone())).is_err() {
                good.remove(&k);
            }
        }
        serde_json::from_value(Value::Object(good)).unwrap_or_default()
    }

    /// Anota el último modelo cargado sin tocar lo demás.
    pub fn remember_model(db: &Db, model: &str) -> AppResult<()> {
        let mut cfg = Self::load(db)?;
        if cfg.last_model.as_deref() != Some(model) {
            cfg.last_model = Some(model.to_string());
            cfg.save(db)?;
        }
        Ok(())
    }

    /// Carpetas a escanear: las configuradas + la de descargas (sin duplicados).
    pub fn scan_dirs(&self) -> Vec<String> {
        let mut v = self.model_dirs.clone();
        if !self.download_dir.is_empty() && !v.iter().any(|d| d.eq_ignore_ascii_case(&self.download_dir)) {
            v.insert(0, self.download_dir.clone());
        }
        v
    }

    pub fn save(&self, db: &Db) -> AppResult<()> {
        db.set_setting("app", &serde_json::to_value(self)?)
    }
}

/// Parámetros de carga del perfil Ultron para un modelo.
pub fn ultron_load_params(model: &str, mmproj: Option<String>, moe_hint: bool) -> LoadParams {
    let p = ultron();
    let l = &p["load"];
    let s = |k: &str| l.get(k).and_then(Value::as_str).map(String::from);
    let n = |k: &str| l.get(k).and_then(Value::as_u64).map(|v| v as u32);
    let b = |k: &str, d: bool| l.get(k).and_then(Value::as_bool).unwrap_or(d);
    let ik = &l["ik"];
    LoadParams {
        model: model.to_string(),
        mmproj,
        ctx_size: n("ctxSize"),
        gpu_layers: s("gpuLayers").unwrap_or_else(|| "auto".into()),
        flash_attn: s("flashAttn").unwrap_or_else(|| "auto".into()),
        cache_type_k: s("cacheTypeK"),
        cache_type_v: s("cacheTypeV"),
        batch: n("batch"),
        ubatch: if moe_hint { n("ubatchMoe").or(n("ubatch")) } else { n("ubatch") },
        threads: physical_cores(),
        threads_batch: std::thread::available_parallelism().ok().map(|n| n.get() as u32),
        parallel: n("parallel"),
        jinja: b("jinja", true),
        mmap: b("mmap", true),
        mlock: b("mlock", false),
        context_shift: None,
        cpu_moe: false,
        n_cpu_moe: None,
        priority: l.get("priority").and_then(Value::as_u64).map(|v| v as u8),
        cpu_range: crate::perf::p_core_range(),
        numa: crate::perf::cpu_topology().numa_nodes > 1,
        rope_scaling: None,
        rope_freq_scale: None,
        yarn_orig_ctx: None,
        ik: IkOptions {
            fused_moe: ik.get("fusedMoe").and_then(Value::as_bool).unwrap_or(true),
            run_time_repack: moe_hint && ik.get("runTimeRepackMoe").and_then(Value::as_bool).unwrap_or(false),
            ..IkOptions::default()
        },
    }
}

/// Contexto máximo que el perfil Ultron intenta usar.
pub fn ultron_ctx_max() -> u64 {
    ultron()["load"]["ctxMax"].as_u64().unwrap_or(32768)
}

/// Núcleos físicos (para `-t`); en CPUs híbridas, solo los P-cores (ver `cpu_topology`).
fn physical_cores() -> Option<u32> {
    let topo = crate::perf::cpu_topology();
    Some(if topo.p_cores > 0 && topo.e_cores > 0 { topo.p_cores } else { topo.physical }.max(1))
}

/// Heurística por nombre hasta tener el parser GGUF (fase 4).
pub fn looks_moe(model: &str) -> bool {
    let up = model.to_ascii_uppercase();
    ["-A3B", "-A22B", "-A4B", "-A2B", "-A1B", "-A10B", "-A12B", "-A17B", "-A35B", "MOE", "MIXTRAL", "8X7B", "8X22B", "GPT-OSS", "DEEPSEEK-V3", "DEEPSEEK-R1"]
        .iter()
        .any(|p| up.contains(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn un_ajuste_ilegible_no_borra_los_demas() {
        let s = AppSettings::salvage(serde_json::json!({ "lastModel": "C:/m.gguf", "vramMarginMb": "mucho", "splitMode": "cpu" }));
        assert_eq!(s.last_model.as_deref(), Some("C:/m.gguf"));
        assert_eq!((s.split_mode.as_str(), s.vram_margin_mb), ("cpu", 500));
    }

    #[test]
    fn perfil_ultron_valido() {
        let p = ultron_load_params("x.gguf", None, true);
        assert_eq!(p.cache_type_k.as_deref(), Some("q8_0"));
        assert_eq!(p.batch, Some(2048));
        assert_eq!(p.ubatch, Some(2048));
        assert!(p.jinja && p.mmap && !p.mlock);
        assert!(p.ik.run_time_repack);
        let s = AppSettings::default();
        assert_eq!(s.engine, EngineKind::Official);
        assert_eq!(s.sampling["temperature"], 0.7);
        assert!(looks_moe("Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf"));
        assert!(!looks_moe("gemma-4-E4B-it-Q4_K_M.gguf"));
    }
}
