//! Parámetros de carga y argumentos comunes a los dos motores.
//! Regla de oro: cada flag se añade solo si `EngineFlags` confirma que existe.

use serde::{Deserialize, Serialize};

use super::flags_detect::EngineFlags;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct IkOptions {
    /// MoE fusionado (`-fmoe`). En builds recientes viene activado y solo existe `-no-fmoe`.
    pub fused_moe: bool,
    /// Reempaquetar en carga los tensores que quedan en RAM (`-rtr`). Desactiva mmap.
    pub run_time_repack: bool,
    /// Búfer máximo de atención en MB (`-amb`).
    pub attn_max_batch: Option<u32>,
    /// Modo MLA (`-mla N`), solo DeepSeek y similares.
    pub mla: Option<u32>,
    /// Tamaño mínimo de lote para procesar el prompt en la GPU (`-cuda offload-batch-size=N`).
    pub offload_batch_size: Option<u32>,
}

impl Default for IkOptions {
    fn default() -> Self {
        Self { fused_moe: true, run_time_repack: false, attn_max_batch: None, mla: None, offload_batch_size: None }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct LoadParams {
    pub model: String,
    pub mmproj: Option<String>,
    /// 0 o None = el contexto entrenado del modelo.
    pub ctx_size: Option<u32>,
    /// "auto" | "all" | número
    pub gpu_layers: String,
    /// "auto" | "on" | "off"
    pub flash_attn: String,
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
    pub batch: Option<u32>,
    pub ubatch: Option<u32>,
    pub threads: Option<u32>,
    pub threads_batch: Option<u32>,
    pub parallel: Option<u32>,
    pub jinja: bool,
    pub mmap: bool,
    pub mlock: bool,
    pub context_shift: Option<bool>,
    /// Todos los expertos MoE en la CPU.
    pub cpu_moe: bool,
    /// Expertos de las primeras N capas en la CPU.
    pub n_cpu_moe: Option<u32>,
    /// Prioridad del proceso: 0 normal, 1 media, 2 alta.
    pub priority: Option<u8>,
    /// CPUs para generar (p. ej. "0-15" = solo P-cores en CPUs híbridas).
    pub cpu_range: Option<String>,
    /// `--numa distribute` en equipos con varios nodos NUMA.
    pub numa: bool,
    /// RoPE / YaRN (avanzado).
    pub rope_scaling: Option<String>,
    pub rope_freq_scale: Option<f32>,
    pub yarn_orig_ctx: Option<u32>,
    pub ik: IkOptions,
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            model: String::new(),
            mmproj: None,
            ctx_size: None,
            gpu_layers: "auto".into(),
            flash_attn: "auto".into(),
            cache_type_k: None,
            cache_type_v: None,
            batch: None,
            ubatch: None,
            threads: None,
            threads_batch: None,
            parallel: Some(1),
            jinja: true,
            mmap: true,
            mlock: false,
            context_shift: None,
            cpu_moe: false,
            n_cpu_moe: None,
            priority: None,
            cpu_range: None,
            numa: false,
            rope_scaling: None,
            rope_freq_scale: None,
            yarn_orig_ctx: None,
            ik: IkOptions::default(),
        }
    }
}

/// Acumula argumentos comprobando cada flag contra la ayuda del motor.
pub struct Args<'a> {
    pub flags: &'a EngineFlags,
    pub out: Vec<String>,
    /// Opciones pedidas que este motor no admite (para avisar en la UI).
    pub skipped: Vec<String>,
}

impl<'a> Args<'a> {
    pub fn new(flags: &'a EngineFlags) -> Self {
        Self { flags, out: Vec::new(), skipped: Vec::new() }
    }

    /// Añade el primer nombre disponible de `names` con su valor (o sin valor).
    pub fn push(&mut self, names: &[&str], value: Option<String>) -> bool {
        match self.flags.first(names) {
            Some(f) => {
                self.out.push(f.to_string());
                if let Some(v) = value {
                    self.out.push(v);
                }
                true
            }
            None => {
                self.skipped.push(names.last().copied().unwrap_or_default().to_string());
                false
            }
        }
    }

    pub fn push_num(&mut self, names: &[&str], value: Option<u32>) {
        if let Some(v) = value {
            self.push(names, Some(v.to_string()));
        }
    }
}

/// Argumentos que entienden los dos motores (con sus variantes según versión).
pub fn common_args(a: &mut Args, p: &LoadParams, host: &str, port: u16, alias: &str) {
    a.push(&["-m", "--model"], Some(p.model.clone()));
    a.push(&["--host"], Some(host.to_string()));
    a.push(&["--port"], Some(port.to_string()));
    a.push(&["-a", "--alias"], Some(alias.to_string()));
    a.push(&["--metrics"], None);
    // La interfaz web propia de llama-server no hace falta: ahorra memoria y arranque.
    if a.flags.has("--no-webui") {
        a.push(&["--no-webui"], None);
    }
    if let Some(mm) = &p.mmproj {
        a.push(&["--mmproj"], Some(mm.clone()));
    }
    if let Some(c) = p.ctx_size.filter(|c| *c > 0) {
        a.push(&["-c", "--ctx-size"], Some(c.to_string()));
    }

    // Capas en GPU: "all"/"auto" solo si el motor los entiende; si no, número alto o el valor por defecto.
    let ngl = ["-ngl", "--gpu-layers", "--n-gpu-layers"];
    match p.gpu_layers.as_str() {
        "auto" => {
            if a.flags.accepts_value("--gpu-layers", "auto") || a.flags.accepts_value("--n-gpu-layers", "auto") {
                a.push(&ngl, Some("auto".into()));
            } else if a.flags.has("--fit") && !a.flags.accepts_value("--fit", "on") {
                // ik_llama.cpp: todas las capas a la GPU y que --fit decida qué tensores dejar en RAM.
                a.push(&ngl, Some("999".into()));
                a.push(&["--fit"], None);
            }
        }
        "all" => {
            let all = a.flags.accepts_value("--gpu-layers", "all") || a.flags.accepts_value("--n-gpu-layers", "all");
            a.push(&ngl, Some(if all { "all".into() } else { "999".into() }));
        }
        n => {
            if let Ok(n) = n.parse::<u32>() {
                a.push(&ngl, Some(n.to_string()));
            }
        }
    }

    // Flash Attention: versiones nuevas usan valor (on/off/auto); las antiguas, un interruptor.
    let fa = ["-fa", "--flash-attn"];
    if a.flags.accepts_value("--flash-attn", "auto") || a.flags.accepts_value("-fa", "auto") {
        a.push(&fa, Some(p.flash_attn.clone()));
    } else if p.flash_attn == "on" {
        a.push(&fa, None);
    } else if p.flash_attn == "off" && a.flags.has("--no-flash-attn") {
        a.push(&["-no-fa", "--no-flash-attn"], None);
    }

    if let Some(k) = &p.cache_type_k {
        a.push(&["-ctk", "--cache-type-k"], Some(k.clone()));
    }
    if let Some(v) = &p.cache_type_v {
        a.push(&["-ctv", "--cache-type-v"], Some(v.clone()));
    }
    a.push_num(&["-b", "--batch-size"], p.batch);
    a.push_num(&["-ub", "--ubatch-size"], p.ubatch);
    a.push_num(&["-t", "--threads"], p.threads);
    a.push_num(&["-tb", "--threads-batch"], p.threads_batch);
    a.push_num(&["-np", "--parallel"], p.parallel);
    if let Some(prio) = p.priority {
        a.push(&["--prio"], Some(prio.to_string()));
    }

    if let Some(r) = &p.cpu_range {
        a.push(&["-Cr", "-cr", "--cpu-range"], Some(r.clone()));
    }
    if p.numa {
        a.push(&["--numa"], Some("distribute".into()));
    }
    if let Some(r) = &p.rope_scaling {
        a.push(&["--rope-scaling"], Some(r.clone()));
    }
    if let Some(f) = p.rope_freq_scale {
        a.push(&["--rope-freq-scale"], Some(f.to_string()));
    }
    a.push_num(&["--yarn-orig-ctx"], p.yarn_orig_ctx);

    if p.jinja {
        a.push(&["--jinja"], None);
    }

    // Modo de carga: `--load-mode` en builds nuevas; `--no-mmap`/`--mlock` en las anteriores.
    if a.flags.has("--load-mode") {
        let mode = match (p.mmap, p.mlock) {
            (true, false) => None, // auto ya es mmap
            (true, true) => Some("mmap+mlock"),
            (false, true) => Some("mlock"),
            (false, false) => Some("none"),
        };
        if let Some(m) = mode.filter(|m| a.flags.accepts_value("--load-mode", m.split('+').next().unwrap_or(m))) {
            a.push(&["--load-mode"], Some(m.to_string()));
        }
    } else {
        if !p.mmap {
            a.push(&["-nmm", "--no-mmap"], None);
        }
        if p.mlock {
            a.push(&["--mlock"], None);
        }
    }

    match p.context_shift {
        Some(on) if a.flags.accepts_value("--context-shift", "on") => {
            a.push(&["--context-shift"], Some(if on { "on" } else { "off" }.into()));
        }
        Some(true) => {
            a.push(&["--context-shift"], None);
        }
        Some(false) => {
            a.push(&["--no-context-shift"], None);
        }
        None => {}
    }
}
