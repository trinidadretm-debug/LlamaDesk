pub mod args_builder;
pub mod flags_detect;
pub mod health;
pub mod ik;
#[cfg(windows)]
pub mod job;
pub mod official;
pub mod sidecar;

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use args_builder::LoadParams;
use flags_detect::EngineFlags;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    /// llama.cpp oficial
    Official,
    /// ik_llama.cpp (predeterminado)
    Ik,
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            EngineKind::Official => "llama.cpp",
            EngineKind::Ik => "ik_llama.cpp",
        }
    }
    pub fn other(self) -> Self {
        match self {
            EngineKind::Official => EngineKind::Ik,
            EngineKind::Ik => EngineKind::Official,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Cuda,
    Cpu,
}

/// Cada motor construye sus propios argumentos; el resto (proceso, API HTTP) es común.
pub trait Engine: Send + Sync {
    fn kind(&self) -> EngineKind;
    /// Devuelve (argumentos, opciones pedidas que este build no admite).
    fn build_args(&self, p: &LoadParams, flags: &EngineFlags, host: &str, port: u16, alias: &str) -> (Vec<String>, Vec<String>);
}

pub fn engine_for(kind: EngineKind) -> Box<dyn Engine> {
    match kind {
        EngineKind::Official => Box::new(official::Official),
        EngineKind::Ik => Box::new(ik::Ik),
    }
}

/// Carpeta dentro de `engine/` para cada combinación.
pub fn variant_dir(kind: EngineKind, backend: Backend) -> &'static str {
    match (kind, backend) {
        (EngineKind::Official, Backend::Cuda) => "cuda",
        (EngineKind::Official, Backend::Cpu) => "cpu",
        (EngineKind::Ik, Backend::Cuda) => "ik-cuda",
        (EngineKind::Ik, Backend::Cpu) => "ik-cpu",
    }
}

/// Motores descargados, actualizados o compilados por el usuario: `<usuario>/LlamaDesk/engine`.
/// Tienen prioridad sobre los incluidos en el instalador.
pub fn user_dir() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join("LlamaDesk").join("engine")
}

pub const SERVER_EXE: &str = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };

pub fn find_exe(roots: &[PathBuf], kind: EngineKind, backend: Backend) -> Option<PathBuf> {
    roots
        .iter()
        .map(|r| r.join(variant_dir(kind, backend)).join(SERVER_EXE))
        .find(|p| p.is_file())
}

/// ¿Hay driver NVIDIA instalado? (comprobación barata, sin lanzar procesos).
pub fn nvidia_driver_present() -> bool {
    if cfg!(windows) {
        let sys = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
        Path::new(&sys).join("System32").join("nvcuda.dll").exists()
    } else {
        Path::new("/proc/driver/nvidia/version").exists()
    }
}

/// Cuantizaciones que solo entiende ik_llama.cpp (IQ2_K, IQ4_KS, *_R4...).
pub fn ik_only_quant(file_name: &str) -> bool {
    let up = file_name.to_ascii_uppercase();
    if up.contains("_R4") || up.contains("_R8") {
        return true;
    }
    ["IQ1_K", "IQ2_K", "IQ3_K", "IQ4_K", "IQ5_K", "IQ6_K", "IQ1_KT", "IQ2_KT", "IQ3_KT", "IQ4_KT", "IQ2_KS", "IQ4_KS", "IQ5_KS", "IQ4_KSS", "IQ2_KL", "IQ3_KS"]
        .iter()
        .any(|q| {
            up.match_indices(q).any(|(i, _)| {
                let next = up[i + q.len()..].chars().next();
                // "IQ4_K" no debe coincidir dentro de "IQ4_K_M"? No existe; pero evita "IQ2_KS" ⊂ "IQ2_K" + "S": ambos son ik.
                !matches!(next, Some(c) if c.is_ascii_alphanumeric() && c != 'S' && c != 'T' && c != 'L')
            })
        })
}

/// GGUF de Unsloth con `_XL` que pueden no funcionar en ik_llama.cpp.
pub fn ik_risky_quant(file_name: &str) -> bool {
    file_name.to_ascii_uppercase().contains("_XL")
}

#[cfg(test)]
mod tests {
    use super::*;
    use args_builder::IkOptions;

    fn flags_official() -> EngineFlags {
        EngineFlags::parse(
            "-m,    --model FNAME   model path\n--host HOST    host\n--port PORT    port\n-a,    --alias STRING    alias\n--metrics    metrics\n--ui,  --webui, --no-ui, --no-webui     webui\n-c,    --ctx-size N   ctx\n-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers, either an exact number,\n                                        'auto', or 'all' (default: auto)\n-fa,   --flash-attn [on|off|auto]   fa\n-ctk,  --cache-type-k TYPE   k\n-ctv,  --cache-type-v TYPE   v\n-b,    --batch-size N   b\n-ub,   --ubatch-size N   ub\n-t,    --threads N   t\n-tb,   --threads-batch N   tb\n-np,   --parallel N   np\n--jinja, --no-jinja   jinja\n-lm,   --load-mode MODE   mode\n                                        - mmap: x\n                                        - mlock: y\n                                        - none: z\n-cmoe, --cpu-moe   all experts\n-ncmoe, --n-cpu-moe N   n experts\n--context-shift, --no-context-shift   shift\n--prio N   prio\n",
        )
    }

    fn flags_ik() -> EngineFlags {
        EngineFlags::parse(
            "  -m,    --model FNAME   model path\n         --host HOST    host\n         --port PORT    port\n  -a,    --alias STRING    alias\n         --metrics    metrics\n  -c,    --ctx-size N   ctx\n  -ngl,  --gpu-layers N           number of layers to store in VRAM\n  -fa, --flash-attn (auto|on|off|0|1)\n                                  set Flash Attention\n  -ctk,  --cache-type-k TYPE   k\n  -ctv,  --cache-type-v TYPE   v\n         --jinja                  jinja\n         --mlock                  mlock\n  -nmm,   --no-mmap               no mmap\n  -rtr,   --run-time-repack       repack\n  -amb,  --attention-max-batch    amb\n  -no-fmoe, --no-fused-moe        disable fused MoE\n  -mla,  --mla-use                enable MLA\n  -ot,   --override-tensor NAME   override\n  -cuda, --cuda-params            cuda params\n",
        )
    }

    fn base() -> LoadParams {
        LoadParams { model: "C:/m/x.gguf".into(), ..Default::default() }
    }

    fn has_pair(args: &[String], a: &str, b: &str) -> bool {
        args.windows(2).any(|w| w[0] == a && w[1] == b)
    }

    #[test]
    fn oficial_usa_valores_nuevos() {
        let p = LoadParams {
            gpu_layers: "all".into(),
            ctx_size: Some(16384),
            mmap: false,
            mlock: true,
            n_cpu_moe: Some(12),
            cache_type_k: Some("q8_0".into()),
            ..base()
        };
        let (args, _) = engine_for(EngineKind::Official).build_args(&p, &flags_official(), "127.0.0.1", 5000, "x");
        assert!(has_pair(&args, "-ngl", "all"));
        assert!(has_pair(&args, "-fa", "auto"));
        assert!(has_pair(&args, "-c", "16384"));
        assert!(has_pair(&args, "--load-mode", "mlock"));
        assert!(has_pair(&args, "-ncmoe", "12"));
        assert!(has_pair(&args, "-ctk", "q8_0"));
        assert!(args.contains(&"--no-webui".to_string()));
        assert!(!args.contains(&"--no-mmap".to_string()), "no enviar flags antiguos");
    }

    #[test]
    fn ik_adapta_flags_y_opciones_propias() {
        let p = LoadParams {
            gpu_layers: "all".into(),
            mmap: false,
            n_cpu_moe: Some(3),
            ik: IkOptions { fused_moe: true, run_time_repack: true, attn_max_batch: Some(512), mla: Some(3), offload_batch_size: Some(32) },
            ..base()
        };
        let (args, skipped) = engine_for(EngineKind::Ik).build_args(&p, &flags_ik(), "127.0.0.1", 5000, "x");
        assert!(has_pair(&args, "-ngl", "999"), "ik no entiende 'all'");
        assert!(args.contains(&"--no-mmap".to_string()) || args.contains(&"-nmm".to_string()));
        assert!(has_pair(&args, "-ot", r"blk\.(0|1|2)\.ffn_.*_exps\.=CPU"));
        assert!(args.contains(&"-rtr".to_string()));
        assert!(has_pair(&args, "-amb", "512"));
        assert!(has_pair(&args, "-mla", "3"));
        assert!(has_pair(&args, "-cuda", "offload-batch-size=32"));
        assert!(!args.iter().any(|a| a == "-fmoe"), "fmoe ya viene activado en esta build");
        assert!(!args.iter().any(|a| a == "--no-webui"));
        assert!(!skipped.iter().any(|s| s.contains("webui")));
    }

    #[test]
    fn auto_ngl_se_omite_si_no_se_entiende() {
        let (args, _) = engine_for(EngineKind::Ik).build_args(&base(), &flags_ik(), "127.0.0.1", 1, "x");
        assert!(!args.iter().any(|a| a == "-ngl"));
    }

    #[test]
    fn auto_ngl_en_ik_usa_fit() {
        let mut f = String::from("  -ngl,  --gpu-layers N           number of layers to store in VRAM\n");
        f.push_str("         --fit                    automatically determine which tensors to offload to the GPU(s)\n");
        f.push_str("  -m,    --model FNAME   model path\n  -c, --ctx-size N  c\n  --host H  h\n  --port P  p\n  -a, --alias A  a\n  --metrics  m\n  --jinja  j\n  -t, --threads N  t\n  -b, --batch-size N  b\n");
        let flags = EngineFlags::parse(&f);
        let (args, _) = engine_for(EngineKind::Ik).build_args(&base(), &flags, "127.0.0.1", 1, "x");
        assert!(has_pair(&args, "-ngl", "999"));
        assert!(args.contains(&"--fit".to_string()));
    }

    #[test]
    fn cuantizaciones_de_ik() {
        assert!(ik_only_quant("DeepSeek-IQ4_KS.gguf"));
        assert!(ik_only_quant("model-IQ2_K.gguf"));
        assert!(ik_only_quant("model-Q4_0_R4.gguf"));
        assert!(!ik_only_quant("model-IQ4_XS.gguf"));
        assert!(!ik_only_quant("model-Q4_K_M.gguf"));
        assert!(ik_risky_quant("Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf"));
    }
}
