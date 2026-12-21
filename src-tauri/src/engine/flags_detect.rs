//! Detecta qué flags admite un `llama-server` concreto leyendo su `--help`.
//! Las opciones cambian entre versiones (y entre llama.cpp e ik_llama.cpp), así que
//! nunca se envía un flag que no aparezca aquí.

use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Default)]
pub struct EngineFlags {
    /// flag (con guiones, p. ej. `--ctx-size` o `-c`) → descripción completa de la opción.
    flags: HashMap<String, String>,
    /// Texto de `--version` (puede estar vacío).
    pub version: String,
}

impl EngineFlags {
    pub fn parse(help: &str) -> Self {
        let mut flags: HashMap<String, String> = HashMap::new();
        let mut current: Vec<String> = Vec::new();
        let mut desc = String::new();

        let flush = |current: &mut Vec<String>, desc: &mut String, flags: &mut HashMap<String, String>| {
            for f in current.drain(..) {
                flags.insert(f, desc.trim().to_string());
            }
            desc.clear();
        };

        for line in help.lines() {
            let trimmed = line.trim_start();
            let indent = line.len() - trimmed.len();
            // Las continuaciones de descripción van muy sangradas, aunque empiecen por "- " (listas de valores).
            if trimmed.starts_with('-') && indent < 16 {
                flush(&mut current, &mut desc, &mut flags);
                // La cabecera son flags y marcadores de argumento (N, FNAME, [on|off], {a,b}, <x>...);
                // termina en la primera palabra normal de la descripción.
                for tok in trimmed.split_whitespace() {
                    let tok = tok.trim_end_matches(',');
                    let placeholder = !tok.starts_with('-')
                        && (tok.starts_with(['(', '[', '{', '<'])
                            || tok.contains('|')
                            || tok.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_' || c == ',' || c == '.'));
                    if !tok.starts_with('-') && !placeholder {
                        break;
                    }
                    if tok.len() > 1 && tok.starts_with('-') && !tok.starts_with("---") {
                        // "--reasoning [on|off]" → quitar lo que venga pegado tras el nombre
                        let name: String = tok
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                            .collect();
                        if name.len() > 1 && name.chars().nth(1).is_some_and(|c| c != '-' || name.len() > 2) {
                            current.push(name);
                        }
                    }
                }
                desc.push_str(trimmed);
            } else if !current.is_empty() && !trimmed.is_empty() {
                desc.push(' ');
                desc.push_str(trimmed);
            } else if trimmed.is_empty() {
                flush(&mut current, &mut desc, &mut flags);
            }
        }
        flush(&mut current, &mut desc, &mut flags);
        EngineFlags { flags, version: String::new() }
    }

    pub fn has(&self, flag: &str) -> bool {
        self.flags.contains_key(flag)
    }

    /// Primer flag disponible de la lista (por si una versión lo renombró).
    pub fn first<'a>(&self, candidates: &[&'a str]) -> Option<&'a str> {
        candidates.iter().copied().find(|f| self.has(f))
    }

    pub fn desc(&self, flag: &str) -> Option<&str> {
        self.flags.get(flag).map(String::as_str)
    }

    /// ¿La descripción del flag menciona este valor? (p. ej. `-fa` con `auto|on|off`).
    pub fn accepts_value(&self, flag: &str, value: &str) -> bool {
        self.desc(flag).is_some_and(|d| {
            d.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .any(|w| w.eq_ignore_ascii_case(value))
        })
    }

    pub fn len(&self) -> usize {
        self.flags.len()
    }

    /// Ejecuta `llama-server --help` (y `--version`) con un tiempo límite.
    pub async fn detect(exe: &Path, path_env: Option<&std::ffi::OsStr>) -> AppResult<Self> {
        let help = run_capture(exe, "--help", path_env).await?;
        let mut flags = Self::parse(&help);
        if flags.len() < 10 {
            return Err(AppError::msg(format!(
                "La ayuda de {} no se pudo interpretar",
                exe.display()
            )));
        }
        if let Ok(v) = run_capture(exe, "--version", path_env).await {
            flags.version = v
                .lines()
                .find(|l| l.contains("version"))
                .unwrap_or("")
                .trim()
                .to_string();
        }
        Ok(flags)
    }
}

async fn run_capture(exe: &Path, arg: &str, path_env: Option<&std::ffi::OsStr>) -> AppResult<String> {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.arg(arg).kill_on_drop(true);
    if let Some(p) = path_env {
        cmd.env("PATH", p);
    }
    if let Some(dir) = exe.parent() {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let out = tokio::time::timeout(Duration::from_secs(20), cmd.output())
        .await
        .map_err(|_| AppError::msg("llama-server no respondió a --help"))??;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    if !out.status.success() && text.trim().len() < 50 {
        return Err(AppError::msg(format!(
            "llama-server no arrancó (código {:?}). Puede faltar una DLL o el driver.",
            out.status.code()
        )));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
general:

  -h,    --help, --usage          print usage and exit
  -c,    --ctx-size N             size of the prompt context (default: 0)
  -ctx-ckpt N, --ctx-checkpoints N
                                  max number of context checkpoints
  -fa, --flash-attn (auto|on|off|0|1)
                                  set Flash Attention (default: on)
  -rea,  --reasoning              [on|off|auto]Use reasoning
         --mlock                  force system to keep model in RAM
  -nmm,   --no-mmap               do not memory-map model
  -rtr,   --run-time-repack       repack tensors if interleaved variant is available
  -ncmoe, --n-cpu-moe N           keep MoE weights of the first N layers in CPU memory
         --log-format {text,json}
-lm,   --load-mode MODE                 model loading mode (default: auto)
                                        - auto: mmap, unless a device does not support it
                                        - mmap+mlock: mmap + force system to keep model in RAM
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM, either an exact number,
                                        'auto', or 'all' (default: auto)
"#;

    #[test]
    fn parsea_flags_cortos_y_largos() {
        let f = EngineFlags::parse(SAMPLE);
        for flag in ["-h", "--help", "--usage", "-c", "--ctx-size", "-ctx-ckpt", "--ctx-checkpoints",
                     "-fa", "--flash-attn", "-rea", "--reasoning", "--mlock", "-nmm", "--no-mmap",
                     "-rtr", "--run-time-repack", "-ncmoe", "--n-cpu-moe", "--log-format"] {
            assert!(f.has(flag), "falta {flag}");
        }
        assert!(!f.has("N"));
        assert!(!f.has("-"));
    }

    /// Comprueba ayudas reales: LLAMADESK_HELP_FILES="ruta1;ruta2" cargo test ayudas_reales
    #[test]
    fn ayudas_reales() {
        let Ok(files) = std::env::var("LLAMADESK_HELP_FILES") else { return };
        for f in files.split(';').filter(|f| !f.is_empty()) {
            let text = std::fs::read_to_string(f).unwrap();
            let flags = EngineFlags::parse(&text);
            for must in ["--help", "--model", "--ctx-size", "--gpu-layers", "--flash-attn", "--cache-type-k", "--host", "--port", "--jinja", "--metrics", "--mmproj", "--alias", "--threads", "--n-cpu-moe"] {
                assert!(flags.has(must), "{f}: falta {must}");
            }
            assert!(flags.accepts_value("--flash-attn", "auto"), "{f}: -fa auto");
            assert!(!flags.has("-") && !flags.has("--"), "{f}: flags vacíos");
            println!("{f}: {} flags", flags.len());
        }
    }

    #[test]
    fn descripcion_multilinea_y_valores() {
        let f = EngineFlags::parse(SAMPLE);
        assert!(f.desc("--ctx-checkpoints").unwrap().contains("max number"));
        assert!(f.accepts_value("--flash-attn", "auto"));
        assert!(!f.accepts_value("--ctx-size", "auto"));
        assert_eq!(f.first(&["--no-such", "--no-mmap"]), Some("--no-mmap"));
        assert!(f.accepts_value("--load-mode", "mlock"));
        assert!(f.accepts_value("--gpu-layers", "all"));
        assert!(f.has("--n-gpu-layers") && f.has("-lm"));
    }
}
