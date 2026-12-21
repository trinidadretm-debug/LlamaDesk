//! Motores instalados, actualización de llama.cpp oficial (releases de ggml-org) y
//! recompilación de ik_llama.cpp optimizada para este PC (script PowerShell incluido).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use serde::Serialize;
use serde_json::Value;
use tauri::{AppHandle, Manager};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::engine::sidecar::EngineManager;
use crate::engine::{Backend, EngineKind};
use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstalledEngine {
    pub kind: EngineKind,
    pub backend: Backend,
    pub path: String,
    pub version: String,
    /// Compilado/actualizado por el usuario (carpeta de datos) en vez del incluido.
    pub user: bool,
}

pub fn user_engine_dir(_app: &AppHandle) -> PathBuf {
    crate::engine::user_dir()
}

pub async fn installed(app: &AppHandle, engine: &EngineManager) -> Vec<InstalledEngine> {
    let user = user_engine_dir(app);
    let mut out = Vec::new();
    for (k, b, p) in engine.installed() {
        let version = engine.version_of(&p).await.unwrap_or_default();
        out.push(InstalledEngine { kind: k, backend: b, user: p.starts_with(&user), path: p.to_string_lossy().into_owned(), version });
    }
    out
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UpdateInfo {
    pub latest: String,
    pub current: Option<String>,
    pub newer: bool,
    pub published: Option<String>,
}

fn build_number(s: &str) -> Option<u64> {
    // "b13574" o "version: 13574 (f9e6c2572)"
    let digits: String = s.chars().skip_while(|c| !c.is_ascii_digit()).take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub async fn check_update(app: &AppHandle, engine: &EngineManager) -> AppResult<UpdateInfo> {
    let v: Value = reqwest::Client::new()
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
        .header("User-Agent", "LlamaDesk")
        .send()
        .await?
        .json()
        .await?;
    let latest = v["tag_name"].as_str().unwrap_or("").to_string();
    let current = installed(app, engine).await.into_iter().filter(|e| e.kind == EngineKind::Official).map(|e| e.version).next();
    let cur_n = current.as_deref().and_then(|c| c.split("build").nth(1).or(Some(c))).and_then(build_number);
    let newer = match (build_number(&latest), cur_n) {
        (Some(l), Some(c)) => l > c,
        (Some(_), None) => true,
        _ => false,
    };
    Ok(UpdateInfo { latest, current, newer, published: v["published_at"].as_str().map(String::from) })
}

/// Descarga la última release oficial (CPU y CUDA 12) a la carpeta de datos de la app.
pub async fn update_official(app: &AppHandle, engine: &Arc<EngineManager>) -> AppResult<String> {
    let http = reqwest::Client::builder().user_agent("LlamaDesk").build()?;
    let v: Value = http.get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest").send().await?.json().await?;
    let tag = v["tag_name"].as_str().ok_or_else(|| AppError::msg("Respuesta de GitHub inesperada"))?.to_string();
    let assets = v["assets"].as_array().cloned().unwrap_or_default();
    let find = |name: &str| assets.iter().find(|a| a["name"].as_str() == Some(name)).and_then(|a| a["browser_download_url"].as_str()).map(String::from);
    let root = user_engine_dir(app);
    let mut wanted = vec![("cpu", format!("llama-{tag}-bin-win-cpu-x64.zip"))];
    if crate::engine::nvidia_driver_present() {
        wanted.push(("cuda", format!("llama-{tag}-bin-win-cuda-12.4-x64.zip")));
        wanted.push(("cuda-runtime", "cudart-llama-bin-win-cuda-12.4-x64.zip".to_string()));
    }
    let tmp = std::env::temp_dir().join(format!("llamadesk-{tag}"));
    std::fs::create_dir_all(&tmp)?;
    for (dir, name) in &wanted {
        let url = find(name).ok_or_else(|| AppError::msg(format!("La release {tag} no trae {name}")))?;
        engine.push_log(&format!("Descargando {name}…"));
        let bytes = http.get(&url).send().await?.error_for_status()?.bytes().await?;
        let zip_path = tmp.join(name);
        std::fs::write(&zip_path, &bytes)?;
        let dest = root.join(dir);
        let staging = root.join(format!("{dir}.new"));
        let _ = std::fs::remove_dir_all(&staging);
        let zp = zip_path.clone();
        let st = staging.clone();
        tauri::async_runtime::spawn_blocking(move || extract_flat(&zp, &st)).await.map_err(|e| AppError::msg(e.to_string()))??;
        // Sustituir solo cuando la extracción terminó bien.
        if dest.exists() {
            if engine.pids().is_empty() {
                std::fs::remove_dir_all(&dest)?;
            } else {
                engine.stop().await;
                std::fs::remove_dir_all(&dest)?;
            }
        }
        std::fs::rename(&staging, &dest)?;
        engine.push_log(&format!("{name} instalado en {}", dest.display()));
    }
    let _ = std::fs::remove_dir_all(&tmp);
    engine.clear_flags_cache();
    Ok(tag)
}

/// Extrae un zip dejando todos los archivos en la misma carpeta (las releases a veces traen subcarpetas).
fn extract_flat(zip_path: &Path, dest: &Path) -> AppResult<()> {
    std::fs::create_dir_all(dest)?;
    let f = std::fs::File::open(zip_path)?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| AppError::msg(format!("Zip inválido: {e}")))?;
    for i in 0..z.len() {
        let mut e = z.by_index(i).map_err(|e| AppError::msg(e.to_string()))?;
        if e.is_dir() {
            continue;
        }
        let name = e.enclosed_name().and_then(|p| p.file_name().map(|n| n.to_owned()));
        let Some(name) = name else { continue };
        let lower = name.to_string_lossy().to_ascii_lowercase();
        // Solo el servidor y bibliotecas: menos espacio.
        if lower.ends_with(".exe") && lower != "llama-server.exe" && lower != "sd-cli.exe" {
            continue;
        }
        let mut buf = Vec::new();
        e.read_to_end(&mut buf)?;
        std::fs::write(dest.join(name), buf)?;
    }
    Ok(())
}

/// Descarga y descomprime un archivo de una release de GitHub en `<motores>/<dir>`, comprobando su SHA256.
async fn install_asset(http: &reqwest::Client, engine: &Arc<EngineManager>, assets: &[Value], name: &str, dir: &str) -> AppResult<()> {
    use sha2::Digest;
    let a = assets.iter().find(|a| a["name"].as_str() == Some(name)).ok_or_else(|| AppError::msg(format!("La release no trae {name}")))?;
    engine.push_log(&format!("Descargando {name}…"));
    let bytes = http.get(a["browser_download_url"].as_str().unwrap_or("")).send().await?.error_for_status()?.bytes().await?;
    if let Some(d) = a["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")) {
        if hex::encode(sha2::Sha256::digest(&bytes)) != d {
            return Err(AppError::msg(format!("El SHA256 de {name} no coincide: no se instala.")));
        }
    }
    let root = crate::engine::user_dir();
    std::fs::create_dir_all(&root)?;
    let zip = root.join(format!("{dir}.zip"));
    std::fs::write(&zip, &bytes)?;
    drop(bytes);
    let (staging, dest) = (root.join(format!("{dir}.new")), root.join(dir));
    let _ = std::fs::remove_dir_all(&staging);
    let (z, st) = (zip.clone(), staging.clone());
    tauri::async_runtime::spawn_blocking(move || extract_flat(&z, &st)).await.map_err(|e| AppError::msg(e.to_string()))??;
    let _ = std::fs::remove_file(&zip);
    if dest.exists() {
        std::fs::remove_dir_all(&dest)?;
    }
    std::fs::rename(&staging, &dest)?;
    Ok(())
}

/// Motor de imágenes (stable-diffusion.cpp): CUDA con NVIDIA, Vulkan en el resto.
pub async fn install_sd(engine: &Arc<EngineManager>) -> AppResult<()> {
    let tag = crate::tools::image::SD_TAG;
    let short = tag.rsplit('-').next().unwrap_or(tag);
    let http = reqwest::Client::builder().user_agent("LlamaDesk").build()?;
    let v: Value = http.get(format!("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/tags/{tag}")).send().await?.error_for_status()?.json().await?;
    let assets = v["assets"].as_array().cloned().unwrap_or_default();
    if crate::engine::nvidia_driver_present() {
        if !engine.has_cuda_runtime() {
            install_asset(&http, engine, &assets, "cudart-sd-bin-win-cu12-x64.zip", "cuda-runtime").await?;
        }
        install_asset(&http, engine, &assets, &format!("sd-master-{short}-bin-win-cuda12-x64.zip"), "sd-cuda").await
    } else {
        install_asset(&http, engine, &assets, &format!("sd-master-{short}-bin-win-vulkan-x64.zip"), "sd-vulkan").await
    }
}

/// Recompila ik_llama.cpp optimizado para este PC con el script incluido.
pub async fn rebuild_ik(app: &AppHandle, engine: &Arc<EngineManager>, variant: &str) -> AppResult<()> {
    let script = app
        .path()
        .resource_dir()
        .ok()
        .and_then(|r| [r.join("scripts").join("build-ik-llama.ps1"), r.join("_up_").join("scripts").join("build-ik-llama.ps1")].into_iter().find(|p| p.is_file()))
        .or_else(|| cfg!(debug_assertions).then(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("scripts").join("build-ik-llama.ps1")))
        .filter(|p| p.is_file())
        .ok_or_else(|| AppError::msg("No se encuentra el script build-ik-llama.ps1"))?;
    let out_root = user_engine_dir(app);
    std::fs::create_dir_all(&out_root)?;
    let variant = if ["cuda", "cpu", "all"].contains(&variant) { variant } else { "all" };
    engine.push_log(&format!("Recompilando ik_llama.cpp ({variant}) para este PC… puede tardar bastante."));
    let mut cmd = tokio::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&script)
        .args(["-Variant", variant, "-Native", "-OutRoot"])
        .arg(&out_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let mut child = cmd.spawn().map_err(|e| AppError::msg(format!("No se pudo lanzar PowerShell: {e}")))?;
    let mut tasks = Vec::new();
    for s in [child.stdout.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>), child.stderr.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>)].into_iter().flatten() {
        let e = engine.clone();
        tasks.push(tauri::async_runtime::spawn(async move {
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                // El log de nvcc es enorme: solo lo importante.
                let ll = l.to_ascii_lowercase();
                if ll.contains("error") || ll.contains("compilando") || ll.contains("listo") || ll.contains("ik-") || ll.contains("mb en") || ll.starts_with('[') {
                    e.push_log(&l);
                }
            }
        }));
    }
    let st = child.wait().await?;
    for t in tasks {
        let _ = t.await;
    }
    engine.clear_flags_cache();
    if st.success() {
        engine.push_log("ik_llama.cpp recompilado para este PC.");
        Ok(())
    } else {
        Err(AppError::msg("La compilación falló: revisa el visor de logs. Hace falta Visual Studio Build Tools (C++), CMake, git y, para CUDA, el CUDA Toolkit 12."))
    }
}
