//! Acceso al servidor desde fuera de la red local mediante Tailscale (HTTPS, sin abrir el router):
//! - "private": `tailscale serve`  → solo los dispositivos de la cuenta de Tailscale del usuario (sin clave).
//! - "public":  `tailscale funnel` → cualquiera con la URL (y una clave API válida).
//!
//! Se ejecuta en primer plano: al cerrar el proceso, Tailscale retira la publicación. Nunca se usa
//! `reset` ni un puerto ya ocupado, para no tocar otros servicios publicados por el usuario.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};

/// Únicos puertos que admite Funnel.
const FUNNEL_PORTS: [u16; 3] = [443, 8443, 10000];

pub struct Tunnel {
    pub url: String,
    pub public: bool,
    child: Child,
}

impl Tunnel {
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
    }
}

pub fn find_exe() -> Option<PathBuf> {
    let name = if cfg!(windows) { "tailscale.exe" } else { "tailscale" };
    let fixed = std::env::var_os("ProgramFiles").map(|p| PathBuf::from(p).join("Tailscale").join(name));
    let in_path = std::env::var_os("PATH").into_iter().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).map(|d| d.join(name));
    fixed.into_iter().chain(in_path).find(|p| p.is_file())
}

fn command(exe: &Path) -> Command {
    let mut c = Command::new(exe);
    c.stdin(Stdio::null()).kill_on_drop(true);
    #[cfg(windows)]
    c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    c
}

async fn json(exe: &Path, args: &[&str]) -> Result<Value, String> {
    let out = tokio::time::timeout(Duration::from_secs(15), command(exe).args(args).output())
        .await
        .map_err(|_| "Tailscale no responde.".to_string())?
        .map_err(|e| format!("No se pudo ejecutar Tailscale: {e}"))?;
    if !out.status.success() {
        return Err(format!("Tailscale: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("Respuesta de Tailscale inesperada: {e}"))
}

/// Puertos ya publicados (configuración permanente y sesiones en primer plano).
pub fn used_ports(serve: &Value) -> BTreeSet<u16> {
    let ports = |v: &Value| -> Vec<u16> { v["TCP"].as_object().map(|o| o.keys().filter_map(|k| k.parse().ok()).collect()).unwrap_or_default() };
    let mut s: BTreeSet<u16> = ports(serve).into_iter().collect();
    for v in serve["Foreground"].as_object().into_iter().flat_map(|o| o.values()) {
        s.extend(ports(v));
    }
    s
}

pub fn pick_port(used: &BTreeSet<u16>, public: bool) -> Option<u16> {
    let extra: &[u16] = if public { &[] } else { &[11443, 12443, 13443] };
    FUNNEL_PORTS.iter().chain(extra).copied().find(|p| !used.contains(p))
}

pub async fn start(local_port: u16, public: bool) -> Result<Tunnel, String> {
    let exe = find_exe().ok_or("Tailscale no está instalado. Instálalo desde tailscale.com/download e inicia sesión.")?;
    let st = json(&exe, &["status", "--json"]).await?;
    if st["BackendState"] != "Running" {
        return Err("Tailscale está instalado pero no conectado: abre Tailscale e inicia sesión.".into());
    }
    let host = st["Self"]["DNSName"].as_str().unwrap_or("").trim_end_matches('.').to_string();
    if host.is_empty() {
        return Err("Este equipo no tiene nombre en Tailscale: activa MagicDNS en su panel.".into());
    }
    // Si no se puede leer qué hay publicado, no seguir: se podría pisar otro servicio.
    let used = used_ports(&json(&exe, &["serve", "status", "--json"]).await?);
    let port = pick_port(&used, public).ok_or("Los puertos de Tailscale (443, 8443 y 10000) ya están ocupados por otros servicios. Usa el modo privado.")?;

    let mut child = command(&exe)
        .arg(if public { "funnel" } else { "serve" })
        .arg(format!("--https={port}"))
        .arg(format!("http://127.0.0.1:{local_port}"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("No se pudo ejecutar Tailscale: {e}"))?;
    #[cfg(windows)]
    if let Some(pid) = child.id() {
        crate::engine::job::attach(pid);
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let out = child.stdout.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>);
    let err = child.stderr.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>);
    for s in [out, err].into_iter().flatten() {
        let tx = tx.clone();
        tauri::async_runtime::spawn(async move {
            // Se lee hasta el final para que el proceso no se bloquee con la salida llena.
            let mut lines = BufReader::new(s).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                let _ = tx.send(l);
            }
        });
    }
    drop(tx);

    let mut seen = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(l)) => {
                if let Some(u) = l.split_whitespace().find(|w| w.starts_with("https://login.tailscale.com/")) {
                    let _ = child.kill().await;
                    return Err(format!("Tailscale pide activar esta función en tu cuenta. Ábrelo, actívala y vuelve a intentarlo: {u}"));
                }
                if l.contains("Available") {
                    break;
                }
                seen.push_str(l.trim());
                seen.push(' ');
            }
            Ok(None) => return Err(format!("Tailscale no pudo publicar el servidor: {}", seen.trim())),
            Err(_) => {
                let _ = child.kill().await;
                return Err(format!("Tailscale tardó demasiado en publicar el servidor. {}", seen.trim()));
            }
        }
    }
    let url = if port == 443 { format!("https://{host}") } else { format!("https://{host}:{port}") };
    Ok(Tunnel { url, public, child })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_pisa_puertos_ocupados() {
        let v = serde_json::json!({ "TCP": { "443": { "HTTPS": true }, "8443": { "HTTPS": true } }, "Foreground": { "abc": { "TCP": { "10000": {} } } } });
        let used = used_ports(&v);
        assert_eq!(used.len(), 3);
        assert_eq!(pick_port(&used, true), None);
        assert_eq!(pick_port(&used, false), Some(11443));
        assert_eq!(pick_port(&used_ports(&serde_json::json!({})), true), Some(443));
        assert_eq!(pick_port(&[443, 8443].into(), true), Some(10000));
    }
}
