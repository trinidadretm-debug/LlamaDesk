//! Modo servidor local (sección 8.4): gateway propio en Rust (axum) delante de llama-server.
//! APIs compatibles con OpenAI, Ollama y Anthropic, MCP para las herramientas de LlamaDesk,
//! claves API, CORS, límite de tasa, varios modelos y registro de peticiones.

pub mod anthropic_api;
pub mod auth;
pub mod gateway;
pub mod mcp;
pub mod model_router;
pub mod ollama_api;
pub mod openai_api;
pub mod tunnel;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use tokio::sync::{oneshot, Semaphore};

use crate::db::Db;
use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ServerSettings {
    /// "127.0.0.1" (solo este PC) | "0.0.0.0" (red local)
    pub host: String,
    pub port: u16,
    /// Exigir clave API (siempre obligatoria si se escucha en la red).
    pub require_key: bool,
    pub cors_origins: Vec<String>,
    pub max_concurrent: usize,
    pub per_client: usize,
    /// Ejecutar las herramientas de LlamaDesk (internet, imágenes) en el servidor cuando la
    /// petición no trae herramientas propias.
    pub server_tools: bool,
    pub aliases: BTreeMap<String, String>,
    pub default_model: Option<String>,
    pub max_models: u32,
    /// Minutos que un modelo extra sigue cargado sin peticiones.
    pub keep_alive_min: u64,
    /// Slots paralelos (-np) al cargar modelos desde el servidor.
    pub parallel: u32,
    pub start_with_windows: bool,
    /// Iniciar el servidor al abrir la app.
    pub auto_start: bool,
}

impl Default for ServerSettings {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 11434,
            require_key: false,
            cors_origins: vec!["*".into()],
            max_concurrent: 4,
            per_client: 2,
            server_tools: true,
            aliases: BTreeMap::new(),
            default_model: None,
            max_models: 1,
            keep_alive_min: 5,
            parallel: 2,
            start_with_windows: false,
            auto_start: false,
        }
    }
}

impl ServerSettings {
    pub fn load(db: &Db) -> Self {
        db.get_setting("server").ok().flatten().and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default()
    }
    pub fn save(&self, db: &Db) -> AppResult<()> {
        db.set_setting("server", &serde_json::to_value(self)?)
    }
    pub fn needs_key(&self) -> bool {
        self.require_key || self.host != "127.0.0.1"
    }
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RequestLog {
    pub ts: i64,
    pub client: String,
    pub key_name: Option<String>,
    pub endpoint: String,
    pub model: String,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub tps: Option<f64>,
    pub latency_ms: u64,
    pub status: u16,
}

/// Estado compartido por todas las rutas del gateway.
pub struct GwState {
    pub app: AppHandle,
    pub db: Arc<Db>,
    pub pool: Arc<model_router::Pool>,
    pub settings: Mutex<ServerSettings>,
    pub global: Arc<Semaphore>,
    pub per_client: Mutex<HashMap<String, Arc<Semaphore>>>,
    pub active: AtomicUsize,
    pub log: Mutex<VecDeque<RequestLog>>,
    pub rate: Mutex<HashMap<String, VecDeque<std::time::Instant>>>,
    /// Publicado fuera de la red local. El tráfico del túnel llega desde 127.0.0.1, así que
    /// mientras esté activo se exige clave a todo el mundo.
    pub tunnel_on: AtomicBool,
}

impl GwState {
    pub fn settings(&self) -> ServerSettings {
        self.settings.lock().unwrap().clone()
    }

    pub fn needs_key(&self) -> bool {
        self.tunnel_on.load(Ordering::SeqCst) || self.settings().needs_key()
    }

    pub fn push_log(&self, l: RequestLog) {
        {
            let mut log = self.log.lock().unwrap();
            if log.len() >= 500 {
                log.pop_front();
            }
            log.push_back(l.clone());
        }
        let _ = self.app.emit("server://request", &l);
    }

    pub fn client_sem(&self, client: &str) -> Arc<Semaphore> {
        let per = self.settings().per_client.max(1);
        self.per_client.lock().unwrap().entry(client.to_string()).or_insert_with(|| Arc::new(Semaphore::new(per))).clone()
    }
}

/// Para decisiones síncronas (cerrar a la bandeja, telemetría).
pub static SERVER_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct Running {
    pub addr: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    reaper: tauri::async_runtime::JoinHandle<()>,
}

pub struct Server {
    pub state: Arc<GwState>,
    running: tokio::sync::Mutex<Option<Running>>,
    tunnel: tokio::sync::Mutex<Option<tunnel::Tunnel>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerStatus {
    pub running: bool,
    pub url: Option<String>,
    pub lan_url: Option<String>,
    pub local_ip: Option<String>,
    pub active: usize,
    pub needs_key: bool,
    pub loaded: Vec<String>,
    /// URL HTTPS fuera de la red local.
    pub tunnel_url: Option<String>,
    pub tunnel_public: bool,
    pub tailscale: bool,
}

/// IP de la red local (sin enviar paquetes: solo consulta la ruta).
pub fn local_ip() -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("192.168.0.1:80").ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

pub fn port_free(host: &str, port: u16) -> bool {
    std::net::TcpListener::bind((host, port)).is_ok()
}

/// Programa que escucha en un puerto local (p. ej. «ollama.exe»), para explicar por qué está ocupado.
#[cfg(windows)]
pub fn port_owner(port: u16) -> Option<String> {
    use std::os::windows::process::CommandExt;
    let run = |exe: &str, args: &[&str]| std::process::Command::new(exe).args(args).creation_flags(0x0800_0000).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    let pid = listening_pid(&run("netstat", &["-ano", "-p", "TCP"])?, port)?;
    let csv = run("tasklist", &["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])?;
    csv.trim().strip_prefix('"')?.split('"').next().map(String::from)
}

#[cfg(not(windows))]
pub fn port_owner(_port: u16) -> Option<String> {
    None
}

/// PID de la línea de netstat que escucha en el puerto (sin depender del idioma: el remoto es :0).
fn listening_pid(netstat: &str, port: u16) -> Option<u32> {
    netstat.lines().find_map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        (f.len() >= 5 && f[0] == "TCP" && f[1].ends_with(&format!(":{port}")) && f[2].ends_with(":0")).then(|| f[f.len() - 1].parse().ok())?
    })
}

#[cfg(test)]
mod port_tests {
    use super::*;

    #[test]
    fn pid_que_escucha() {
        let t = "  Proto  Dirección local   Dirección remota   Estado   PID\n  TCP    127.0.0.1:50000    127.0.0.1:11434    ESTABLISHED     7\n  TCP    127.0.0.1:11434    0.0.0.0:0    LISTENING    28544\n  TCP    127.0.0.1:114340    0.0.0.0:0    LISTENING    9\n";
        assert_eq!(listening_pid(t, 11434), Some(28544));
        assert_eq!(listening_pid(t, 1), None);
    }

    #[cfg(windows)]
    #[test]
    fn nombre_del_programa() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let name = port_owner(l.local_addr().unwrap().port()).unwrap();
        assert!(name.to_lowercase().ends_with(".exe") && name.to_lowercase().contains("llamadesk"), "{name}");
    }
}

impl Server {
    pub fn new(app: AppHandle, db: Arc<Db>, pool: Arc<model_router::Pool>) -> Arc<Self> {
        let s = ServerSettings::load(&db);
        let state = Arc::new(GwState {
            app,
            db,
            pool,
            global: Arc::new(Semaphore::new(s.max_concurrent.max(1))),
            settings: Mutex::new(s),
            per_client: Mutex::new(HashMap::new()),
            active: AtomicUsize::new(0),
            log: Mutex::new(VecDeque::new()),
            rate: Mutex::new(HashMap::new()),
            tunnel_on: AtomicBool::new(false),
        });
        Arc::new(Self { state, running: tokio::sync::Mutex::new(None), tunnel: tokio::sync::Mutex::new(None) })
    }

    /// URL del túnel activo; si el proceso murió, se limpia.
    async fn tunnel_info(&self) -> Option<(String, bool)> {
        // Mientras se está abriendo, el cerrojo está ocupado: no bloquear el estado de la interfaz.
        let mut t = self.tunnel.try_lock().ok()?;
        if t.as_mut().is_some_and(|x| !x.alive()) {
            *t = None;
            self.state.tunnel_on.store(false, Ordering::SeqCst);
        }
        t.as_ref().map(|x| (x.url.clone(), x.public))
    }

    /// Publica el servidor fuera de la red local (Tailscale). Exige servidor en marcha y una clave activa.
    pub async fn tunnel_start(&self, public: bool) -> AppResult<ServerStatus> {
        let mut t = self.tunnel.lock().await;
        let port = self.running.lock().await.as_ref().map(|r| r.addr.port()).ok_or_else(|| AppError::msg("Inicia primero el servidor."))?;
        if auth::list_keys(&self.state.db)?.iter().all(|k| k.revoked) {
            return Err(AppError::msg("Crea antes una clave API en Seguridad: sin ella no se publica el servidor en internet."));
        }
        if let Some(old) = t.take() {
            old.stop().await;
        }
        // La clave se exige antes de publicar, no después.
        self.state.tunnel_on.store(true, Ordering::SeqCst);
        match tunnel::start(port, public).await {
            Ok(x) => *t = Some(x),
            Err(e) => {
                self.state.tunnel_on.store(false, Ordering::SeqCst);
                return Err(AppError::msg(e));
            }
        }
        drop(t);
        let st = self.status().await;
        let _ = self.state.app.emit("server://status", &st);
        Ok(st)
    }

    pub async fn tunnel_stop(&self) {
        if let Some(x) = self.tunnel.lock().await.take() {
            x.stop().await;
        }
        self.state.tunnel_on.store(false, Ordering::SeqCst);
    }

    pub async fn status(&self) -> ServerStatus {
        let tun = self.tunnel_info().await;
        let r = self.running.lock().await;
        let s = self.state.settings();
        let ip = local_ip();
        let url = r.as_ref().map(|r| format!("http://{}:{}", if s.host == "0.0.0.0" { "127.0.0.1".to_string() } else { s.host.clone() }, r.addr.port()));
        let lan_url = r.as_ref().filter(|_| s.host == "0.0.0.0").and_then(|r| ip.as_ref().map(|ip| format!("http://{ip}:{}", r.addr.port())));
        ServerStatus {
            running: r.is_some(),
            url,
            lan_url,
            local_ip: ip,
            active: self.state.active.load(Ordering::Relaxed),
            needs_key: self.state.needs_key(),
            loaded: self.state.pool.running().into_iter().map(|(_, a)| a).collect(),
            tunnel_public: tun.as_ref().is_some_and(|t| t.1),
            tunnel_url: tun.map(|t| t.0),
            tailscale: tunnel::find_exe().is_some(),
        }
    }

    pub async fn start(self: &Arc<Self>) -> AppResult<ServerStatus> {
        self.start_with(None).await
    }

    /// Arranca el servidor; `overrides` permite cambiar host/puerto sin guardarlo (modo --headless).
    pub async fn start_with(self: &Arc<Self>, overrides: Option<ServerSettings>) -> AppResult<ServerStatus> {
        let mut r = self.running.lock().await;
        if r.is_some() {
            drop(r);
            return Ok(self.status().await);
        }
        let s = overrides.unwrap_or_else(|| ServerSettings::load(&self.state.db));
        if s.host != "127.0.0.1" && auth::list_keys(&self.state.db)?.iter().all(|k| k.revoked) {
            return Err(AppError::msg("Para escuchar en la red local hace falta al menos una clave API: créala en la sección Seguridad."));
        }
        *self.state.settings.lock().unwrap() = s.clone();
        self.state.per_client.lock().unwrap().clear();
        let addr: SocketAddr = format!("{}:{}", s.host, s.port).parse().map_err(|e| AppError::msg(format!("Dirección inválida: {e}")))?;
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .map_err(|e| match port_owner(s.port).filter(|_| e.kind() == std::io::ErrorKind::AddrInUse) {
                Some(p) => AppError::msg(format!("El puerto {} lo está usando «{p}». Cierra ese programa o elige otro puerto.", s.port)),
                None => AppError::msg(format!("No se pudo abrir el puerto {}: {e}. Elige otro puerto.", s.port)),
            })?;
        let addr = listener.local_addr()?;
        let router = gateway::router(self.state.clone());
        let (tx, rx) = oneshot::channel::<()>();
        tauri::async_runtime::spawn(async move {
            let _ = axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });
        let pool = self.state.pool.clone();
        let keep = Duration::from_secs(s.keep_alive_min.max(1) * 60);
        let reaper = tauri::async_runtime::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(30)).await;
                pool.reap(keep).await;
            }
        });
        *r = Some(Running { addr, shutdown: Some(tx), reaper });
        drop(r);
        SERVER_RUNNING.store(true, Ordering::Relaxed);
        let st = self.status().await;
        let _ = self.state.app.emit("server://status", &st);
        Ok(st)
    }

    pub async fn stop(&self) {
        self.tunnel_stop().await;
        if let Some(mut r) = self.running.lock().await.take() {
            if let Some(tx) = r.shutdown.take() {
                let _ = tx.send(());
            }
            r.reaper.abort();
        }
        SERVER_RUNNING.store(false, Ordering::Relaxed);
        self.state.pool.stop_extras().await;
        let st = self.status().await;
        let _ = self.state.app.emit("server://status", &st);
    }

    pub async fn is_running(&self) -> bool {
        self.running.lock().await.is_some()
    }

    pub fn logs(&self) -> Vec<RequestLog> {
        self.state.log.lock().unwrap().iter().cloned().collect()
    }
}
