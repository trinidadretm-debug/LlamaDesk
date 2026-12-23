//! Gestor del proceso `llama-server`: elige motor y backend, lo lanza en un puerto libre,
//! captura sus logs, espera a que esté listo y aplica los respaldos:
//!   * CUDA que no arranca → CPU del mismo motor.
//!   * Modelo que el motor no entiende → el otro motor (ik_llama.cpp ⇄ llama.cpp).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{mpsc, oneshot};

use super::args_builder::LoadParams;
use super::flags_detect::EngineFlags;
use super::health::{self, Failure, Health};
use super::{engine_for, find_exe, ik_only_quant, nvidia_driver_present, Backend, EngineKind};
use crate::error::{AppError, AppResult};

const LOG_CAP: usize = 4000;
const LOAD_TIMEOUT: Duration = Duration::from_secs(20 * 60);

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Stopped,
    Loading,
    Ready,
    Error,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineState {
    pub status: Status,
    pub engine: Option<EngineKind>,
    pub backend: Option<Backend>,
    pub version: String,
    pub model: Option<String>,
    pub alias: Option<String>,
    pub port: Option<u16>,
    pub vision: bool,
    pub n_ctx: Option<u64>,
    /// Capas en GPU según el log, p. ej. "49/49".
    pub offload: Option<String>,
    /// El motor dejó capas enteras en la CPU y perdió la atención fusionada (mucho más lento).
    pub layers_on_cpu: bool,
    /// Capas que están en la GPU pero con sus expertos en RAM, según el ajuste automático del motor.
    pub partial_layers: Option<u32>,
    /// Tamaño del modelo y parte que está en la GPU, en MiB; el resto está en RAM.
    pub model_mib: Option<f64>,
    pub model_gpu_mib: f64,
    pub pid: Option<u32>,
    pub args: Vec<String>,
    /// Opciones pedidas que el build activo no admite.
    pub skipped: Vec<String>,
    pub error: Option<String>,
    /// Aviso para la barra de estado (p. ej. "CUDA falló, usando CPU").
    pub notice: Option<String>,
    pub load_started_ms: Option<u64>,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            status: Status::Stopped,
            engine: None,
            backend: None,
            version: String::new(),
            model: None,
            alias: None,
            port: None,
            vision: false,
            n_ctx: None,
            offload: None,
            layers_on_cpu: false,
            partial_layers: None,
            model_mib: None,
            model_gpu_mib: 0.0,
            pid: None,
            args: vec![],
            skipped: vec![],
            error: None,
            notice: None,
            load_started_ms: None,
        }
    }
}

/// Preferencias de carga que vienen de Configuración / perfil del modelo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnginePrefs {
    pub engine: EngineKind,
    /// None = automático (CUDA si hay driver NVIDIA).
    pub backend: Option<Backend>,
}

struct Running {
    kill: Option<oneshot::Sender<()>>,
    done: Option<oneshot::Receiver<()>>,
}

pub struct EngineManager {
    app: AppHandle,
    state: Mutex<EngineState>,
    logs: Arc<Mutex<VecDeque<String>>>,
    flags_cache: Mutex<HashMap<PathBuf, EngineFlags>>,
    running: tokio::sync::Mutex<Option<Running>>,
    /// Serializa cargas/paradas.
    op: tokio::sync::Mutex<()>,
    /// Se incrementa en cada arranque: los avisos de procesos antiguos se ignoran.
    generation: Arc<std::sync::atomic::AtomicU64>,
    http: reqwest::Client,
    log_tx: mpsc::UnboundedSender<String>,
    /// Motivo del último fallo de carga (para la autoasignación de memoria).
    last_failure: Mutex<Option<Failure>>,
    /// Última carga correcta (para expulsar y volver a cargar, p. ej. al generar imágenes).
    last_load: Mutex<Option<(LoadParams, EnginePrefs)>>,
    /// Lectura = petición en marcha; escritura = recarga por cambio de contexto.
    usage: Arc<tokio::sync::RwLock<()>>,
    /// Tokens que pidió la última petición y cuándo.
    last_use: Mutex<Option<(u64, Instant)>>,
    /// Aviso que se muestra solo mientras dura la carga.
    load_note: Mutex<Option<String>>,
    /// Instancias extra del modo servidor: no publican su estado en la interfaz.
    silent: bool,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

impl EngineManager {
    pub fn new(app: AppHandle) -> Arc<Self> {
        Self::new_with(app, false)
    }

    pub fn new_with(app: AppHandle, silent: bool) -> Arc<Self> {
        let (log_tx, mut log_rx) = mpsc::unbounded_channel::<String>();
        let logs: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::with_capacity(LOG_CAP)));

        // Agrupa las líneas de log y las emite como mucho cada 200 ms (barato para la UI).
        let app2 = app.clone();
        let logs2 = logs.clone();
        tauri::async_runtime::spawn(async move {
            let mut batch: Vec<String> = Vec::new();
            loop {
                let first = match log_rx.recv().await {
                    Some(l) => l,
                    None => break,
                };
                batch.push(first);
                let deadline = tokio::time::sleep(Duration::from_millis(200));
                tokio::pin!(deadline);
                loop {
                    tokio::select! {
                        _ = &mut deadline => break,
                        l = log_rx.recv() => match l { Some(l) => batch.push(l), None => break },
                    }
                }
                {
                    let mut buf = logs2.lock().unwrap();
                    for l in &batch {
                        if buf.len() == LOG_CAP {
                            buf.pop_front();
                        }
                        buf.push_back(l.clone());
                    }
                }
                let _ = app2.emit("engine://log", &batch);
                batch.clear();
            }
        });

        Arc::new(Self {
            app,
            state: Mutex::new(EngineState::default()),
            logs,
            flags_cache: Mutex::new(HashMap::new()),
            running: tokio::sync::Mutex::new(None),
            op: tokio::sync::Mutex::new(()),
            generation: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            http: reqwest::Client::builder().no_proxy().build().expect("cliente HTTP"),
            log_tx,
            last_failure: Mutex::new(None),
            last_load: Mutex::new(None),
            usage: Arc::new(tokio::sync::RwLock::new(())),
            last_use: Mutex::new(None),
            load_note: Mutex::new(None),
            silent,
        })
    }

    /// El motor de la ventana (no una instancia extra del servidor).
    pub fn is_main(&self) -> bool {
        !self.silent
    }

    pub fn app(&self) -> &AppHandle {
        &self.app
    }

    pub fn usage(&self) -> Arc<tokio::sync::RwLock<()>> {
        self.usage.clone()
    }

    pub fn note_use(&self, tokens: u64) {
        *self.last_use.lock().unwrap() = Some((tokens, Instant::now()));
    }

    /// Sigue en uso: reinicia el reposo.
    pub fn touch(&self) {
        if let Some(u) = self.last_use.lock().unwrap().as_mut() {
            u.1 = Instant::now();
        }
    }

    pub fn clear_use(&self) {
        *self.last_use.lock().unwrap() = None;
    }

    pub fn last_use(&self) -> Option<(u64, Duration)> {
        self.last_use.lock().unwrap().map(|(t, at)| (t, at.elapsed()))
    }

    pub fn set_load_note(&self, msg: Option<String>) {
        *self.load_note.lock().unwrap() = msg;
    }

    pub fn state(&self) -> EngineState {
        self.state.lock().unwrap().clone()
    }

    pub fn logs(&self) -> Vec<String> {
        self.logs.lock().unwrap().iter().cloned().collect()
    }

    pub fn base_url(&self) -> Option<String> {
        let s = self.state.lock().unwrap();
        match (s.status, s.port) {
            (Status::Ready, Some(p)) => Some(format!("http://127.0.0.1:{p}")),
            _ => None,
        }
    }

    pub fn last_failure(&self) -> Option<Failure> {
        self.last_failure.lock().unwrap().clone()
    }

    pub fn last_load(&self) -> Option<(LoadParams, EnginePrefs)> {
        self.last_load.lock().unwrap().clone()
    }

    pub fn pids(&self) -> Vec<u32> {
        self.state.lock().unwrap().pid.into_iter().collect()
    }

    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }

    fn update(&self, f: impl FnOnce(&mut EngineState)) {
        let snapshot = {
            let mut s = self.state.lock().unwrap();
            f(&mut s);
            s.clone()
        };
        if !self.silent {
            let _ = self.app.emit("engine://state", &snapshot);
        }
    }

    /// Aviso en la barra superior (p. ej. mientras se genera una imagen).
    pub fn set_notice(&self, msg: Option<&str>) {
        self.update(|s| s.notice = msg.map(String::from));
    }

    pub fn push_log(&self, line: &str) {
        // Sin ventana no hay visor de logs: los avisos de la app salen por consola.
        if std::env::args().any(|a| a == "--headless") {
            eprintln!("[LlamaDesk] {line}");
        }
        self.log(line.to_string());
    }

    fn log(&self, line: impl Into<String>) {
        let _ = self.log_tx.send(line.into());
    }

    /// PATH del proceso del motor: su carpeta + el runtime de CUDA compartido (engine/cuda-runtime).
    pub fn child_path(&self, exe: &Path) -> Option<std::ffi::OsString> {
        let mut dirs: Vec<PathBuf> = Vec::new();
        if let Some(d) = exe.parent() {
            dirs.push(d.to_path_buf());
            // Primero el runtime junto a este motor (misma raíz), luego el de las demás raíces.
            if let Some(root) = d.parent() {
                dirs.push(root.join("cuda-runtime"));
            }
        }
        dirs.extend(self.engine_roots().into_iter().map(|r| r.join("cuda-runtime")));
        dirs.retain(|d| d.is_dir());
        if let Some(old) = std::env::var_os("PATH") {
            dirs.extend(std::env::split_paths(&old));
        }
        std::env::join_paths(dirs).ok()
    }

    pub fn has_cuda_runtime(&self) -> bool {
        self.engine_roots().iter().any(|r| r.join("cuda-runtime").join("cudart64_12.dll").is_file())
    }

    pub fn clear_flags_cache(&self) {
        self.flags_cache.lock().unwrap().clear();
    }

    /// Versión de un binario (de `--version`, en caché).
    pub async fn version_of(&self, exe: &Path) -> Option<String> {
        self.flags_for(exe).await.ok().map(|f| f.version).filter(|v| !v.is_empty())
    }

    /// Carpetas donde buscar `engine/<variante>/llama-server` (la del usuario primero:
    /// actualizaciones y recompilaciones para este PC tienen prioridad).
    fn engine_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![super::user_dir()];
        if let Ok(res) = self.app.path().resource_dir() {
            roots.push(res.join("engine"));
            roots.push(res.join("binaries").join("engine"));
        }
        if cfg!(debug_assertions) {
            roots.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("binaries").join("engine"));
        }
        roots
    }

    /// Qué motores/backends hay instalados.
    pub fn installed(&self) -> Vec<(EngineKind, Backend, PathBuf)> {
        let roots = self.engine_roots();
        let mut out = Vec::new();
        for kind in [EngineKind::Ik, EngineKind::Official] {
            for be in [Backend::Cuda, Backend::Cpu] {
                if let Some(p) = find_exe(&roots, kind, be) {
                    out.push((kind, be, p));
                }
            }
        }
        out
    }

    /// Orden de intentos: motor preferido (CUDA → CPU) y luego el otro motor.
    fn plan(&self, prefs: EnginePrefs, model: &str) -> Vec<(EngineKind, Backend, PathBuf)> {
        let installed = self.installed();
        let gpu = nvidia_driver_present();
        let backends: Vec<Backend> = match prefs.backend {
            Some(b) => vec![b],
            None if gpu => vec![Backend::Cuda, Backend::Cpu],
            None => vec![Backend::Cpu],
        };
        let file = Path::new(model).file_name().and_then(|f| f.to_str()).unwrap_or("");
        let kinds: Vec<EngineKind> = if ik_only_quant(file) {
            vec![EngineKind::Ik]
        } else {
            vec![prefs.engine, prefs.engine.other()]
        };
        let mut out = Vec::new();
        for k in kinds {
            for b in &backends {
                if let Some((_, _, p)) = installed.iter().find(|(ik, ib, _)| *ik == k && ib == b) {
                    out.push((k, *b, p.clone()));
                }
            }
        }
        out
    }

    async fn flags_for(&self, exe: &Path) -> AppResult<EngineFlags> {
        if let Some(f) = self.flags_cache.lock().unwrap().get(exe) {
            return Ok(f.clone());
        }
        let f = EngineFlags::detect(exe, self.child_path(exe).as_deref()).await?;
        self.flags_cache.lock().unwrap().insert(exe.to_path_buf(), f.clone());
        Ok(f)
    }

    /// Flags del motor (para que la UI oculte lo no disponible).
    pub async fn flags_of(&self, kind: EngineKind) -> AppResult<Vec<String>> {
        let installed = self.installed();
        let (_, _, exe) = installed
            .iter()
            .find(|(k, _, _)| *k == kind)
            .ok_or_else(|| AppError::msg(format!("{} no está instalado", kind.label())))?;
        let f = self.flags_for(exe).await?;
        let mut v: Vec<String> = ["--n-cpu-moe", "--cpu-moe", "--run-time-repack", "--attention-max-batch", "--mla-use", "--no-fused-moe", "--fused-moe", "--override-tensor", "--load-mode", "--mlock", "--no-mmap", "--flash-attn", "--fit", "--prio", "--cuda-params", "--mmproj"]
            .iter()
            .filter(|x| f.has(x))
            .map(|s| s.to_string())
            .collect();
        v.sort();
        Ok(v)
    }

    pub async fn stop(&self) {
        let _op = self.op.lock().await;
        self.stop_inner().await;
        self.update(|s| {
            *s = EngineState { notice: s.notice.take(), ..EngineState::default() };
        });
    }

    async fn stop_inner(&self) {
        self.generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if let Some(mut r) = self.running.lock().await.take() {
            if let Some(k) = r.kill.take() {
                let _ = k.send(());
            }
            if let Some(d) = r.done.take() {
                let _ = tokio::time::timeout(Duration::from_secs(10), d).await;
            }
        }
    }

    /// Carga un modelo con respaldo automático. Devuelve el estado final.
    pub async fn load(self: &Arc<Self>, params: LoadParams, prefs: EnginePrefs) -> AppResult<EngineState> {
        let _op = self.op.lock().await;
        self.stop_inner().await;
        *self.last_failure.lock().unwrap() = None;

        if !Path::new(&params.model).is_file() {
            return Err(AppError::msg(format!("No existe el archivo del modelo: {}", params.model)));
        }
        let attempts = self.plan(prefs, &params.model);
        if attempts.is_empty() {
            let msg = "No hay ningún motor instalado. Ábrelo en Configuración → Motor e instálalo con un clic.";
            self.update(|s| {
                s.status = Status::Error;
                s.error = Some(msg.into());
            });
            return Err(AppError::msg(msg));
        }

        let alias = model_alias(&params.model);
        let mut notices: Vec<String> = Vec::new();
        let mut last_err = String::new();
        let mut skip_backend: Vec<(EngineKind, Backend)> = Vec::new();
        let mut skip_engine: Vec<EngineKind> = Vec::new();

        for (kind, backend, exe) in attempts {
            if skip_engine.contains(&kind) || skip_backend.contains(&(kind, backend)) {
                continue;
            }
            self.update(|s| {
                *s = EngineState {
                    status: Status::Loading,
                    engine: Some(kind),
                    backend: Some(backend),
                    model: Some(params.model.clone()),
                    alias: Some(alias.clone()),
                    notice: {
                        let all: Vec<String> = self.load_note.lock().unwrap().iter().chain(&notices).cloned().collect();
                        (!all.is_empty()).then(|| all.join(" · "))
                    },
                    load_started_ms: Some(now_ms()),
                    ..EngineState::default()
                };
            });
            self.log(format!("── {} ({:?}) · {} ──", kind.label(), backend, exe.display()));

            let flags = match self.flags_for(&exe).await {
                Ok(f) => f,
                Err(e) => {
                    // El ejecutable ni siquiera arranca: típico de DLL de CUDA ausente o driver antiguo.
                    self.log(format!("No se pudo ejecutar el motor: {e}"));
                    last_err = e.to_string();
                    if backend == Backend::Cuda {
                        notices.push(format!("{}: CUDA no arranca, se usa CPU", kind.label()));
                    }
                    continue;
                }
            };

            match self.try_start(kind, backend, &exe, &flags, &params, &alias).await {
                Ok(()) => {
                    if let Some(note) = self.load_note.lock().unwrap().clone() {
                        // La nota de carga ya no hace falta; los demás avisos se quedan.
                        self.update(|s| {
                            s.notice = s.notice.take().map(|n| n.replacen(&note, "", 1).trim_start_matches(" · ").to_string()).filter(|n| !n.is_empty());
                        });
                    }
                    *self.last_load.lock().unwrap() = Some((params.clone(), EnginePrefs { engine: kind, backend: Some(backend) }));
                    let state = self.state();
                    return Ok(state);
                }
                Err((failure, msg)) => {
                    *self.last_failure.lock().unwrap() = Some(failure.clone());
                    last_err = msg;
                    match failure {
                        Failure::CudaInit if backend == Backend::Cuda => {
                            notices.push(format!("{}: CUDA falló, se usa CPU", kind.label()));
                            skip_backend.push((kind, Backend::Cuda));
                        }
                        Failure::Unsupported => {
                            notices.push(format!("{} no admite este modelo, se prueba {}", kind.label(), kind.other().label()));
                            skip_engine.push(kind);
                        }
                        Failure::OutOfMemory => {
                            // Cambiar de motor o a CPU no arregla la falta de memoria: parar y explicar.
                            break;
                        }
                        _ => {
                            skip_engine.push(kind);
                            notices.push(format!("{} falló, se prueba {}", kind.label(), kind.other().label()));
                        }
                    }
                }
            }
        }

        let notice = if notices.is_empty() { None } else { Some(notices.join(" · ")) };
        self.update(|s| {
            s.status = Status::Error;
            s.error = Some(last_err.clone());
            s.notice = notice;
            s.port = None;
        });
        Err(AppError::msg(last_err))
    }

    async fn try_start(
        self: &Arc<Self>,
        kind: EngineKind,
        backend: Backend,
        exe: &Path,
        flags: &EngineFlags,
        params: &LoadParams,
        alias: &str,
    ) -> Result<(), (Failure, String)> {
        let port = free_port().map_err(|e| (Failure::Other, e.to_string()))?;
        let mut p = params.clone();
        if backend == Backend::Cpu {
            p.gpu_layers = "0".into();
        }
        let (args, skipped) = engine_for(kind).build_args(&p, flags, "127.0.0.1", port, alias);
        self.log(format!("$ llama-server {}", args.join(" ")));

        let mut cmd = tokio::process::Command::new(exe);
        if let Some(p) = self.child_path(exe) {
            cmd.env("PATH", p);
        }
        cmd.args(&args)
            .current_dir(exe.parent().unwrap_or(Path::new(".")))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        // Cada intento informa de su propio reparto.
        self.update(|s| {
            s.offload = None;
            s.layers_on_cpu = false;
            s.partial_layers = None;
            s.model_mib = None;
            s.model_gpu_mib = 0.0;
        });
        let mut child = cmd.spawn().map_err(|e| (Failure::CudaInit, format!("No se pudo lanzar llama-server: {e}")))?;
        let pid = child.id();
        #[cfg(windows)]
        if let Some(pid) = pid {
            super::job::attach(pid);
        }

        let generation = self.generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::with_capacity(200)));
        for stream in [child.stdout.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
                       child.stderr.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>)]
            .into_iter()
            .flatten()
        {
            let tx = self.log_tx.clone();
            let tail = tail.clone();
            let me_log = self.clone();
            tauri::async_runtime::spawn(async move {
                let mut lines = BufReader::new(stream).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(off) = parse_offload(&line) {
                        me_log.update(|s| s.offload = Some(off));
                    }
                    if let Some(n) = parse_partial_layers(&line) {
                        me_log.update(|s| s.partial_layers = Some(n));
                    }
                    if let Some(m) = parse_model_size(&line) {
                        me_log.update(|s| s.model_mib = Some(m));
                    }
                    if let Some(m) = parse_gpu_buffer(&line) {
                        me_log.update(|s| s.model_gpu_mib += m);
                    }
                    if is_layer_on_cpu(&line) && !me_log.state().layers_on_cpu {
                        me_log.update(|s| s.layers_on_cpu = true);
                    }
                    // Las consultas de telemetría (/metrics, /slots, /health) no van al visor de logs.
                    if is_poll_noise(&line) {
                        continue;
                    }
                    {
                        let mut t = tail.lock().unwrap();
                        if t.len() == 200 {
                            t.pop_front();
                        }
                        t.push_back(line.clone());
                    }
                    let _ = tx.send(line);
                }
            });
        }

        // Tarea dueña del proceso: espera a que termine o a la orden de matarlo.
        let (kill_tx, kill_rx) = oneshot::channel::<()>();
        let (done_tx, done_rx) = oneshot::channel::<()>();
        let (exit_tx, mut exit_rx) = oneshot::channel::<Option<i32>>();
        let me = self.clone();
        let tail2 = tail.clone();
        tauri::async_runtime::spawn(async move {
            let code = tokio::select! {
                st = child.wait() => st.ok().and_then(|s| s.code()),
                _ = kill_rx => {
                    let _ = child.kill().await;
                    None
                }
            };
            let _ = exit_tx.send(code);
            let _ = done_tx.send(());
            // Si este proceso sigue siendo el actual y estaba listo, es un cierre inesperado.
            if me.generation.load(std::sync::atomic::Ordering::SeqCst) == generation && me.state().status == Status::Ready {
                let log: String = tail2.lock().unwrap().iter().cloned().collect::<Vec<_>>().join("\n");
                let f = health::classify(&log, code);
                me.log(format!("llama-server terminó (código {code:?})"));
                me.update(|s| {
                    s.status = Status::Error;
                    s.error = Some(health::explain_crash(&f));
                    s.port = None;
                });
            }
        });
        *self.running.lock().await = Some(Running { kill: Some(kill_tx), done: Some(done_rx) });

        self.update(|s| {
            s.port = Some(port);
            s.pid = pid;
            s.args = args.clone();
            s.skipped = skipped.clone();
            s.version = flags.version.clone();
        });

        let base = format!("http://127.0.0.1:{port}");
        let started = Instant::now();
        loop {
            if let Ok(code) = exit_rx.try_recv() {
                let log: String = tail.lock().unwrap().iter().cloned().collect::<Vec<_>>().join("\n");
                let f = health::classify(&log, code);
                let last = tail.lock().unwrap().iter().rev().find(|l| !l.trim().is_empty()).cloned().unwrap_or_default();
                *self.running.lock().await = None;
                return Err((f.clone(), format!("{} Última línea: {}", health::explain(&f), last.trim())));
            }
            match health::check(&self.http, &base).await {
                Health::Ready => break,
                _ => {}
            }
            if started.elapsed() > LOAD_TIMEOUT {
                self.stop_inner().await;
                return Err((Failure::Other, "El modelo tardó demasiado en cargar.".into()));
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }

        let props = health::props(&self.http, &base).await;
        let vision = props
            .as_ref()
            .and_then(|p| p.pointer("/modalities/vision"))
            .and_then(|v| v.as_bool())
            .unwrap_or(params.mmproj.is_some());
        let n_ctx = props
            .as_ref()
            .and_then(|p| p.pointer("/default_generation_settings/n_ctx").or_else(|| p.get("n_ctx")))
            .and_then(|v| v.as_u64());
        self.log(format!("Listo en {:.1} s", started.elapsed().as_secs_f32()));
        self.update(|s| {
            s.status = Status::Ready;
            s.vision = vision;
            if params.mmproj.is_some() && !vision {
                let msg = "El proyector de visión no se activó: el modelo no verá imágenes.";
                s.notice = Some(s.notice.take().map_or(msg.into(), |n| format!("{n} · {msg}")));
            }
            s.n_ctx = n_ctx;
            s.error = None;
        });
        Ok(())
    }
}

fn is_poll_noise(line: &str) -> bool {
    ["path=\"/metrics\"", "path=\"/slots\"", "path=\"/health\"", "GET /metrics", "GET /slots", "GET /health", "all slots are idle", "slot data", "process_single_task", "update_slots: all slots"]
        .iter()
        .any(|p| line.contains(p))
}

/// "load_tensors: offloaded 35/49 layers to GPU" → "35/49"
pub fn parse_offload(line: &str) -> Option<String> {
    let i = line.find("offloaded ")?;
    let rest = &line[i + 10..];
    let frac = rest.split_whitespace().next()?;
    (frac.contains('/') && rest.contains("layers")).then(|| frac.to_string())
}

/// "- CUDA0 (…): 31 layers (20 overflowing), 6447 MiB used" → 20. Sin paréntesis, ninguna.
/// El motor lo repite mientras ajusta: vale la última línea.
fn parse_partial_layers(line: &str) -> Option<u32> {
    if !line.contains("params_fit") || !line.contains("MiB used") {
        return None;
    }
    let (_, rest) = line.split_once(" layers")?;
    match rest.split_once(" overflowing") {
        Some((n, _)) => n.trim().trim_start_matches('(').trim().parse().ok(),
        None => Some(0),
    }
}

/// "print_info: file size   = 12.01 GiB (4.09 BPW)" → MiB
fn parse_model_size(line: &str) -> Option<f64> {
    let (_, rest) = line.split_once("print_info: file size")?;
    let mut it = rest.trim().trim_start_matches('=').split_whitespace();
    let n: f64 = it.next()?.parse().ok()?;
    Some(if it.next()? == "GiB" { n * 1024.0 } else { n })
}

/// "load_tensors: CUDA0 model buffer size = 5981.31 MiB" → 5981.31 (los búferes de CPU no cuentan).
fn parse_gpu_buffer(line: &str) -> Option<f64> {
    let (head, rest) = line.split_once(" model buffer size =")?;
    let device = head.split_whitespace().last()?;
    if device.starts_with("CPU") || device.ends_with("_Host") {
        return None;
    }
    rest.split_whitespace().next()?.parse().ok()
}

/// "resolve_fused_ops: layer 3 is assigned to device CPU but Flash Attention … is assigned to device CUDA0"
fn is_layer_on_cpu(line: &str) -> bool {
    line.contains("is assigned to device CPU but Flash Attention")
}

pub fn model_alias(model: &str) -> String {
    let name = Path::new(model).file_stem().and_then(|s| s.to_str()).unwrap_or("modelo");
    // Quita el sufijo de partes "-00001-of-00003".
    match name.rfind("-of-") {
        Some(i) if i >= 6 && name[i - 6..i].starts_with('-') && name[i - 5..i].chars().all(|c| c.is_ascii_digit()) => name[..i - 6].to_string(),
        _ => name.to_string(),
    }
}

fn free_port() -> std::io::Result<u16> {
    let l = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(l.local_addr()?.port())
}

#[cfg(test)]
mod tests {
    #[test]
    fn capas_en_gpu() {
        assert_eq!(super::parse_offload("load_tensors: offloaded 35/49 layers to GPU").as_deref(), Some("35/49"));
        assert_eq!(super::parse_offload("otra cosa"), None);
        // Líneas reales de b13574 con gemma-4-26B en una GPU de 8 GB.
        let p = super::parse_partial_layers;
        assert_eq!(p("0.06 I common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3070 Ti): 31 layers (20 overflowing),   6447 MiB used,    661 MiB free"), Some(20));
        assert_eq!(p("0.02 I common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3070 Ti): 31 layers,   3236 MiB used,   3872 MiB free"), Some(0));
        assert_eq!(p("load_tensors: offloaded 31/31 layers to GPU"), None);
        assert_eq!(super::parse_model_size("0.06 I print_info: file size   = 12.01 GiB (4.09 BPW)").map(|m| m.round()), Some(12298.0));
        assert_eq!(super::parse_gpu_buffer("0.16 I load_tensors:        CUDA0 model buffer size =  5981.31 MiB"), Some(5981.31));
        assert_eq!(super::parse_gpu_buffer("0.16 I load_tensors:   CPU_Mapped model buffer size =   748.00 MiB"), None);
        assert_eq!(super::parse_gpu_buffer("0.16 I load_tensors:    CUDA_Host model buffer size =   748.00 MiB"), None);
        assert!(super::is_layer_on_cpu("W resolve_fused_ops: layer 3 is assigned to device CPU but Flash Attention over K/V rows is assigned to device CUDA0 (usually due to missing support)"));
        assert!(!super::is_layer_on_cpu("offloaded 42/42 layers to GPU"));
    }

    #[test]
    fn alias_sin_partes() {
        assert_eq!(super::model_alias("C:/m/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"), "Qwen4-35B-A3B-UD-Q3_K_XL");
        assert_eq!(super::model_alias("C:/m/gemma-4-E4B-it-Q4_K_M.gguf"), "gemma-4-E4B-it-Q4_K_M");
    }
}
