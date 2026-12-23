mod autoctx;
mod chat;
mod bench;
mod db;
mod engine;
mod engine_admin;
mod error;
mod estimator;
mod gguf;
mod hub;
mod loader;
mod perf;
mod secret;
mod server;
mod models;
mod relocate;
mod settings;
mod telemetry;
mod tools;

use std::sync::Arc;

use serde::Deserialize;
use tauri::ipc::Channel;
use tauri::{Manager, State};

use chat::{ChatRequest, StreamEvent, Streams};
use db::{Conversation, ConversationPatch, Db, Message};
use engine::args_builder::LoadParams;
use engine::sidecar::{EngineManager, EngineState};
use engine::{Backend, EngineKind};
use error::{AppError, AppResult};
use models::LocalModel;
use settings::AppSettings;
use tools::ToolContext;

struct AppState {
    db: Arc<Db>,
    downloads: Arc<hub::downloader::Downloader>,
    engine: Arc<EngineManager>,
    streams: Streams,
    telemetry: Arc<telemetry::Telemetry>,
    server: Arc<server::Server>,
}

type S<'a> = State<'a, Arc<AppState>>;

// ── Motor ──────────────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LoadRequest {
    model: String,
    /// Parámetros explícitos; si faltan se usa el perfil Ultron.
    params: Option<LoadParams>,
    /// Forzar motor para esta carga (si no, el de Configuración).
    engine: Option<EngineKind>,
    backend: Option<Backend>,
    /// Cargar sin proyector de visión.
    #[serde(default)]
    no_vision: bool,
}

#[tauri::command]
async fn engine_state(s: S<'_>) -> AppResult<EngineState> {
    Ok(s.engine.state())
}

#[tauri::command]
async fn engine_logs(s: S<'_>) -> AppResult<Vec<String>> {
    Ok(s.engine.logs())
}

#[tauri::command]
async fn engine_installed(s: S<'_>) -> AppResult<Vec<(EngineKind, Backend, String)>> {
    Ok(s.engine.installed().into_iter().map(|(k, b, p)| (k, b, p.to_string_lossy().into_owned())).collect())
}

#[tauri::command]
async fn engine_flags(s: S<'_>, engine: EngineKind) -> AppResult<Vec<String>> {
    s.engine.flags_of(engine).await
}

#[tauri::command]
async fn engine_load(s: S<'_>, req: LoadRequest) -> AppResult<EngineState> {
    let opts = loader::LoadOptions { model: req.model.clone(), parallel: None, params: req.params, engine: req.engine, backend: req.backend, no_vision: req.no_vision, ctx: None };
    let _use = s.engine.usage().read_owned().await;
    s.engine.clear_use();
    loader::smart_load(&s.db, &s.telemetry, &s.engine, opts).await
}

// ── Modelos: información GGUF, estimador y perfiles ─────────────────

#[tauri::command]
async fn model_info(s: S<'_>, path: String) -> AppResult<gguf::model_info::ModelInfo> {
    let st = s.inner().clone();
    tauri::async_runtime::spawn_blocking(move || gguf::local_info(&st.db, std::path::Path::new(&path)).map_err(AppError::msg))
        .await
        .map_err(|e| AppError::msg(e.to_string()))?
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct EstimateRequest {
    path: String,
    params: Option<LoadParams>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct EstimateResponse {
    estimate: estimator::Estimate,
    params: LoadParams,
    info: gguf::model_info::ModelInfo,
}

#[tauri::command]
async fn model_estimate(s: S<'_>, req: EstimateRequest) -> AppResult<EstimateResponse> {
    let st = s.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        let info = gguf::local_info(&st.db, std::path::Path::new(&req.path)).map_err(AppError::msg)?;
        let cfg = AppSettings::load(&st.db)?;
        let hw = loader::hw_view(&st.telemetry, &st.engine);
        let params = match req.params {
            Some(p) => p,
            None => loader::initial_params(&st.db, &cfg, &hw, &req.path, Some(&info), false),
        };
        let mm = params.mmproj.as_ref().and_then(|m| std::fs::metadata(m).ok()).map(|m| m.len()).unwrap_or(0);
        let estimate = estimator::estimate(&info, &loader::estimate_input(&cfg, &hw, &params, mm));
        Ok(EstimateResponse { estimate, params, info })
    })
    .await
    .map_err(|e| AppError::msg(e.to_string()))?
}

#[tauri::command]
async fn profile_get(s: S<'_>, path: String) -> AppResult<loader::ModelProfile> {
    Ok(loader::load_profile(&s.db, &path))
}

#[tauri::command]
async fn profile_set(s: S<'_>, path: String, profile: loader::ModelProfile) -> AppResult<()> {
    loader::save_profile(&s.db, &path, &profile)
}

#[tauri::command]
async fn model_delete(s: S<'_>, path: String) -> AppResult<()> {
    if s.engine.state().model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case(&path)) {
        s.engine.stop().await;
    }
    // A la papelera (recuperable), con todas sus partes.
    for p in gguf::split_parts(std::path::Path::new(&path)) {
        if p.exists() {
            trash::delete(&p).map_err(|e| AppError::msg(format!("No se pudo mover a la papelera: {e}")))?;
        }
    }
    Ok(())
}

// ── Hugging Face y descargas ───────────────────────────────────────

#[tauri::command]
async fn hf_search(query: String, sort: String) -> AppResult<Vec<hub::hf_api::RepoSummary>> {
    let token = secret::get("hf_token");
    hub::hf_api::search(&tool_http(), &query, &sort, 50, token.as_deref()).await.map_err(AppError::msg)
}

#[tauri::command]
async fn hf_repo(s: S<'_>, repo: String) -> AppResult<hub::catalog::RepoDetail> {
    let cfg = AppSettings::load(&s.db)?;
    let hw = loader::hw_view(&s.telemetry, &s.engine);
    hub::repo_detail(&s.db, &tool_http(), &cfg, &hw, &repo).await.map_err(AppError::msg)
}

#[tauri::command]
async fn secret_set(name: String, value: String) -> AppResult<()> {
    if !["hf_token", "tavily_key", "brave_key", "image_api_key"].contains(&name.as_str()) {
        return Err(AppError::msg("Secreto desconocido"));
    }
    secret::set(&name, value.trim()).map_err(AppError::msg)
}

#[tauri::command]
async fn secret_has(name: String) -> AppResult<bool> {
    Ok(secret::has(&name))
}

#[tauri::command]
async fn dl_enqueue(s: S<'_>, files: Vec<hub::downloader::NewFile>) -> AppResult<String> {
    let cfg = AppSettings::load(&s.db)?;
    s.downloads.enqueue(&cfg, files, None)
}

#[derive(serde::Serialize)]
struct DlState {
    rows: Vec<hub::downloader::DownloadRow>,
    live: std::collections::HashMap<String, hub::downloader::Live>,
}

#[tauri::command]
async fn dl_list(s: S<'_>) -> AppResult<DlState> {
    Ok(DlState { rows: s.downloads.list()?, live: s.downloads.live() })
}

#[tauri::command]
async fn dl_action(s: S<'_>, id: Option<String>, action: String) -> AppResult<()> {
    let id = id.unwrap_or_default();
    match action.as_str() {
        "pause" => s.downloads.pause(&id),
        "resume" => s.downloads.resume(&id),
        "cancel" => s.downloads.cancel(&id),
        "resume_all" => s.downloads.resume_all(),
        "clear" => s.downloads.clear_finished(),
        _ => return Err(AppError::msg("Acción desconocida")),
    }
    Ok(())
}

// ── Motores y benchmarks ───────────────────────────────────────────

#[tauri::command]
async fn engines_info(app: tauri::AppHandle, s: S<'_>) -> AppResult<Vec<engine_admin::InstalledEngine>> {
    Ok(engine_admin::installed(&app, &s.engine).await)
}

#[tauri::command]
async fn engine_check_update(app: tauri::AppHandle, s: S<'_>) -> AppResult<engine_admin::UpdateInfo> {
    engine_admin::check_update(&app, &s.engine).await
}

#[tauri::command]
async fn engine_update_official(app: tauri::AppHandle, s: S<'_>) -> AppResult<String> {
    engine_admin::update_official(&app, &s.engine).await
}

#[tauri::command]
async fn engine_rebuild_ik(app: tauri::AppHandle, s: S<'_>, variant: String) -> AppResult<()> {
    engine_admin::rebuild_ik(&app, &s.engine, &variant).await
}

#[tauri::command]
async fn bench_optimize(app: tauri::AppHandle, s: S<'_>, kind: String) -> AppResult<Vec<bench::BenchResult>> {
    bench::optimize(&app, &s.db, &s.engine, &kind).await
}

#[tauri::command]
async fn bench_once(s: S<'_>) -> AppResult<(f64, f64)> {
    bench::run_once(&s.engine).await
}

// ── Modo servidor ──────────────────────────────────────────────────

#[tauri::command]
async fn server_status(s: S<'_>) -> AppResult<server::ServerStatus> {
    Ok(s.server.status().await)
}

#[tauri::command]
async fn server_start(s: S<'_>) -> AppResult<server::ServerStatus> {
    let st = s.server.start().await?;
    s.telemetry.server_active.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(st)
}

#[tauri::command]
async fn server_stop(s: S<'_>) -> AppResult<()> {
    s.server.stop().await;
    s.telemetry.server_active.store(false, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

#[tauri::command]
async fn tunnel_start(s: S<'_>, public: bool) -> AppResult<server::ServerStatus> {
    s.server.tunnel_start(public).await
}

#[tauri::command]
async fn tunnel_stop(s: S<'_>) -> AppResult<server::ServerStatus> {
    s.server.tunnel_stop().await;
    Ok(s.server.status().await)
}

#[tauri::command]
async fn server_settings_get(s: S<'_>) -> AppResult<server::ServerSettings> {
    Ok(server::ServerSettings::load(&s.db))
}

#[tauri::command]
async fn server_settings_set(app: tauri::AppHandle, s: S<'_>, settings: server::ServerSettings) -> AppResult<()> {
    use tauri_plugin_autostart::ManagerExt;
    let prev = server::ServerSettings::load(&s.db);
    if prev.start_with_windows != settings.start_with_windows {
        let al = app.autolaunch();
        let r = if settings.start_with_windows { al.enable() } else { al.disable() };
        r.map_err(|e| AppError::msg(format!("No se pudo cambiar el arranque con Windows: {e}")))?;
    }
    settings.save(&s.db)?;
    *s.server.state.settings.lock().unwrap() = settings;
    Ok(())
}

#[tauri::command]
async fn server_logs(s: S<'_>) -> AppResult<Vec<server::RequestLog>> {
    Ok(s.server.logs())
}

#[tauri::command]
async fn server_port_user(host: String, port: u16) -> AppResult<Option<String>> {
    // None = libre; si no, el programa que lo usa.
    tauri::async_runtime::spawn_blocking(move || (!server::port_free(&host, port)).then(|| server::port_owner(port).unwrap_or_else(|| "otro programa".into())))
        .await
        .map_err(|e| AppError::msg(e.to_string()))
}

#[tauri::command]
async fn api_keys_list(s: S<'_>) -> AppResult<Vec<server::auth::ApiKey>> {
    server::auth::list_keys(&s.db)
}

#[tauri::command]
async fn api_key_create(s: S<'_>, name: String, rate_per_min: u32) -> AppResult<String> {
    server::auth::create_key(&s.db, name.trim(), rate_per_min)
}

#[tauri::command]
async fn api_key_revoke(s: S<'_>, id: String) -> AppResult<()> {
    server::auth::revoke_key(&s.db, &id)
}

#[tauri::command]
async fn served_models(s: S<'_>) -> AppResult<Vec<server::model_router::ServedModel>> {
    let srv = server::ServerSettings::load(&s.db);
    Ok(s.server.state.pool.list(&srv))
}

// ── Generador de imágenes ──────────────────────────────────────────

fn image_hw(s: &S<'_>) -> (u64, u64) {
    let t = s.telemetry.snapshot();
    (t.gpus.first().map(|g| g.vram_total).unwrap_or(0), t.ram_total)
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ImageCatalog {
    gpu: String,
    vram: u64,
    engine_installed: bool,
    /// Hay un modelo listo para usarse con el generador propio.
    ready: bool,
    models: Vec<tools::image_catalog::Row>,
}

#[tauri::command]
async fn image_catalog(s: S<'_>) -> AppResult<ImageCatalog> {
    let img = AppSettings::load(&s.db)?.image;
    let (vram, ram) = image_hw(&s);
    let engine_installed = tools::image::sd_engine().is_some();
    let models = tools::image_catalog::rows(&img.image_dir, &img.image_model, vram, ram);
    Ok(ImageCatalog {
        gpu: s.telemetry.snapshot().gpus.first().map(|g| g.name.clone()).unwrap_or_default(),
        vram,
        engine_installed,
        ready: engine_installed && models.iter().any(|m| m.quants.iter().any(|q| q.active)),
        models,
    })
}

/// Descarga un modelo de imagen a su carpeta y, si falta, el motor (GitHub).
/// Sin `id`: el recomendado para la GPU de este PC.
#[tauri::command]
async fn image_install(s: S<'_>, id: Option<String>, quant: Option<String>) -> AppResult<()> {
    use tools::image_catalog::{recommended, Model};
    let cfg = AppSettings::load(&s.db)?;
    let (vram, ram) = image_hw(&s);
    let m = Model::find(id.as_deref().unwrap_or(recommended(vram, ram))).ok_or_else(|| AppError::msg("Modelo de imagen desconocido."))?;
    let quant = quant.unwrap_or_else(|| m.best(vram, ram).into());
    let wanted = m.files(&quant).ok_or_else(|| AppError::msg(format!("{} no tiene la versión {quant}.", m.name)))?;
    let dir = m.dir(&cfg.image.image_dir);
    if s.downloads.list()?.iter().any(|d| d.kind == "image" && d.status != "done" && relocate::is_inside(std::path::Path::new(&d.dest), &dir)) {
        return Err(AppError::msg(format!("{} ya se está descargando: mira la lista de descargas.", m.name)));
    }
    let http = tool_http();
    let mut files = Vec::new();
    for (repo, path) in wanted {
        let f = hub::hf_api::tree(&http, repo, None).await.map_err(AppError::msg)?.into_iter().find(|f| f.path == path).ok_or_else(|| AppError::msg(format!("No se encuentra {path} en {repo}")))?;
        files.push(hub::downloader::NewFile { repo: repo.into(), path: f.path, size: f.size, sha256: f.sha256, kind: "image".into(), dir: Some(dir.to_string_lossy().into_owned()) });
    }
    s.downloads.enqueue(&cfg, files, None)?;
    if tools::image::sd_engine().is_none() {
        engine_admin::install_sd(&s.engine).await?;
    }
    Ok(())
}

/// Carpeta actual, destino real y archivos del traslado.
fn move_items(cfg: &AppSettings, image: bool, to: &str) -> AppResult<(std::path::PathBuf, Vec<relocate::Item>)> {
    use relocate::Kind;
    if image {
        // Solo las carpetas de los modelos del catálogo: en la elegida puede haber otras cosas.
        let mut items = Vec::new();
        for m in tools::image_catalog::MODELS {
            items.extend(relocate::list(Kind::Image, &m.dir(&cfg.image.image_dir), &m.dir(to))?);
        }
        return Ok((to.into(), items));
    }
    let dest = std::path::PathBuf::from(to);
    let items = relocate::list(Kind::Models, std::path::Path::new(&cfg.download_dir), &dest)?;
    Ok((dest, items))
}

#[tauri::command]
async fn models_move_plan(s: S<'_>, image: bool, to: String) -> AppResult<relocate::Plan> {
    let cfg = AppSettings::load(&s.db)?;
    let (dest, items) = move_items(&cfg, image, &to)?;
    Ok(relocate::plan(&items, &dest))
}

/// Mueve los modelos a otra carpeta y la deja configurada. Devuelve los originales sin borrar.
#[tauri::command]
async fn models_move(app: tauri::AppHandle, s: S<'_>, image: bool, to: String) -> AppResult<Vec<String>> {
    let cfg = AppSettings::load(&s.db)?;
    let from = if image { std::path::PathBuf::from(&cfg.image.image_dir) } else { std::path::PathBuf::from(&cfg.download_dir) };
    let (dest, items) = move_items(&cfg, image, &to)?;
    if s.downloads.list()?.iter().any(|d| d.status != "done" && relocate::is_inside(std::path::Path::new(&d.dest), &from)) {
        return Err(AppError::msg("Hay descargas sin terminar en esa carpeta: termínalas o cancélalas antes de moverla."));
    }
    // Nada puede usar los archivos mientras se mueven.
    let _image = tools::image::BUSY.try_lock().map_err(|_| AppError::msg("Se está generando una imagen: espera a que termine."))?;
    let _use = s.engine.usage().try_write_owned().map_err(|_| AppError::msg("El modelo está respondiendo: espera a que termine."))?;
    let in_use = s.server.state.pool.running().iter().any(|(p, _)| relocate::is_inside(std::path::Path::new(p), &from));
    if in_use || s.engine.state().model.is_some_and(|m| relocate::is_inside(std::path::Path::new(&m), &from)) {
        return Err(AppError::msg("Hay un modelo de esa carpeta cargado: expúlsalo antes de moverla."));
    }
    let st = s.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        relocate::run(
            &items,
            &from,
            &dest,
            |p| {
                let _ = tauri::Emitter::emit(&app, "move://progress", p);
            },
            |map| {
                relocate::update_paths(&st.db, map)?;
                let mut cfg = AppSettings::load(&st.db)?;
                if image {
                    cfg.image.image_dir = to.clone();
                } else {
                    for d in cfg.model_dirs.iter_mut().filter(|d| d.eq_ignore_ascii_case(&cfg.download_dir)) {
                        *d = to.clone();
                    }
                    cfg.download_dir = to.clone();
                }
                cfg.save(&st.db)
            },
        )
    })
    .await
    .map_err(|e| AppError::msg(e.to_string()))?
}

#[tauri::command]
async fn cpu_info() -> AppResult<perf::CpuTopology> {
    Ok(perf::cpu_topology())
}

#[tauri::command]
async fn engine_stop(s: S<'_>) -> AppResult<()> {
    let _use = s.engine.usage().read_owned().await;
    s.engine.stop().await;
    Ok(())
}

// ── Modelos y ajustes ──────────────────────────────────────────────

#[tauri::command]
async fn models_scan(s: S<'_>) -> AppResult<Vec<LocalModel>> {
    let dirs = AppSettings::load(&s.db)?.scan_dirs();
    tauri::async_runtime::spawn_blocking(move || models::scan(&dirs))
        .await
        .map_err(|e| AppError::msg(e.to_string()))
}

const MASK: &str = "••••••••";

#[tauri::command]
async fn settings_get(s: S<'_>) -> AppResult<AppSettings> {
    let mut c = AppSettings::load(&s.db)?;
    // Las claves viven en el almacén de credenciales; al frontend solo llega una máscara.
    c.tools.tavily_key = secret::has("tavily_key").then(|| MASK.to_string());
    c.tools.brave_key = secret::has("brave_key").then(|| MASK.to_string());
    Ok(c)
}

/// Permite que la interfaz muestre las imágenes generadas (protocolo asset).
fn allow_images_dir(app: &tauri::AppHandle, dir: &str) {
    if !dir.is_empty() {
        let _ = std::fs::create_dir_all(dir);
        let _ = app.asset_protocol_scope().allow_directory(dir, true);
    }
}

#[tauri::command]
async fn settings_set(app: tauri::AppHandle, s: S<'_>, mut settings: AppSettings) -> AppResult<()> {
    for (name, val) in [("tavily_key", settings.tools.tavily_key.take()), ("brave_key", settings.tools.brave_key.take())] {
        if let Some(v) = val.filter(|v| v != MASK) {
            secret::set(name, v.trim()).map_err(AppError::msg)?;
        }
    }
    if !settings.download_dir.is_empty() {
        std::fs::create_dir_all(&settings.download_dir)
            .map_err(|e| AppError::msg(format!("No se pudo crear la carpeta de descargas: {e}")))?;
    }
    allow_images_dir(&app, &settings.image.output_dir);
    perf::UI_LOW_PRIORITY.store(settings.ui_low_priority, std::sync::atomic::Ordering::Relaxed);
    s.telemetry.interval_ms.store(settings.telemetry_interval_ms.clamp(250, 10_000), std::sync::atomic::Ordering::Relaxed);
    // El último modelo lo anota la carga: la copia de la ventana puede estar atrasada.
    settings.last_model = AppSettings::load(&s.db)?.last_model;
    settings.save(&s.db)
}

#[tauri::command]
async fn profile_ultron() -> AppResult<serde_json::Value> {
    Ok(serde_json::from_str(settings::ULTRON_PROFILE)?)
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct HwInfo {
    gpus: Vec<telemetry::GpuInfo>,
    ram_total: u64,
    ram_available: u64,
    physical_cores: usize,
    logical_cores: usize,
}

#[tauri::command]
async fn hw_info(s: S<'_>) -> AppResult<HwInfo> {
    let h = s.telemetry.snapshot();
    Ok(HwInfo { gpus: h.gpus, ram_total: h.ram_total, ram_available: h.ram_available, physical_cores: h.physical_cores, logical_cores: h.logical_cores })
}

// ── Conversaciones ─────────────────────────────────────────────────

#[tauri::command]
async fn conv_list(s: S<'_>) -> AppResult<Vec<Conversation>> {
    s.db.conversations()
}

#[tauri::command]
async fn conv_create(s: S<'_>, conv: Conversation) -> AppResult<()> {
    s.db.create_conversation(&conv)
}

#[tauri::command]
async fn conv_update(s: S<'_>, id: String, patch: ConversationPatch) -> AppResult<()> {
    s.db.update_conversation(&id, &patch)
}

#[tauri::command]
async fn conv_delete(s: S<'_>, id: String) -> AppResult<()> {
    s.db.delete_conversation(&id)
}

#[tauri::command]
async fn msg_list(s: S<'_>, conversation_id: String) -> AppResult<Vec<Message>> {
    s.db.messages(&conversation_id)
}

#[tauri::command]
async fn msg_upsert(s: S<'_>, msg: Message) -> AppResult<()> {
    s.db.upsert_message(&msg)
}

#[tauri::command]
async fn msg_delete_from(s: S<'_>, conversation_id: String, seq: i64) -> AppResult<()> {
    s.db.delete_messages_from(&conversation_id, seq)
}

// ── Chat ───────────────────────────────────────────────────────────

#[tauri::command]
async fn chat_stream(s: S<'_>, stream_id: String, request: ChatRequest, on_event: Channel<StreamEvent>) -> AppResult<()> {
    if s.engine.base_url().is_none() {
        return Err(AppError::msg("No hay ningún modelo cargado y listo."));
    }
    let mut cfg = AppSettings::load(&s.db)?;
    cfg.tools.tavily_key = secret::get("tavily_key");
    cfg.tools.brave_key = secret::get("brave_key");
    let ctx = Arc::new(ToolContext { http: tool_http(), settings: cfg.tools, image: cfg.image.resolved(), engine: Some(s.engine.clone()) });
    let cancel = s.streams.register(&stream_id);
    let http = s.engine.http().clone();
    // Modo rendimiento: sin suspensión y plan de alto rendimiento mientras se genera.
    let _guard = perf::PerfGuard::start(cfg.perf_mode);
    if cfg.perf_mode {
        perf::power_plan::enter();
    }
    let sink = |ev: StreamEvent| {
        let _ = on_event.send(ev);
    };
    let eng = s.engine.clone();
    let base = move || eng.base_url();
    let r = chat::run(&http, &base, request, ctx, cancel, &sink).await;
    s.streams.finish(&stream_id);
    if cfg.perf_mode {
        perf::power_plan::leave();
    }
    if let Err(e) = &r {
        sink(StreamEvent::Error { message: e.to_string() });
    }
    Ok(())
}

#[tauri::command]
async fn chat_cancel(s: S<'_>, stream_id: String) -> AppResult<()> {
    s.streams.cancel(&stream_id);
    Ok(())
}

/// Cliente HTTP para internet (con proxy del sistema, a diferencia del de llama-server).
fn tool_http() -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::limited(8))
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()
        .unwrap_or_default()
}

/// Momento de arranque del proceso (para medir el arranque en frío).
static STARTED: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// La interfaz pide la telemetría completa en el próximo tick.
#[tauri::command]
async fn telemetry_resend(s: S<'_>) -> AppResult<()> {
    s.telemetry.resend.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Errores de la interfaz → visor de logs y salida estándar (diagnóstico).
#[tauri::command]
async fn ui_log(s: S<'_>, msg: String) -> AppResult<()> {
    eprintln!("[interfaz] {msg}");
    s.engine.push_log(&format!("[interfaz] {msg}"));
    Ok(())
}

/// La interfaz avisa cuando ya es usable: devuelve los ms desde el arranque del proceso.
#[tauri::command]
async fn app_ready() -> AppResult<u64> {
    Ok(STARTED.get().map(|t| t.elapsed().as_millis() as u64).unwrap_or(0))
}

#[derive(Clone, Default)]
struct CliArgs {
    headless: bool,
    hidden: bool,
    port: Option<u16>,
    host: Option<String>,
    model: Option<String>,
    /// "private" | "public": publicar fuera de la red local con Tailscale.
    tunnel: Option<String>,
}

/// `llamadesk --headless --port 8080 --host 0.0.0.0 --model <alias>` · `--autostart` · `--minimized`
fn cli_args() -> CliArgs {
    let a: Vec<String> = std::env::args().collect();
    let val = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    CliArgs {
        headless: a.iter().any(|x| x == "--headless"),
        hidden: a.iter().any(|x| x == "--autostart" || x == "--minimized"),
        port: val("--port").and_then(|p| p.parse().ok()),
        host: val("--host"),
        model: val("--model"),
        tunnel: val("--tunnel").filter(|t| t == "private" || t == "public"),
    }
}

fn show_main(app: &tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    } else if let Some(cfg) = app.config().app.windows.first().cloned() {
        let _ = tauri::WebviewWindowBuilder::from_config(app, &cfg).and_then(|b| b.build());
    }
}

/// Icono de la bandeja: mostrar, iniciar/detener el servidor y salir.
fn build_tray(app: &tauri::App) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem};
    use tauri::tray::{MouseButton, TrayIconBuilder, TrayIconEvent};
    let show = MenuItem::with_id(app, "show", "Mostrar LlamaDesk", true, None::<&str>)?;
    let toggle = MenuItem::with_id(app, "server", "Iniciar / detener servidor", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Salir", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &toggle, &quit])?;
    let mut b = TrayIconBuilder::with_id("main").tooltip("LlamaDesk").menu(&menu).show_menu_on_left_click(false);
    if let Some(icon) = app.default_window_icon() {
        b = b.icon(icon.clone());
    }
    b.on_menu_event(|app, e| match e.id.as_ref() {
        "show" => show_main(app),
        "server" => {
            if let Some(st) = app.try_state::<Arc<AppState>>() {
                let st = st.inner().clone();
                tauri::async_runtime::spawn(async move {
                    if st.server.is_running().await {
                        st.server.stop().await;
                        st.telemetry.server_active.store(false, std::sync::atomic::Ordering::Relaxed);
                    } else if st.server.start().await.is_ok() {
                        st.telemetry.server_active.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        }
        "quit" => {
            server::SERVER_RUNNING.store(false, std::sync::atomic::Ordering::Relaxed);
            app.exit(0);
        }
        _ => {}
    })
    .on_tray_icon_event(|tray, e| {
        if let TrayIconEvent::DoubleClick { button: MouseButton::Left, .. } = e {
            show_main(tray.app_handle());
        }
    })
    .build(app)?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    STARTED.get_or_init(std::time::Instant::now);
    // Runtime con solo 2 hilos de trabajo: el resto del CPU queda para la IA.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name("llamadesk")
        .build()
        .expect("runtime tokio");
    tauri::async_runtime::set(rt.handle().clone());

    let mut builder = tauri::Builder::default();
    // Al cerrar la ventana con el servidor activo la app sigue en la bandeja: abrirla otra vez debe
    // mostrar esa misma, no arrancar una segunda que se pelee por el puerto. Las instancias
    // --headless o con otra carpeta de datos son independientes.
    if !cli_args().headless && std::env::var_os("LLAMADESK_DATA_DIR").is_none_or(|d| d.is_empty()) {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| show_main(app)));
    }
    let app = builder
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_autostart::init(tauri_plugin_autostart::MacosLauncher::LaunchAgent, Some(vec!["--autostart"])))
        .setup(|app| {
            // LLAMADESK_DATA_DIR: otra carpeta de datos (instalación portátil o pruebas).
            let data = match std::env::var_os("LLAMADESK_DATA_DIR").filter(|d| !d.is_empty()) {
                Some(d) => std::path::PathBuf::from(d),
                None => app.path().app_data_dir()?,
            };
            let db = Arc::new(Db::open(&data.join("llamadesk.db"))?);
            let downloads = hub::downloader::Downloader::new(app.handle().clone(), db.clone());
            let engine = EngineManager::new(app.handle().clone());
            if let Err(e) = loader::migrate_default_engine(&db) {
                eprintln!("No se pudo actualizar el motor predeterminado: {e}");
            }
            let cfg = AppSettings::load(&db).unwrap_or_default();
            // La carpeta de descargas debe existir (el diálogo de abrir archivo parte de ahí).
            let _ = std::fs::create_dir_all(&cfg.download_dir);
            allow_images_dir(app.handle(), &cfg.image.output_dir);
            perf::UI_LOW_PRIORITY.store(cfg.ui_low_priority, std::sync::atomic::Ordering::Relaxed);
            if cfg.ui_low_priority {
                perf::lower_ui_priority();
            }
            let telemetry = telemetry::Telemetry::new(cfg.telemetry_interval_ms);
            telemetry.spawn(app.handle().clone(), engine.clone());
            let pool = server::model_router::Pool::new(app.handle().clone(), db.clone(), telemetry.clone(), engine.clone());
            let server = server::Server::new(app.handle().clone(), db.clone(), pool);
            let state = Arc::new(AppState { db: db.clone(), downloads, engine, streams: Streams::default(), telemetry, server });
            app.manage(state.clone());
            autoctx::spawn_idle_shrink(state.engine.clone());

            // Ventana (no en modo --headless; oculta si arrancó con Windows).
            let args = cli_args();
            if !args.headless {
                if let Some(cfg) = app.config().app.windows.first().cloned() {
                    tauri::WebviewWindowBuilder::from_config(app.handle(), &cfg)?.visible(!args.hidden).build()?;
                }
            }
            build_tray(app)?;

            // Servidor automático: --headless, arranque con Windows o «iniciar al abrir».
            let srv_cfg = server::ServerSettings::load(&db);
            if args.headless || args.hidden || srv_cfg.auto_start {
                let st = state.clone();
                tauri::async_runtime::spawn(async move {
                    let mut over = server::ServerSettings::load(&st.db);
                    if let Some(p) = args.port {
                        over.port = p;
                    }
                    if let Some(h) = args.host.clone() {
                        over.host = h;
                    }
                    match st.server.start_with(Some(over.clone())).await {
                        Ok(s) => {
                            st.telemetry.server_active.store(true, std::sync::atomic::Ordering::Relaxed);
                            st.engine.push_log(&format!("Servidor iniciado en {}", s.url.unwrap_or_default()));
                            if let Some(t) = &args.tunnel {
                                let msg = match st.server.tunnel_start(t == "public").await {
                                    Ok(s) => format!("Accesible desde fuera en {}", s.tunnel_url.unwrap_or_default()),
                                    Err(e) => format!("No se pudo publicar fuera de la red local: {e}"),
                                };
                                eprintln!("{msg}");
                                st.engine.push_log(&msg);
                            }
                        }
                        Err(e) => st.engine.push_log(&format!("No se pudo iniciar el servidor: {e}")),
                    }
                    // Modelo predeterminado para que los agentes lo encuentren listo.
                    if let Some(m) = args.model.or(over.default_model.clone()) {
                        match st.server.state.pool.resolve(&over, &m) {
                            Ok(path) => {
                                let _ = st.server.state.pool.ensure(&over, &path).await;
                            }
                            Err(e) => st.engine.push_log(&e.to_string()),
                        }
                    }
                });
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            // Con el servidor activo, cerrar la ventana la manda a la bandeja.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if server::SERVER_RUNNING.load(std::sync::atomic::Ordering::Relaxed) {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            engine_state,
            engine_logs,
            engine_installed,
            engine_flags,
            engine_load,
            engine_stop,
            models_scan,
            settings_get,
            settings_set,
            profile_ultron,
            hw_info,
            model_info,
            model_estimate,
            profile_get,
            profile_set,
            model_delete,
            cpu_info,
            image_catalog,
            image_install,
            models_move_plan,
            models_move,
            engines_info,
            engine_check_update,
            engine_update_official,
            engine_rebuild_ik,
            bench_optimize,
            bench_once,
            server_status,
            server_start,
            server_stop,
            tunnel_start,
            tunnel_stop,
            server_settings_get,
            server_settings_set,
            server_logs,
            server_port_user,
            api_keys_list,
            api_key_create,
            api_key_revoke,
            served_models,
            app_ready,
            telemetry_resend,
            ui_log,
            hf_search,
            hf_repo,
            secret_set,
            secret_has,
            dl_enqueue,
            dl_list,
            dl_action,
            conv_list,
            conv_create,
            conv_update,
            conv_delete,
            msg_list,
            msg_upsert,
            msg_delete_from,
            chat_stream,
            chat_cancel,
        ])
        .build(tauri::generate_context!())
        .expect("error al iniciar LlamaDesk");

    app.run(move |handle, event| {
        if let tauri::RunEvent::Exit = event {
            // Cerrar llama-server con la app para no dejar procesos huérfanos.
            if let Some(st) = handle.try_state::<Arc<AppState>>() {
                let engine = st.engine.clone();
                let srv = st.server.clone();
                rt.block_on(async move {
                    srv.stop().await;
                    engine.stop().await;
                });
            }
        }
    });
}
