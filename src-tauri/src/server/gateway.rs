//! Rutas del gateway y piezas comunes:
//! - un flujo de eventos de chat unificado (`Ev`) que sale de llama-server directamente o del
//!   bucle de herramientas de LlamaDesk, y que cada API traduce a su formato;
//! - `Ticket`: permisos de concurrencia + registro de la petición al terminar.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{HeaderValue, Method};
use axum::routing::{get, post};
use axum::Router;
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use super::auth::Caller;
use super::{GwState, RequestLog};
use crate::chat::{self, ChatRequest, StreamEvent};
use crate::engine::sidecar::EngineManager;
use crate::error::{AppError, AppResult};
use crate::settings::AppSettings;
use crate::tools::ToolContext;

pub fn router(st: Arc<GwState>) -> Router {
    let s = st.settings();
    let cors = if s.cors_origins.iter().any(|o| o == "*") {
        CorsLayer::new().allow_origin(Any).allow_methods(Any).allow_headers(Any)
    } else {
        let origins: Vec<HeaderValue> = s.cors_origins.iter().filter_map(|o| o.parse().ok()).collect();
        CorsLayer::new().allow_origin(AllowOrigin::list(origins)).allow_methods([Method::GET, Method::POST, Method::OPTIONS]).allow_headers(Any)
    };
    Router::new()
        .route("/", get(|| async { "Ollama is running (LlamaDesk)" }))
        .route("/health", get(|| async { axum::Json(json!({ "status": "ok" })) }))
        // OpenAI
        .route("/v1/models", get(super::openai_api::models))
        .route("/v1/chat/completions", post(super::openai_api::chat_completions))
        .route("/v1/completions", post(super::openai_api::completions))
        .route("/v1/embeddings", post(super::openai_api::embeddings))
        // Ollama
        .route("/api/version", get(super::ollama_api::version))
        .route("/api/tags", get(super::ollama_api::tags))
        .route("/api/ps", get(super::ollama_api::ps))
        .route("/api/show", post(super::ollama_api::show))
        .route("/api/chat", post(super::ollama_api::chat))
        .route("/api/generate", post(super::ollama_api::generate))
        .route("/api/embeddings", post(super::ollama_api::embeddings))
        .route("/api/embed", post(super::ollama_api::embed))
        // Anthropic Messages
        .route("/v1/messages", post(super::anthropic_api::messages))
        .route("/v1/messages/count_tokens", post(super::anthropic_api::count_tokens))
        // MCP (herramientas de LlamaDesk para agentes)
        .route("/mcp", post(super::mcp::handle).get(super::mcp::get_not_allowed))
        .layer(axum::middleware::from_fn_with_state(st.clone(), super::auth::middleware))
        // Imágenes en base64: el límite por defecto (2 MB) rechazaba fotos normales.
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(cors)
        .with_state(st)
}

/// Permisos de concurrencia y datos del registro; al soltarse (fin de la respuesta o del
/// streaming) se registra la petición.
pub struct Ticket {
    st: Arc<GwState>,
    _permits: (OwnedSemaphorePermit, OwnedSemaphorePermit),
    pub log: Arc<Mutex<RequestLog>>,
    started: Instant,
}

impl Ticket {
    pub async fn acquire(st: &Arc<GwState>, caller: &Caller, endpoint: &str) -> Ticket {
        let client = st.client_sem(&caller.client);
        // Cola: esperar turno (global y por cliente).
        let p1 = client.acquire_owned().await.expect("semáforo");
        let p2 = st.global.clone().acquire_owned().await.expect("semáforo");
        st.active.fetch_add(1, Ordering::Relaxed);
        Ticket {
            st: st.clone(),
            _permits: (p1, p2),
            log: Arc::new(Mutex::new(RequestLog {
                ts: crate::db::now(),
                client: caller.client.clone(),
                key_name: caller.key_name.clone(),
                endpoint: endpoint.into(),
                status: 200,
                ..Default::default()
            })),
            started: Instant::now(),
        }
    }
    pub fn set_model(&self, m: &str) {
        self.log.lock().unwrap().model = m.into();
    }
    pub fn set_status(&self, s: u16) {
        self.log.lock().unwrap().status = s;
    }
    pub fn tokens(&self, input: u64, output: u64, tps: Option<f64>) {
        let mut l = self.log.lock().unwrap();
        l.tokens_in = input;
        l.tokens_out = output;
        l.tps = tps;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.st.active.fetch_sub(1, Ordering::Relaxed);
        let mut l = self.log.lock().unwrap().clone();
        l.latency_ms = self.started.elapsed().as_millis() as u64;
        self.st.push_log(l);
    }
}

/// Resuelve el modelo y devuelve el motor listo (cargándolo si hace falta).
pub async fn engine_for(st: &Arc<GwState>, requested: &str) -> AppResult<(Arc<EngineManager>, String, String)> {
    let s = st.settings();
    let path = st.pool.resolve(&s, requested)?;
    let engine = st.pool.ensure(&s, &path).await?;
    let base = engine.base_url().ok_or_else(|| AppError::msg("El modelo no está listo."))?;
    let alias = engine.state().alias.unwrap_or_else(|| requested.to_string());
    Ok((engine, base, alias))
}

/// Eventos de chat comunes a todas las APIs.
#[derive(Debug, Clone)]
pub enum Ev {
    Text(String),
    Reasoning(String),
    ToolDelta { index: usize, id: Option<String>, name: Option<String>, args: String },
    Done { finish: String, prompt: u64, completion: u64, tps: Option<f64> },
    Error(String),
}

/// ¿Usar las herramientas de LlamaDesk en el servidor para esta petición?
pub fn use_server_tools(st: &GwState, body: &Value) -> bool {
    let has_client_tools = body.get("tools").and_then(Value::as_array).is_some_and(|a| !a.is_empty());
    st.settings().server_tools && !has_client_tools
}

/// Lanza la conversación (cuerpo en formato OpenAI) y devuelve el flujo de eventos.
pub fn start_chat(st: &Arc<GwState>, engine: Arc<EngineManager>, body: Value, server_tools: bool) -> mpsc::Receiver<Ev> {
    let (tx, rx) = mpsc::channel::<Ev>(256);
    let http = engine.http().clone();
    if server_tools {
        let db = st.db.clone();
        tauri::async_runtime::spawn(async move {
            let mut cfg = AppSettings::load(&db).unwrap_or_default();
            cfg.tools.tavily_key = crate::secret::get("tavily_key");
            cfg.tools.brave_key = crate::secret::get("brave_key");
            let ctx = Arc::new(ToolContext { http: reqwest::Client::new(), settings: cfg.tools, image: cfg.image.resolved(), engine: Some(engine.clone()) });
            let messages = body.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut sampling = body.clone();
            if let Some(o) = sampling.as_object_mut() {
                for k in ["messages", "stream", "stream_options", "tools", "tool_choice", "model"] {
                    o.remove(k);
                }
            }
            let (_ctx_tx, cancel) = tokio::sync::watch::channel(false);
            let tx2 = tx.clone();
            let sink = move |ev: StreamEvent| {
                let e = match ev {
                    StreamEvent::Delta { content, reasoning } => {
                        if !reasoning.is_empty() {
                            let _ = tx2.try_send(Ev::Reasoning(reasoning));
                        }
                        if content.is_empty() {
                            return;
                        }
                        Ev::Text(content)
                    }
                    StreamEvent::Done { finish_reason, timings, prompt_tokens, completion_tokens, .. } => Ev::Done {
                        finish: finish_reason,
                        prompt: prompt_tokens.or_else(|| timings.as_ref().and_then(|t| t["prompt_n"].as_u64())).unwrap_or(0),
                        completion: completion_tokens.or_else(|| timings.as_ref().and_then(|t| t["predicted_n"].as_u64())).unwrap_or(0),
                        tps: timings.as_ref().and_then(|t| t["predicted_per_second"].as_f64()),
                    },
                    StreamEvent::Error { message } => Ev::Error(message),
                    _ => return,
                };
                let _ = tx2.try_send(e);
            };
            let eng = engine.clone();
            let base = move || eng.base_url();
            let req = ChatRequest { messages, sampling, use_tools: true };
            if let Err(e) = chat::run(&http, &base, req, ctx, cancel, &sink).await {
                let _ = tx.send(Ev::Error(e.to_string())).await;
            }
        });
        return rx;
    }

    // Directo a llama-server (las herramientas, si las hay, son del cliente).
    tauri::async_runtime::spawn(async move {
        let _use = crate::autoctx::prepare(&engine, &body).await;
        let Some(base) = engine.base_url() else {
            let _ = tx.send(Ev::Error("El modelo no está listo.".into())).await;
            return;
        };
        let mut body = body;
        body["stream"] = json!(true);
        body["stream_options"] = json!({ "include_usage": true });
        let resp = match http.post(format!("{base}/v1/chat/completions")).json(&body).timeout(Duration::from_secs(3600)).send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Ev::Error(e.to_string())).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let t = resp.text().await.unwrap_or_default();
            let msg = serde_json::from_str::<Value>(&t).ok().and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(String::from)).unwrap_or(t);
            let _ = tx.send(Ev::Error(msg)).await;
            return;
        }
        let mut stream = resp.bytes_stream();
        let mut buf = Vec::<u8>::new();
        let (mut finish, mut prompt, mut completion, mut tps) = ("stop".to_string(), 0u64, 0u64, None);
        'outer: while let Some(chunk) = stream.next().await {
            let Ok(chunk) = chunk else { break };
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'outer;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                    prompt = u["prompt_tokens"].as_u64().unwrap_or(prompt);
                    completion = u["completion_tokens"].as_u64().unwrap_or(completion);
                }
                if let Some(t) = v.get("timings") {
                    tps = t["predicted_per_second"].as_f64().or(tps);
                }
                let Some(c) = v.pointer("/choices/0") else { continue };
                if let Some(f) = c["finish_reason"].as_str() {
                    finish = f.to_string();
                }
                let d = &c["delta"];
                if let Some(r) = d["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
                    let _ = tx.send(Ev::Reasoning(r.into())).await;
                }
                if let Some(t) = d["content"].as_str().filter(|s| !s.is_empty()) {
                    let _ = tx.send(Ev::Text(t.into())).await;
                }
                for tc in d["tool_calls"].as_array().into_iter().flatten() {
                    let _ = tx
                        .send(Ev::ToolDelta {
                            index: tc["index"].as_u64().unwrap_or(0) as usize,
                            id: tc["id"].as_str().map(String::from),
                            name: tc.pointer("/function/name").and_then(Value::as_str).map(String::from),
                            args: tc.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("").to_string(),
                        })
                        .await;
                }
            }
        }
        let _ = tx.send(Ev::Done { finish, prompt, completion, tps }).await;
    });
    rx
}

/// Recoge todo el flujo (para respuestas sin streaming).
pub struct Collected {
    pub text: String,
    pub reasoning: String,
    pub tools: Vec<(String, String, String)>,
    pub finish: String,
    pub prompt: u64,
    pub completion: u64,
    pub tps: Option<f64>,
}

pub async fn collect(mut rx: mpsc::Receiver<Ev>) -> Result<Collected, String> {
    let mut c = Collected { text: String::new(), reasoning: String::new(), tools: vec![], finish: "stop".into(), prompt: 0, completion: 0, tps: None };
    while let Some(ev) = rx.recv().await {
        match ev {
            Ev::Text(t) => c.text.push_str(&t),
            Ev::Reasoning(r) => c.reasoning.push_str(&r),
            Ev::ToolDelta { index, id, name, args } => {
                while c.tools.len() <= index {
                    c.tools.push((String::new(), String::new(), String::new()));
                }
                let t = &mut c.tools[index];
                if let Some(i) = id {
                    t.0 = i;
                }
                if let Some(n) = name {
                    t.1.push_str(&n);
                }
                t.2.push_str(&args);
            }
            Ev::Done { finish, prompt, completion, tps } => {
                c.finish = finish;
                c.prompt = prompt;
                c.completion = completion;
                c.tps = tps;
            }
            Ev::Error(e) => return Err(e),
        }
    }
    for (i, t) in c.tools.iter_mut().enumerate() {
        if t.0.is_empty() {
            t.0 = format!("call_{i}");
        }
    }
    Ok(c)
}

/// JSON del cuerpo sin exigir `Content-Type: application/json` (Ollama y muchos clientes no lo envían).
pub struct LooseJson(pub Value);

impl<S: Send + Sync> axum::extract::FromRequest<S> for LooseJson {
    type Rejection = axum::response::Response;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, Self::Rejection> {
        let bytes = axum::body::Bytes::from_request(req, state).await.map_err(axum::response::IntoResponse::into_response)?;
        if bytes.is_empty() {
            return Ok(LooseJson(Value::Object(Default::default())));
        }
        serde_json::from_slice(&bytes)
            .map(LooseJson)
            .map_err(|e| super::auth::error_json(axum::http::StatusCode::BAD_REQUEST, &format!("JSON inválido: {e}")))
    }
}

pub fn id(prefix: &str) -> String {
    format!("{prefix}{:x}", crate::db::now())
}

pub fn unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
