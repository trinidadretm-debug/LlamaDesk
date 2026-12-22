//! API compatible con OpenAI: /v1/models, /v1/chat/completions, /v1/completions, /v1/embeddings.
//! Sin herramientas del servidor, las peticiones se reenvían tal cual a llama-server (streaming
//! incluido, con `tools`, `response_format`, imágenes…).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde_json::{json, Value};

use super::auth::{error_json, Caller};
use super::gateway::{self, collect, engine_for, start_chat, use_server_tools, Ev, Ticket};
use super::gateway::LooseJson;
use super::GwState;

pub async fn models(State(st): State<Arc<GwState>>) -> Json<Value> {
    let s = st.settings();
    let data: Vec<Value> = st
        .pool
        .list(&s)
        .into_iter()
        .map(|m| json!({ "id": m.id, "object": "model", "created": gateway::unix(), "owned_by": "llamadesk", "meta": { "loaded": m.loaded, "vision": m.vision, "size": m.size } }))
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

/// Reenvía la petición a llama-server y devuelve la respuesta en streaming, anotando el uso.
async fn proxy(st: &Arc<GwState>, caller: &Caller, path: &str, mut body: Value) -> Response {
    let ticket = Ticket::acquire(st, caller, path).await;
    let model = body["model"].as_str().unwrap_or("").to_string();
    let (engine, _, alias) = match engine_for(st, &model).await {
        Ok(x) => x,
        Err(e) => {
            ticket.set_status(404);
            return error_json(StatusCode::NOT_FOUND, &e.to_string());
        }
    };
    ticket.set_model(&alias);
    body["model"] = json!(alias);
    // El puerto puede cambiar si el modelo se recarga con más contexto.
    let in_use = crate::autoctx::prepare(&engine, &body).await;
    let Some(base) = engine.base_url() else {
        ticket.set_status(503);
        return error_json(StatusCode::SERVICE_UNAVAILABLE, "El modelo no está listo.");
    };
    let streaming = body["stream"].as_bool().unwrap_or(false);
    if streaming && path.ends_with("chat/completions") {
        body["stream_options"] = json!({ "include_usage": true });
    }
    let resp = match engine.http().post(format!("{base}{path}")).json(&body).timeout(Duration::from_secs(3600)).send().await {
        Ok(r) => r,
        Err(e) => {
            ticket.set_status(502);
            return error_json(StatusCode::BAD_GATEWAY, &format!("llama-server no respondió: {e}"));
        }
    };
    let status = resp.status().as_u16();
    ticket.set_status(status);
    let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("application/json").to_string();
    // Se observa el final del flujo para registrar tokens sin alterar la respuesta.
    let tail = Arc::new(Mutex::new(Vec::<u8>::new()));
    let tail2 = tail.clone();
    let log = ticket.log.clone();
    let stream = resp.bytes_stream().map(move |chunk| {
        if let Ok(b) = &chunk {
            let mut t = tail2.lock().unwrap();
            t.extend_from_slice(b);
            let len = t.len();
            if len > 16 * 1024 {
                t.drain(..len - 16 * 1024);
            }
        }
        chunk
    });
    struct Finish {
        tail: Arc<Mutex<Vec<u8>>>,
        log: Arc<Mutex<super::RequestLog>>,
        _ticket: Ticket,
        _in_use: crate::autoctx::InUse,
    }
    impl Drop for Finish {
        fn drop(&mut self) {
            let t = String::from_utf8_lossy(&self.tail.lock().unwrap()).into_owned();
            let mut l = self.log.lock().unwrap();
            for part in t.rsplit("data:").map(str::trim) {
                if let Ok(v) = serde_json::from_str::<Value>(part.strip_suffix("[DONE]").unwrap_or(part).trim()).or_else(|_| serde_json::from_str::<Value>(&t)) {
                    if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                        l.tokens_in = u["prompt_tokens"].as_u64().unwrap_or(0);
                        l.tokens_out = u["completion_tokens"].as_u64().unwrap_or(0);
                    }
                    if let Some(tm) = v.get("timings") {
                        l.tps = tm["predicted_per_second"].as_f64();
                    }
                    if l.tokens_out > 0 {
                        break;
                    }
                }
            }
        }
    }
    let finish = Finish { tail, log, _ticket: ticket, _in_use: in_use };
    let stream = stream.map(move |c| {
        let _keep = &finish;
        c
    });
    Response::builder().status(status).header("content-type", ctype).header("cache-control", "no-cache").body(Body::from_stream(stream)).unwrap()
}

pub async fn chat_completions(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    if !use_server_tools(&st, &body) {
        return proxy(&st, &caller, "/v1/chat/completions", body).await;
    }
    // Con las herramientas de LlamaDesk ejecutadas en el servidor.
    let ticket = Ticket::acquire(&st, &caller, "/v1/chat/completions").await;
    let model = body["model"].as_str().unwrap_or("").to_string();
    let (engine, _base, alias) = match engine_for(&st, &model).await {
        Ok(x) => x,
        Err(e) => {
            ticket.set_status(404);
            return error_json(StatusCode::NOT_FOUND, &e.to_string());
        }
    };
    ticket.set_model(&alias);
    let streaming = body["stream"].as_bool().unwrap_or(false);
    let rx = start_chat(&st, engine, body, true);
    let cid = gateway::id("chatcmpl-");
    let created = gateway::unix();
    if !streaming {
        return match collect(rx).await {
            Ok(c) => {
                ticket.tokens(c.prompt, c.completion, c.tps);
                let mut msg = json!({ "role": "assistant", "content": c.text });
                if !c.reasoning.is_empty() {
                    msg["reasoning_content"] = json!(c.reasoning);
                }
                Json(json!({
                    "id": cid, "object": "chat.completion", "created": created, "model": alias,
                    "choices": [{ "index": 0, "message": msg, "finish_reason": c.finish }],
                    "usage": { "prompt_tokens": c.prompt, "completion_tokens": c.completion, "total_tokens": c.prompt + c.completion }
                }))
                .into_response()
            }
            Err(e) => {
                ticket.set_status(500);
                error_json(StatusCode::INTERNAL_SERVER_ERROR, &e)
            }
        };
    }
    let chunk = move |delta: Value, finish: Option<&str>| {
        format!("data: {}\n\n", json!({ "id": cid, "object": "chat.completion.chunk", "created": created, "model": alias, "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }] }))
    };
    let stream = async_stream(rx, ticket, move |ev, t| match ev {
        Ev::Text(s) => Some(chunk(json!({ "content": s }), None)),
        Ev::Reasoning(s) => Some(chunk(json!({ "reasoning_content": s }), None)),
        Ev::Done { finish, prompt, completion, tps } => {
            t.tokens(prompt, completion, tps);
            Some(format!("{}data: [DONE]\n\n", chunk(json!({}), Some(&finish))))
        }
        Ev::Error(e) => Some(format!("data: {}\n\ndata: [DONE]\n\n", json!({ "error": { "message": e } }))),
        Ev::ToolDelta { .. } => None,
    });
    Response::builder().header("content-type", "text/event-stream").header("cache-control", "no-cache").body(Body::from_stream(stream)).unwrap()
}

/// Convierte el flujo de eventos en texto para el cliente (SSE o NDJSON). El ticket vive
/// hasta que termina el flujo, y entonces se registra la petición.
pub fn async_stream<F>(rx: tokio::sync::mpsc::Receiver<Ev>, ticket: Ticket, fmt: F) -> impl futures_util::Stream<Item = Result<String, std::io::Error>> + Send + 'static
where
    F: FnMut(Ev, &Ticket) -> Option<String> + Send + 'static,
{
    futures_util::stream::unfold((rx, ticket, fmt), |(mut rx, ticket, mut fmt)| async move {
        loop {
            match rx.recv().await {
                Some(ev) => {
                    if let Some(s) = fmt(ev, &ticket) {
                        return Some((Ok(s), (rx, ticket, fmt)));
                    }
                }
                None => return None,
            }
        }
    })
}

pub async fn completions(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    proxy(&st, &caller, "/v1/completions", body).await
}

pub async fn embeddings(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    proxy(&st, &caller, "/v1/embeddings", body).await
}
