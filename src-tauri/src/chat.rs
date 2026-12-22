//! Bucle de chat compartido (app y, en la fase 7, gateway del modo servidor):
//! streaming SSE desde llama-server, agrupado de tokens (~40 ms), llamadas a herramientas
//! y reintento con sus resultados hasta obtener la respuesta final.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::watch;

use crate::error::{AppError, AppResult};
use crate::tools::{self, ToolContext};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatRequest {
    /// Mensajes en formato OpenAI (`role`, `content` texto o partes con `image_url`).
    pub messages: Vec<Value>,
    /// Muestreo: temperature, top_p, top_k, min_p, repeat_penalty, seed, max_tokens, stop…
    #[serde(default)]
    pub sampling: Value,
    /// Usar las herramientas configuradas.
    #[serde(default = "yes")]
    pub use_tools: bool,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum StreamEvent {
    #[serde(rename_all = "camelCase")]
    Delta { content: String, reasoning: String },
    #[serde(rename_all = "camelCase")]
    ToolCall { id: String, name: String, arguments: String },
    #[serde(rename_all = "camelCase")]
    ToolResult { id: String, name: String, ok: bool, preview: String, image: Option<String> },
    #[serde(rename_all = "camelCase")]
    Done {
        finish_reason: String,
        timings: Option<Value>,
        ttft_ms: Option<u64>,
        total_ms: u64,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        cancelled: bool,
    },
    #[serde(rename_all = "camelCase")]
    Error { message: String },
}

/// Cancelaciones activas por id de stream.
#[derive(Default)]
pub struct Streams(Mutex<HashMap<String, watch::Sender<bool>>>);

impl Streams {
    pub fn register(&self, id: &str) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        self.0.lock().unwrap().insert(id.to_string(), tx);
        rx
    }
    pub fn cancel(&self, id: &str) {
        if let Some(tx) = self.0.lock().unwrap().remove(id) {
            let _ = tx.send(true);
        }
    }
    pub fn finish(&self, id: &str) {
        self.0.lock().unwrap().remove(id);
    }
}

#[derive(Default, Debug, Clone)]
struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

/// Ejecuta la conversación completa, emitiendo eventos por `sink`.
pub async fn run(
    http: &reqwest::Client,
    base_url: &(dyn Fn() -> Option<String> + Send + Sync),
    req: ChatRequest,
    tool_ctx: Arc<ToolContext>,
    mut cancel: watch::Receiver<bool>,
    sink: impl Fn(StreamEvent) + Send + Sync,
) -> AppResult<()> {
    let started = Instant::now();
    let mut ttft: Option<u64> = None;
    let mut messages = req.messages.clone();
    let defs = if req.use_tools { tools::definitions(&tool_ctx.settings, &tool_ctx.image) } else { vec![] };
    let max_rounds = tool_ctx.settings.max_rounds.max(1);

    if !defs.is_empty() {
        if let Some(hint) = tools::system_hint(&tool_ctx.settings, &tool_ctx.image) {
            match messages.first_mut() {
                Some(m) if m["role"] == "system" => {
                    let prev = m["content"].as_str().unwrap_or("").to_string();
                    m["content"] = Value::String(if prev.is_empty() { hint } else { format!("{prev}\n\n{hint}") });
                }
                _ => messages.insert(0, json!({ "role": "system", "content": hint })),
            }
        }
    }

    for round in 0..=max_rounds {
        let mut body = json!({
            "messages": messages,
            "stream": true,
            "stream_options": { "include_usage": true },
            "timings_per_token": false,
            "cache_prompt": true,
        });
        if let Some(obj) = req.sampling.as_object() {
            for (k, v) in obj {
                if !v.is_null() {
                    body[k] = v.clone();
                }
            }
        }
        // En la última ronda no se ofrecen herramientas: obliga a responder.
        if !defs.is_empty() && round < max_rounds {
            body["tools"] = Value::Array(defs.clone());
        }

        // Asegura que quepa (puede recargar el modelo con más contexto) y evita recargas hasta acabar la ronda.
        let in_use = match &tool_ctx.engine {
            Some(e) => tokio::select! {
                g = crate::autoctx::prepare(e, &body) => Some(g),
                _ = cancel.changed() => {
                    sink(StreamEvent::Done {
                        finish_reason: "cancelled".into(),
                        timings: None,
                        ttft_ms: ttft,
                        total_ms: started.elapsed().as_millis() as u64,
                        prompt_tokens: None,
                        completion_tokens: None,
                        cancelled: true,
                    });
                    return Ok(());
                }
            },
            None => None,
        };

        // La URL puede cambiar entre rondas (p. ej. el modelo se recargó tras generar una imagen).
        let base = base_url().ok_or_else(|| AppError::msg("El modelo de texto no está cargado."))?;
        let resp = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&body)
            .timeout(Duration::from_secs(60 * 60))
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let msg = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(String::from))
                .unwrap_or(text);
            return Err(AppError::msg(friendly_error(status.as_u16(), &msg)));
        }

        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        let mut pend_c = String::new();
        let mut pend_r = String::new();
        let mut last_flush = Instant::now();
        let mut full_content = String::new();
        let mut calls: Vec<PendingCall> = Vec::new();
        let mut finish = String::from("stop");
        let mut timings: Option<Value> = None;
        let mut usage: Option<Value> = None;
        let mut cancelled = false;

        let flush = |c: &mut String, r: &mut String| {
            if !c.is_empty() || !r.is_empty() {
                sink(StreamEvent::Delta { content: std::mem::take(c), reasoning: std::mem::take(r) });
            }
        };

        'read: loop {
            let chunk = tokio::select! {
                c = stream.next() => c,
                _ = cancel.changed() => { cancelled = true; break 'read; }
            };
            let Some(chunk) = chunk else { break };
            buf.extend_from_slice(&chunk?);
            while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let line = line.trim();
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'read;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(e) = v.get("error") {
                    flush(&mut pend_c, &mut pend_r);
                    return Err(AppError::msg(e["message"].as_str().unwrap_or("error del motor").to_string()));
                }
                if let Some(t) = v.get("timings") {
                    timings = Some(t.clone());
                }
                if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
                    usage = Some(u.clone());
                }
                let Some(choice) = v.pointer("/choices/0") else { continue };
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    finish = fr.to_string();
                }
                let delta = &choice["delta"];
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    if !c.is_empty() {
                        ttft.get_or_insert(started.elapsed().as_millis() as u64);
                        pend_c.push_str(c);
                        full_content.push_str(c);
                    }
                }
                if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                    if !r.is_empty() {
                        ttft.get_or_insert(started.elapsed().as_millis() as u64);
                        pend_r.push_str(r);
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(calls.len() as u64) as usize;
                        while calls.len() <= idx {
                            calls.push(PendingCall::default());
                        }
                        let c = &mut calls[idx];
                        if let Some(id) = tc.get("id").and_then(Value::as_str) {
                            c.id = id.to_string();
                        }
                        if let Some(n) = tc.pointer("/function/name").and_then(Value::as_str) {
                            c.name.push_str(n);
                        }
                        if let Some(a) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                            c.arguments.push_str(a);
                        }
                    }
                }
                if last_flush.elapsed() >= Duration::from_millis(40) {
                    flush(&mut pend_c, &mut pend_r);
                    last_flush = Instant::now();
                }
            }
        }
        flush(&mut pend_c, &mut pend_r);

        let calls: Vec<PendingCall> = calls.into_iter().filter(|c| !c.name.is_empty()).collect();
        if cancelled || calls.is_empty() || defs.is_empty() {
            sink(StreamEvent::Done {
                finish_reason: if cancelled { "cancelled".into() } else { finish },
                timings,
                ttft_ms: ttft,
                total_ms: started.elapsed().as_millis() as u64,
                prompt_tokens: usage.as_ref().and_then(|u| u["prompt_tokens"].as_u64()),
                completion_tokens: usage.as_ref().and_then(|u| u["completion_tokens"].as_u64()),
                cancelled,
            });
            return Ok(());
        }

        drop(in_use);
        // El modelo pidió herramientas: ejecutarlas y volver a preguntar con los resultados.
        let tool_calls: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let id = if c.id.is_empty() { format!("call_{round}_{i}") } else { c.id.clone() };
                json!({ "id": id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } })
            })
            .collect();
        messages.push(json!({ "role": "assistant", "content": full_content, "tool_calls": tool_calls }));
        for tc in &tool_calls {
            let id = tc["id"].as_str().unwrap_or("").to_string();
            let name = tc.pointer("/function/name").and_then(Value::as_str).unwrap_or("").to_string();
            let raw = tc.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}");
            sink(StreamEvent::ToolCall { id: id.clone(), name: name.clone(), arguments: raw.to_string() });
            let args: Value = serde_json::from_str(raw).unwrap_or_else(|_| json!({}));
            let out = tokio::select! {
                r = tools::execute(&tool_ctx, &name, &args) => r,
                _ = cancel.changed() => tools::ToolOutput { ok: false, text: "Cancelado".to_string(), image: None },
            };
            let (ok, result) = (out.ok, out.text);
            let preview: String = result.chars().take(600).collect();
            sink(StreamEvent::ToolResult { id: id.clone(), name: name.clone(), ok, preview, image: out.image });
            messages.push(json!({ "role": "tool", "tool_call_id": id, "name": name, "content": result }));
            if *cancel.borrow() {
                sink(StreamEvent::Done {
                    finish_reason: "cancelled".into(),
                    timings: None,
                    ttft_ms: ttft,
                    total_ms: started.elapsed().as_millis() as u64,
                    prompt_tokens: None,
                    completion_tokens: None,
                    cancelled: true,
                });
                return Ok(());
            }
        }
    }
    Ok(())
}

fn friendly_error(status: u16, msg: &str) -> String {
    let l = msg.to_ascii_lowercase();
    if l.contains("context") && (l.contains("exceed") || l.contains("too long") || l.contains("larger")) {
        return "La conversación supera el contexto del modelo: abre un chat nuevo, recorta mensajes o carga el modelo con más contexto.".into();
    }
    if l.contains("tools") || l.contains("tool_choice") {
        return format!("El modelo o su plantilla no admite herramientas ({msg}). Desactívalas para este chat.");
    }
    if l.contains("image") || l.contains("multimodal") {
        return "El modelo cargado no admite imágenes (falta el proyector de visión mmproj).".into();
    }
    format!("El motor respondió {status}: {msg}")
}
