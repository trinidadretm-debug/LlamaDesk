//! API compatible con Anthropic Messages (`POST /v1/messages`), traducida a llama-server.
//! Soporta system, imágenes, herramientas (tool_use / tool_result), razonamiento y streaming.

use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use super::auth::{error_json, Caller};
use super::gateway::{collect, engine_for, start_chat, use_server_tools, Ev, Ticket};
use super::openai_api::async_stream;
use super::gateway::LooseJson;
use super::GwState;

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

/// Petición Anthropic → cuerpo OpenAI para llama-server.
pub fn to_openai(body: &Value, model: &str) -> Value {
    let mut msgs: Vec<Value> = Vec::new();
    let sys = text_of(&body["system"]);
    if !sys.is_empty() {
        msgs.push(json!({ "role": "system", "content": sys }));
    }
    for m in body["messages"].as_array().into_iter().flatten() {
        let role = m["role"].as_str().unwrap_or("user");
        let blocks: Vec<Value> = match &m["content"] {
            Value::String(s) => vec![json!({ "type": "text", "text": s })],
            Value::Array(a) => a.clone(),
            _ => vec![],
        };
        if role == "assistant" {
            let text: String = blocks.iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect::<Vec<_>>().join("");
            let calls: Vec<Value> = blocks
                .iter()
                .filter(|b| b["type"] == "tool_use")
                .map(|b| json!({ "id": b["id"], "type": "function", "function": { "name": b["name"], "arguments": b["input"].to_string() } }))
                .collect();
            let mut msg = json!({ "role": "assistant", "content": text });
            if !calls.is_empty() {
                msg["tool_calls"] = json!(calls);
            }
            msgs.push(msg);
            continue;
        }
        // Usuario: los tool_result van como mensajes "tool"; el resto como partes.
        let mut parts: Vec<Value> = Vec::new();
        for b in &blocks {
            match b["type"].as_str() {
                Some("tool_result") => msgs.push(json!({ "role": "tool", "tool_call_id": b["tool_use_id"], "content": text_of(&b["content"]) })),
                Some("text") => parts.push(json!({ "type": "text", "text": b["text"] })),
                Some("image") => {
                    let src = &b["source"];
                    let url = if src["type"] == "base64" {
                        format!("data:{};base64,{}", src["media_type"].as_str().unwrap_or("image/png"), src["data"].as_str().unwrap_or(""))
                    } else {
                        src["url"].as_str().unwrap_or("").to_string()
                    };
                    parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
                }
                _ => {}
            }
        }
        if !parts.is_empty() {
            let only_text = parts.iter().all(|p| p["type"] == "text");
            let content = if only_text { json!(parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n")) } else { json!(parts) };
            msgs.push(json!({ "role": "user", "content": content }));
        }
    }
    let mut out = json!({ "model": model, "messages": msgs });
    for (from, to) in [("max_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("stop_sequences", "stop")] {
        if let Some(v) = body.get(from) {
            out[to] = v.clone();
        }
    }
    if let Some(tools) = body["tools"].as_array().filter(|a| !a.is_empty()) {
        out["tools"] = json!(tools
            .iter()
            .filter(|t| t.get("input_schema").is_some())
            .map(|t| json!({ "type": "function", "function": { "name": t["name"], "description": t["description"], "parameters": t["input_schema"] } }))
            .collect::<Vec<_>>());
        match body["tool_choice"]["type"].as_str() {
            Some("any") => out["tool_choice"] = json!("required"),
            Some("none") => out["tool_choice"] = json!("none"),
            Some("tool") => out["tool_choice"] = json!({ "type": "function", "function": { "name": body["tool_choice"]["name"] } }),
            _ => {}
        }
    }
    out
}

fn stop_reason(finish: &str, has_tools: bool) -> &'static str {
    if has_tools {
        return "tool_use";
    }
    match finish {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

pub async fn count_tokens(LooseJson(body): LooseJson) -> Json<Value> {
    // Aproximación: ~4 caracteres por token.
    let chars = body.to_string().chars().count() as u64;
    Json(json!({ "input_tokens": chars / 4 }))
}

pub async fn messages(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    let ticket = Ticket::acquire(&st, &caller, "/v1/messages").await;
    let model = body["model"].as_str().unwrap_or("").to_string();
    let (engine, _base, alias) = match engine_for(&st, &model).await {
        Ok(x) => x,
        Err(e) => {
            ticket.set_status(404);
            return error_json(StatusCode::NOT_FOUND, &e.to_string());
        }
    };
    ticket.set_model(&alias);
    let oa = to_openai(&body, &alias);
    let server_tools = use_server_tools(&st, &oa);
    let rx = start_chat(&st, engine, oa, server_tools);
    let msg_id = super::gateway::id("msg_");

    if !body["stream"].as_bool().unwrap_or(false) {
        return match collect(rx).await {
            Ok(c) => {
                ticket.tokens(c.prompt, c.completion, c.tps);
                let mut content = Vec::new();
                if !c.reasoning.is_empty() {
                    content.push(json!({ "type": "thinking", "thinking": c.reasoning, "signature": "" }));
                }
                if !c.text.is_empty() {
                    content.push(json!({ "type": "text", "text": c.text }));
                }
                for (id, name, args) in &c.tools {
                    content.push(json!({ "type": "tool_use", "id": id, "name": name, "input": serde_json::from_str::<Value>(args).unwrap_or(json!({})) }));
                }
                Json(json!({
                    "id": msg_id, "type": "message", "role": "assistant", "model": model, "content": content,
                    "stop_reason": stop_reason(&c.finish, !c.tools.is_empty()), "stop_sequence": null,
                    "usage": { "input_tokens": c.prompt, "output_tokens": c.completion }
                }))
                .into_response()
            }
            Err(e) => {
                ticket.set_status(500);
                (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "type": "error", "error": { "type": "api_error", "message": e } }))).into_response()
            }
        };
    }

    // Streaming con los eventos de Anthropic.
    #[derive(PartialEq)]
    enum Block {
        None,
        Thinking,
        Text,
        Tool(usize),
    }
    let mut cur = Block::None;
    let mut index: i64 = -1;
    let mut started = false;
    let mut any_tool = false;
    let model2 = model.clone();
    let ev = |name: &str, data: Value| format!("event: {name}\ndata: {data}\n\n");
    let stream = async_stream(rx, ticket, move |e, t| {
        let mut out = String::new();
        if !started {
            started = true;
            out.push_str(&ev(
                "message_start",
                json!({ "type": "message_start", "message": { "id": msg_id, "type": "message", "role": "assistant", "model": model2, "content": [], "stop_reason": null, "stop_sequence": null, "usage": { "input_tokens": 0, "output_tokens": 0 } } }),
            ));
        }
        let mut open = |kind: Block, block: Value, out: &mut String, cur: &mut Block, index: &mut i64| {
            if *cur != kind {
                if *cur != Block::None {
                    out.push_str(&ev("content_block_stop", json!({ "type": "content_block_stop", "index": *index })));
                }
                *index += 1;
                out.push_str(&ev("content_block_start", json!({ "type": "content_block_start", "index": *index, "content_block": block })));
                *cur = kind;
            }
        };
        match e {
            Ev::Reasoning(s) => {
                open(Block::Thinking, json!({ "type": "thinking", "thinking": "" }), &mut out, &mut cur, &mut index);
                out.push_str(&ev("content_block_delta", json!({ "type": "content_block_delta", "index": index, "delta": { "type": "thinking_delta", "thinking": s } })));
            }
            Ev::Text(s) => {
                open(Block::Text, json!({ "type": "text", "text": "" }), &mut out, &mut cur, &mut index);
                out.push_str(&ev("content_block_delta", json!({ "type": "content_block_delta", "index": index, "delta": { "type": "text_delta", "text": s } })));
            }
            Ev::ToolDelta { index: ti, id, name, args } => {
                any_tool = true;
                if cur != Block::Tool(ti) {
                    open(
                        Block::Tool(ti),
                        json!({ "type": "tool_use", "id": id.unwrap_or_else(|| format!("toolu_{ti}")), "name": name.unwrap_or_default(), "input": {} }),
                        &mut out,
                        &mut cur,
                        &mut index,
                    );
                }
                if !args.is_empty() {
                    out.push_str(&ev("content_block_delta", json!({ "type": "content_block_delta", "index": index, "delta": { "type": "input_json_delta", "partial_json": args } })));
                }
            }
            Ev::Done { finish, prompt, completion, tps } => {
                t.tokens(prompt, completion, tps);
                if cur != Block::None {
                    out.push_str(&ev("content_block_stop", json!({ "type": "content_block_stop", "index": index })));
                }
                out.push_str(&ev(
                    "message_delta",
                    json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason(&finish, any_tool), "stop_sequence": null }, "usage": { "input_tokens": prompt, "output_tokens": completion } }),
                ));
                out.push_str(&ev("message_stop", json!({ "type": "message_stop" })));
            }
            Ev::Error(m) => out.push_str(&ev("error", json!({ "type": "error", "error": { "type": "api_error", "message": m } }))),
        }
        (!out.is_empty()).then_some(out)
    });
    Response::builder().header("content-type", "text/event-stream").header("cache-control", "no-cache").body(Body::from_stream(stream)).unwrap()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn traduce_herramientas_e_imagenes() {
        let body = json!({
            "system": [{ "type": "text", "text": "Eres útil" }],
            "max_tokens": 100,
            "tools": [{ "name": "tiempo", "description": "clima", "input_schema": { "type": "object" } }],
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "mira" }, { "type": "image", "source": { "type": "base64", "media_type": "image/jpeg", "data": "QQ==" } }] },
                { "role": "assistant", "content": [{ "type": "tool_use", "id": "t1", "name": "tiempo", "input": { "c": "Madrid" } }] },
                { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "t1", "content": "sol" }] }
            ]
        });
        let o = super::to_openai(&body, "m");
        let m = o["messages"].as_array().unwrap();
        assert_eq!(m[0]["role"], "system");
        assert_eq!(m[1]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,QQ==");
        assert_eq!(m[2]["tool_calls"][0]["function"]["arguments"], "{\"c\":\"Madrid\"}");
        assert_eq!(m[3]["role"], "tool");
        assert_eq!(m[3]["tool_call_id"], "t1");
        assert_eq!(o["tools"][0]["function"]["name"], "tiempo");
        assert_eq!(o["max_tokens"], 100);
        assert_eq!(super::stop_reason("stop", true), "tool_use");
    }
}
