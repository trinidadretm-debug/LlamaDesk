//! API compatible con Ollama (para apps que solo hablan Ollama: Open WebUI, n8n, Continue…):
//! /api/version, /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/embeddings, /api/embed.

use std::sync::Arc;
use std::time::Duration;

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

pub async fn version() -> Json<Value> {
    Json(json!({ "version": "0.9.0" }))
}

fn rfc3339() -> String {
    let secs = super::gateway::unix() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Fecha civil (igual que en tools::web), sin dependencias extra.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, (rem % 3600) / 60, rem % 60)
}

fn details(name: &str) -> Value {
    let q = crate::gguf::quant::from_name(&format!("{name}.gguf"));
    json!({ "format": "gguf", "family": "", "parameter_size": "", "quantization_level": q.map(|q| q.name).unwrap_or_default() })
}

pub async fn tags(State(st): State<Arc<GwState>>) -> Json<Value> {
    let s = st.settings();
    let models: Vec<Value> = st
        .pool
        .list(&s)
        .into_iter()
        .map(|m| json!({ "name": m.id, "model": m.id, "modified_at": rfc3339(), "size": m.size, "digest": format!("{:x}", m.size), "details": details(&m.id) }))
        .collect();
    Json(json!({ "models": models }))
}

pub async fn ps(State(st): State<Arc<GwState>>) -> Json<Value> {
    let models: Vec<Value> = st
        .pool
        .running()
        .into_iter()
        .map(|(path, alias)| {
            let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            json!({ "name": alias, "model": alias, "size": size, "size_vram": size, "details": details(&alias), "expires_at": rfc3339() })
        })
        .collect();
    Json(json!({ "models": models }))
}

pub async fn show(State(st): State<Arc<GwState>>, LooseJson(body): LooseJson) -> Response {
    let name = body["model"].as_str().or(body["name"].as_str()).unwrap_or("");
    let s = st.settings();
    match st.pool.resolve(&s, name) {
        Ok(path) => {
            let info = crate::gguf::local_info(&st.db, std::path::Path::new(&path)).ok();
            let mut caps = vec!["completion"];
            if info.as_ref().is_some_and(|i| i.supports_tools) {
                caps.push("tools");
            }
            if crate::loader::find_mmproj(&st.db, &path).is_some() {
                caps.push("vision");
            }
            let arch = info.as_ref().map(|i| i.arch.clone()).unwrap_or_else(|| "llama".into());
            // Los editores llenan todo el contexto que se anuncia: se ofrece uno que responda en un tiempo razonable.
            let trained = info.as_ref().and_then(|i| i.context_length).unwrap_or(32_768);
            let current = st.pool.main.state().n_ctx.unwrap_or(0);
            let auto = crate::settings::AppSettings::load(&st.db).is_ok_and(|c| c.auto_context);
            let ctx = if auto || current == 0 { trained.min(65_536).max(current) } else { current };
            let mut model_info = json!({ "general.architecture": arch, "general.basename": crate::engine::sidecar::model_alias(&path), "context_length": ctx });
            model_info[format!("{arch}.context_length")] = json!(ctx);
            let mut det = details(&crate::engine::sidecar::model_alias(&path));
            det["family"] = json!(arch);
            Json(json!({
                "modelfile": "", "parameters": "", "template": "",
                "details": det,
                "model_info": model_info,
                "capabilities": caps,
            }))
            .into_response()
        }
        Err(e) => error_json(StatusCode::NOT_FOUND, &e.to_string()),
    }
}

/// Opciones de Ollama → parámetros de muestreo de llama-server (formato OpenAI).
fn apply_options(out: &mut Value, body: &Value) {
    if let Some(o) = body["options"].as_object() {
        let map = [
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("min_p", "min_p"),
            ("repeat_penalty", "repeat_penalty"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
            ("seed", "seed"),
            ("stop", "stop"),
            ("num_predict", "max_tokens"),
        ];
        for (from, to) in map {
            if let Some(v) = o.get(from) {
                out[to] = v.clone();
            }
        }
    }
    match &body["format"] {
        Value::String(s) if s == "json" => out["response_format"] = json!({ "type": "json_object" }),
        Value::Object(_) => out["response_format"] = json!({ "type": "json_schema", "json_schema": { "name": "salida", "schema": body["format"] } }),
        _ => {}
    }
    if let Some(t) = body.get("tools") {
        out["tools"] = t.clone();
    }
}

/// Mensajes de Ollama (con `images` en base64) → OpenAI.
fn convert_messages(msgs: &[Value]) -> Vec<Value> {
    msgs.iter()
        .map(|m| {
            let role = m["role"].as_str().unwrap_or("user");
            let text = m["content"].as_str().unwrap_or("");
            let mut out = match m["images"].as_array().filter(|a| !a.is_empty()) {
                Some(imgs) => {
                    let mut parts = vec![json!({ "type": "text", "text": text })];
                    for i in imgs.iter().filter_map(Value::as_str) {
                        let url = if i.starts_with("data:") { i.to_string() } else { format!("data:image/png;base64,{i}") };
                        parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
                    }
                    json!({ "role": role, "content": parts })
                }
                None => json!({ "role": role, "content": text }),
            };
            if let Some(tc) = m["tool_calls"].as_array() {
                // Ollama manda los argumentos como objeto; OpenAI, como texto JSON.
                out["tool_calls"] = json!(tc
                    .iter()
                    .enumerate()
                    .map(|(i, c)| json!({ "id": format!("call_{i}"), "type": "function", "function": { "name": c["function"]["name"], "arguments": c["function"]["arguments"].to_string() } }))
                    .collect::<Vec<_>>());
            }
            if role == "tool" {
                out["tool_call_id"] = m.get("tool_call_id").cloned().unwrap_or(json!("call_0"));
            }
            out
        })
        .collect()
}

fn final_stats(model: &str, prompt: u64, completion: u64, tps: Option<f64>, finish: &str, extra: Value) -> Value {
    let eval_ns = match tps {
        Some(t) if t > 0.0 => (completion as f64 / t * 1e9) as u64,
        _ => 0,
    };
    let mut v = json!({
        "model": model, "created_at": rfc3339(), "done": true, "done_reason": if finish == "length" { "length" } else { "stop" },
        "total_duration": eval_ns, "load_duration": 0, "prompt_eval_count": prompt, "prompt_eval_duration": 0, "eval_count": completion, "eval_duration": eval_ns,
    });
    if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
        for (k, x) in e {
            o.insert(k.clone(), x.clone());
        }
    }
    v
}

async fn run(st: Arc<GwState>, caller: Caller, body: Value, endpoint: &str, generate: bool) -> Response {
    let ticket = Ticket::acquire(&st, &caller, endpoint).await;
    let model = body["model"].as_str().unwrap_or("").to_string();
    let (engine, _base, alias) = match engine_for(&st, &model).await {
        Ok(x) => x,
        Err(e) => {
            ticket.set_status(404);
            return error_json(StatusCode::NOT_FOUND, &e.to_string());
        }
    };
    ticket.set_model(&alias);
    let mut messages = if generate {
        let mut v = Vec::new();
        if let Some(sys) = body["system"].as_str() {
            v.push(json!({ "role": "system", "content": sys }));
        }
        v.push(json!({ "role": "user", "content": body["prompt"].as_str().unwrap_or(""), "images": body["images"] }));
        convert_messages(&v)
    } else {
        convert_messages(body["messages"].as_array().map(|a| a.as_slice()).unwrap_or(&[]))
    };
    if generate && body["prompt"].as_str().unwrap_or("").is_empty() {
        // Ollama usa /api/generate sin prompt para cargar el modelo.
        ticket.set_status(200);
        return Json(json!({ "model": model, "created_at": rfc3339(), "response": "", "done": true, "done_reason": "load" })).into_response();
    }
    let mut oa = json!({ "model": alias, "messages": [] });
    oa["messages"] = json!(std::mem::take(&mut messages));
    apply_options(&mut oa, &body);
    let server_tools = use_server_tools(&st, &oa);
    let streaming = body["stream"].as_bool().unwrap_or(true);
    let rx = start_chat(&st, engine, oa, server_tools);
    let name = model.clone();

    if !streaming {
        return match collect(rx).await {
            Ok(c) => {
                ticket.tokens(c.prompt, c.completion, c.tps);
                let extra = if generate {
                    json!({ "response": c.text, "thinking": if c.reasoning.is_empty() { Value::Null } else { json!(c.reasoning) } })
                } else {
                    let mut msg = json!({ "role": "assistant", "content": c.text });
                    if !c.reasoning.is_empty() {
                        msg["thinking"] = json!(c.reasoning);
                    }
                    if !c.tools.is_empty() {
                        msg["tool_calls"] = json!(c.tools.iter().map(|(_, n, a)| json!({ "function": { "name": n, "arguments": serde_json::from_str::<Value>(a).unwrap_or(json!({})) } })).collect::<Vec<_>>());
                    }
                    json!({ "message": msg })
                };
                Json(final_stats(&name, c.prompt, c.completion, c.tps, &c.finish, extra)).into_response()
            }
            Err(e) => {
                ticket.set_status(500);
                error_json(StatusCode::INTERNAL_SERVER_ERROR, &e)
            }
        };
    }
    // Las llamadas a herramientas se envían completas al final (Ollama no las trocea).
    let mut tools: Vec<(String, String)> = Vec::new();
    let stream = async_stream(rx, ticket, move |ev, t| {
        let line = |v: Value| Some(format!("{v}\n"));
        match ev {
            Ev::Text(s) if generate => line(json!({ "model": name, "created_at": rfc3339(), "response": s, "done": false })),
            Ev::Text(s) => line(json!({ "model": name, "created_at": rfc3339(), "message": { "role": "assistant", "content": s }, "done": false })),
            Ev::Reasoning(s) if generate => line(json!({ "model": name, "created_at": rfc3339(), "response": "", "thinking": s, "done": false })),
            Ev::Reasoning(s) => line(json!({ "model": name, "created_at": rfc3339(), "message": { "role": "assistant", "content": "", "thinking": s }, "done": false })),
            Ev::ToolDelta { index, name: n, args, .. } => {
                while tools.len() <= index {
                    tools.push((String::new(), String::new()));
                }
                if let Some(n) = n {
                    tools[index].0.push_str(&n);
                }
                tools[index].1.push_str(&args);
                None
            }
            Ev::Done { finish, prompt, completion, tps } => {
                t.tokens(prompt, completion, tps);
                let mut out = String::new();
                if !tools.is_empty() && !generate {
                    let calls: Vec<Value> = tools.iter().map(|(n, a)| json!({ "function": { "name": n, "arguments": serde_json::from_str::<Value>(a).unwrap_or(json!({})) } })).collect();
                    out.push_str(&format!("{}\n", json!({ "model": name, "created_at": rfc3339(), "message": { "role": "assistant", "content": "", "tool_calls": calls }, "done": false })));
                }
                let extra = if generate { json!({ "response": "" }) } else { json!({ "message": { "role": "assistant", "content": "" } }) };
                out.push_str(&format!("{}\n", final_stats(&name, prompt, completion, tps, &finish, extra)));
                Some(out)
            }
            Ev::Error(e) => line(json!({ "error": e })),
        }
    });
    Response::builder().header("content-type", "application/x-ndjson").body(Body::from_stream(stream)).unwrap()
}

pub async fn chat(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    run(st, caller, body, "/api/chat", false).await
}

pub async fn generate(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    run(st, caller, body, "/api/generate", true).await
}

async fn embed_inner(st: &Arc<GwState>, caller: &Caller, model: &str, inputs: Vec<String>, endpoint: &str) -> Result<(Vec<Value>, String, Ticket), Response> {
    let ticket = Ticket::acquire(st, caller, endpoint).await;
    let (engine, base, alias) = match engine_for(st, model).await {
        Ok(x) => x,
        Err(e) => {
            ticket.set_status(404);
            return Err(error_json(StatusCode::NOT_FOUND, &e.to_string()));
        }
    };
    ticket.set_model(&alias);
    let r = engine.http().post(format!("{base}/v1/embeddings")).json(&json!({ "model": alias, "input": inputs })).timeout(Duration::from_secs(600)).send().await;
    let v: Value = match r {
        Ok(r) => r.json().await.unwrap_or(json!({})),
        Err(e) => {
            ticket.set_status(502);
            return Err(error_json(StatusCode::BAD_GATEWAY, &e.to_string()));
        }
    };
    let Some(data) = v["data"].as_array() else {
        ticket.set_status(400);
        return Err(error_json(StatusCode::BAD_REQUEST, "El modelo cargado no genera embeddings (carga uno de embeddings, p. ej. nomic-embed)."));
    };
    Ok((data.iter().map(|d| d["embedding"].clone()).collect(), alias, ticket))
}

pub async fn embeddings(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    let text = body["prompt"].as_str().unwrap_or("").to_string();
    match embed_inner(&st, &caller, body["model"].as_str().unwrap_or(""), vec![text], "/api/embeddings").await {
        Ok((mut e, _, _t)) => Json(json!({ "embedding": e.pop().unwrap_or(json!([])) })).into_response(),
        Err(r) => r,
    }
}

pub async fn embed(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(body): LooseJson) -> Response {
    let inputs: Vec<String> = match &body["input"] {
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => vec![],
    };
    match embed_inner(&st, &caller, body["model"].as_str().unwrap_or(""), inputs, "/api/embed").await {
        Ok((e, model, _t)) => Json(json!({ "model": model, "embeddings": e })).into_response(),
        Err(r) => r,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn convierte_imagenes_y_opciones() {
        let m = super::convert_messages(&[serde_json::json!({ "role": "user", "content": "¿qué ves?", "images": ["AAAA"] })]);
        assert_eq!(m[0]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA");
        let mut out = serde_json::json!({});
        super::apply_options(&mut out, &serde_json::json!({ "options": { "num_predict": 50, "temperature": 0.2 }, "format": "json" }));
        assert_eq!(out["max_tokens"], 50);
        assert_eq!(out["response_format"]["type"], "json_object");
        assert!(super::rfc3339().ends_with('Z'));
    }
}
