//! Servidor MCP (Model Context Protocol, transporte HTTP «streamable», respuestas JSON):
//! expone las herramientas de LlamaDesk (internet, imágenes, diseños) a agentes externos como
//! Claude Code, Cline o Continue. URL: http://<host>:<puerto>/mcp

use std::sync::Arc;

use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use serde_json::{json, Value};

use super::auth::Caller;
use super::gateway::Ticket;
use super::gateway::LooseJson;
use super::GwState;
use crate::settings::AppSettings;
use crate::tools::{self, ToolContext};

const PROTOCOL: &str = "2025-06-18";

fn ctx(st: &GwState) -> ToolContext {
    let mut cfg = AppSettings::load(&st.db).unwrap_or_default();
    cfg.tools.tavily_key = crate::secret::get("tavily_key");
    cfg.tools.brave_key = crate::secret::get("brave_key");
    // Desde MCP las herramientas están disponibles aunque el chat las tenga desactivadas.
    cfg.tools.enabled = true;
    ToolContext { http: reqwest::Client::new(), settings: cfg.tools, image: cfg.image.resolved(), engine: Some(st.pool.main.clone()) }
}

fn ok(id: &Value, result: Value) -> Response {
    Json(json!({ "jsonrpc": "2.0", "id": id, "result": result })).into_response()
}

fn err(id: &Value, code: i64, msg: &str) -> Response {
    Json(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } })).into_response()
}

pub async fn get_not_allowed() -> Response {
    (StatusCode::METHOD_NOT_ALLOWED, "Usa POST con JSON-RPC").into_response()
}

pub async fn handle(State(st): State<Arc<GwState>>, Extension(caller): Extension<Caller>, LooseJson(req): LooseJson) -> Response {
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let method = req["method"].as_str().unwrap_or("");
    // Notificaciones: sin respuesta.
    if req.get("id").is_none() {
        return StatusCode::ACCEPTED.into_response();
    }
    match method {
        "initialize" => ok(
            &id,
            json!({
                "protocolVersion": req["params"]["protocolVersion"].as_str().unwrap_or(PROTOCOL),
                "capabilities": { "tools": { "listChanged": false } },
                "serverInfo": { "name": "LlamaDesk", "version": env!("CARGO_PKG_VERSION") },
                "instructions": "Herramientas de LlamaDesk: buscar en internet, leer páginas, fecha y hora, generar imágenes y crear diseños."
            }),
        ),
        "ping" => ok(&id, json!({})),
        "tools/list" => {
            let c = ctx(&st);
            let list: Vec<Value> = tools::definitions(&c.settings, &c.image)
                .into_iter()
                .map(|d| json!({ "name": d["function"]["name"], "description": d["function"]["description"], "inputSchema": d["function"]["parameters"] }))
                .collect();
            ok(&id, json!({ "tools": list }))
        }
        "tools/call" => {
            let ticket = Ticket::acquire(&st, &caller, "/mcp tools/call").await;
            let name = req["params"]["name"].as_str().unwrap_or("").to_string();
            ticket.set_model(&format!("herramienta:{name}"));
            let args = req["params"]["arguments"].clone();
            let c = ctx(&st);
            let out = tools::execute(&c, &name, &args).await;
            let mut content = vec![json!({ "type": "text", "text": out.text })];
            if let Some(p) = &out.image {
                if let Ok(bytes) = std::fs::read(p) {
                    content.push(json!({ "type": "image", "data": base64::engine::general_purpose::STANDARD.encode(bytes), "mimeType": "image/png" }));
                }
            }
            if !out.ok {
                ticket.set_status(500);
            }
            ok(&id, json!({ "content": content, "isError": !out.ok }))
        }
        "resources/list" => ok(&id, json!({ "resources": [] })),
        "prompts/list" => ok(&id, json!({ "prompts": [] })),
        _ => err(&id, -32601, &format!("Método no soportado: {method}")),
    }
}
