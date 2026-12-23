//! Herramientas que el modelo puede usar (function calling).
//! Módulo compartido: lo usa el chat de la app y lo usará el gateway del modo servidor
//! (fase 7), tanto ejecutándolas en el servidor como exponiéndolas por MCP.

pub mod image;
pub mod image_catalog;
pub mod web;

use std::sync::Arc;

use serde_json::{json, Value};

use crate::engine::sidecar::EngineManager;
use crate::settings::ToolSettings;

pub struct ToolContext {
    pub http: reqwest::Client,
    pub settings: ToolSettings,
    pub image: image::ImageSettings,
    /// Motor (para liberar VRAM al generar imágenes). None en contextos sin motor propio.
    pub engine: Option<Arc<EngineManager>>,
}

/// Resultado de una herramienta: texto para el modelo e imagen opcional para la interfaz.
pub struct ToolOutput {
    pub ok: bool,
    pub text: String,
    pub image: Option<String>,
}

/// Definiciones en formato OpenAI `tools` para las herramientas activadas.
pub fn definitions(s: &ToolSettings, img: &image::ImageSettings) -> Vec<Value> {
    if !s.enabled {
        return vec![];
    }
    let mut v = image::definitions(img);
    if s.web_search {
        v.push(json!({
            "type": "function",
            "function": {
                "name": "buscar_web",
                "description": "Busca en internet información actual (noticias, precios, documentación, datos recientes). Devuelve títulos, URLs y fragmentos. Usa después leer_pagina para ver el contenido completo de los resultados útiles.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "consulta": { "type": "string", "description": "Texto a buscar" },
                        "max_resultados": { "type": "integer", "description": "Entre 1 y 10 (por defecto 6)" }
                    },
                    "required": ["consulta"]
                }
            }
        }));
    }
    if s.fetch_url {
        v.push(json!({
            "type": "function",
            "function": {
                "name": "leer_pagina",
                "description": "Descarga una página web y devuelve su texto principal (sin menús ni scripts). Úsala para leer artículos, documentación o resultados de búsqueda.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "URL completa con http:// o https://" },
                        "max_caracteres": { "type": "integer", "description": "Límite de texto devuelto (por defecto 12000)" }
                    },
                    "required": ["url"]
                }
            }
        }));
    }
    if s.date_time {
        v.push(json!({
            "type": "function",
            "function": {
                "name": "fecha_hora",
                "description": "Devuelve la fecha y hora actuales del equipo. Úsala antes de buscar algo que dependa de la fecha.",
                "parameters": { "type": "object", "properties": {} }
            }
        }));
    }
    v
}

/// Ejecuta una herramienta. Nunca falla: los errores se devuelven como texto para el modelo.
pub async fn execute(ctx: &ToolContext, name: &str, args: &Value) -> ToolOutput {
    let num = |k: &str| args.get(k).and_then(Value::as_u64).map(|v| v as u32);
    match name {
        "crear_diseno" => {
            let svg = args.get("svg").and_then(Value::as_str).unwrap_or("");
            let nombre = args.get("nombre").and_then(Value::as_str).unwrap_or("diseno");
            let dir = std::path::PathBuf::from(&ctx.image.output_dir);
            let ts = crate::db::now();
            let out = dir.join(format!("{}-{ts}.png", nombre.chars().filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_').take(40).collect::<String>()));
            let (w, h, svg) = (num("ancho"), num("alto"), svg.to_string());
            let out2 = out.clone();
            let r = tauri::async_runtime::spawn_blocking(move || image::render_svg(&svg, w, h, &dir, &out2)).await.unwrap_or_else(|e| Err(e.to_string()));
            return match r {
                Ok((w, h)) => ToolOutput { ok: true, text: format!("Diseño guardado en {} ({w}×{h} px).", out.display()), image: Some(out.to_string_lossy().into_owned()) },
                Err(e) => ToolOutput { ok: false, text: format!("Error: {e}. Corrige el SVG y vuelve a intentarlo."), image: None },
            };
        }
        "crear_imagen" => {
            let (width, height) = ctx.image.fit_size(num("ancho").unwrap_or(ctx.image.width).clamp(256, 2048), num("alto").unwrap_or(ctx.image.height).clamp(256, 2048));
            let req = image::GenRequest {
                prompt: args.get("prompt").and_then(Value::as_str).unwrap_or("").to_string(),
                negative: args.get("negativo").and_then(Value::as_str).map(String::from).unwrap_or_else(|| ctx.image.negative.clone()),
                width,
                height,
                seed: args.get("semilla").and_then(Value::as_i64).unwrap_or(-1),
            };
            if req.prompt.trim().is_empty() {
                return ToolOutput { ok: false, text: "Error: falta el prompt.".into(), image: None };
            }
            let (w, h) = (req.width, req.height);
            return match image::generate(&ctx.http, &ctx.image, ctx.engine.as_ref(), req).await {
                Ok(p) => ToolOutput { ok: true, text: format!("Imagen generada y guardada en {} ({w}×{h} px).", p.display()), image: Some(p.to_string_lossy().into_owned()) },
                Err(e) => ToolOutput { ok: false, text: format!("Error: {e}"), image: None },
            };
        }
        _ => {}
    }
    let r = match name {
        "buscar_web" => {
            let q = args.get("consulta").or_else(|| args.get("query")).and_then(Value::as_str).unwrap_or("").trim();
            if q.is_empty() {
                Err("Falta el parámetro «consulta».".to_string())
            } else {
                let n = args.get("max_resultados").and_then(Value::as_u64).unwrap_or(6).clamp(1, 10) as usize;
                web::search(&ctx.http, &ctx.settings, q, n).await
            }
        }
        "leer_pagina" => {
            let url = args.get("url").and_then(Value::as_str).unwrap_or("").trim();
            let max = args.get("max_caracteres").and_then(Value::as_u64).unwrap_or(12_000).clamp(500, 40_000) as usize;
            web::fetch(url, max).await
        }
        "fecha_hora" => Ok(web::now_text()),
        other => Err(format!("Herramienta desconocida: {other}")),
    };
    match r {
        Ok(t) => ToolOutput { ok: true, text: t, image: None },
        Err(e) => ToolOutput { ok: false, text: format!("Error: {e}"), image: None },
    }
}

/// Texto para el prompt del sistema cuando hay herramientas.
pub fn system_hint(s: &ToolSettings, img: &image::ImageSettings) -> Option<String> {
    if !s.enabled {
        return None;
    }
    let mut parts = Vec::new();
    if s.web_search || s.fetch_url {
        parts.push(format!(
            "Tienes acceso a internet mediante herramientas (buscar_web, leer_pagina, fecha_hora). Úsalas siempre que la pregunta dependa de información actual, reciente o que no conozcas con seguridad, y cita las URLs usadas. Fecha actual: {}.",
            web::now_text()
        ));
    }
    if img.generation_ready() {
        parts.push("Puedes generar imágenes con crear_imagen.".into());
    }
    if img.design_enabled {
        parts.push("Puedes crear diseños gráficos (carteles, portadas, publicaciones) con crear_diseno escribiendo un SVG cuidado; combínalo con crear_imagen para fondos o ilustraciones.".into());
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}
