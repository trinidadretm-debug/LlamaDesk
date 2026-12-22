//! Contexto automático: crece antes de responder si la petición no va a caber y se reduce cuando
//! el modelo lleva un rato en reposo y le sobra. llama-server no puede cambiar `-c` en caliente,
//! así que cada cambio recarga el modelo: nunca con otra respuesta en marcha.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tauri::Manager;
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard};

use crate::engine::sidecar::{EngineManager, Status};
use crate::estimator::{self, Fit};
use crate::loader::{self, LoadOptions};
use crate::settings::AppSettings;
use crate::AppState;

const MB: u64 = 1024 * 1024;
const MIN_CTX: u64 = 8192;
/// Con escalones intermedios: cada duplicación de más quita sitio al modelo en la GPU.
const TIERS: [u64; 13] = [8192, 16_384, 32_768, 49_152, 65_536, 98_304, 131_072, 196_608, 262_144, 393_216, 524_288, 786_432, 1_048_576];
/// Hueco para la respuesta si la petición no fija `max_tokens`.
const DEFAULT_REPLY: u64 = 4096;
/// Los agentes piden `max_tokens` enormes (Claude Code, 32000) y usan unos cientos: no se reserva todo.
const MAX_REPLY: u64 = 8192;
/// Tokens por imagen (cota prudente: ~1000 en una de 1024×1024).
const IMAGE_TOKENS: u64 = 2000;
/// Reposo antes de reducir y memoria mínima que debe liberar para que compense recargar.
const IDLE: Duration = Duration::from_secs(180);
const MIN_SAVING: u64 = 200 * MB;
/// RAM que siempre se deja libre para el resto del sistema al crecer.
const KEEP_FREE: u64 = 1536 * MB;

/// (reposo, ahorro mínimo). En desarrollo, `LLAMADESK_SHRINK_SECS` los acorta para poder probarlo.
fn shrink_limits() -> (Duration, u64) {
    if cfg!(debug_assertions) {
        if let Some(s) = std::env::var("LLAMADESK_SHRINK_SECS").ok().and_then(|v| v.parse().ok()) {
            return (Duration::from_secs(s), 0);
        }
    }
    (IDLE, MIN_SAVING)
}

/// A partir de este contexto total no se duplica memoria para atender dos peticiones a la vez.
const ONE_SLOT_FROM: u64 = 65_536;

/// Mientras exista, el modelo no se recarga por un cambio de contexto.
pub type InUse = OwnedRwLockReadGuard<()>;

/// Texto e imágenes de la petición (los datos base64 no cuentan como texto).
fn collect(v: &Value, text: &mut String, images: &mut u64) {
    match v {
        Value::String(s) => {
            text.push_str(s);
            text.push('\n');
        }
        Value::Array(a) => a.iter().for_each(|x| collect(x, text, images)),
        Value::Object(o) if o.contains_key("image_url") || o.get("type").is_some_and(|t| t == "input_image" || t == "image") => *images += 1,
        Value::Object(o) => o.values().for_each(|x| collect(x, text, images)),
        _ => {}
    }
}

fn reply_tokens(body: &Value) -> u64 {
    ["max_tokens", "max_completion_tokens", "n_predict"]
        .iter()
        .find_map(|k| body[*k].as_i64())
        .filter(|n| *n > 0)
        .map(|n| (n as u64).min(MAX_REPLY))
        .unwrap_or(DEFAULT_REPLY)
}

/// Escalón más pequeño que cubre `need`; si no cabe en memoria, el mayor que quepa y lo duplique
/// (recargar por menos no compensa).
fn grow_target(need: u64, current: u64, trained: u64, fits: impl Fn(u64) -> bool) -> Option<u64> {
    let tiers: Vec<u64> = TIERS.iter().copied().filter(|t| *t < trained).chain([trained]).collect();
    let want = tiers.iter().copied().find(|t| *t >= need).unwrap_or(trained);
    tiers.into_iter().rev().find(|t| *t <= want && *t > current && fits(*t)).filter(|t| *t >= need || *t >= current * 2 || *t == trained)
}

/// Escalón al que reducir, si sobra al menos la mitad.
fn shrink_target(need: u64, current: u64) -> Option<u64> {
    let t = TIERS.iter().copied().find(|t| *t >= need.max(MIN_CTX))?;
    (t * 2 <= current).then_some(t)
}

/// Tokens que necesita la petición: entrada (contada por el propio modelo) + respuesta.
async fn needed(engine: &EngineManager, body: &Value) -> u64 {
    let (mut text, mut images) = (String::new(), 0);
    for k in ["messages", "prompt", "input", "tools"] {
        collect(&body[k], &mut text, &mut images);
    }
    let msgs = body["messages"].as_array().map_or(1, Vec::len) as u64;
    // Estimación prudente; solo se cuenta de verdad si puede acercarse al límite.
    let rough = text.chars().count() as u64 / 2;
    let mut tokens = rough;
    let current = engine.state().n_ctx.unwrap_or(0);
    if rough > 1000 && current > 0 {
        if let Some(base) = engine.base_url() {
            let r = engine.http().post(format!("{base}/tokenize")).json(&json!({ "content": text })).timeout(Duration::from_secs(20)).send().await;
            if let Ok(r) = r {
                if let Some(n) = r.json::<Value>().await.ok().and_then(|v| v["tokens"].as_array().map(Vec::len)) {
                    tokens = n as u64;
                }
            }
        }
    }
    // Las etiquetas de la plantilla y el JSON de las herramientas añaden algo más.
    tokens + tokens / 10 + msgs * 12 + 256 + images * IMAGE_TOKENS + reply_tokens(body)
}

fn enabled(engine: &EngineManager) -> bool {
    engine.app().try_state::<Arc<AppState>>().and_then(|s| AppSettings::load(&s.db).ok()).is_some_and(|c| c.auto_context)
}

/// Llamar antes de cada petición al motor y conservar el resultado hasta que termine.
pub async fn prepare(engine: &Arc<EngineManager>, body: &Value) -> InUse {
    let lock = engine.usage();
    if !enabled(engine) {
        return lock.read_owned().await;
    }
    let need = needed(engine, body).await;
    let short = |e: &EngineManager| e.state().n_ctx.is_some_and(|c| c > 0 && c < need);
    let guard = lock.clone().read_owned().await;
    engine.note_use(need);
    if !short(engine) {
        return guard;
    }
    drop(guard);
    let w = lock.write_owned().await;
    // Otra petición pudo ampliarlo mientras se esperaba.
    if !short(engine) {
        return w.downgrade();
    }
    // En una tarea aparte: si el usuario cancela, la recarga termina igualmente.
    let e = engine.clone();
    let task = tauri::async_runtime::spawn(async move { resize(&e, w, need, true).await });
    match task.await {
        Ok(g) => g,
        Err(_) => engine.usage().read_owned().await,
    }
}

async fn resize(engine: &Arc<EngineManager>, w: OwnedRwLockWriteGuard<()>, need: u64, grow: bool) -> InUse {
    let app = engine.app().clone();
    let (Some(st), Some((last, prefs)), Some(current)) = (app.try_state::<Arc<AppState>>(), engine.last_load(), engine.state().n_ctx) else {
        return w.downgrade();
    };
    let Ok(cfg) = AppSettings::load(&st.db) else { return w.downgrade() };
    let Some(info) = loader::model_info(&st.db, &last.model) else { return w.downgrade() };
    let slots = last.parallel.unwrap_or(1).max(1) as u64;
    let hw = loader::hw_view(&st.telemetry, engine);
    let mm = last.mmproj.as_ref().and_then(|m| std::fs::metadata(m).ok()).map_or(0, |m| m.len());
    let est = |ctx: u64| {
        let p = crate::engine::args_builder::LoadParams { ctx_size: Some((ctx * if ctx * slots > ONE_SLOT_FROM { 1 } else { slots }) as u32), ..last.clone() };
        estimator::estimate(&info, &loader::estimate_input(&cfg, &hw, &p, mm))
    };
    // El modelo ya está cargado: lo que tiene que caber es solo la memoria que se añade.
    let size = |ctx: u64| est(ctx).kv_cache + est(ctx).compute;
    let free = st.telemetry.snapshot().ram_available.saturating_sub(KEEP_FREE);
    // El contexto se reparte entre los slots: con conversaciones largas, uno solo (las demás esperan).
    let slots_for = |ctx: u64| if ctx * slots > ONE_SLOT_FROM { 1 } else { slots };
    let target = if grow {
        grow_target(need, current, info.context_length.unwrap_or(32_768), |c| est(c).fit != Fit::None || size(c).saturating_sub(size(current)) <= free)
    } else {
        shrink_target(need, current).filter(|t| size(current).saturating_sub(size(*t)) >= shrink_limits().1)
    };
    let Some(target) = target else {
        if grow {
            engine.push_log(&format!("La petición necesita ~{need} tokens y el contexto ({current}) no puede crecer más en este PC (RAM libre: {} MB).", (free + KEEP_FREE) / MB));
        }
        return w.downgrade();
    };
    let verb = if grow { "Ampliando" } else { "Reduciendo" };
    let msg = format!("{verb} el contexto a {}K para esta conversación…", target / 1024);
    engine.push_log(&format!("{msg} (necesita ~{need} tokens, había {current})"));
    engine.set_load_note(Some(msg));
    let opts = LoadOptions {
        model: last.model.clone(),
        parallel: Some(slots_for(target) as u32),
        params: None,
        engine: Some(prefs.engine),
        backend: prefs.backend,
        no_vision: last.mmproj.is_none(),
        ctx: Some((target * slots_for(target)) as u32),
    };
    let r = loader::smart_load(&st.db, &st.telemetry, engine, opts).await;
    if let Err(e) = r {
        engine.push_log(&format!("No se pudo cambiar el contexto ({e}); se vuelve al anterior."));
        let _ = engine.load(last, prefs).await;
    }
    engine.set_load_note(None);
    w.downgrade()
}

/// Vigila el reposo del motor principal para reducir el contexto que sobra.
pub fn spawn_idle_shrink(engine: Arc<EngineManager>) {
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(20)).await;
            let Ok(w) = engine.usage().try_write_owned() else {
                engine.touch();
                continue;
            };
            let Some((need, idle)) = engine.last_use() else { continue };
            if idle < shrink_limits().0 || engine.state().status != Status::Ready || !enabled(&engine) {
                continue;
            }
            // Una sola comprobación por periodo de reposo.
            engine.clear_use();
            resize(&engine, w, need, false).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crece_al_escalon_justo() {
        assert_eq!(grow_target(20_000, 8192, 131_072, |_| true), Some(32_768));
        assert_eq!(grow_target(500_000, 32_768, 131_072, |_| true), Some(131_072));
        // Conversación real de 68K en Claude Code: 96K, no 128K.
        assert_eq!(grow_target(84_000, 65_536, 1_048_576, |_| true), Some(98_304));
        // Contexto entrenado que no es potencia de dos.
        assert_eq!(grow_target(39_000, 32_768, 40_960, |_| true), Some(40_960));
        // No cabe lo ideal: el mayor que quepa; si ninguno mejora, no se toca.
        assert_eq!(grow_target(100_000, 16_384, 262_144, |c| c <= 65_536), Some(65_536));
        assert_eq!(grow_target(100_000, 65_536, 262_144, |c| c <= 65_536), None);
        assert_eq!(grow_target(25_000, 6144, 131_072, |c| c <= 8192), None);
    }

    #[test]
    fn se_reduce_solo_si_sobra() {
        assert_eq!(shrink_target(5000, 32_768), Some(8192));
        assert_eq!(shrink_target(20_000, 32_768), None);
        assert_eq!(shrink_target(20_000, 131_072), Some(32_768));
        assert_eq!(shrink_target(100, 8192), None);
    }

    #[test]
    fn las_imagenes_no_cuentan_como_texto() {
        let b = json!([{ "role": "user", "content": [{ "type": "text", "text": "hola" }, { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }] }]);
        let (mut t, mut n) = (String::new(), 0);
        collect(&b, &mut t, &mut n);
        assert_eq!(n, 1);
        assert!(t.contains("hola") && !t.contains("base64"));
        assert_eq!(reply_tokens(&json!({ "max_tokens": -1 })), DEFAULT_REPLY);
        assert_eq!(reply_tokens(&json!({ "max_tokens": 500 })), 500);
        assert_eq!(reply_tokens(&json!({ "max_tokens": 32000 })), MAX_REPLY);
    }
}
