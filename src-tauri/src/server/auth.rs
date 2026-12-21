//! Claves API del servidor: se guarda solo el hash SHA256; la clave se muestra una vez al crearla.
//! Se aceptan en `Authorization: Bearer <clave>` y en `x-api-key`. Límite de peticiones por minuto.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{ConnectInfo, Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use rusqlite::params;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::GwState;
use crate::db::{now, Db};
use crate::error::AppResult;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ApiKey {
    pub id: String,
    pub name: String,
    pub prefix: String,
    pub rate_per_min: u32,
    pub created_at: i64,
    pub revoked: bool,
}

fn hash(k: &str) -> String {
    hex::encode(Sha256::digest(k.as_bytes()))
}

pub fn create_key(db: &Db, name: &str, rate_per_min: u32) -> AppResult<String> {
    let mut raw = [0u8; 24];
    getrandom_fill(&mut raw);
    let key = format!("ld-{}", hex::encode(raw));
    let mut idb = [0u8; 8];
    getrandom_fill(&mut idb);
    let id = format!("k{}", hex::encode(idb));
    db.with_conn(|c| {
        c.execute(
            "INSERT INTO api_keys (id,name,prefix,hash,rate_per_min,created_at,revoked) VALUES (?1,?2,?3,?4,?5,?6,0)",
            params![id, name, &key[..10], hash(&key), rate_per_min, now()],
        )
    })?;
    Ok(key)
}

/// Aleatoriedad criptográfica del sistema operativo.
fn getrandom_fill(buf: &mut [u8]) {
    getrandom::fill(buf).expect("generador aleatorio del sistema");
}

pub fn list_keys(db: &Db) -> AppResult<Vec<ApiKey>> {
    db.with_conn(|c| {
        let mut st = c.prepare("SELECT id,name,prefix,rate_per_min,created_at,revoked FROM api_keys ORDER BY created_at DESC")?;
        let r = st.query_map([], |r| {
            Ok(ApiKey { id: r.get(0)?, name: r.get(1)?, prefix: r.get(2)?, rate_per_min: r.get::<_, i64>(3)? as u32, created_at: r.get(4)?, revoked: r.get::<_, i64>(5)? != 0 })
        })?;
        r.collect()
    })
}

pub fn revoke_key(db: &Db, id: &str) -> AppResult<()> {
    db.with_conn(|c| c.execute("UPDATE api_keys SET revoked=1 WHERE id=?1", [id]))?;
    Ok(())
}

fn find_key(db: &Db, key: &str) -> Option<(String, u32)> {
    use rusqlite::OptionalExtension;
    db.with_conn(|c| c.query_row("SELECT name, rate_per_min FROM api_keys WHERE hash=?1 AND revoked=0", [hash(key)], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u32))).optional())
        .ok()
        .flatten()
}

/// Identidad de quien llama (para el registro y los límites).
#[derive(Clone, Debug)]
pub struct Caller {
    pub client: String,
    pub key_name: Option<String>,
}

pub fn error_json(status: StatusCode, msg: &str) -> Response {
    (status, axum::Json(serde_json::json!({ "error": { "message": msg, "type": "llamadesk_error" } }))).into_response()
}

pub async fn middleware(State(st): State<Arc<GwState>>, ConnectInfo(addr): ConnectInfo<SocketAddr>, mut req: Request, next: Next) -> Response {
    let path = req.uri().path().to_string();
    let open = req.method() == axum::http::Method::OPTIONS || path == "/" || path == "/health";
    let headers = req.headers();
    let presented = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    // Por el túnel todo llega desde 127.0.0.1: la IP real va en X-Forwarded-For.
    let forwarded = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()).and_then(|v| v.split(',').next()).and_then(|v| v.trim().parse::<std::net::IpAddr>().ok());
    let client = match forwarded {
        Some(ip) if addr.ip().is_loopback() && st.tunnel_on.load(std::sync::atomic::Ordering::SeqCst) => ip,
        _ => addr.ip(),
    }
    .to_string();
    let key = presented.as_deref().and_then(|k| find_key(&st.db, k));
    if !open && st.needs_key() && key.is_none() {
        return error_json(StatusCode::UNAUTHORIZED, "Falta una clave API válida (cabecera Authorization: Bearer … o x-api-key).");
    }
    // Límite de tasa por clave (o por IP sin clave).
    let ident = key.as_ref().map(|(n, _)| format!("key:{n}")).unwrap_or_else(|| client.clone());
    if let Some((_, rate)) = key.as_ref().filter(|(_, r)| *r > 0) {
        let mut map = st.rate.lock().unwrap();
        let q = map.entry(ident.clone()).or_insert_with(VecDeque::new);
        while q.front().is_some_and(|t| t.elapsed() > Duration::from_secs(60)) {
            q.pop_front();
        }
        if q.len() as u32 >= *rate {
            return error_json(StatusCode::TOO_MANY_REQUESTS, "Límite de peticiones por minuto alcanzado para esta clave.");
        }
        q.push_back(Instant::now());
    }
    req.extensions_mut().insert(Caller { client, key_name: key.map(|(n, _)| n) });
    next.run(req).await
}

#[cfg(test)]
mod tests {
    #[test]
    fn claves() {
        let dir = std::env::temp_dir().join(format!("ld-keys-{}", crate::db::now()));
        let db = crate::db::Db::open(&dir.join("k.db")).unwrap();
        let k = super::create_key(&db, "agente", 30).unwrap();
        assert!(k.starts_with("ld-") && k.len() > 40);
        assert_eq!(super::find_key(&db, &k).map(|x| x.0).as_deref(), Some("agente"));
        assert!(super::find_key(&db, "ld-falsa").is_none());
        let id = super::list_keys(&db).unwrap()[0].id.clone();
        super::revoke_key(&db, &id).unwrap();
        assert!(super::find_key(&db, &k).is_none());
        let k2 = super::create_key(&db, "otra", 0).unwrap();
        assert_ne!(k, k2);
        let _ = std::fs::remove_dir_all(dir);
    }
}
