//! SQLite (modo WAL) para conversaciones, mensajes y ajustes.
//! Cada escritura es una transacción corta: si el PC se apaga, no se pierde lo ya enviado.

use std::path::Path;
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::AppResult;

const MIGRATIONS: &[&str] = &[
    // v1
    r#"
    CREATE TABLE conversations (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        system_prompt TEXT,
        pinned INTEGER NOT NULL DEFAULT 0,
        model TEXT,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL
    );
    CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        reasoning TEXT,
        meta TEXT,
        created_at INTEGER NOT NULL
    );
    CREATE INDEX idx_messages_conv ON messages(conversation_id, seq);
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    "#,
    // v2: caché de encabezados GGUF, descargas, proyectores emparejados y claves API
    r#"
    CREATE TABLE cache (key TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime INTEGER NOT NULL, value TEXT NOT NULL);
    CREATE TABLE downloads (
        id TEXT PRIMARY KEY,
        group_id TEXT NOT NULL,
        repo TEXT NOT NULL,
        file TEXT NOT NULL,
        url TEXT NOT NULL,
        dest TEXT NOT NULL,
        size INTEGER NOT NULL DEFAULT 0,
        sha256 TEXT,
        downloaded INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL,
        error TEXT,
        kind TEXT NOT NULL DEFAULT 'model',
        created_at INTEGER NOT NULL
    );
    CREATE TABLE mmproj_pairs (model_path TEXT PRIMARY KEY, mmproj_path TEXT NOT NULL, repo TEXT);
    CREATE TABLE model_origin (model_path TEXT PRIMARY KEY, repo TEXT NOT NULL, has_vision INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE api_keys (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        prefix TEXT NOT NULL,
        hash TEXT NOT NULL,
        rate_per_min INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        revoked INTEGER NOT NULL DEFAULT 0
    );
    "#,
];

pub struct Db(Mutex<Connection>);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub system_prompt: Option<String>,
    pub pinned: bool,
    pub model: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Message {
    pub id: String,
    pub conversation_id: String,
    pub seq: i64,
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    /// JSON libre: estadísticas, adjuntos, llamadas a herramientas…
    pub meta: Option<Value>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConversationPatch {
    pub title: Option<String>,
    pub system_prompt: Option<Option<String>>,
    pub pinned: Option<bool>,
    pub model: Option<String>,
}

pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

impl Db {
    pub fn open(path: &Path) -> AppResult<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=3000;")?;
        let version: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        for (i, sql) in MIGRATIONS.iter().enumerate().skip(version as usize) {
            let tx = conn.unchecked_transaction()?;
            tx.execute_batch(sql)?;
            tx.execute_batch(&format!("PRAGMA user_version={}", i + 1))?;
            tx.commit()?;
        }
        Ok(Db(Mutex::new(conn)))
    }

    fn conn(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ── Conversaciones ──────────────────────────────────────────────

    pub fn conversations(&self) -> AppResult<Vec<Conversation>> {
        let c = self.conn();
        let mut st = c.prepare("SELECT id,title,system_prompt,pinned,model,created_at,updated_at FROM conversations ORDER BY pinned DESC, updated_at DESC")?;
        let rows = st.query_map([], |r| {
            Ok(Conversation {
                id: r.get(0)?,
                title: r.get(1)?,
                system_prompt: r.get(2)?,
                pinned: r.get::<_, i64>(3)? != 0,
                model: r.get(4)?,
                created_at: r.get(5)?,
                updated_at: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    pub fn create_conversation(&self, conv: &Conversation) -> AppResult<()> {
        self.conn().execute(
            "INSERT INTO conversations (id,title,system_prompt,pinned,model,created_at,updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7)",
            params![conv.id, conv.title, conv.system_prompt, conv.pinned as i64, conv.model, conv.created_at, conv.updated_at],
        )?;
        Ok(())
    }

    pub fn update_conversation(&self, id: &str, p: &ConversationPatch) -> AppResult<()> {
        let c = self.conn();
        let tx = c.unchecked_transaction()?;
        if let Some(t) = &p.title {
            tx.execute("UPDATE conversations SET title=?2 WHERE id=?1", params![id, t])?;
        }
        if let Some(sp) = &p.system_prompt {
            tx.execute("UPDATE conversations SET system_prompt=?2 WHERE id=?1", params![id, sp])?;
        }
        if let Some(pin) = p.pinned {
            tx.execute("UPDATE conversations SET pinned=?2 WHERE id=?1", params![id, pin as i64])?;
        }
        if let Some(m) = &p.model {
            tx.execute("UPDATE conversations SET model=?2 WHERE id=?1", params![id, m])?;
        }
        tx.execute("UPDATE conversations SET updated_at=?2 WHERE id=?1", params![id, now()])?;
        tx.commit()?;
        Ok(())
    }

    pub fn delete_conversation(&self, id: &str) -> AppResult<()> {
        self.conn().execute("DELETE FROM conversations WHERE id=?1", params![id])?;
        Ok(())
    }

    // ── Mensajes ────────────────────────────────────────────────────

    pub fn messages(&self, conversation_id: &str) -> AppResult<Vec<Message>> {
        let c = self.conn();
        let mut st = c.prepare("SELECT id,conversation_id,seq,role,content,reasoning,meta,created_at FROM messages WHERE conversation_id=?1 ORDER BY seq")?;
        let rows = st.query_map(params![conversation_id], |r| {
            let meta: Option<String> = r.get(6)?;
            Ok(Message {
                id: r.get(0)?,
                conversation_id: r.get(1)?,
                seq: r.get(2)?,
                role: r.get(3)?,
                content: r.get(4)?,
                reasoning: r.get(5)?,
                meta: meta.and_then(|m| serde_json::from_str(&m).ok()),
                created_at: r.get(7)?,
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Inserta o actualiza un mensaje (se llama también durante el streaming).
    pub fn upsert_message(&self, m: &Message) -> AppResult<()> {
        let c = self.conn();
        let tx = c.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO messages (id,conversation_id,seq,role,content,reasoning,meta,created_at) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)
             ON CONFLICT(id) DO UPDATE SET content=excluded.content, reasoning=excluded.reasoning, meta=excluded.meta, seq=excluded.seq",
            params![m.id, m.conversation_id, m.seq, m.role, m.content, m.reasoning, m.meta.as_ref().map(|v| v.to_string()), m.created_at],
        )?;
        tx.execute("UPDATE conversations SET updated_at=?2 WHERE id=?1", params![m.conversation_id, now()])?;
        tx.commit()?;
        Ok(())
    }

    /// Borra los mensajes desde `seq` (incluido): para editar y reenviar o regenerar.
    pub fn delete_messages_from(&self, conversation_id: &str, seq: i64) -> AppResult<()> {
        self.conn().execute("DELETE FROM messages WHERE conversation_id=?1 AND seq>=?2", params![conversation_id, seq])?;
        Ok(())
    }

    // ── Caché genérica (encabezados GGUF, metadatos remotos) ────────

    pub fn cache_get(&self, key: &str, size: i64, mtime: i64) -> AppResult<Option<Value>> {
        let v: Option<String> = self
            .conn()
            .query_row("SELECT value FROM cache WHERE key=?1 AND size=?2 AND mtime=?3", params![key, size, mtime], |r| r.get(0))
            .optional()?;
        Ok(v.and_then(|s| serde_json::from_str(&s).ok()))
    }

    pub fn cache_put(&self, key: &str, size: i64, mtime: i64, value: &Value) -> AppResult<()> {
        self.conn().execute(
            "INSERT INTO cache (key,size,mtime,value) VALUES (?1,?2,?3,?4) ON CONFLICT(key) DO UPDATE SET size=excluded.size, mtime=excluded.mtime, value=excluded.value",
            params![key, size, mtime, value.to_string()],
        )?;
        Ok(())
    }

    pub fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> rusqlite::Result<T>) -> AppResult<T> {
        Ok(f(&self.conn())?)
    }

    // ── Ajustes ─────────────────────────────────────────────────────

    pub fn get_setting(&self, key: &str) -> AppResult<Option<Value>> {
        let v: Option<String> = self.conn().query_row("SELECT value FROM settings WHERE key=?1", params![key], |r| r.get(0)).optional()?;
        Ok(v.and_then(|s| serde_json::from_str(&s).ok()))
    }

    pub fn set_setting(&self, key: &str, value: &Value) -> AppResult<()> {
        self.conn().execute(
            "INSERT INTO settings (key,value) VALUES (?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            params![key, value.to_string()],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversaciones_y_mensajes() {
        let dir = std::env::temp_dir().join(format!("llamadesk-test-{}", now()));
        let db = Db::open(&dir.join("t.db")).unwrap();
        let conv = Conversation { id: "c1".into(), title: "Hola".into(), system_prompt: None, pinned: false, model: None, created_at: 1, updated_at: 1 };
        db.create_conversation(&conv).unwrap();
        let mut m = Message { id: "m1".into(), conversation_id: "c1".into(), seq: 0, role: "user".into(), content: "a".into(), reasoning: None, meta: None, created_at: 1 };
        db.upsert_message(&m).unwrap();
        m.content = "ab".into();
        db.upsert_message(&m).unwrap();
        let msgs = db.messages("c1").unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "ab");
        db.update_conversation("c1", &ConversationPatch { pinned: Some(true), ..Default::default() }).unwrap();
        assert!(db.conversations().unwrap()[0].pinned);
        db.delete_messages_from("c1", 0).unwrap();
        assert!(db.messages("c1").unwrap().is_empty());
        db.delete_conversation("c1").unwrap();
        let _ = std::fs::remove_dir_all(dir);
    }
}
