//! Gestor de descargas reanudables.
//! - Escribe a `<archivo>.part` y continúa con `Range` tras cualquier corte (red, luz, cierre).
//! - Reintentos con espera exponencial; verificación de tamaño y SHA256 (si HF lo da).
//! - Cola con límite de descargas simultáneas y de velocidad; comprobación de espacio libre.
//! - Los grupos (modelo + proyector de visión) se registran juntos al terminar.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter};
use tokio::sync::{watch, Notify};

use crate::db::{now, Db};
use crate::error::{AppError, AppResult};
use crate::settings::AppSettings;

const BUF: usize = 4 * 1024 * 1024;
const MAX_RETRIES: u32 = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadRow {
    pub id: String,
    pub group_id: String,
    pub repo: String,
    pub file: String,
    pub url: String,
    pub dest: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub downloaded: u64,
    /// queued | downloading | paused | verifying | done | error | cancelled
    pub status: String,
    pub error: Option<String>,
    /// model | mmproj
    pub kind: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Live {
    pub downloaded: u64,
    pub speed: f64,
    pub status: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NewFile {
    pub repo: String,
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
    /// model | mmproj | image
    pub kind: String,
    /// Carpeta de destino distinta de la de modelos (generador de imágenes).
    #[serde(default)]
    pub dir: Option<String>,
}

pub struct Downloader {
    app: AppHandle,
    db: Arc<Db>,
    http: reqwest::Client,
    live: Mutex<HashMap<String, Live>>,
    cancels: Mutex<HashMap<String, watch::Sender<&'static str>>>,
    wake: Notify,
}

fn row(r: &rusqlite::Row) -> rusqlite::Result<DownloadRow> {
    Ok(DownloadRow {
        id: r.get(0)?,
        group_id: r.get(1)?,
        repo: r.get(2)?,
        file: r.get(3)?,
        url: r.get(4)?,
        dest: r.get(5)?,
        size: r.get::<_, i64>(6)? as u64,
        sha256: r.get(7)?,
        downloaded: r.get::<_, i64>(8)? as u64,
        status: r.get(9)?,
        error: r.get(10)?,
        kind: r.get(11)?,
        created_at: r.get(12)?,
    })
}

const COLS: &str = "id,group_id,repo,file,url,dest,size,sha256,downloaded,status,error,kind,created_at";

/// Espacio libre en la unidad de `path`.
pub fn free_space(path: &Path) -> Option<u64> {
    let disks = sysinfo::Disks::new_with_refreshed_list().ok()?;
    let p = std::fs::canonicalize(path).ok().or_else(|| path.ancestors().find_map(|a| std::fs::canonicalize(a).ok()))?;
    let ps = p.to_string_lossy().trim_start_matches(r"\\?\").to_ascii_lowercase();
    disks
        .iter()
        .filter(|d| ps.starts_with(&d.mount_point().to_string_lossy().to_ascii_lowercase()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}

impl Downloader {
    pub fn new(app: AppHandle, db: Arc<Db>) -> Arc<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(60))
            .user_agent("LlamaDesk")
            .build()
            .unwrap_or_default();
        let d = Arc::new(Self { app, db, http, live: Mutex::new(HashMap::new()), cancels: Mutex::new(HashMap::new()), wake: Notify::new() });
        // Lo que se estaba descargando al cerrar la app queda en pausa para ofrecer reanudarlo.
        let _ = d.db.with_conn(|c| c.execute("UPDATE downloads SET status='paused', error='Interrumpida al cerrar la app' WHERE status IN ('downloading','verifying')", []));
        let me = d.clone();
        tauri::async_runtime::spawn(async move { me.scheduler().await });
        let me = d.clone();
        tauri::async_runtime::spawn(async move { me.progress_loop().await });
        d
    }

    pub fn list(&self) -> AppResult<Vec<DownloadRow>> {
        self.db.with_conn(|c| {
            let mut st = c.prepare(&format!("SELECT {COLS} FROM downloads WHERE status!='cancelled' ORDER BY created_at DESC"))?;
            let rows = st.query_map([], row)?;
            rows.collect()
        })
    }

    pub fn live(&self) -> HashMap<String, Live> {
        self.live.lock().unwrap().clone()
    }

    fn set_status(&self, id: &str, status: &str, error: Option<&str>) {
        let _ = self.db.with_conn(|c| c.execute("UPDATE downloads SET status=?2, error=?3 WHERE id=?1", params![id, status, error]));
        if let Some(l) = self.live.lock().unwrap().get_mut(id) {
            l.status = status.into();
        }
        let _ = self.app.emit("download://changed", ());
    }

    /// Añade un grupo (modelo y, opcionalmente, su proyector) a la cola.
    pub fn enqueue(&self, cfg: &AppSettings, files: Vec<NewFile>, token: Option<&str>) -> AppResult<String> {
        let _ = token;
        if files.is_empty() {
            return Err(AppError::msg("No hay archivos que descargar."));
        }
        let base = PathBuf::from(&cfg.download_dir);
        std::fs::create_dir_all(&base).map_err(|e| AppError::msg(format!("No se pudo crear la carpeta de descargas: {e}")))?;
        let group = crate::db::now().to_string() + &format!("-{}", files[0].path.len());
        let mut needed = 0u64;
        let mut rows = Vec::new();
        for f in &files {
            // <descargas>/<autor>/<repo>/<archivo>
            let dir = match &f.dir {
                Some(d) => PathBuf::from(d),
                None => f.repo.split('/').fold(base.clone(), |d, part| d.join(sanitize(part))),
            };
            let fname = f.path.rsplit('/').next().unwrap_or(&f.path);
            let dest = dir.join(fname);
            // Reutilizar si ya existe completo (p. ej. el mismo mmproj de otra cuantización).
            if dest.metadata().map(|m| m.len() == f.size).unwrap_or(false) {
                rows.push((f, dest, "done"));
                continue;
            }
            let part = part_path(&dest);
            let have = part.metadata().map(|m| m.len()).unwrap_or(0);
            needed += f.size.saturating_sub(have);
            rows.push((f, dest, "queued"));
        }
        // El espacio se mira en la unidad de destino, que puede no ser la de los modelos de chat.
        let base = files[0].dir.as_ref().map(PathBuf::from).unwrap_or(base);
        if let Some(free) = free_space(&base) {
            if needed + 512 * 1024 * 1024 > free {
                return Err(AppError::msg(format!(
                    "No hay espacio suficiente en {}: hacen falta {:.1} GB y quedan {:.1} GB libres. Elige otra carpeta de descargas en Configuración.",
                    base.display(),
                    needed as f64 / 1073741824.0,
                    free as f64 / 1073741824.0
                )));
            }
        }
        for (i, (f, dest, status)) in rows.iter().enumerate() {
            let id = format!("{group}-{i}");
            let url = crate::hub::hf_api::resolve_url(&f.repo, &f.path);
            self.db.with_conn(|c| {
                c.execute(
                    &format!("INSERT INTO downloads ({COLS}) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,NULL,?11,?12)"),
                    params![id, group, f.repo, f.path, url, dest.to_string_lossy(), f.size as i64, f.sha256, if *status == "done" { f.size as i64 } else { 0 }, status, f.kind, now() + i as i64],
                )
            })?;
        }
        self.after_group_change(&group);
        self.wake.notify_one();
        let _ = self.app.emit("download://changed", ());
        Ok(group)
    }

    pub fn pause(&self, id: &str) {
        if let Some(tx) = self.cancels.lock().unwrap().get(id) {
            let _ = tx.send("paused");
        }
        self.set_status(id, "paused", None);
    }

    pub fn resume(&self, id: &str) {
        self.set_status(id, "queued", None);
        self.wake.notify_one();
    }

    pub fn resume_all(&self) {
        let _ = self.db.with_conn(|c| c.execute("UPDATE downloads SET status='queued', error=NULL WHERE status IN ('paused','error')", []));
        self.wake.notify_one();
        let _ = self.app.emit("download://changed", ());
    }

    pub fn cancel(&self, id: &str) {
        if let Some(tx) = self.cancels.lock().unwrap().get(id) {
            let _ = tx.send("cancelled");
        }
        if let Ok(Some(r)) = self.get(id) {
            if r.status != "done" {
                let _ = std::fs::remove_file(part_path(Path::new(&r.dest)));
            }
        }
        let _ = self.db.with_conn(|c| c.execute("DELETE FROM downloads WHERE id=?1", [id]));
        self.live.lock().unwrap().remove(id);
        let _ = self.app.emit("download://changed", ());
    }

    pub fn clear_finished(&self) {
        let _ = self.db.with_conn(|c| c.execute("DELETE FROM downloads WHERE status='done'", []));
        let _ = self.app.emit("download://changed", ());
    }

    fn get(&self, id: &str) -> AppResult<Option<DownloadRow>> {
        use rusqlite::OptionalExtension;
        self.db.with_conn(|c| c.query_row(&format!("SELECT {COLS} FROM downloads WHERE id=?1"), [id], row).optional())
    }

    async fn scheduler(self: Arc<Self>) {
        loop {
            let max = AppSettings::load(&self.db).map(|c| c.max_downloads.clamp(1, 6)).unwrap_or(2) as usize;
            let active = self.cancels.lock().unwrap().len();
            if active < max {
                let next: Option<DownloadRow> = self
                    .db
                    .with_conn(|c| {
                        use rusqlite::OptionalExtension;
                        c.query_row(&format!("SELECT {COLS} FROM downloads WHERE status='queued' ORDER BY created_at LIMIT 1"), [], row).optional()
                    })
                    .ok()
                    .flatten();
                if let Some(r) = next {
                    let (tx, rx) = watch::channel("");
                    self.cancels.lock().unwrap().insert(r.id.clone(), tx);
                    self.set_status(&r.id, "downloading", None);
                    let me = self.clone();
                    tauri::async_runtime::spawn(async move {
                        let id = r.id.clone();
                        let group = r.group_id.clone();
                        let res = me.run(r, rx).await;
                        me.cancels.lock().unwrap().remove(&id);
                        match res {
                            Ok(true) => {
                                me.set_status(&id, "done", None);
                                me.after_group_change(&group);
                            }
                            Ok(false) => {} // pausada o cancelada
                            Err(e) => me.set_status(&id, "error", Some(&e)),
                        }
                        me.wake.notify_one();
                    });
                    continue;
                }
            }
            tokio::select! {
                _ = self.wake.notified() => {},
                _ = tokio::time::sleep(Duration::from_secs(2)) => {},
            }
        }
    }

    async fn progress_loop(self: Arc<Self>) {
        let mut last_persist = Instant::now();
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let live = self.live();
            if live.values().any(|l| l.status == "downloading" || l.status == "verifying") {
                let _ = self.app.emit("download://progress", &live);
                if last_persist.elapsed() > Duration::from_secs(5) {
                    last_persist = Instant::now();
                    for (id, l) in &live {
                        let _ = self.db.with_conn(|c| c.execute("UPDATE downloads SET downloaded=?2 WHERE id=?1", params![id, l.downloaded as i64]));
                    }
                }
            }
        }
    }

    /// Descarga un archivo. Ok(true) = terminado; Ok(false) = pausado/cancelado.
    async fn run(&self, r: DownloadRow, mut stop: watch::Receiver<&'static str>) -> Result<bool, String> {
        let dest = PathBuf::from(&r.dest);
        if let Some(d) = dest.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let part = part_path(&dest);
        let token = crate::secret::get("hf_token");
        let mut attempt = 0u32;
        loop {
            let have = part.metadata().map(|m| m.len()).unwrap_or(0);
            self.live.lock().unwrap().insert(r.id.clone(), Live { downloaded: have, speed: 0.0, status: "downloading".into() });
            if r.size > 0 && have >= r.size {
                break;
            }
            match self.fetch_range(&r, &part, have, token.as_deref(), &mut stop).await {
                Ok(Fetch::Done) => break,
                Ok(Fetch::Stopped) => return Ok(false),
                Err((e, fatal)) => {
                    attempt += 1;
                    if fatal || attempt > MAX_RETRIES {
                        return Err(e);
                    }
                    let wait = Duration::from_secs((2u64 << attempt.min(6)).min(120));
                    self.set_status(&r.id, "downloading", Some(&format!("{e} · reintento {attempt}/{MAX_RETRIES} en {} s", wait.as_secs())));
                    tokio::select! {
                        _ = tokio::time::sleep(wait) => {},
                        _ = stop.changed() => return Ok(false),
                    }
                }
            }
        }
        // Verificación
        let size = part.metadata().map(|m| m.len()).unwrap_or(0);
        if r.size > 0 && size != r.size {
            let _ = std::fs::remove_file(&part);
            return Err(format!("Tamaño incorrecto ({size} de {} bytes); se descargará de nuevo.", r.size));
        }
        if let Some(sha) = r.sha256.clone().filter(|s| s.len() == 64) {
            self.set_status(&r.id, "verifying", None);
            let p2 = part.clone();
            let got = tauri::async_runtime::spawn_blocking(move || sha256_file(&p2)).await.map_err(|e| e.to_string())??;
            if !got.eq_ignore_ascii_case(&sha) {
                let _ = std::fs::remove_file(&part);
                return Err("El SHA256 no coincide: el archivo estaba dañado y se ha borrado.".into());
            }
        }
        std::fs::rename(&part, &dest).map_err(|e| format!("No se pudo renombrar el archivo: {e}"))?;
        let _ = self.db.with_conn(|c| c.execute("UPDATE downloads SET downloaded=size WHERE id=?1", [&r.id]));
        self.live.lock().unwrap().remove(&r.id);
        Ok(true)
    }

    async fn fetch_range(&self, r: &DownloadRow, part: &Path, have: u64, token: Option<&str>, stop: &mut watch::Receiver<&'static str>) -> Result<Fetch, (String, bool)> {
        let mut req = self.http.get(&r.url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let resp = req.send().await.map_err(|e| (format!("Conexión: {e}"), false))?;
        let status = resp.status().as_u16();
        match status {
            200 | 206 => {}
            416 => return Ok(Fetch::Done),
            401 | 403 => return Err(("Acceso denegado: añade tu token de Hugging Face y acepta la licencia del modelo.".into(), true)),
            404 => return Err(("El archivo ya no existe en Hugging Face.".into(), true)),
            s => return Err((format!("Hugging Face respondió {s}"), s < 500 && s != 429)),
        }
        let append = status == 206 && have > 0;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(part)
            .map_err(|e| (format!("No se pudo escribir en disco: {e}"), true))?;
        let mut w = std::io::BufWriter::with_capacity(BUF, file);
        let mut done = if append { have } else { 0 };
        let mut stream = resp.bytes_stream();
        let mut window = (Instant::now(), done);
        let limit = AppSettings::load(&self.db).map(|c| c.speed_limit_kbps).unwrap_or(0) * 1024;
        loop {
            let chunk = tokio::select! {
                c = stream.next() => c,
                _ = stop.changed() => {
                    let _ = w.flush();
                    return Ok(Fetch::Stopped);
                }
            };
            let Some(chunk) = chunk else { break };
            let chunk = chunk.map_err(|e| {
                let _ = w.flush();
                (format!("Corte de la conexión: {e}"), false)
            })?;
            w.write_all(&chunk).map_err(|e| (format!("Error de disco: {e}"), true))?;
            done += chunk.len() as u64;
            let el = window.0.elapsed().as_secs_f64();
            if el >= 1.0 {
                let speed = (done - window.1) as f64 / el;
                window = (Instant::now(), done);
                if let Some(l) = self.live.lock().unwrap().get_mut(&r.id) {
                    l.speed = speed;
                }
            }
            if let Some(l) = self.live.lock().unwrap().get_mut(&r.id) {
                l.downloaded = done;
            }
            if limit > 0 {
                // El límite es para el total: se reparte entre las descargas activas en este momento.
                let share = limit as f64 / self.cancels.lock().unwrap().len().max(1) as f64;
                let pause = chunk.len() as f64 / share;
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs_f64(pause)) => {},
                    _ = stop.changed() => {
                        let _ = w.flush();
                        return Ok(Fetch::Stopped);
                    }
                }
            }
        }
        w.flush().map_err(|e| (format!("Error de disco: {e}"), true))?;
        if r.size > 0 && done < r.size {
            return Err(("La descarga se cortó antes de terminar".into(), false));
        }
        Ok(Fetch::Done)
    }

    /// Cuando un grupo termina: registra origen y emparejamiento modelo ↔ proyector.
    fn after_group_change(&self, group: &str) {
        let rows: Vec<DownloadRow> = self
            .db
            .with_conn(|c| {
                let mut st = c.prepare(&format!("SELECT {COLS} FROM downloads WHERE group_id=?1"))?;
                let r = st.query_map([group], row)?;
                r.collect()
            })
            .unwrap_or_default();
        if rows.is_empty() || rows.iter().any(|r| r.status != "done") {
            return;
        }
        let mut models: Vec<&DownloadRow> = rows.iter().filter(|r| r.kind == "model").collect();
        models.sort_by(|a, b| a.dest.cmp(&b.dest));
        let mm = rows.iter().find(|r| r.kind == "mmproj");
        if let Some(first) = models.first() {
            let _ = self.db.with_conn(|c| {
                c.execute(
                    "INSERT INTO model_origin (model_path,repo,has_vision) VALUES (?1,?2,?3) ON CONFLICT(model_path) DO UPDATE SET repo=excluded.repo, has_vision=excluded.has_vision",
                    params![first.dest, first.repo, mm.is_some() as i64],
                )
            });
            if let Some(m) = mm {
                let _ = self.db.with_conn(|c| {
                    c.execute(
                        "INSERT INTO mmproj_pairs (model_path,mmproj_path,repo) VALUES (?1,?2,?3) ON CONFLICT(model_path) DO UPDATE SET mmproj_path=excluded.mmproj_path",
                        params![first.dest, m.dest, m.repo],
                    )
                });
            }
        }
        let _ = self.app.emit("download://group-done", group);
    }
}

enum Fetch {
    Done,
    Stopped,
}

pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if r#"\/:*?"<>|"#.contains(c) { '_' } else { c }).collect()
}

fn sha256_file(p: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; BUF];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn rutas_y_hash() {
        let p = super::part_path(std::path::Path::new("C:/x/m.gguf"));
        assert!(p.to_string_lossy().ends_with("m.gguf.part"));
        assert_eq!(super::sanitize("a:b?c"), "a_b_c");
        let f = std::env::temp_dir().join("llamadesk-sha.txt");
        std::fs::write(&f, b"abc").unwrap();
        assert_eq!(super::sha256_file(&f).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert!(super::free_space(&std::env::temp_dir()).unwrap_or(0) > 0);
    }
}
