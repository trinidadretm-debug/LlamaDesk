//! Traslado de modelos a otra carpeta o unidad.
//!
//! Orden seguro: comprobar todo → copiar (o renombrar, si es la misma unidad) → actualizar las
//! rutas guardadas → borrar los originales. Si algo falla antes del último paso, se deshace.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use rusqlite::params;
use serde::Serialize;
use serde_json::Value;

use crate::db::Db;
use crate::error::{AppError, AppResult};

const MARGIN: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Modelos GGUF de una carpeta (con proyectores), manteniendo las subcarpetas.
    Models,
    /// Archivos del generador de imágenes.
    Image,
}

#[derive(Debug, Clone)]
pub struct Item {
    pub from: PathBuf,
    pub to: PathBuf,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    pub files: usize,
    pub bytes: u64,
    pub free: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub file: String,
    pub done: u64,
    pub total: u64,
}

fn walk(dir: &Path, depth: u32, kind: Kind, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let (p, Ok(t)) = (e.path(), e.file_type()) else { continue };
        if t.is_dir() && depth < 6 {
            walk(&p, depth + 1, kind, out);
        } else if t.is_file() {
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("").to_ascii_lowercase();
            let wanted = match kind {
                Kind::Models => ext == "gguf",
                Kind::Image => ext == "gguf" || ext == "safetensors",
            };
            if wanted {
                out.push(p);
            }
        }
    }
}

/// Sin distinguir mayúsculas y por componentes: «D:/modelos2» no está dentro de «D:/modelos».
pub fn is_inside(path: &Path, dir: &Path) -> bool {
    let norm = |p: &Path| -> Vec<String> { p.components().filter(|c| !matches!(c, Component::CurDir)).map(|c| c.as_os_str().to_string_lossy().to_lowercase().replace('/', "\\")).collect() };
    let (p, d) = (norm(path), norm(dir));
    p.len() >= d.len() && p[..d.len()] == d[..]
}

pub fn list(kind: Kind, from: &Path, to: &Path) -> AppResult<Vec<Item>> {
    if !to.is_absolute() {
        return Err(AppError::msg("Elige una carpeta con su ruta completa."));
    }
    if is_inside(to, from) || is_inside(from, to) {
        return Err(AppError::msg("La carpeta nueva no puede estar dentro de la actual, ni al revés."));
    }
    let mut files = Vec::new();
    walk(from, 0, kind, &mut files);
    files
        .into_iter()
        .map(|f| {
            let rel = f.strip_prefix(from).map_err(|e| AppError::msg(e.to_string()))?.to_path_buf();
            Ok(Item { size: f.metadata()?.len(), to: to.join(rel), from: f })
        })
        .collect()
}

pub fn plan(items: &[Item], to: &Path) -> Plan {
    Plan { files: items.len(), bytes: items.iter().map(|i| i.size).sum(), free: crate::hub::downloader::free_space(to) }
}

fn temp_of(to: &Path) -> PathBuf {
    let mut s = to.as_os_str().to_owned();
    s.push(".moviendo");
    PathBuf::from(s)
}

fn copy(it: &Item, tick: &mut dyn FnMut(u64)) -> std::io::Result<()> {
    let tmp = temp_of(&it.to);
    let r = (|| {
        let (mut a, mut b) = (std::fs::File::open(&it.from)?, std::fs::File::create(&tmp)?);
        let mut buf = vec![0u8; 8 * 1024 * 1024];
        let mut n = 0u64;
        loop {
            let k = a.read(&mut buf)?;
            if k == 0 {
                break;
            }
            b.write_all(&buf[..k])?;
            n += k as u64;
            tick(k as u64);
        }
        b.sync_all()?;
        drop(b);
        if n != it.size || tmp.metadata()?.len() != it.size {
            return Err(std::io::Error::other("la copia no tiene el tamaño esperado"));
        }
        std::fs::rename(&tmp, &it.to)
    })();
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

/// Mueve los archivos y llama a `commit` (actualizar rutas) antes de borrar los originales.
/// Devuelve los originales que no se pudieron borrar.
pub fn run(items: &[Item], from: &Path, to: &Path, mut progress: impl FnMut(Progress), commit: impl FnOnce(&HashMap<String, String>) -> AppResult<()>) -> AppResult<Vec<String>> {
    if let Some(i) = items.iter().find(|i| i.to.exists()) {
        return Err(AppError::msg(format!("Ya existe «{}» en la carpeta nueva. No se ha movido nada.", i.to.display())));
    }
    let total: u64 = items.iter().map(|i| i.size).sum();
    let mut done = 0u64;
    // (elemento, true = renombrado: el original ya no existe)
    let mut moved: Vec<(&Item, bool)> = Vec::new();
    let undo = |moved: &[(&Item, bool)]| {
        for (i, renamed) in moved {
            if *renamed {
                let _ = std::fs::rename(&i.to, &i.from);
            } else {
                let _ = std::fs::remove_file(&i.to);
            }
        }
    };
    let mut same_volume = true;
    for i in items {
        let name = i.from.file_name().unwrap_or_default().to_string_lossy().into_owned();
        progress(Progress { file: name.clone(), done, total });
        let step = (|| -> AppResult<bool> {
            if let Some(d) = i.to.parent() {
                std::fs::create_dir_all(d)?;
            }
            if same_volume && std::fs::rename(&i.from, &i.to).is_ok() {
                done += i.size;
                return Ok(true);
            }
            if same_volume {
                same_volume = false;
                let left: u64 = total - done;
                if crate::hub::downloader::free_space(to).is_some_and(|f| f < left + MARGIN) {
                    return Err(AppError::msg(format!("No hay espacio: hacen falta {:.1} GB libres.", (left + MARGIN) as f64 / 1e9)));
                }
            }
            let mut last = std::time::Instant::now();
            copy(i, &mut |k| {
                done += k;
                if last.elapsed().as_millis() > 250 {
                    last = std::time::Instant::now();
                    progress(Progress { file: name.clone(), done, total });
                }
            })?;
            Ok(false)
        })();
        match step {
            Ok(renamed) => moved.push((i, renamed)),
            Err(e) => {
                undo(&moved);
                return Err(AppError::msg(format!("No se pudo mover «{name}»: {e} Todo sigue en su sitio.")));
            }
        }
    }
    let map = items.iter().map(|i| (key(&i.from.to_string_lossy()), i.to.to_string_lossy().into_owned())).collect();
    if let Err(e) = commit(&map) {
        undo(&moved);
        return Err(AppError::msg(format!("No se pudieron actualizar las rutas: {e} Todo sigue en su sitio.")));
    }
    let mut left = Vec::new();
    for (i, renamed) in &moved {
        if !renamed && std::fs::remove_file(&i.from).is_err() {
            left.push(i.from.to_string_lossy().into_owned());
        }
        // Solo desaparecen las subcarpetas que quedan vacías, nunca la carpeta elegida.
        let mut d = i.from.parent();
        while let Some(p) = d.filter(|p| *p != from && is_inside(p, from) && std::fs::remove_dir(p).is_ok()) {
            d = p.parent();
        }
    }
    progress(Progress { file: String::new(), done: total, total });
    Ok(left)
}

fn key(p: &str) -> String {
    p.replace('/', "\\").to_lowercase()
}

fn replace(v: &mut Value, map: &HashMap<String, String>) {
    match v {
        Value::String(s) => {
            if let Some(n) = map.get(&key(s)) {
                *s = n.clone();
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| replace(x, map)),
        Value::Object(o) => o.values_mut().for_each(|x| replace(x, map)),
        _ => {}
    }
}

/// Cambia las rutas antiguas en ajustes, perfiles, proyectores emparejados y descargas.
pub fn update_paths(db: &Db, map: &HashMap<String, String>) -> AppResult<()> {
    db.with_conn(|c| {
        let tx = c.unchecked_transaction()?;
        let rows: Vec<(String, String)> = tx.prepare("SELECT key, value FROM settings")?.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_, _>>()?;
        for (k, raw) in rows {
            let Ok(mut v) = serde_json::from_str::<Value>(&raw) else { continue };
            let before = v.clone();
            replace(&mut v, map);
            let new_key = k.strip_prefix("profile:").and_then(|p| map.get(&key(p))).map(|n| crate::loader::profile_key(n));
            if let Some(nk) = new_key {
                tx.execute("DELETE FROM settings WHERE key=?1", [&k])?;
                tx.execute("INSERT OR REPLACE INTO settings (key,value) VALUES (?1,?2)", params![nk, v.to_string()])?;
            } else if v != before {
                tx.execute("UPDATE settings SET value=?2 WHERE key=?1", params![k, v.to_string()])?;
            }
        }
        for (table, col) in [("mmproj_pairs", "model_path"), ("mmproj_pairs", "mmproj_path"), ("model_origin", "model_path"), ("downloads", "dest")] {
            let rows: Vec<(i64, String)> = tx.prepare(&format!("SELECT rowid, {col} FROM {table}"))?.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_, _>>()?;
            for (id, p) in rows {
                if let Some(n) = map.get(&key(&p)) {
                    tx.execute(&format!("UPDATE OR REPLACE {table} SET {col}=?2 WHERE rowid=?1"), params![id, n])?;
                }
            }
        }
        tx.commit()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(n: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("llamadesk-rel-{n}-{}", crate::db::now()));
        let _ = std::fs::create_dir_all(&d);
        d
    }

    #[test]
    fn dentro_por_componentes() {
        assert!(is_inside(Path::new("D:/Modelos/a/b.gguf"), Path::new("d:\\modelos")));
        assert!(!is_inside(Path::new("D:/modelos2/b.gguf"), Path::new("D:/modelos")));
    }

    #[test]
    fn mueve_y_actualiza_rutas() {
        let root = tmp("ok");
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(a.join("org/repo")).unwrap();
        std::fs::write(a.join("org/repo/m.gguf"), b"modelo").unwrap();
        std::fs::write(a.join("org/repo/mmproj.gguf"), b"ojo").unwrap();
        std::fs::write(a.join("notas.txt"), b"mio").unwrap();
        let old = a.join("org").join("repo").join("m.gguf").to_string_lossy().into_owned();
        let db = Db::open(&root.join("x.db")).unwrap();
        db.set_setting("app", &serde_json::json!({ "lastModel": old })).unwrap();
        db.set_setting(&crate::loader::profile_key(&old), &serde_json::json!({ "params": { "model": old } })).unwrap();
        db.with_conn(|c| c.execute("INSERT INTO mmproj_pairs VALUES (?1,?2,NULL)", params![old, a.join("org").join("repo").join("mmproj.gguf").to_string_lossy()])).unwrap();

        let items = list(Kind::Models, &a, &b).unwrap();
        assert_eq!(items.len(), 2);
        assert!(run(&items, &a, &b, |_| {}, |m| update_paths(&db, m)).unwrap().is_empty());
        let new = b.join("org").join("repo").join("m.gguf");
        assert_eq!(std::fs::read(&new).unwrap(), b"modelo");
        assert!(!a.join("org").exists() && a.join("notas.txt").exists());
        let new = new.to_string_lossy().into_owned();
        assert_eq!(db.get_setting("app").unwrap().unwrap()["lastModel"], new.as_str());
        assert_eq!(db.get_setting(&crate::loader::profile_key(&new)).unwrap().unwrap()["params"]["model"], new.as_str());
        assert!(crate::loader::find_mmproj(&db, &new).unwrap().contains("b"));
        drop(db);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn si_falla_no_cambia_nada() {
        let root = tmp("fail");
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::write(a.join("m.gguf"), b"modelo").unwrap();
        let items = list(Kind::Models, &a, &b).unwrap();
        assert!(run(&items, &a, &b, |_| {}, |_| Err(AppError::msg("x"))).is_err());
        assert!(a.join("m.gguf").exists() && !b.join("m.gguf").exists());
        // No pisa archivos del destino.
        std::fs::write(b.join("m.gguf"), b"otro").unwrap();
        assert!(run(&items, &a, &b, |_| {}, |_| Ok(())).is_err());
        assert_eq!(std::fs::read(b.join("m.gguf")).unwrap(), b"otro");
        assert!(list(Kind::Models, &a, &a.join("sub")).is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    /// Entre unidades: LLAMADESK_MOVE_TO=J:/carpeta cargo test otra_unidad -- --ignored --nocapture
    #[test]
    #[ignore = "necesita otra unidad"]
    fn otra_unidad() {
        let a = tmp("c");
        let b = PathBuf::from(std::env::var("LLAMADESK_MOVE_TO").unwrap()).join("destino");
        std::fs::create_dir_all(a.join("x")).unwrap();
        let data: Vec<u8> = (0..600 * 1024 * 1024u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        std::fs::write(a.join("x/m.gguf"), &data).unwrap();
        let items = list(Kind::Models, &a, &b).unwrap();
        let (mut ticks, t) = (0, std::time::Instant::now());
        assert!(run(&items, &a, &b, |_| ticks += 1, |_| Ok(())).unwrap().is_empty());
        println!("600 MB en {:?}, {ticks} avisos de progreso", t.elapsed());
        assert!(std::fs::read(b.join("x/m.gguf")).unwrap() == data && !a.join("x").exists() && a.exists());
        // Sin espacio o con error, el original sigue: se simula con un destino ocupado.
        std::fs::write(a.join("n.gguf"), b"1").unwrap();
        let back = list(Kind::Models, &a, &b).unwrap();
        assert!(run(&back, &a, &b, |_| {}, |_| Err(AppError::msg("x"))).is_err());
        assert!(a.join("n.gguf").exists() && !b.join("n.gguf").exists());
        let _ = std::fs::remove_dir_all(a);
        let _ = std::fs::remove_dir_all(b);
    }
}
