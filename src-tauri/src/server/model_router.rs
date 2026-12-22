//! Enrutado de modelos del modo servidor: el campo `model` elige el modelo (por alias,
//! nombre o ruta); si no está cargado se carga bajo demanda. Varios modelos a la vez hasta el
//! límite configurado, con expulsión por inactividad (como `keep_alive` de Ollama).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tauri::AppHandle;

use crate::db::Db;
use crate::engine::sidecar::{EngineManager, Status};
use crate::error::{AppError, AppResult};
use crate::loader::{self, LoadOptions};
use crate::models::{self, LocalModel};
use crate::settings::AppSettings;
use crate::telemetry::Telemetry;

use super::ServerSettings;

/// Modelo virtual: el que esté cargado en LlamaDesk.
pub const AUTO: &str = "auto";

fn is_auto(name: &str) -> bool {
    let n = name.trim().trim_end_matches(":latest");
    n.is_empty() || [AUTO, "default", "llamadesk"].iter().any(|a| n.eq_ignore_ascii_case(a))
}

pub struct Pool {
    app: AppHandle,
    db: Arc<Db>,
    tel: Arc<Telemetry>,
    /// El motor de la interfaz (modelo cargado en el chat).
    pub main: Arc<EngineManager>,
    extras: Mutex<HashMap<String, Arc<EngineManager>>>,
    last_used: Mutex<HashMap<String, Instant>>,
    load_lock: tokio::sync::Mutex<()>,
    models_cache: Mutex<(Option<Instant>, Vec<LocalModel>)>,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ServedModel {
    pub id: String,
    pub path: String,
    pub size: u64,
    pub loaded: bool,
    pub vision: bool,
    pub alias_of: Option<String>,
}

impl Pool {
    pub fn new(app: AppHandle, db: Arc<Db>, tel: Arc<Telemetry>, main: Arc<EngineManager>) -> Arc<Self> {
        Arc::new(Self {
            app,
            db,
            tel,
            main,
            extras: Mutex::new(HashMap::new()),
            last_used: Mutex::new(HashMap::new()),
            load_lock: tokio::sync::Mutex::new(()),
            models_cache: Mutex::new((None, vec![])),
        })
    }

    pub fn local_models(&self) -> Vec<LocalModel> {
        let mut c = self.models_cache.lock().unwrap();
        if c.0.is_none_or(|t| t.elapsed() > Duration::from_secs(30)) {
            let dirs = AppSettings::load(&self.db).map(|s| s.scan_dirs()).unwrap_or_default();
            *c = (Some(Instant::now()), models::scan(&dirs));
        }
        c.1.clone()
    }

    fn loaded_paths(&self) -> Vec<String> {
        let mut v: Vec<String> = self.extras.lock().unwrap().keys().cloned().collect();
        if let Some(m) = self.main.state().model.filter(|_| self.main.state().status == Status::Ready) {
            v.push(m.to_lowercase());
        }
        v
    }

    /// Lista para /v1/models y /api/tags (alias incluidos).
    pub fn list(&self, srv: &ServerSettings) -> Vec<ServedModel> {
        let loaded = self.loaded_paths();
        let models = self.local_models();
        let mut out: Vec<ServedModel> = models
            .iter()
            .map(|m| ServedModel { id: m.name.clone(), path: m.path.clone(), size: m.size, loaded: loaded.contains(&m.path.to_lowercase()), vision: m.mmproj.is_some(), alias_of: None })
            .collect();
        for (alias, target) in &srv.aliases {
            if let Some(m) = self.resolve_local(target, &models) {
                out.insert(0, ServedModel { id: alias.clone(), path: m.path.clone(), size: m.size, loaded: loaded.contains(&m.path.to_lowercase()), vision: m.mmproj.is_some(), alias_of: Some(m.name.clone()) });
            }
        }
        // El primero: los editores y agentes pueden dejarlo fijo y usar siempre el modelo cargado.
        if let Some(path) = self.auto_model(srv) {
            let info = models.iter().find(|m| m.path.eq_ignore_ascii_case(&path));
            out.insert(0, ServedModel {
                id: AUTO.into(),
                size: info.map_or(0, |m| m.size),
                loaded: loaded.contains(&path.to_lowercase()),
                vision: info.is_some_and(|m| m.mmproj.is_some()),
                alias_of: Some(crate::engine::sidecar::model_alias(&path)),
                path,
            });
        }
        out
    }

    /// Modelo de «auto»: el cargado (o en carga) › el último usado en esta sesión › el
    /// predeterminado del servidor › el último cargado en la app.
    fn auto_model(&self, srv: &ServerSettings) -> Option<String> {
        self.main
            .state()
            .model
            .or_else(|| self.main.last_load().map(|(p, _)| p.model))
            .or_else(|| srv.default_model.as_deref().filter(|d| !is_auto(d)).and_then(|d| self.resolve(srv, d).ok()))
            .or_else(|| AppSettings::load(&self.db).ok().and_then(|s| s.last_model))
            .filter(|m| std::path::Path::new(m).is_file())
    }

    fn resolve_local<'a>(&self, name: &str, models: &'a [LocalModel]) -> Option<&'a LocalModel> {
        let n = name.trim().trim_end_matches(":latest").to_lowercase();
        models
            .iter()
            .find(|m| m.name.to_lowercase() == n || m.path.to_lowercase() == n)
            .or_else(|| models.iter().find(|m| m.path.to_lowercase().ends_with(&format!("{n}.gguf"))))
            .or_else(|| models.iter().find(|m| m.name.to_lowercase().contains(&n) && n.len() >= 4))
    }

    /// Ruta del modelo pedido (alias › nombre › ruta); vacío = el cargado o el predeterminado.
    pub fn resolve(&self, srv: &ServerSettings, requested: &str) -> AppResult<String> {
        let req = requested.trim();
        if is_auto(req) {
            return self.auto_model(srv).ok_or_else(|| AppError::msg("No hay ningún modelo cargado: carga uno en LlamaDesk."));
        }
        let models = self.local_models();
        let target = srv.aliases.iter().find(|(a, _)| a.eq_ignore_ascii_case(req)).map(|(_, t)| t.as_str()).unwrap_or(req);
        // Si coincide con el modelo cargado en la interfaz (por alias de llama-server), úsalo.
        let st = self.main.state();
        if st.alias.as_deref().is_some_and(|a| a.eq_ignore_ascii_case(target)) {
            if let Some(m) = st.model {
                return Ok(m);
            }
        }
        self.resolve_local(target, &models)
            .map(|m| m.path.clone())
            .ok_or_else(|| AppError::msg(format!("Modelo «{req}» no encontrado. Usa GET /v1/models para ver los disponibles.")))
    }

    /// Motor listo con ese modelo (cargándolo si hace falta).
    pub async fn ensure(&self, srv: &ServerSettings, path: &str) -> AppResult<Arc<EngineManager>> {
        let key = path.to_lowercase();
        self.last_used.lock().unwrap().insert(key.clone(), Instant::now());
        let ready = |e: &Arc<EngineManager>| {
            let s = e.state();
            s.status == Status::Ready && s.model.as_deref().is_some_and(|m| m.eq_ignore_ascii_case(path))
        };
        if ready(&self.main) {
            return Ok(self.main.clone());
        }
        if let Some(e) = self.extras.lock().unwrap().get(&key).cloned() {
            if ready(&e) {
                return Ok(e);
            }
        }
        let _g = self.load_lock.lock().await;
        // Otra petición pudo cargarlo mientras esperábamos.
        if ready(&self.main) {
            return Ok(self.main.clone());
        }
        let par = Some(srv.parallel.max(1));
        let opts = |m: &str| LoadOptions { model: m.to_string(), parallel: par, params: None, engine: None, backend: None, no_vision: false, ctx: None };
        let max = srv.max_models.max(1) as usize;
        if max == 1 {
            // Un solo modelo: se cambia el de la interfaz (como Ollama).
            // Espera a que acaben las respuestas en marcha (o la imagen, o un cambio de contexto).
            let _w = self.main.usage().write_owned().await;
            if ready(&self.main) {
                return Ok(self.main.clone());
            }
            loader::smart_load(&self.db, &self.tel, &self.main, opts(path)).await?;
            return Ok(self.main.clone());
        }
        // Expulsar el menos usado si se alcanzó el límite.
        let loaded = 1 + self.extras.lock().unwrap().len();
        if loaded >= max {
            let victim = {
                let used = self.last_used.lock().unwrap();
                self.extras.lock().unwrap().keys().min_by_key(|k| used.get(*k).copied().unwrap_or_else(Instant::now)).cloned()
            };
            if let Some(v) = victim {
                let removed = self.extras.lock().unwrap().remove(&v);
                if let Some(e) = removed {
                    e.stop().await;
                }
            }
        }
        let e = EngineManager::new_with(self.app.clone(), true);
        loader::smart_load(&self.db, &self.tel, &e, opts(path)).await?;
        self.extras.lock().unwrap().insert(key, e.clone());
        Ok(e)
    }

    /// Expulsa los modelos extra inactivos más de `keep_alive`.
    pub async fn reap(&self, keep_alive: Duration) {
        let idle: Vec<String> = {
            let used = self.last_used.lock().unwrap();
            self.extras
                .lock()
                .unwrap()
                .keys()
                .filter(|k| used.get(*k).is_none_or(|t| t.elapsed() > keep_alive))
                .cloned()
                .collect()
        };
        for k in idle {
            let e = self.extras.lock().unwrap().remove(&k);
            if let Some(e) = e {
                e.stop().await;
            }
        }
    }

    pub async fn stop_extras(&self) {
        let all: Vec<Arc<EngineManager>> = self.extras.lock().unwrap().drain().map(|(_, e)| e).collect();
        for e in all {
            e.stop().await;
        }
    }

    pub fn running(&self) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> = self.extras.lock().unwrap().iter().map(|(k, e)| (k.clone(), e.state().alias.unwrap_or_default())).collect();
        let st = self.main.state();
        if st.status == Status::Ready {
            if let (Some(m), Some(a)) = (st.model, st.alias) {
                v.insert(0, (m, a));
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::is_auto;

    #[test]
    fn nombres_de_auto() {
        assert!(["", "auto", "Auto", "auto:latest", "default", "llamadesk"].iter().all(|n| is_auto(n)));
        assert!(!is_auto("autocoder-7b") && !is_auto("gemma"));
    }
}
