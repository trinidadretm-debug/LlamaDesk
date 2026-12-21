pub mod catalog;
pub mod downloader;
pub mod hf_api;

use crate::db::Db;
use crate::estimator::{EstimateInput, MB};
use crate::gguf::model_info::ModelInfo;
use crate::gguf::remote_header;
use crate::loader::HwView;
use crate::settings::AppSettings;

/// Encabezado remoto con caché en SQLite (clave repo/archivo + tamaño).
pub async fn remote_info(db: &Db, http: &reqwest::Client, repo: &str, f: &hf_api::RepoFile, token: Option<&str>) -> Result<ModelInfo, String> {
    let key = format!("remote:{repo}/{}", f.path);
    if let Ok(Some(v)) = db.cache_get(&key, f.size as i64, 0) {
        if let Ok(i) = serde_json::from_value::<ModelInfo>(v) {
            return Ok(i);
        }
    }
    let name = f.path.rsplit('/').next().unwrap_or(&f.path);
    let info = remote_header::fetch(http, &catalog::url_for(repo, f), token, name, f.size).await?;
    let _ = db.cache_put(&key, f.size as i64, 0, &serde_json::to_value(&info).unwrap_or_default());
    Ok(info)
}

pub async fn repo_detail(db: &Db, http: &reqwest::Client, cfg: &AppSettings, hw: &HwView, repo: &str) -> Result<catalog::RepoDetail, String> {
    let token = crate::secret::get("hf_token");
    let files = hf_api::tree(http, repo, token.as_deref()).await?;
    let (mut entries, mut mmprojs) = catalog::group(repo, &files);
    if entries.is_empty() {
        return Err("Este repo no tiene archivos .gguf.".into());
    }
    // Sin proyector en el repo: probar el repo oficial de ggml-org.
    if mmprojs.is_empty() {
        if let Some(alt) = catalog::ggml_org_candidate(repo) {
            if let Ok(alt_files) = hf_api::tree(http, &alt, token.as_deref()).await {
                let (_, mm) = catalog::group(&alt, &alt_files);
                mmprojs = mm;
            }
        }
    }
    // Metadatos de un archivo (el más pequeño: menos datos que leer) sirven para todo el repo.
    let (info, info_error) = match catalog::smallest_model_file(&entries) {
        Some(f) => match remote_info(db, http, repo, f, token.as_deref()).await {
            Ok(mut i) => {
                // En modelos divididos el primer archivo no trae todos los tensores: escalar por tamaño.
                let total: u64 = entries.iter().find(|e| e.files.first().map(|x| &x.path) == Some(&f.path)).map(|e| e.size).unwrap_or(f.size);
                if total > i.weights_bytes {
                    i = catalog::scale_info(&i, total);
                }
                (Some(i), None)
            }
            Err(e) => (None, Some(e)),
        },
        None => (None, None),
    };
    let ultron = crate::settings::ultron_load_params("x.gguf", None, info.as_ref().map(|i| i.is_moe()).unwrap_or(false));
    let inp = EstimateInput {
        ctx: 8192,
        cache_type_k: ultron.cache_type_k.clone().unwrap_or_else(|| "f16".into()),
        cache_type_v: ultron.cache_type_v.clone().unwrap_or_else(|| "f16".into()),
        ubatch: ultron.ubatch.unwrap_or(512) as u64,
        vram_total: hw.vram_total,
        vram_used_others: hw.vram_used_others,
        ram_available: hw.ram_available,
        margin: cfg.vram_margin_mb * MB,
        gpu_bw_gbs: cfg.gpu_bw_gbs.unwrap_or_else(|| crate::estimator::gpu_bandwidth(&hw.gpu_name)),
        ram_bw_gbs: cfg.ram_bw_gbs,
        ..Default::default()
    };
    catalog::annotate(&mut entries, info.as_ref(), &mmprojs, &cfg.mmproj_pref, &inp);
    // Ordenar por tamaño.
    entries.sort_by_key(|e| e.size);
    let moe = info.as_ref().map(|i| i.is_moe()).unwrap_or_else(|| crate::settings::looks_moe(repo));
    Ok(catalog::RepoDetail { repo: repo.into(), vision: !mmprojs.is_empty(), moe, entries, mmprojs, info, info_error })
}
