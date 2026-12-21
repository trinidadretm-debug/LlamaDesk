pub mod model_info;
pub mod parser;
pub mod quant;
pub mod remote_header;

use std::path::Path;

use model_info::ModelInfo;

use crate::db::Db;

/// Archivos auxiliares que no son un modelo de chat: borradores para decodificación especulativa
/// (dflash, mtp, eagle…), matrices de importancia y vocabularios.
pub fn is_helper_file(file_name: &str) -> bool {
    let l = file_name.to_ascii_lowercase();
    ["dflash-", "dspark-", "mtp-", "eagle", "medusa", "draft-", "ggml-vocab", "imatrix"].iter().any(|p| l.starts_with(p))
        || ["-draft", "_draft", "imatrix", "-dflash", "-eagle"].iter().any(|p| l.contains(p))
}

/// Partes de un modelo dividido a partir de la primera (`-00001-of-00003`).
pub fn split_parts(first: &Path) -> Vec<std::path::PathBuf> {
    let stem = first.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let Some(i) = stem.rfind("-of-") else { return vec![first.to_path_buf()] };
    let Ok(total) = stem[i + 4..].parse::<u32>() else { return vec![first.to_path_buf()] };
    if i < 6 {
        return vec![first.to_path_buf()];
    }
    let prefix = &stem[..i - 5];
    let dir = first.parent().unwrap_or(Path::new("."));
    (1..=total).map(|k| dir.join(format!("{prefix}{k:05}-of-{total:05}.gguf"))).collect()
}

/// Información de un modelo local (con caché por ruta + tamaño + fecha).
pub fn local_info(db: &Db, path: &Path) -> Result<ModelInfo, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("No se puede leer {}: {e}", path.display()))?;
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs() as i64).unwrap_or(0);
    let key = format!("local:{}", path.display());
    if let Ok(Some(v)) = db.cache_get(&key, meta.len() as i64, mtime) {
        if let Ok(info) = serde_json::from_value::<ModelInfo>(v) {
            return Ok(info);
        }
    }
    let file_name = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
    let h = parser::parse_file(path)?;
    let first = model_info::from_header(&h, file_name, meta.len());
    let parts = split_parts(path);
    let info = if parts.len() > 1 {
        let others: Vec<ModelInfo> = parts[1..]
            .iter()
            .filter_map(|p| {
                let size = std::fs::metadata(p).ok()?.len();
                let h = parser::parse_file(p).ok()?;
                Some(model_info::from_header(&h, file_name, size))
            })
            .collect();
        model_info::merge_parts(first, &others)
    } else {
        first
    };
    let _ = db.cache_put(&key, meta.len() as i64, mtime, &serde_json::to_value(&info).unwrap_or_default());
    Ok(info)
}

#[cfg(test)]
mod tests {
    #[test]
    fn partes() {
        let p = super::split_parts(std::path::Path::new("C:/m/Qwen-A3B-Q3-00001-of-00003.gguf"));
        assert_eq!(p.len(), 3);
        assert!(p[2].to_string_lossy().ends_with("Qwen-A3B-Q3-00003-of-00003.gguf"));
        assert_eq!(super::split_parts(std::path::Path::new("x.gguf")).len(), 1);
    }
}

#[cfg(test)]
mod real_files {
    /// LLAMADESK_GGUF_FILES="a.gguf;b.gguf" cargo test archivos_reales -- --nocapture
    #[test]
    fn archivos_reales() {
        let Ok(files) = std::env::var("LLAMADESK_GGUF_FILES") else { return };
        for f in files.split(';').filter(|f| !f.is_empty()) {
            let p = std::path::Path::new(f);
            let h = super::parser::parse_file(p).unwrap_or_else(|e| panic!("{f}: {e}"));
            let size = std::fs::metadata(p).unwrap().len();
            let first = super::model_info::from_header(&h, p.file_name().unwrap().to_str().unwrap(), size);
            let parts = super::split_parts(p);
            let others: Vec<_> = parts[1..].iter().map(|q| {
                let h = super::parser::parse_file(q).unwrap();
                super::model_info::from_header(&h, "", std::fs::metadata(q).unwrap().len())
            }).collect();
            let i = super::model_info::merge_parts(first, &others);
            println!(
                "{}: arch={} capas={} ctx={:?} quant={:?} params={:.2}B activos={:.2}B expertos={}/{} kv={:?} swa={:?} pesos={:.2}GB archivo={:.2}GB exps={:.2}GB tools={} proyector={}",
                p.file_name().unwrap().to_string_lossy(), i.arch, i.block_count, i.context_length, i.quant,
                i.params_total as f64 / 1e9, i.params_active as f64 / 1e9, i.expert_used_count, i.expert_count,
                i.head_count_kv.first(), i.sliding_window, i.weights_bytes as f64 / 1073741824.0, i.file_size as f64 / 1073741824.0,
                i.experts_bytes() as f64 / 1073741824.0, i.supports_tools, i.is_projector
            );
            assert!(i.is_projector || i.block_count > 0);
            // Los pesos leídos deben cuadrar con el tamaño del archivo (±3 %).
            if !i.is_projector {
                let ratio = i.weights_bytes as f64 / i.file_size as f64;
                assert!(ratio > 0.97 && ratio <= 1.0, "{f}: pesos/archivo = {ratio}");
            }
        }
    }
}
