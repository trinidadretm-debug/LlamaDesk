//! API pública de Hugging Face: búsqueda de modelos GGUF y árbol de archivos de un repo.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const HF: &str = "https://huggingface.co";

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoSummary {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub pipeline: Option<String>,
    pub tags: Vec<String>,
    pub gated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoFile {
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
}

fn auth(req: reqwest::RequestBuilder, token: Option<&str>) -> reqwest::RequestBuilder {
    match token {
        Some(t) if !t.is_empty() => req.bearer_auth(t),
        _ => req,
    }
}

pub async fn search(http: &reqwest::Client, q: &str, sort: &str, limit: u32, token: Option<&str>) -> Result<Vec<RepoSummary>, String> {
    let sort_key = match sort {
        "trending" => "trendingScore",
        "likes" => "likes",
        "recent" => "lastModified",
        _ => "downloads",
    };
    let limit = limit.clamp(1, 100).to_string();
    let mut params = vec![("filter", "gguf"), ("sort", sort_key), ("direction", "-1"), ("limit", limit.as_str())];
    if !q.trim().is_empty() {
        params.push(("search", q.trim()));
    }
    let r = auth(http.get(format!("{HF}/api/models")).query(&params), token)
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| format!("No se pudo conectar con Hugging Face: {e}"))?;
    if !r.status().is_success() {
        return Err(format!("Hugging Face respondió {}", r.status()));
    }
    let v: Vec<Value> = r.json().await.map_err(|e| e.to_string())?;
    Ok(v.into_iter()
        .map(|m| RepoSummary {
            id: m["id"].as_str().unwrap_or("").to_string(),
            downloads: m["downloads"].as_u64().unwrap_or(0),
            likes: m["likes"].as_u64().unwrap_or(0),
            last_modified: m["lastModified"].as_str().map(String::from),
            pipeline: m["pipeline_tag"].as_str().map(String::from),
            tags: m["tags"].as_array().map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect()).unwrap_or_default(),
            gated: m["gated"].as_bool().unwrap_or(false) || m["gated"].is_string(),
        })
        .filter(|r| !r.id.is_empty())
        .collect())
}

/// Lista recursiva de archivos del repo (rama main), con tamaño real (LFS) y SHA256.
pub async fn tree(http: &reqwest::Client, repo: &str, token: Option<&str>) -> Result<Vec<RepoFile>, String> {
    let mut url = format!("{HF}/api/models/{repo}/tree/main?recursive=true");
    let mut out = Vec::new();
    for _ in 0..20 {
        let r = auth(http.get(&url), token).timeout(Duration::from_secs(25)).send().await.map_err(|e| e.to_string())?;
        match r.status().as_u16() {
            200 => {}
            401 | 403 => return Err("Repo con acceso restringido: añade tu token de Hugging Face y acepta la licencia en su página.".into()),
            404 => return Err(format!("No existe el repo {repo}")),
            s => return Err(format!("Hugging Face respondió {s}")),
        }
        // Paginación por cabecera Link (repos con miles de archivos).
        let next = r
            .headers()
            .get("link")
            .and_then(|l| l.to_str().ok())
            .and_then(|l| l.split(',').find(|p| p.contains("rel=\"next\"")))
            .and_then(|p| p.split(';').next())
            .map(|u| u.trim().trim_start_matches('<').trim_end_matches('>').to_string());
        let v: Vec<Value> = r.json().await.map_err(|e| e.to_string())?;
        for f in v {
            if f["type"] != "file" {
                continue;
            }
            out.push(RepoFile {
                path: f["path"].as_str().unwrap_or("").to_string(),
                size: f["lfs"]["size"].as_u64().or_else(|| f["size"].as_u64()).unwrap_or(0),
                sha256: f["lfs"]["oid"].as_str().map(String::from),
            });
        }
        match next {
            Some(n) => url = n,
            None => break,
        }
    }
    Ok(out)
}

pub fn resolve_url(repo: &str, path: &str) -> String {
    let enc: Vec<String> = path.split('/').map(|s| s.replace(' ', "%20")).collect();
    format!("{HF}/{repo}/resolve/main/{}", enc.join("/"))
}
