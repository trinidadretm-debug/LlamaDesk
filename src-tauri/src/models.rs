//! Escaneo sencillo de modelos `.gguf` en las carpetas configuradas.
//! (La lectura completa del encabezado GGUF llega en la fase 4.)

use std::path::{Path, PathBuf};

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalModel {
    pub path: String,
    pub name: String,
    pub dir: String,
    pub size: u64,
    pub parts: u32,
    pub mmproj: Option<String>,
    pub moe_hint: bool,
    pub ik_only: bool,
}

/// "-00001-of-00003" → Some((1, 3))
fn split_part(stem: &str) -> Option<(u32, u32)> {
    let i = stem.rfind("-of-")?;
    let total = stem.get(i + 4..)?.parse().ok()?;
    let part = stem.get(i.checked_sub(5)?..i)?.parse().ok()?;
    if stem.as_bytes().get(i.checked_sub(6)?) != Some(&b'-') {
        return None;
    }
    Some((part, total))
}

fn is_aux(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("mmproj") || crate::gguf::is_helper_file(&l)
}

/// Tamaños que aparecen en un nombre («26b», «a4b», «e4b», «35b»…).
fn size_tokens(name: &str) -> Vec<String> {
    name.to_ascii_lowercase()
        .split(['-', '_', ' '])
        .filter(|t| {
            let n = t.strip_prefix(['a', 'e']).unwrap_or(t);
            n.strip_suffix(['b', 'm']).is_some_and(|d| d.starts_with(|c: char| c.is_ascii_digit()) && d.chars().all(|c| c.is_ascii_digit() || c == '.'))
        })
        .map(str::to_string)
        .collect()
}

/// Un proyector que indica tamaño («mmproj-gemma-4-26B-A4B…») solo sirve a modelos de ese tamaño.
pub fn mmproj_fits(mmproj: &Path, model_name: &str) -> bool {
    let model = size_tokens(model_name);
    let stem = mmproj.file_stem().and_then(|f| f.to_str()).unwrap_or("");
    model.is_empty() || size_tokens(stem).iter().all(|t| model.contains(t))
}

/// Elige el proyector de visión de la carpeta: F16 > BF16 > Q8 > cualquiera.
pub fn pick_mmproj(dir: &Path, model_name: &str) -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.to_ascii_lowercase().contains("mmproj"))
                && mmproj_fits(p, model_name)
        })
        .collect();
    if cands.is_empty() {
        return None;
    }
    // Si hay proyectores de varios modelos en la misma carpeta, preferir el que comparte nombre.
    let base = model_name.to_ascii_lowercase();
    let family: String = base.split(['-', '_']).take(2).collect::<Vec<_>>().join("-");
    let matching: Vec<PathBuf> = cands
        .iter()
        .filter(|p| p.to_string_lossy().to_ascii_lowercase().replace('_', "-").contains(&family))
        .cloned()
        .collect();
    if !matching.is_empty() {
        cands = matching;
    } else if cands.len() > 1 {
        // Varios proyectores ajenos: no adivinar.
        let generic: Vec<PathBuf> = cands
            .iter()
            .filter(|p| {
                let f = p.file_stem().and_then(|f| f.to_str()).unwrap_or("").to_ascii_lowercase();
                matches!(f.as_str(), "mmproj-f16" | "mmproj-bf16" | "mmproj-q8_0" | "mmproj-model-f16" | "mmproj")
            })
            .cloned()
            .collect();
        if generic.is_empty() {
            return None;
        }
        cands = generic;
    }
    let rank = |p: &PathBuf| {
        let f = p.to_string_lossy().to_ascii_uppercase();
        if f.contains("F16") && !f.contains("BF16") { 0 } else if f.contains("BF16") { 1 } else if f.contains("Q8") { 2 } else { 3 }
    };
    cands.sort_by_key(rank);
    cands.into_iter().next()
}

pub fn scan(dirs: &[String]) -> Vec<LocalModel> {
    let mut out = Vec::new();
    for d in dirs {
        walk(Path::new(d), 0, &mut out);
    }
    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    out.dedup_by(|a, b| a.path.eq_ignore_ascii_case(&b.path));
    out
}

fn walk(dir: &Path, depth: u32, out: &mut Vec<LocalModel>) {
    if depth > 4 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<PathBuf> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, depth + 1, out);
        } else if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            files.push(p);
        }
    }
    for p in &files {
        let fname = p.file_name().and_then(|f| f.to_str()).unwrap_or("").to_string();
        if is_aux(&fname) {
            continue;
        }
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        let (name, size, parts) = match split_part(&stem) {
            Some((1, total)) => {
                let prefix = &stem[..stem.len() - format!("-00001-of-{:05}", total).len()];
                let size: u64 = files
                    .iter()
                    .filter(|q| q.file_stem().and_then(|s| s.to_str()).is_some_and(|s| s.starts_with(prefix) && split_part(s).is_some_and(|(_, t)| t == total)))
                    .filter_map(|q| q.metadata().ok().map(|m| m.len()))
                    .sum();
                (prefix.to_string(), size, total)
            }
            Some(_) => continue, // las demás partes se cuentan con la primera
            None => (stem.clone(), p.metadata().map(|m| m.len()).unwrap_or(0), 1),
        };
        if size < 1_000_000 {
            continue; // archivos de vocabulario o de prueba
        }
        out.push(LocalModel {
            path: p.to_string_lossy().into_owned(),
            mmproj: pick_mmproj(dir, &name).map(|m| m.to_string_lossy().into_owned()),
            moe_hint: crate::settings::looks_moe(&name),
            ik_only: crate::engine::ik_only_quant(&fname),
            dir: dir.to_string_lossy().into_owned(),
            name,
            size,
            parts,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partes() {
        assert_eq!(split_part("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002"), Some((1, 2)));
        assert_eq!(split_part("modelo-Q4_K_M"), None);
    }

    #[test]
    fn escaneo_y_proyector() {
        let dir = std::env::temp_dir().join(format!("llamadesk-scan-{}", crate::db::now()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let big = vec![0u8; 1_100_000];
        std::fs::write(dir.join("gemma-4-E4B-it-Q4_K_M.gguf"), &big).unwrap();
        std::fs::write(dir.join("mmproj-gemma-4-E4B-it-BF16.gguf"), b"x").unwrap();
        std::fs::write(dir.join("mmproj-gemma-4-E4B-it-F16.gguf"), b"x").unwrap();
        std::fs::write(dir.join("sub").join("Big-A3B-Q4-00001-of-00002.gguf"), &big).unwrap();
        std::fs::write(dir.join("sub").join("Big-A3B-Q4-00002-of-00002.gguf"), &big).unwrap();
        let m = scan(&[dir.to_string_lossy().into_owned()]);
        assert_eq!(m.len(), 2);
        let big_m = m.iter().find(|x| x.name == "Big-A3B-Q4").unwrap();
        assert_eq!(big_m.parts, 2);
        assert_eq!(big_m.size, 2_200_000);
        assert!(big_m.moe_hint && big_m.mmproj.is_none());
        let g = m.iter().find(|x| x.name.starts_with("gemma")).unwrap();
        assert!(g.mmproj.as_ref().unwrap().contains("F16") && !g.mmproj.as_ref().unwrap().contains("BF16"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn proyectores_de_varios_modelos_en_una_carpeta() {
        let dir = std::env::temp_dir().join(format!("llamadesk-mm-{}", crate::db::now()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["mmproj-Qwen3.6-35B-A3B-F16.gguf", "mmproj-Qwen4-35B-A3B-BF16.gguf", "mmproj-gemma-4-26B-A4B-it-BF16.gguf"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let pick = |m: &str| pick_mmproj(&dir, m).map(|p| p.file_name().unwrap().to_string_lossy().into_owned());
        assert_eq!(pick("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002").as_deref(), Some("mmproj-Qwen4-35B-A3B-BF16.gguf"));
        assert_eq!(pick("Qwen3.6-35B-A3B-UD-Q3_K_XL").as_deref(), Some("mmproj-Qwen3.6-35B-A3B-F16.gguf"));
        assert_eq!(pick("gemma-4-26B-A4B-it-UD-Q3_K_XL").as_deref(), Some("mmproj-gemma-4-26B-A4B-it-BF16.gguf"));
        // El de 26B no vale para el E4B aunque compartan familia.
        assert_eq!(pick("gemma-4-E4B-it-Q4_K_M"), None);
        assert!(mmproj_fits(Path::new("mmproj-model-f16.gguf"), "gemma-4-E4B-it-Q4_K_M"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
