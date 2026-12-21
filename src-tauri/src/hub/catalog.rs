//! Detalle de un repo para la pestaña Descargar: una fila por cuantización con sus etiquetas
//! (visión, MoE, cuantización, tamaño, compatibilidad, solo-ik) y la recomendada para este equipo.

use std::collections::BTreeMap;

use serde::Serialize;

use super::hf_api::{self, RepoFile};
use crate::estimator::{self, EstimateInput, Estimate, Fit};
use crate::gguf::model_info::ModelInfo;
use crate::gguf::quant::{self, QuantInfo};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MmprojOption {
    pub repo: String,
    pub path: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub kind: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantEntry {
    /// Nombre visible (sin sufijo de partes).
    pub name: String,
    pub files: Vec<RepoFile>,
    pub size: u64,
    pub quant: Option<QuantInfo>,
    pub estimate: Option<Estimate>,
    /// Estimación incluyendo el proyector de visión elegido.
    pub mmproj: Option<MmprojOption>,
    pub mmproj_note: Option<String>,
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RepoDetail {
    pub repo: String,
    pub entries: Vec<QuantEntry>,
    pub mmprojs: Vec<MmprojOption>,
    pub vision: bool,
    pub moe: bool,
    pub info: Option<ModelInfo>,
    pub info_error: Option<String>,
}

fn is_split_part(name: &str) -> Option<(String, u32, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let i = stem.rfind("-of-")?;
    let total: u32 = stem.get(i + 4..)?.parse().ok()?;
    let part: u32 = stem.get(i.checked_sub(5)?..i)?.parse().ok()?;
    (stem.as_bytes().get(i - 6) == Some(&b'-')).then(|| (stem[..i - 6].to_string(), part, total))
}

pub fn mmproj_kind(path: &str) -> String {
    let up = path.to_ascii_uppercase();
    if up.contains("BF16") {
        "bf16".into()
    } else if up.contains("F16") {
        "f16".into()
    } else if up.contains("Q8") {
        "q8_0".into()
    } else if up.contains("F32") {
        "f32".into()
    } else {
        "otro".into()
    }
}

/// Agrupa los GGUF del árbol: modelos (uniendo partes) y proyectores.
pub fn group(repo: &str, files: &[RepoFile]) -> (Vec<QuantEntry>, Vec<MmprojOption>) {
    let mut models: BTreeMap<String, Vec<RepoFile>> = BTreeMap::new();
    let mut mmprojs = Vec::new();
    for f in files.iter().filter(|f| f.path.to_ascii_lowercase().ends_with(".gguf")) {
        let fname = f.path.rsplit('/').next().unwrap_or(&f.path);
        if fname.to_ascii_lowercase().contains("mmproj") {
            mmprojs.push(MmprojOption { repo: repo.into(), path: f.path.clone(), size: f.size, sha256: f.sha256.clone(), kind: mmproj_kind(fname) });
            continue;
        }
        if crate::gguf::is_helper_file(fname) {
            continue;
        }
        let key = match is_split_part(&f.path) {
            Some((base, _, _)) => base,
            None => f.path.trim_end_matches(".gguf").to_string(),
        };
        models.entry(key).or_default().push(f.clone());
    }
    let entries = models
        .into_iter()
        .map(|(key, mut files)| {
            files.sort_by(|a, b| a.path.cmp(&b.path));
            let name = key.rsplit('/').next().unwrap_or(&key).to_string();
            QuantEntry {
                quant: quant::from_name(&format!("{name}.gguf")).or_else(|| quant::from_name(&key)),
                size: files.iter().map(|f| f.size).sum(),
                files,
                name,
                estimate: None,
                mmproj: None,
                mmproj_note: None,
                recommended: false,
            }
        })
        .collect();
    (entries, mmprojs)
}

/// Escala la información leída de un archivo a otra cuantización del mismo modelo (por tamaño).
pub fn scale_info(base: &ModelInfo, size: u64) -> ModelInfo {
    let mut m = base.clone();
    let from = base.weights_bytes.max(1) as f64;
    let r = size as f64 / from;
    m.layer_bytes = base.layer_bytes.iter().map(|b| (*b as f64 * r) as u64).collect();
    m.layer_expert_bytes = base.layer_expert_bytes.iter().map(|b| (*b as f64 * r) as u64).collect();
    m.other_bytes = (base.other_bytes as f64 * r) as u64;
    m.output_bytes = (base.output_bytes as f64 * r) as u64;
    m.weights_bytes = size;
    m.file_size = size;
    m
}

/// Elige el proyector según la preferencia (f16 > bf16 > q8_0) y si cabe junto al modelo.
pub fn choose_mmproj(opts: &[MmprojOption], pref: &str) -> Option<MmprojOption> {
    let order: Vec<&str> = match pref {
        "bf16" => vec!["bf16", "f16", "q8_0", "f32", "otro"],
        "q8_0" => vec!["q8_0", "f16", "bf16", "f32", "otro"],
        _ => vec!["f16", "bf16", "q8_0", "f32", "otro"],
    };
    order.iter().find_map(|k| opts.iter().find(|o| o.kind == *k)).cloned()
}

/// Rellena estimaciones, proyector elegido y la cuantización recomendada.
pub fn annotate(entries: &mut [QuantEntry], info: Option<&ModelInfo>, mmprojs: &[MmprojOption], pref: &str, inp: &EstimateInput) {
    let preferred = choose_mmproj(mmprojs, pref);
    let q8 = mmprojs.iter().find(|o| o.kind == "q8_0").cloned();
    for e in entries.iter_mut() {
        let Some(base) = info else { continue };
        let m = scale_info(base, e.size);
        let mut mm = preferred.clone();
        let mut est = estimator::estimate(&m, &EstimateInput { mmproj_bytes: mm.as_ref().map(|x| x.size).unwrap_or(0), ..inp.clone() });
        // Si con el proyector F16/BF16 deja de caber en la GPU pero con Q8 sí, usar Q8 y avisar.
        if let (Some(p), Some(q)) = (&preferred, &q8) {
            if p.kind != "q8_0" && est.fit != Fit::Gpu {
                let alt = estimator::estimate(&m, &EstimateInput { mmproj_bytes: q.size, ..inp.clone() });
                if alt.fit == Fit::Gpu {
                    est = alt;
                    mm = Some(q.clone());
                    e.mmproj_note = Some("El proyector F16 no cabe junto al modelo en la VRAM: se usará el Q8_0.".into());
                }
            }
        }
        e.estimate = Some(est);
        e.mmproj = mm;
    }
    // Recomendada: la de más bits que cabe en GPU; si ninguna, la de más bits en GPU+RAM.
    for target in [Fit::Gpu, Fit::Hybrid] {
        let best = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.estimate.as_ref().is_some_and(|x| x.fit == target) && e.quant.as_ref().is_some_and(|q| q.bits < 16.0 && !q.ik_only))
            .max_by(|a, b| {
                let ba = a.1.quant.as_ref().map(|q| q.bits).unwrap_or(0.0);
                let bb = b.1.quant.as_ref().map(|q| q.bits).unwrap_or(0.0);
                ba.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i);
        if let Some(i) = best {
            entries[i].recommended = true;
            break;
        }
    }
}

/// Repo oficial de ggml-org con el mismo modelo (para buscar el proyector si el repo no lo trae).
pub fn ggml_org_candidate(repo: &str) -> Option<String> {
    let name = repo.rsplit('/').next()?;
    let base = name.trim_end_matches("-GGUF").trim_end_matches("-gguf");
    let candidate = format!("ggml-org/{base}-GGUF");
    (candidate.to_ascii_lowercase() != repo.to_ascii_lowercase()).then_some(candidate)
}

pub fn smallest_model_file(entries: &[QuantEntry]) -> Option<&RepoFile> {
    entries.iter().filter(|e| !e.files.is_empty()).min_by_key(|e| e.size).map(|e| &e.files[0])
}

pub fn url_for(repo: &str, f: &RepoFile) -> String {
    hf_api::resolve_url(repo, &f.path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(p: &str, s: u64) -> RepoFile {
        RepoFile { path: p.into(), size: s, sha256: None }
    }

    #[test]
    fn agrupa_partes_y_proyectores() {
        let files = vec![
            f("Qwen-A3B-Q4_K_M.gguf", 100),
            f("Q8_0/Qwen-A3B-Q8_0-00001-of-00002.gguf", 60),
            f("Q8_0/Qwen-A3B-Q8_0-00002-of-00002.gguf", 50),
            f("mmproj-F16.gguf", 10),
            f("mmproj-Q8_0.gguf", 6),
            f("README.md", 1),
            f("dflash-Qwen-A3B-Q4_K_M.gguf", 2),
            f("MTP/mtp-Qwen-A3B-Q8_0.gguf", 3),
            f("imatrix_unsloth.gguf", 1),
        ];
        let (entries, mm) = group("org/Qwen-A3B-GGUF", &files);
        assert_eq!(entries.len(), 2);
        let q8 = entries.iter().find(|e| e.quant.as_ref().unwrap().name == "Q8_0").unwrap();
        assert_eq!(q8.size, 110);
        assert_eq!(smallest_model_file(&entries).unwrap().path, "Qwen-A3B-Q4_K_M.gguf");
        assert_eq!(q8.files.len(), 2);
        assert_eq!(mm.len(), 2);
        assert_eq!(choose_mmproj(&mm, "f16").unwrap().kind, "f16");
        assert_eq!(choose_mmproj(&mm, "q8_0").unwrap().kind, "q8_0");
        assert_eq!(mmproj_kind("mmproj-model-BF16.gguf"), "bf16");
        assert_eq!(ggml_org_candidate("unsloth/gemma-3-4b-it-GGUF").as_deref(), Some("ggml-org/gemma-3-4b-it-GGUF"));
        assert_eq!(ggml_org_candidate("ggml-org/gemma-3-4b-it-GGUF"), None);
    }
}
