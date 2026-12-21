//! Cuantizaciones: detección por nombre de archivo o `general.file_type`, bits por peso y nota de calidad.

use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct QuantInfo {
    pub name: String,
    pub bits: f32,
    pub note: &'static str,
    /// Solo funciona en ik_llama.cpp.
    pub ik_only: bool,
    /// Dinámica de Unsloth (UD-…/…_XL): puede fallar en ik_llama.cpp.
    pub unsloth_dynamic: bool,
}

/// (nombre, bits por peso, nota, solo ik)
const TABLE: &[(&str, f32, &str, bool)] = &[
    ("IQ4_KSS", 4.0, "ik · buena calidad, muy compacta", true),
    ("IQ1_KT", 1.75, "ik · extrema, calidad muy baja", true),
    ("IQ2_KT", 2.13, "ik · muy compacta", true),
    ("IQ3_KT", 3.13, "ik · compacta", true),
    ("IQ4_KT", 4.0, "ik · buena calidad", true),
    ("IQ2_KS", 2.19, "ik · muy compacta", true),
    ("IQ2_KL", 2.69, "ik · compacta", true),
    ("IQ3_KS", 3.19, "ik · compacta", true),
    ("IQ4_KS", 4.25, "ik · equilibrio muy bueno", true),
    ("IQ5_KS", 5.25, "ik · alta calidad", true),
    ("IQ2_K", 2.38, "ik · muy compacta", true),
    ("IQ3_K", 3.44, "ik · compacta", true),
    ("IQ4_K", 4.5, "ik · equilibrio muy bueno", true),
    ("IQ5_K", 5.5, "ik · alta calidad", true),
    ("IQ6_K", 6.6, "ik · casi sin pérdida", true),
    ("IQ1_S", 1.56, "extrema, calidad muy baja", false),
    ("IQ1_M", 1.75, "extrema, calidad muy baja", false),
    ("IQ2_XXS", 2.06, "muy compacta, calidad baja", false),
    ("IQ2_XS", 2.31, "muy compacta, calidad baja", false),
    ("IQ2_S", 2.5, "muy compacta", false),
    ("IQ2_M", 2.7, "compacta, calidad aceptable en modelos grandes", false),
    ("IQ3_XXS", 3.06, "compacta", false),
    ("IQ3_XS", 3.3, "compacta", false),
    ("IQ3_S", 3.44, "compacta", false),
    ("IQ3_M", 3.66, "compacta, buena para su tamaño", false),
    ("IQ4_XS", 4.25, "equilibrio muy bueno", false),
    ("IQ4_NL", 4.5, "equilibrio, buena en CPU/ARM", false),
    ("Q2_K_XL", 3.0, "dinámica, compacta", false),
    ("Q3_K_XL", 3.9, "dinámica, compacta", false),
    ("Q4_K_XL", 5.0, "dinámica, equilibrio", false),
    ("Q5_K_XL", 5.9, "dinámica, alta calidad", false),
    ("Q6_K_XL", 6.8, "dinámica, casi sin pérdida", false),
    ("Q8_K_XL", 8.8, "dinámica, prácticamente sin pérdida", false),
    ("Q2_K_S", 2.6, "muy baja calidad", false),
    ("Q2_K_L", 3.0, "baja calidad", false),
    ("Q2_K", 2.63, "muy baja calidad", false),
    ("Q3_K_S", 3.5, "baja calidad", false),
    ("Q3_K_M", 3.91, "aceptable", false),
    ("Q3_K_L", 4.27, "aceptable", false),
    ("Q4_K_S", 4.58, "buena", false),
    ("Q4_K_M", 4.89, "equilibrio recomendado", false),
    ("Q4_K_L", 5.1, "equilibrio recomendado", false),
    ("Q4_0", 4.5, "básica, rápida en CPU", false),
    ("Q4_1", 5.0, "básica", false),
    ("Q5_K_S", 5.54, "alta calidad", false),
    ("Q5_K_M", 5.7, "alta calidad", false),
    ("Q5_K_L", 5.9, "alta calidad", false),
    ("Q5_0", 5.5, "alta calidad", false),
    ("Q5_1", 6.0, "alta calidad", false),
    ("Q6_K", 6.56, "casi sin pérdida", false),
    ("Q6_K_L", 6.8, "casi sin pérdida", false),
    ("Q8_0", 8.5, "prácticamente sin pérdida", false),
    ("MXFP4", 4.25, "nativa de gpt-oss", false),
    ("TQ1_0", 1.69, "ternaria", false),
    ("TQ2_0", 2.06, "ternaria", false),
    ("BF16", 16.0, "sin cuantizar", false),
    ("F16", 16.0, "sin cuantizar", false),
    ("F32", 32.0, "sin cuantizar", false),
];

/// Detecta la cuantización en un nombre de archivo (la coincidencia más larga gana).
pub fn from_name(file_name: &str) -> Option<QuantInfo> {
    let up = file_name.to_ascii_uppercase();
    // Las que pueden fallar en ik_llama.cpp son las _XL, no todas las UD-.
    let ud = up.contains("_XL");
    let mut best: Option<(usize, &(&str, f32, &str, bool))> = None;
    for e in TABLE {
        for (i, _) in up.match_indices(e.0) {
            let before = up[..i].chars().last();
            let after = up[i + e.0.len()..].chars().next();
            let sep = |c: Option<char>| c.is_none_or(|c| !c.is_ascii_alphanumeric());
            // "Q4_K" no debe coincidir dentro de "IQ4_K": exige separador antes.
            if sep(before) && (sep(after) || after == Some('_')) {
                if best.is_none_or(|(_, b)| e.0.len() > b.0.len()) {
                    best = Some((i, e));
                }
            }
        }
    }
    let ik_r = up.contains("_R4") || up.contains("_R8");
    best.map(|(_, e)| QuantInfo { name: e.0.to_string(), bits: e.1, note: e.2, ik_only: e.3 || ik_r, unsloth_dynamic: ud })
}

/// `general.file_type` (llama_ftype) → nombre.
pub fn from_file_type(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => return None,
    })
}

pub fn info_for(name: &str) -> Option<QuantInfo> {
    from_name(&format!("-{name}."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detecta_cuantizaciones() {
        assert_eq!(from_name("Qwen3-8B-Q4_K_M.gguf").unwrap().name, "Q4_K_M");
        assert_eq!(from_name("gemma-4-E4B-it-Q4_K_M.gguf").unwrap().note, "equilibrio recomendado");
        let ud = from_name("Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf").unwrap();
        assert_eq!(ud.name, "Q3_K_XL");
        assert!(ud.unsloth_dynamic && !ud.ik_only);
        assert_eq!(from_name("DeepSeek-V3-IQ4_KS.gguf").unwrap().name, "IQ4_KS");
        assert!(from_name("DeepSeek-V3-IQ4_KS.gguf").unwrap().ik_only);
        assert_eq!(from_name("model-IQ4_XS.gguf").unwrap().name, "IQ4_XS");
        assert_eq!(from_name("model.IQ2_K.gguf").unwrap().name, "IQ2_K");
        assert_eq!(from_name("mmproj-model-f16.gguf").unwrap().name, "F16");
        assert_eq!(from_name("mmproj-BF16.gguf").unwrap().name, "BF16");
        assert!(from_name("Q4_0_R4-model.gguf").unwrap().ik_only);
        assert_eq!(from_file_type(15), Some("Q4_K_M"));
        assert!(from_name("modelo-sin-cuant.gguf").is_none());
    }
}
