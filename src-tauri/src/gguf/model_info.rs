//! Información útil de un modelo a partir de su encabezado GGUF.

use serde::{Deserialize, Serialize};

use super::parser::{GgufHeader, MetaValue};
use super::quant;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelInfo {
    pub arch: String,
    pub name: Option<String>,
    pub size_label: Option<String>,
    pub quant: Option<String>,
    pub quant_bits: Option<f32>,
    pub quant_note: Option<String>,
    pub ik_only: bool,
    pub unsloth_dynamic: bool,
    pub params_total: u64,
    /// Parámetros activos por token (MoE); igual al total en modelos densos.
    pub params_active: u64,
    pub context_length: Option<u64>,
    pub block_count: u32,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    /// Cabezas KV por capa (expandido a `block_count` elementos).
    pub head_count_kv: Vec<u64>,
    pub key_length: Option<u64>,
    pub value_length: Option<u64>,
    pub expert_count: u64,
    pub expert_used_count: u64,
    pub sliding_window: Option<u64>,
    /// Capas con atención completa (las demás son SWA o recurrentes).
    pub full_attention_layers: Vec<bool>,
    /// Capas que tienen caché KV (en híbridos con Mamba/SSM no todas).
    pub kv_layers: Vec<bool>,
    pub vocab_size: Option<u64>,
    pub has_chat_template: bool,
    pub supports_tools: bool,
    pub supports_thinking: bool,
    /// El propio archivo es un proyector de visión (mmproj).
    pub is_projector: bool,
    pub split_count: u32,
    /// Bytes de pesos de los tensores leídos.
    pub weights_bytes: u64,
    /// Bytes por capa (índice = número de bloque).
    pub layer_bytes: Vec<u64>,
    /// Bytes de expertos por capa (tensores *_exps).
    pub layer_expert_bytes: Vec<u64>,
    /// Bytes fuera de las capas (embeddings, salida…).
    pub other_bytes: u64,
    pub output_bytes: u64,
    pub file_size: u64,
}

impl ModelInfo {
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }
    pub fn experts_bytes(&self) -> u64 {
        self.layer_expert_bytes.iter().sum()
    }
}

fn block_of(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    rest.split('.').next()?.parse().ok()
}

pub fn from_header(h: &GgufHeader, file_name: &str, file_size: u64) -> ModelInfo {
    let m = &h.meta;
    let arch = m.get("general.architecture").and_then(MetaValue::as_str).unwrap_or("desconocida").to_string();
    let k = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| m.get(&k(s)).and_then(MetaValue::as_u64);
    let block_count = u("block_count").unwrap_or(0) as u32;
    let n = block_count as usize;

    let per_layer = |key: &str| -> Vec<u64> {
        match m.get(&k(key)) {
            Some(MetaValue::Nums(v)) => {
                let mut out: Vec<u64> = v.iter().map(|x| *x as u64).collect();
                out.resize(n, out.last().copied().unwrap_or(0));
                out
            }
            Some(v) => vec![v.as_u64().unwrap_or(0); n],
            None => vec![],
        }
    };
    let head_count = match m.get(&k("attention.head_count")) {
        Some(MetaValue::Nums(v)) => v.iter().cloned().fold(0.0, f64::max) as u64,
        Some(v) => v.as_u64().unwrap_or(0),
        None => 0,
    };
    let mut head_count_kv = per_layer("attention.head_count_kv");
    if head_count_kv.is_empty() {
        head_count_kv = vec![head_count; n];
    }
    let emb = u("embedding_length");
    let key_length = u("attention.key_length").or_else(|| emb.zip(Some(head_count)).filter(|(_, h)| *h > 0).map(|(e, h)| e / h));
    let value_length = u("attention.value_length").or(key_length);

    // SWA: patrón explícito por capa, o "cada N capas una global".
    let sliding_window = u("attention.sliding_window").filter(|w| *w > 0);
    let mut full_attention_layers = vec![true; n];
    if sliding_window.is_some() {
        match m.get(&k("attention.sliding_window_pattern")) {
            Some(MetaValue::Nums(v)) if !v.is_empty() => {
                // true = capa SWA en el formato por capa de llama.cpp
                for (i, f) in full_attention_layers.iter_mut().enumerate() {
                    *f = v.get(i).map(|x| *x == 0.0).unwrap_or(true);
                }
            }
            Some(v) => {
                if let Some(p) = v.as_u64().filter(|p| *p > 1) {
                    for (i, f) in full_attention_layers.iter_mut().enumerate() {
                        *f = (i as u64 + 1) % p == 0;
                    }
                }
            }
            None => {
                if arch.starts_with("gemma") {
                    for (i, f) in full_attention_layers.iter_mut().enumerate() {
                        *f = (i + 1) % 6 == 0;
                    }
                }
            }
        }
    }
    // Híbridos (atención + SSM): solo algunas capas tienen KV.
    let mut kv_layers = vec![true; n];
    if let Some(iv) = u("full_attention_interval").filter(|v| *v > 1) {
        for (i, f) in kv_layers.iter_mut().enumerate() {
            *f = (i as u64 + 1) % iv == 0;
        }
    } else if head_count_kv.iter().any(|h| *h == 0) && head_count_kv.iter().any(|h| *h > 0) {
        for (i, f) in kv_layers.iter_mut().enumerate() {
            *f = head_count_kv[i] > 0;
        }
    }

    let mut layer_bytes = vec![0u64; n];
    let mut layer_expert_bytes = vec![0u64; n];
    let mut other = 0u64;
    let mut output_bytes = 0u64;
    let mut params_total = 0u64;
    let mut expert_params = 0u64;
    for t in &h.tensors {
        let elems: u64 = t.dims.iter().product();
        params_total += elems;
        let is_exp = t.name.contains("_exps");
        if is_exp {
            expert_params += elems;
        }
        match block_of(&t.name) {
            Some(b) if b < n => {
                layer_bytes[b] += t.bytes;
                if is_exp {
                    layer_expert_bytes[b] += t.bytes;
                }
            }
            _ => {
                other += t.bytes;
                if t.name.starts_with("output") {
                    output_bytes += t.bytes;
                }
            }
        }
    }
    let expert_count = u("expert_count").unwrap_or(0);
    let expert_used_count = u("expert_used_count").unwrap_or(0);
    let params_active = if expert_count > 1 && expert_used_count > 0 {
        params_total - expert_params + expert_params * expert_used_count / expert_count
    } else {
        params_total
    };

    let template = m.get("tokenizer.chat_template").and_then(MetaValue::as_str).unwrap_or("");
    let q = quant::from_name(file_name).or_else(|| {
        m.get("general.file_type").and_then(MetaValue::as_u64).and_then(quant::from_file_type).and_then(quant::info_for)
    });
    let weights_bytes: u64 = h.tensors.iter().map(|t| t.bytes).sum();

    ModelInfo {
        name: m.get("general.name").and_then(MetaValue::as_str).map(String::from),
        size_label: m.get("general.size_label").and_then(MetaValue::as_str).map(String::from),
        quant: q.as_ref().map(|q| q.name.clone()),
        quant_bits: q.as_ref().map(|q| q.bits),
        quant_note: q.as_ref().map(|q| q.note.to_string()),
        ik_only: q.as_ref().is_some_and(|q| q.ik_only),
        unsloth_dynamic: q.as_ref().is_some_and(|q| q.unsloth_dynamic),
        params_total,
        params_active,
        context_length: u("context_length"),
        block_count,
        embedding_length: emb,
        head_count: Some(head_count).filter(|h| *h > 0),
        head_count_kv,
        key_length,
        value_length,
        expert_count,
        expert_used_count,
        sliding_window,
        full_attention_layers,
        kv_layers,
        vocab_size: match m.get("tokenizer.ggml.tokens") {
            Some(MetaValue::Len(n)) => Some(*n),
            _ => u("vocab_size"),
        },
        has_chat_template: !template.is_empty(),
        supports_tools: template.contains("tools") || template.contains("tool_call"),
        supports_thinking: template.contains("<think>") || template.contains("enable_thinking") || template.contains("reasoning"),
        is_projector: arch == "clip" || m.contains_key("clip.has_vision_encoder") || m.contains_key("clip.vision.image_size"),
        split_count: m.get("split.count").and_then(MetaValue::as_u64).unwrap_or(1) as u32,
        weights_bytes,
        layer_bytes,
        layer_expert_bytes,
        other_bytes: other,
        output_bytes,
        arch,
        file_size,
    }
}

/// Une la información de las partes de un modelo dividido (tensores repartidos).
pub fn merge_parts(mut first: ModelInfo, others: &[ModelInfo]) -> ModelInfo {
    for o in others {
        for (i, b) in o.layer_bytes.iter().enumerate() {
            if let Some(x) = first.layer_bytes.get_mut(i) {
                *x += b;
            }
        }
        for (i, b) in o.layer_expert_bytes.iter().enumerate() {
            if let Some(x) = first.layer_expert_bytes.get_mut(i) {
                *x += b;
            }
        }
        first.other_bytes += o.other_bytes;
        first.output_bytes += o.output_bytes;
        first.weights_bytes += o.weights_bytes;
        first.params_total += o.params_total;
        first.file_size += o.file_size;
    }
    if first.is_moe() && first.expert_used_count > 0 {
        // Recalcular activos con todas las partes (aprox. por bytes de expertos).
        let exp = first.experts_bytes() as f64;
        let frac = if first.weights_bytes > 0 { exp / first.weights_bytes as f64 } else { 0.0 };
        let total = first.params_total as f64;
        first.params_active = (total * (1.0 - frac) + total * frac * first.expert_used_count as f64 / first.expert_count as f64) as u64;
    } else {
        first.params_active = first.params_total;
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::parser::{parse, tests::build_gguf};

    #[test]
    fn moe_y_swa() {
        let bytes = build_gguf(
            &[
                ("general.architecture", MetaValue::Str("qwen3moe".into())),
                ("qwen3moe.block_count", MetaValue::U64(2)),
                ("qwen3moe.attention.head_count", MetaValue::U64(32)),
                ("qwen3moe.attention.head_count_kv", MetaValue::U64(4)),
                ("qwen3moe.embedding_length", MetaValue::U64(2048)),
                ("qwen3moe.expert_count", MetaValue::U64(128)),
                ("qwen3moe.expert_used_count", MetaValue::U64(8)),
                ("tokenizer.chat_template", MetaValue::Str("{% if tools %}...<think>".into())),
            ],
            &[
                ("token_embd.weight", vec![64, 10], 0, 0),
                ("blk.0.ffn_up_exps.weight", vec![64, 128], 0, 2560),
                ("blk.0.attn_q.weight", vec![64, 64], 0, 35328),
                ("blk.1.ffn_up_exps.weight", vec![64, 128], 0, 51712),
                ("output.weight", vec![64, 10], 0, 84480),
            ],
        );
        let h = parse(&bytes, None).unwrap();
        let i = from_header(&h, "Qwen3-30B-A3B-Q4_K_M.gguf", 1);
        assert!(i.is_moe());
        assert_eq!(i.expert_used_count, 8);
        assert_eq!(i.head_count_kv, vec![4, 4]);
        assert_eq!(i.key_length, Some(64));
        assert_eq!(i.layer_expert_bytes, vec![64 * 128 * 4, 64 * 128 * 4]);
        assert!(i.params_active < i.params_total);
        assert!(i.supports_tools && i.supports_thinking);
        assert_eq!(i.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(i.output_bytes, 64 * 10 * 4);
    }
}
