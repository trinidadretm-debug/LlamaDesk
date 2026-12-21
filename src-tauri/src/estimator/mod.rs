//! Estimador de memoria: «¿cabe en mi GPU?» y reparto automático capas/expertos (sección 7).
//!
//! VRAM_libre = VRAM_total − VRAM_usada_por_otros − margen
//! Total      = Pesos (+ mmproj) + KV_cache + Compute_buf
//! KV_cache   = Σ capas con KV: n_ctx_eff × n_head_kv × (key_len·bK + value_len·bV)

use serde::{Deserialize, Serialize};

use crate::gguf::model_info::ModelInfo;

pub const GB: f64 = 1024.0 * 1024.0 * 1024.0;
pub const MB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Fit {
    /// 🟢 cabe entero en la GPU
    Gpu,
    /// 🟡 GPU + RAM
    Hybrid,
    /// 🟠 solo CPU/RAM
    Cpu,
    /// 🔴 no cabe
    None,
}

/// Bytes por elemento de la caché KV según su tipo.
pub fn kv_bytes(t: &str) -> f64 {
    match t.to_ascii_lowercase().as_str() {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 1.0625,
        "q5_0" => 0.6875,
        "q5_1" => 0.75,
        "q4_0" => 0.5625,
        "q4_1" => 0.625,
        "iq4_nl" => 0.5625,
        "q6_0" => 0.8125,
        _ => 2.0,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct EstimateInput {
    pub ctx: u64,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub ubatch: u64,
    pub mmproj_bytes: u64,
    pub vram_total: u64,
    pub vram_used_others: u64,
    pub ram_available: u64,
    pub margin: u64,
    /// Ancho de banda (GB/s) para la estimación de velocidad.
    pub gpu_bw_gbs: f64,
    pub ram_bw_gbs: f64,
    pub parallel: u64,
}

impl Default for EstimateInput {
    fn default() -> Self {
        Self {
            ctx: 8192,
            cache_type_k: "f16".into(),
            cache_type_v: "f16".into(),
            ubatch: 512,
            mmproj_bytes: 0,
            vram_total: 0,
            vram_used_others: 0,
            ram_available: 0,
            margin: 500 * MB,
            gpu_bw_gbs: 400.0,
            ram_bw_gbs: 50.0,
            parallel: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Estimate {
    pub fit: Fit,
    pub weights: u64,
    pub kv_cache: u64,
    pub compute: u64,
    pub total: u64,
    pub vram_free: u64,
    /// Lo que iría a la GPU con el reparto sugerido.
    pub vram_needed: u64,
    pub ram_needed: u64,
    /// Capas sugeridas en GPU (`-ngl`).
    pub gpu_layers: u32,
    pub block_count: u32,
    /// MoE: expertos de las primeras N capas a la RAM (`--n-cpu-moe`).
    pub n_cpu_moe: Option<u32>,
    pub est_tps: Option<f64>,
    pub message: String,
}

pub fn kv_cache_bytes(m: &ModelInfo, inp: &EstimateInput) -> u64 {
    let n = m.block_count as usize;
    let (kl, vl) = (m.key_length.unwrap_or(128) as f64, m.value_length.or(m.key_length).unwrap_or(128) as f64);
    let (bk, bv) = (kv_bytes(&inp.cache_type_k), kv_bytes(&inp.cache_type_v));
    let mut total = 0.0;
    for i in 0..n {
        if !m.kv_layers.get(i).copied().unwrap_or(true) {
            continue;
        }
        let full = m.full_attention_layers.get(i).copied().unwrap_or(true);
        let ctx = match (full, m.sliding_window) {
            (false, Some(w)) => (w + inp.ubatch).min(inp.ctx),
            _ => inp.ctx,
        } as f64;
        let hkv = m.head_count_kv.get(i).copied().unwrap_or(8) as f64;
        total += ctx * hkv * (kl * bk + vl * bv);
    }
    // -c es el contexto total, repartido entre los slots (-np): la KV no se multiplica.
    total.max(0.0) as u64
}

/// Búfer de cálculo aproximado (configurable con el margen).
pub fn compute_bytes(m: &ModelInfo, inp: &EstimateInput) -> u64 {
    let vocab = m.vocab_size.unwrap_or(32_000) as f64;
    let emb = m.embedding_length.unwrap_or(4096) as f64;
    let est = inp.ubatch as f64 * (vocab + emb * 4.0) * 4.0 + 200.0 * MB as f64;
    (est as u64).clamp(300 * MB, 1600 * MB)
}

/// Bytes que van a la GPU con `ngl` capas y los expertos de las primeras `cpu_moe` capas en RAM.
fn gpu_bytes(m: &ModelInfo, inp: &EstimateInput, kv_total: u64, compute: u64, ngl: u32, cpu_moe: u32) -> u64 {
    let n = m.block_count.max(1);
    let ngl = ngl.min(n);
    let first_gpu = (n - ngl) as usize; // llama.cpp descarga las últimas capas
    let mut w = 0u64;
    for i in first_gpu..n as usize {
        w += m.layer_bytes.get(i).copied().unwrap_or(0);
        if (i as u32) < cpu_moe {
            w -= m.layer_expert_bytes.get(i).copied().unwrap_or(0);
        }
    }
    // La capa de salida va a la GPU cuando están todas las capas.
    if ngl == n {
        w += m.output_bytes;
    }
    let kv = kv_total * ngl as u64 / n as u64;
    let comp = if ngl > 0 { compute } else { 0 };
    let mm = if ngl > 0 { inp.mmproj_bytes } else { 0 };
    w + kv + comp + mm
}

pub fn estimate(m: &ModelInfo, inp: &EstimateInput) -> Estimate {
    let weights = if m.weights_bytes > 0 { m.weights_bytes } else { m.file_size } + inp.mmproj_bytes;
    let kv = kv_cache_bytes(m, inp);
    let compute = compute_bytes(m, inp);
    let total = weights + kv + compute;
    let vram_free = inp.vram_total.saturating_sub(inp.vram_used_others).saturating_sub(inp.margin);
    let n = m.block_count.max(1);

    let mut ngl = 0u32;
    let mut cpu_moe: Option<u32> = None;
    // Lo que iría a la GPU con todas las capas (los embeddings de entrada se quedan en la CPU).
    let full_gpu = gpu_bytes(m, inp, kv, compute, n, 0);
    let fit;
    if inp.vram_total == 0 {
        fit = if total <= inp.ram_available { Fit::Cpu } else { Fit::None };
    } else if full_gpu <= vram_free {
        fit = Fit::Gpu;
        ngl = n;
    } else if total > vram_free + inp.ram_available {
        fit = Fit::None;
    } else if m.is_moe() && m.experts_bytes() > 0 {
        // MoE: todas las capas en GPU y el mínimo de capas de expertos en RAM.
        ngl = n;
        let mut chosen = None;
        for k in 0..=n {
            if gpu_bytes(m, inp, kv, compute, n, k) <= vram_free {
                chosen = Some(k);
                break;
            }
        }
        match chosen {
            Some(k) => cpu_moe = Some(k),
            None => {
                // Ni con todos los expertos en RAM: además bajar capas.
                cpu_moe = Some(n);
                ngl = (0..=n).rev().find(|&l| gpu_bytes(m, inp, kv, compute, l, n) <= vram_free).unwrap_or(0);
            }
        }
        fit = if ngl == 0 { Fit::Cpu } else { Fit::Hybrid };
    } else {
        ngl = (0..=n).rev().find(|&l| gpu_bytes(m, inp, kv, compute, l, 0) <= vram_free).unwrap_or(0);
        fit = if ngl * 10 < n { Fit::Cpu } else { Fit::Hybrid };
    }
    let vram_needed = gpu_bytes(m, inp, kv, compute, ngl, cpu_moe.unwrap_or(0));
    let ram_needed = total.saturating_sub(vram_needed);

    // Velocidad aproximada: bytes leídos por token / ancho de banda de cada memoria.
    // Por token se leen las capas (en MoE solo los expertos activos) y la salida; los
    // embeddings de entrada solo aportan una fila, así que no cuentan.
    let used_frac = if m.is_moe() && m.expert_count > 0 { m.expert_used_count as f64 / m.expert_count as f64 } else { 1.0 };
    let first_gpu = (n - ngl.min(n)) as usize;
    let (mut gpu_read, mut cpu_read) = (0.0f64, 0.0f64);
    for i in 0..n as usize {
        let total_l = m.layer_bytes.get(i).copied().unwrap_or(0) as f64;
        let exp = m.layer_expert_bytes.get(i).copied().unwrap_or(0) as f64;
        let dense_part = total_l - exp;
        let exp_read = exp * used_frac;
        let on_gpu = i >= first_gpu;
        let exp_on_cpu = (i as u32) < cpu_moe.unwrap_or(0);
        if on_gpu {
            gpu_read += dense_part;
            if exp_on_cpu { cpu_read += exp_read } else { gpu_read += exp_read }
        } else {
            cpu_read += dense_part + exp_read;
        }
    }
    if ngl >= n && n > 0 { gpu_read += m.output_bytes as f64 } else { cpu_read += m.output_bytes as f64 }
    if m.layer_bytes.iter().all(|b| *b == 0) {
        // Sin desglose por capa (p. ej. metadatos incompletos): aproximar con el tamaño.
        let w = (m.weights_bytes.max(m.file_size)) as f64 * if m.params_total > 0 { m.params_active as f64 / m.params_total as f64 } else { 1.0 };
        if fit == Fit::Gpu { gpu_read = w } else { cpu_read = w }
    }
    let secs = gpu_read / (inp.gpu_bw_gbs.max(1.0) * GB) + cpu_read / (inp.ram_bw_gbs.max(1.0) * GB);
    let est_tps = (secs > 0.0 && fit != Fit::None).then(|| ((0.65 / secs) * 10.0).round() / 10.0);

    let gbs = |b: u64| format!("{:.1} GB", b as f64 / GB);
    let message = match fit {
        Fit::Gpu => format!("Cabe en la GPU: {} de {} libres.", gbs(vram_needed), gbs(vram_free)),
        Fit::Hybrid if cpu_moe.is_some() => format!(
            "Modelo MoE: los expertos de {} capas irán a la RAM; velocidad estimada buena porque solo {:.1} B parámetros están activos por token.",
            cpu_moe.unwrap_or(0),
            m.params_active as f64 / 1e9
        ),
        Fit::Hybrid => format!("GPU + RAM: {ngl} de {n} capas en la GPU ({} en VRAM, {} en RAM).", gbs(vram_needed), gbs(ram_needed)),
        Fit::Cpu => format!("Solo CPU/RAM: necesita {} de RAM.", gbs(total)),
        Fit::None => format!("No cabe: necesita {} y hay {} entre VRAM y RAM. Usa una cuantización menor o reduce el contexto.", gbs(total), gbs(vram_free + inp.ram_available)),
    };

    Estimate { fit, weights, kv_cache: kv, compute, total, vram_free, vram_needed, ram_needed, gpu_layers: ngl, block_count: n, n_cpu_moe: cpu_moe, est_tps, message }
}

/// Mayor contexto (entre `min` y `max`, múltiplos de 1024) que mantiene el ajuste en GPU o el mismo nivel.
pub fn best_context(m: &ModelInfo, inp: &EstimateInput, min: u64, max: u64) -> u64 {
    let max = m.context_length.map(|c| c.min(max)).unwrap_or(max);
    let mut best = min.min(max);
    let base = estimate(m, &EstimateInput { ctx: min, ..inp.clone() }).fit;
    let mut c = min;
    while c <= max {
        let e = estimate(m, &EstimateInput { ctx: c, ..inp.clone() });
        if e.fit == base && e.fit != Fit::None {
            best = c;
        } else {
            break;
        }
        c += 1024;
    }
    best
}

/// Ancho de banda aproximado de la GPU por su nombre (GB/s).
pub fn gpu_bandwidth(name: &str) -> f64 {
    let n = name.to_ascii_uppercase();
    let table: &[(&str, f64)] = &[
        ("5090", 1792.0), ("5080", 960.0), ("5070 TI", 896.0), ("5070", 672.0), ("5060 TI", 448.0), ("5060", 448.0),
        ("4090", 1008.0), ("4080", 717.0), ("4070 TI SUPER", 672.0), ("4070 TI", 504.0), ("4070 SUPER", 504.0), ("4070", 504.0), ("4060 TI", 288.0), ("4060", 272.0),
        ("3090 TI", 1008.0), ("3090", 936.0), ("3080 TI", 912.0), ("3080", 760.0), ("3070 TI", 608.0), ("3070", 448.0), ("3060 TI", 448.0), ("3060", 360.0), ("3050", 224.0),
        ("2080 TI", 616.0), ("2080", 448.0), ("2070", 448.0), ("2060", 336.0), ("1660", 192.0), ("1080 TI", 484.0), ("1080", 320.0), ("1070", 256.0),
        ("7900 XTX", 960.0), ("7900 XT", 800.0), ("7800 XT", 624.0), ("7700 XT", 432.0), ("7600", 288.0), ("6900 XT", 512.0), ("6800", 512.0), ("6700 XT", 384.0),
        ("A770", 560.0), ("A750", 512.0), ("B580", 456.0),
    ];
    table.iter().find(|(k, _)| n.contains(k)).map(|(_, v)| *v).unwrap_or(400.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(layers: u32, layer_mb: u64) -> ModelInfo {
        let n = layers as usize;
        ModelInfo {
            arch: "llama".into(),
            block_count: layers,
            head_count: Some(32),
            head_count_kv: vec![8; n],
            key_length: Some(128),
            value_length: Some(128),
            embedding_length: Some(4096),
            vocab_size: Some(128_000),
            full_attention_layers: vec![true; n],
            kv_layers: vec![true; n],
            layer_bytes: vec![layer_mb * MB; n],
            layer_expert_bytes: vec![0; n],
            other_bytes: 500 * MB,
            output_bytes: 250 * MB,
            weights_bytes: layer_mb * MB * layers as u64 + 500 * MB,
            params_total: 8_000_000_000,
            params_active: 8_000_000_000,
            ..Default::default()
        }
    }

    fn gpu(vram_gb: u64, ram_gb: u64) -> EstimateInput {
        EstimateInput { vram_total: vram_gb * 1024 * MB, ram_available: ram_gb * 1024 * MB, ..Default::default() }
    }

    #[test]
    fn kv_cache_formula() {
        // 32 capas × 8192 ctx × 8 cabezas × (128+128) × 2 bytes = 1 GiB
        let m = dense(32, 100);
        let kv = kv_cache_bytes(&m, &EstimateInput { ctx: 8192, ..Default::default() });
        assert_eq!(kv, 1024 * MB);
        let q8 = kv_cache_bytes(&m, &EstimateInput { ctx: 8192, cache_type_k: "q8_0".into(), cache_type_v: "q8_0".into(), ..Default::default() });
        assert_eq!(q8, (1024.0 * MB as f64 * 1.0625 / 2.0) as u64);
    }

    #[test]
    fn swa_reduce_kv() {
        let mut m = dense(12, 100);
        m.sliding_window = Some(1024);
        m.full_attention_layers = (0..12).map(|i| (i + 1) % 6 == 0).collect();
        let full = kv_cache_bytes(&dense(12, 100), &EstimateInput { ctx: 32768, ..Default::default() });
        let swa = kv_cache_bytes(&m, &EstimateInput { ctx: 32768, ..Default::default() });
        assert!(swa < full / 3, "SWA {swa} vs {full}");
    }

    #[test]
    fn clasificacion_densa() {
        let m = dense(32, 140); // ~4.9 GB
        assert_eq!(estimate(&m, &gpu(8, 32)).fit, Fit::Gpu);
        let e = estimate(&m, &gpu(4, 32));
        assert_eq!(e.fit, Fit::Hybrid);
        assert!(e.gpu_layers > 0 && e.gpu_layers < 32);
        assert!(e.vram_needed <= e.vram_free);
        assert_eq!(estimate(&m, &gpu(0, 32)).fit, Fit::Cpu);
        assert_eq!(estimate(&m, &gpu(2, 2)).fit, Fit::None);
    }

    #[test]
    fn moe_manda_expertos_a_ram() {
        let mut m = dense(48, 330); // ~16 GB
        m.expert_count = 128;
        m.expert_used_count = 8;
        m.layer_expert_bytes = vec![300 * MB; 48];
        m.params_total = 30_000_000_000;
        m.params_active = 3_000_000_000;
        let e = estimate(&m, &gpu(8, 64));
        assert_eq!(e.fit, Fit::Hybrid);
        assert_eq!(e.gpu_layers, 48, "todas las capas en GPU");
        let k = e.n_cpu_moe.unwrap();
        assert!(k > 0 && k < 48, "k = {k}");
        assert!(e.vram_needed <= e.vram_free);
        // el mínimo: con una capa menos de expertos en RAM ya no cabe
        let inp = gpu(8, 64);
        let kv = kv_cache_bytes(&m, &inp);
        let c = compute_bytes(&m, &inp);
        assert!(gpu_bytes(&m, &inp, kv, c, 48, k - 1) > e.vram_free);
        assert!(e.message.contains("MoE"));
        assert!(e.est_tps.unwrap() > 0.0);
    }

    #[test]
    fn velocidad_estimada_razonable() {
        // ~4.6 GB en GPU a 608 GB/s → del orden de 80–90 tok/s (no 10).
        let mut m = dense(32, 140);
        m.other_bytes = 3000 * MB;
        let e = estimate(&m, &EstimateInput { gpu_bw_gbs: 608.0, ..gpu(8, 32) });
        let t = e.est_tps.unwrap();
        assert!(t > 60.0 && t < 130.0, "tps = {t}");
    }

    #[test]
    fn embeddings_de_entrada_no_cuentan_en_gpu() {
        // Modelo con embeddings por capa enormes fuera de los bloques (como gemma-4 E4B).
        let mut m = dense(42, 50);
        m.other_bytes = 3000 * MB;
        m.weights_bytes = 42 * 50 * MB + 3000 * MB;
        let e = estimate(&m, &gpu(6, 32));
        assert_eq!(e.fit, Fit::Gpu, "{}", e.message);
        assert!(e.vram_needed < e.total);
    }

    #[test]
    fn contexto_maximo() {
        let mut m = dense(32, 140);
        m.context_length = Some(131072);
        let c = best_context(&m, &gpu(8, 32), 8192, 32768);
        assert!((8192..=32768).contains(&c));
        assert_eq!(c % 1024, 0);
        assert_eq!(gpu_bandwidth("NVIDIA GeForce RTX 3070 Ti"), 608.0);
    }
}
