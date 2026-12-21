//! Motor ik_llama.cpp (ikawrakow/ik_llama.cpp): mejor rendimiento en CPU e híbrido GPU/CPU,
//! MoE fusionado, reempaquetado en carga (-rtr), MLA y cuantizaciones IQ_K.

use super::args_builder::{common_args, Args, LoadParams};
use super::flags_detect::EngineFlags;
use super::{Engine, EngineKind};

pub struct Ik;

/// Patrón `-ot` que manda a la CPU los expertos de las capas `0..n`.
pub fn experts_to_cpu_pattern(n: u32) -> String {
    let layers: Vec<String> = (0..n).map(|i| i.to_string()).collect();
    format!(r"blk\.({})\.ffn_.*_exps\.=CPU", layers.join("|"))
}

impl Engine for Ik {
    fn kind(&self) -> EngineKind {
        EngineKind::Ik
    }

    fn build_args(&self, p: &LoadParams, flags: &EngineFlags, host: &str, port: u16, alias: &str) -> (Vec<String>, Vec<String>) {
        let mut a = Args::new(flags);
        common_args(&mut a, p, host, port, alias);

        // Expertos MoE en RAM: --cpu-moe / --n-cpu-moe si existen; si no, -ot con patrón por capa.
        if p.cpu_moe {
            if !a.flags.has("--cpu-moe") {
                a.push(&["-ot", "--override-tensor"], Some(r"\.ffn_.*_exps\.=CPU".into()));
            } else {
                a.push(&["-cmoe", "--cpu-moe"], None);
            }
        } else if let Some(n) = p.n_cpu_moe.filter(|n| *n > 0) {
            if a.flags.has("--n-cpu-moe") {
                a.push(&["-ncmoe", "--n-cpu-moe"], Some(n.to_string()));
            } else {
                a.push(&["-ot", "--override-tensor"], Some(experts_to_cpu_pattern(n)));
            }
        }

        let ik = &p.ik;
        // Las builds nuevas traen MoE fusionado activado y solo exponen -no-fmoe.
        if ik.fused_moe {
            if a.flags.has("-fmoe") || a.flags.has("--fused-moe") {
                a.push(&["-fmoe", "--fused-moe"], None);
            }
        } else if a.flags.has("--no-fused-moe") {
            a.push(&["-no-fmoe", "--no-fused-moe"], None);
        }
        if ik.run_time_repack {
            a.push(&["-rtr", "--run-time-repack"], None);
        }
        a.push_num(&["-amb", "--attention-max-batch"], ik.attn_max_batch);
        a.push_num(&["-mla", "--mla-use"], ik.mla);
        if let Some(n) = ik.offload_batch_size {
            a.push(&["-cuda", "--cuda-params"], Some(format!("offload-batch-size={n}")));
        }
        (a.out, a.skipped)
    }
}
