//! Motor llama.cpp oficial (ggml-org/llama.cpp).

use super::args_builder::{common_args, Args, LoadParams};
use super::flags_detect::EngineFlags;
use super::{Engine, EngineKind};

pub struct Official;

impl Engine for Official {
    fn kind(&self) -> EngineKind {
        EngineKind::Official
    }

    fn build_args(&self, p: &LoadParams, flags: &EngineFlags, host: &str, port: u16, alias: &str) -> (Vec<String>, Vec<String>) {
        let mut a = Args::new(flags);
        common_args(&mut a, p, host, port, alias);
        // El nivel por defecto (3) ya no dice cuántas capas van a la GPU; el 4 sí.
        a.push(&["-lv", "--verbosity"], Some("4".into()));
        if p.cpu_moe {
            a.push(&["-cmoe", "--cpu-moe"], None);
        } else if let Some(n) = p.n_cpu_moe.filter(|n| *n > 0) {
            a.push(&["-ncmoe", "--n-cpu-moe"], Some(n.to_string()));
        }
        (a.out, a.skipped)
    }
}
