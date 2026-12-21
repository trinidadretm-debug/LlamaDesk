//! CPU y RAM con una única instancia de `sysinfo` (solo se refresca lo necesario).

use std::time::Instant;

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

pub struct CpuRam {
    sys: System,
    own_pid: Pid,
    /// Procesos de la propia app (WebView2 incluido), redescubiertos cada cierto tiempo.
    own_tree: Vec<Pid>,
    last_tree_scan: Option<Instant>,
}

#[derive(Debug, Clone, Default, serde::Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CpuRamSample {
    pub cpu_total: f32,
    pub cpu_cores: Vec<f32>,
    pub cpu_name: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub ram_total: u64,
    pub ram_used: u64,
    pub app_ram: u64,
    pub app_cpu: f32,
    pub engine_ram: u64,
    pub engine_cpu: f32,
}

impl CpuRam {
    pub fn new() -> Self {
        let mut sys = System::new().expect("no se pudo iniciar sysinfo");
        sys.refresh_cpu_all();
        sys.refresh_memory();
        Self { sys, own_pid: Pid::from_u32(std::process::id()), own_tree: vec![], last_tree_scan: None }
    }

    fn scan_tree(&mut self) {
        // Lista completa de procesos solo cada 15 s: es lo caro.
        self.sys.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::nothing().with_exe(UpdateKind::Never));
        let mut tree = vec![self.own_pid];
        let mut i = 0;
        while i < tree.len() {
            let parent = tree[i];
            for (pid, p) in self.sys.processes() {
                if p.parent() == Some(parent) && !tree.contains(pid) {
                    let name = p.name().to_string_lossy().to_ascii_lowercase();
                    // El motor se mide aparte.
                    if !name.starts_with("llama-server") {
                        tree.push(*pid);
                    }
                }
            }
            i += 1;
        }
        let children: Vec<u32> = tree.iter().skip(1).map(|p| p.as_u32()).collect();
        crate::perf::lower_priority_of(&children);
        self.own_tree = tree;
        self.last_tree_scan = Some(Instant::now());
    }

    pub fn sample(&mut self, engine_pids: &[u32]) -> CpuRamSample {
        if self.last_tree_scan.is_none_or(|t| t.elapsed().as_secs() > 15) {
            self.scan_tree();
        }
        self.sys.refresh_cpu_usage();
        self.sys.refresh_memory();
        let mut pids: Vec<Pid> = self.own_tree.clone();
        pids.extend(engine_pids.iter().map(|p| Pid::from_u32(*p)));
        self.sys
            .refresh_processes_specifics(ProcessesToUpdate::Some(&pids), true, ProcessRefreshKind::nothing().with_cpu().with_memory());

        let n = self.sys.cpus().len().max(1) as f32;
        let sum = |list: &[Pid]| -> (u64, f32) {
            list.iter().filter_map(|p| self.sys.process(*p)).fold((0, 0.0), |(m, c), p| (m + p.memory(), c + p.cpu_usage() / n))
        };
        let (app_ram, app_cpu) = sum(&self.own_tree);
        let engine: Vec<Pid> = engine_pids.iter().map(|p| Pid::from_u32(*p)).collect();
        let (engine_ram, engine_cpu) = sum(&engine);

        CpuRamSample {
            cpu_total: self.sys.global_cpu_usage(),
            cpu_cores: self.sys.cpus().iter().map(|c| (c.usage() * 10.0).round() / 10.0).collect(),
            cpu_name: self.sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default(),
            physical_cores: System::physical_core_count().unwrap_or(0),
            logical_cores: self.sys.cpus().len(),
            ram_total: self.sys.total_memory(),
            ram_used: self.sys.used_memory(),
            app_ram,
            app_cpu: (app_cpu * 10.0).round() / 10.0,
            engine_ram,
            engine_cpu: (engine_cpu * 10.0).round() / 10.0,
        }
    }

    pub fn available_memory(&mut self) -> u64 {
        self.sys.refresh_memory();
        self.sys.available_memory()
    }
}
