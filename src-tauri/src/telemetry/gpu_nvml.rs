//! GPU NVIDIA por NVML (sin lanzar nvidia-smi).

use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::Nvml;

use super::GpuInfo;

pub struct NvmlGpu {
    nvml: Nvml,
}

impl NvmlGpu {
    pub fn init() -> Option<Self> {
        Nvml::init().ok().filter(|n| n.device_count().map(|c| c > 0).unwrap_or(false)).map(|nvml| Self { nvml })
    }

    /// VRAM usada por estos procesos en la GPU 0.
    pub fn process_vram(&self, pids: &[u32]) -> u64 {
        use nvml_wrapper::enums::device::UsedGpuMemory;
        let Ok(d) = self.nvml.device_by_index(0) else { return 0 };
        let mut list = d.running_compute_processes().unwrap_or_default();
        list.extend(d.running_graphics_processes().unwrap_or_default());
        list.iter()
            .filter(|p| pids.contains(&p.pid))
            .map(|p| match p.used_gpu_memory {
                UsedGpuMemory::Used(b) => b,
                UsedGpuMemory::Unavailable => 0,
            })
            .sum()
    }

    pub fn read(&self) -> Vec<GpuInfo> {
        let count = self.nvml.device_count().unwrap_or(0);
        (0..count)
            .filter_map(|i| {
                let d = self.nvml.device_by_index(i).ok()?;
                let mem = d.memory_info().ok()?;
                let util = d.utilization_rates().ok();
                Some(GpuInfo {
                    index: i,
                    name: d.name().unwrap_or_else(|_| "GPU NVIDIA".into()),
                    vendor: "nvidia".into(),
                    util: util.map(|u| u.gpu as f32),
                    vram_total: mem.total,
                    vram_used: mem.used,
                    temp_c: d.temperature(TemperatureSensor::Gpu).ok().map(|t| t as f32),
                    power_w: d.power_usage().ok().map(|mw| mw as f32 / 1000.0),
                    clock_mhz: d.clock_info(Clock::Graphics).ok(),
                    approximate: false,
                })
            })
            .collect()
    }
}
