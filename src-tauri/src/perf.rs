//! Rendimiento (sección 8.5): topología e instrucciones del CPU, prioridad de la interfaz
//! y "modo rendimiento" mientras se genera.

use std::sync::OnceLock;

use serde::Serialize;

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct CpuTopology {
    pub physical: u32,
    pub logical: u32,
    /// Núcleos de rendimiento / eficiencia (CPUs híbridas de Intel). 0/0 si no es híbrida.
    pub p_cores: u32,
    pub e_cores: u32,
    /// CPUs lógicas de los P-cores (para `--cpu-range`).
    pub p_core_cpus: Vec<u32>,
    pub numa_nodes: u32,
    pub features: Vec<String>,
}

pub fn cpu_topology() -> CpuTopology {
    static T: OnceLock<CpuTopology> = OnceLock::new();
    T.get_or_init(detect).clone()
}

fn features() -> Vec<String> {
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! feat {
            ($($name:tt => $label:expr),*) => { $( if std::arch::is_x86_feature_detected!($name) { f.push($label.to_string()); } )* };
        }
        feat!("avx" => "AVX", "avx2" => "AVX2", "fma" => "FMA", "f16c" => "F16C", "avx512f" => "AVX-512", "avx512vnni" => "AVX-512 VNNI", "avx512bf16" => "AVX-512 BF16", "avxvnni" => "AVX-VNNI");
    }
    f
}

#[cfg(windows)]
fn detect() -> CpuTopology {
    use windows::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX};

    let mut t = CpuTopology { features: features(), ..Default::default() };
    let mut cores: Vec<(u8, Vec<u32>)> = Vec::new();
    unsafe {
        let mut len = 0u32;
        let _ = GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len);
        let mut buf = vec![0u8; len as usize];
        if GetLogicalProcessorInformationEx(RelationProcessorCore, Some(buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX), &mut len).is_ok() {
            let mut off = 0usize;
            while off < len as usize {
                let info = &*(buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                let p = &info.Anonymous.Processor;
                let mut cpus = Vec::new();
                for g in 0..p.GroupCount as usize {
                    let gm = *p.GroupMask.as_ptr().add(g);
                    for bit in 0..64u32 {
                        if gm.Mask & (1usize << bit) != 0 {
                            cpus.push(gm.Group as u32 * 64 + bit);
                        }
                    }
                }
                cores.push((p.EfficiencyClass, cpus));
                off += info.Size as usize;
            }
        }
    }
    t.physical = cores.len() as u32;
    t.logical = cores.iter().map(|(_, c)| c.len() as u32).sum();
    let max_class = cores.iter().map(|(e, _)| *e).max().unwrap_or(0);
    let min_class = cores.iter().map(|(e, _)| *e).min().unwrap_or(0);
    if max_class != min_class {
        for (e, cpus) in &cores {
            if *e == max_class {
                t.p_cores += 1;
                t.p_core_cpus.extend(cpus);
            } else {
                t.e_cores += 1;
            }
        }
        t.p_core_cpus.sort();
    }
    t.numa_nodes = unsafe {
        let mut hi = 0u32;
        if windows::Win32::System::Threading::GetNumaHighestNodeNumber(&mut hi).is_ok() { hi + 1 } else { 1 }
    };
    if t.physical == 0 {
        let n = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(4);
        t.logical = n;
        t.physical = (n / 2).max(1);
    }
    t
}

#[cfg(not(windows))]
fn detect() -> CpuTopology {
    let logical = std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(4);
    CpuTopology { physical: sysinfo::System::physical_core_count().map(|c| c as u32).unwrap_or(logical / 2).max(1), logical, numa_nodes: 1, features: features(), ..Default::default() }
}

/// `--cpu-range` con los P-cores ("0-15") si la CPU es híbrida.
pub fn p_core_range() -> Option<String> {
    let t = cpu_topology();
    if t.e_cores == 0 || t.p_core_cpus.is_empty() {
        return None;
    }
    let (first, last) = (*t.p_core_cpus.first()?, *t.p_core_cpus.last()?);
    // Solo si son contiguas (lo habitual: los P-cores van primero).
    (last - first + 1 == t.p_core_cpus.len() as u32).then(|| format!("{first}-{last}"))
}

/// La interfaz en prioridad "por debajo de lo normal" para no robar CPU al motor.
pub fn lower_ui_priority() {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentProcess, SetPriorityClass, BELOW_NORMAL_PRIORITY_CLASS};
        let _ = SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    }
}

/// Si la interfaz debe ir con prioridad baja (lo fija la configuración).
pub static UI_LOW_PRIORITY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Baja la prioridad de otros procesos de la app (WebView2).
pub fn lower_priority_of(pids: &[u32]) {
    if !UI_LOW_PRIORITY.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    #[cfg(windows)]
    unsafe {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::{OpenProcess, SetPriorityClass, BELOW_NORMAL_PRIORITY_CLASS, PROCESS_SET_INFORMATION};
        for pid in pids {
            if let Ok(h) = OpenProcess(PROCESS_SET_INFORMATION, false, *pid) {
                let _ = SetPriorityClass(h, BELOW_NORMAL_PRIORITY_CLASS);
                let _ = CloseHandle(h);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = pids;
}

/// Modo rendimiento: evita la suspensión durante la generación.
pub struct PerfGuard {
    active: bool,
}

impl PerfGuard {
    pub fn start(enabled: bool) -> Self {
        #[cfg(windows)]
        if enabled {
            unsafe {
                use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
                SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
            }
        }
        Self { active: enabled }
    }
}

impl Drop for PerfGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            unsafe {
                use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS};
                SetThreadExecutionState(ES_CONTINUOUS);
            }
        }
    }
}

/// Plan de energía de alto rendimiento mientras se genera (powercfg), y vuelta al anterior.
pub mod power_plan {
    use std::sync::Mutex;

    static PREV: Mutex<Option<String>> = Mutex::new(None);
    const HIGH: &str = "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c";

    fn run(args: &[&str]) -> Option<String> {
        let mut c = std::process::Command::new("powercfg");
        c.args(args);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000);
        }
        let out = c.output().ok()?;
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    pub fn enter() {
        if !cfg!(windows) {
            return;
        }
        let mut prev = PREV.lock().unwrap();
        if prev.is_some() {
            return;
        }
        if let Some(out) = run(&["/getactivescheme"]) {
            let guid = out.split_whitespace().find(|w| w.len() == 36 && w.matches('-').count() == 4).map(String::from);
            if guid.as_deref() != Some(HIGH) {
                if let Some(g) = guid {
                    *prev = Some(g);
                    run(&["/setactive", HIGH]);
                }
            }
        }
    }

    pub fn leave() {
        if let Some(g) = PREV.lock().unwrap().take() {
            run(&["/setactive", &g]);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn topologia() {
        let t = super::cpu_topology();
        assert!(t.physical >= 1 && t.logical >= t.physical);
        assert!(t.numa_nodes >= 1);
    }
}
