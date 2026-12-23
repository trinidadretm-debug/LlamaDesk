//! Telemetría barata: un único bucle en Rust que lee GPU (NVML/DXGI), CPU/RAM (sysinfo)
//! y el motor, y envía al frontend solo lo que cambió.
//! Intervalo: el configurado con la ventana activa, 5 s en segundo plano y pausa si está minimizada
//! (salvo que el modo servidor esté activo).

pub mod cpu_ram;
pub mod gpu_dxgi;
pub mod gpu_nvml;
pub mod inference_metrics;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use serde_json::{Map, Value};
use tauri::{AppHandle, Emitter, Manager};

use crate::engine::sidecar::{EngineManager, Status};

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub vendor: String,
    pub util: Option<f32>,
    pub vram_total: u64,
    pub vram_used: u64,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub clock_mhz: Option<u32>,
    /// true si los datos son aproximados (DXGI).
    pub approximate: bool,
}

/// Última lectura de hardware (la usan el estimador y la autoasignación).
#[derive(Debug, Clone, Default)]
pub struct HwSnapshot {
    pub gpus: Vec<GpuInfo>,
    pub ram_total: u64,
    pub ram_available: u64,
    /// RAM de llama-server (se libera al cambiar de modelo).
    pub engine_ram: u64,
    pub physical_cores: usize,
    pub logical_cores: usize,
}

pub struct Telemetry {
    pub interval_ms: AtomicU64,
    /// El modo servidor necesita telemetría aunque la ventana esté minimizada.
    pub server_active: AtomicBool,
    /// La interfaz pide el estado completo (p. ej. al abrirse): el próximo tick lo envía todo.
    pub resend: AtomicBool,
    /// VRAM usada sin ningún motor cargado (otras apps). En Windows (WDDM) NVML no da la VRAM
    /// por proceso, así que se usa esta referencia para saber cuánta ocupa el modelo.
    pub baseline_vram: AtomicU64,
    pub last: Mutex<HwSnapshot>,
    nvml: Option<gpu_nvml::NvmlGpu>,
    cpu: Mutex<cpu_ram::CpuRam>,
}

impl Telemetry {
    pub fn new(interval_ms: u64) -> Arc<Self> {
        let t = Arc::new(Self {
            interval_ms: AtomicU64::new(interval_ms.clamp(250, 10_000)),
            server_active: AtomicBool::new(false),
            resend: AtomicBool::new(true),
            baseline_vram: AtomicU64::new(0),
            last: Mutex::new(HwSnapshot::default()),
            nvml: gpu_nvml::NvmlGpu::init(),
            cpu: Mutex::new(cpu_ram::CpuRam::new()),
        });
        t.read_hw(&[]);
        t
    }

    pub fn gpus(&self) -> Vec<GpuInfo> {
        match &self.nvml {
            Some(n) => n.read(),
            None => gpu_dxgi::read(),
        }
    }

    /// Lee GPU/CPU/RAM y actualiza la instantánea compartida.
    pub fn read_hw(&self, engine_pids: &[u32]) -> (Vec<GpuInfo>, cpu_ram::CpuRamSample) {
        let gpus = self.gpus();
        let (cpu, avail) = {
            let mut c = self.cpu.lock().unwrap();
            let s = c.sample(engine_pids);
            let a = c.available_memory();
            (s, a)
        };
        *self.last.lock().unwrap() = HwSnapshot {
            gpus: gpus.clone(),
            ram_total: cpu.ram_total,
            ram_available: avail,
            engine_ram: cpu.engine_ram,
            physical_cores: cpu.physical_cores,
            logical_cores: cpu.logical_cores,
        };
        (gpus, cpu)
    }

    /// VRAM ocupada por estos procesos; si el sistema no la da por proceso, se calcula con la
    /// referencia tomada sin motor cargado.
    pub fn process_vram(&self, pids: &[u32]) -> u64 {
        if pids.is_empty() {
            return 0;
        }
        let direct = self.nvml.as_ref().map(|n| n.process_vram(pids)).unwrap_or(0);
        if direct > 0 {
            return direct;
        }
        let base = self.baseline_vram.load(Ordering::Relaxed);
        let used = self.last.lock().unwrap().gpus.first().map(|g| g.vram_used).unwrap_or(0);
        if base > 0 { used.saturating_sub(base) } else { 0 }
    }

    pub fn snapshot(&self) -> HwSnapshot {
        self.last.lock().unwrap().clone()
    }

    pub fn spawn(self: &Arc<Self>, app: AppHandle, engine: Arc<EngineManager>) {
        let me = self.clone();
        tauri::async_runtime::spawn(async move {
            let mut prev = Map::new();
            let mut inf = inference_metrics::InferenceReader::default();
            loop {
                let (visible, focused) = app
                    .get_webview_window("main")
                    .map(|w| (w.is_visible().unwrap_or(true) && !w.is_minimized().unwrap_or(false), w.is_focused().unwrap_or(true)))
                    .unwrap_or((true, true));
                let server = me.server_active.load(Ordering::Relaxed);
                let wait = if !visible && !server {
                    tokio::time::sleep(Duration::from_millis(1000)).await;
                    continue;
                } else if focused {
                    me.interval_ms.load(Ordering::Relaxed)
                } else {
                    // A la vista junto a otro programa (p. ej. un editor que usa el servidor): en vivo también.
                    me.interval_ms.load(Ordering::Relaxed).max(if visible { 1000 } else { 5000 })
                };

                let pids = engine.pids();
                let no_engine = pids.is_empty();
                let me2 = me.clone();
                let (gpus, cpu) = tauri::async_runtime::spawn_blocking(move || me2.read_hw(&pids)).await.unwrap_or_default();
                if no_engine {
                    if let Some(g) = gpus.first() {
                        me.baseline_vram.store(g.vram_used, Ordering::Relaxed);
                    }
                }
                let st = engine.state();
                let inference = match (st.status, engine.base_url()) {
                    (Status::Ready, Some(base)) => Some(inf.sample(engine.http(), &base).await),
                    _ => None,
                };

                let tick = serde_json::json!({
                    "gpus": gpus,
                    "cpu": cpu,
                    "inference": inference,
                    "engine": {
                        "status": st.status,
                        "offload": st.offload,
                        "partialLayers": st.partial_layers,
                        "modelMib": st.model_mib,
                        "modelGpuMib": st.model_gpu_mib,
                        "nCtx": st.n_ctx,
                        "cacheType": arg_value(&st.args, &["-ctk", "--cache-type-k"]),
                        "flashAttn": arg_value(&st.args, &["-fa", "--flash-attn"]),
                        "threads": arg_value(&st.args, &["-t", "--threads"]),
                        "nCpuMoe": arg_value(&st.args, &["-ncmoe", "--n-cpu-moe"]),
                        "cpuMoe": st.args.iter().any(|a| a == "-cmoe" || a == "--cpu-moe"),
                    },
                    "intervalMs": wait,
                });
                // Solo las claves que cambiaron (o todo, si la interfaz lo pidió).
                if me.resend.swap(false, Ordering::Relaxed) {
                    prev.clear();
                }
                let mut diff = Map::new();
                if let Value::Object(obj) = tick {
                    for (k, v) in obj {
                        if prev.get(&k) != Some(&v) {
                            diff.insert(k.clone(), v.clone());
                            prev.insert(k, v);
                        }
                    }
                }
                if !diff.is_empty() {
                    let _ = app.emit("telemetry://tick", Value::Object(diff));
                }
                tokio::time::sleep(Duration::from_millis(wait)).await;
            }
        });
    }
}

fn arg_value(args: &[String], names: &[&str]) -> Option<String> {
    args.windows(2).find(|w| names.contains(&w[0].as_str())).map(|w| w[1].clone())
}
