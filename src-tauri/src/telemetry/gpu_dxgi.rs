//! Respaldo para GPUs AMD/Intel en Windows: memoria de vídeo por DXGI.
//! DXGI no da el uso global de la GPU; la VRAM usada se aproxima como total − presupuesto disponible.

use super::GpuInfo;

#[cfg(windows)]
pub fn read() -> Vec<GpuInfo> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };

    let mut out = Vec::new();
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return out };
        let mut i = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(i) {
            i += 1;
            let Ok(desc) = adapter.GetDesc1() else { continue };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                continue;
            }
            let vendor = match desc.VendorId {
                0x10DE => "nvidia",
                0x1002 | 0x1022 => "amd",
                0x8086 => "intel",
                _ => "otra",
            };
            let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_string();
            let total = desc.DedicatedVideoMemory as u64;
            let mut used = 0u64;
            if let Ok(a3) = adapter.cast::<IDXGIAdapter3>() {
                let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                if a3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info).is_ok() {
                    used = total.saturating_sub(info.Budget);
                }
            }
            if total < 256 * 1024 * 1024 {
                continue; // gráficas integradas sin memoria dedicada útil
            }
            out.push(GpuInfo {
                index: out.len() as u32,
                name,
                vendor: vendor.into(),
                util: None,
                vram_total: total,
                vram_used: used,
                temp_c: None,
                power_w: None,
                clock_mhz: None,
                approximate: true,
            });
        }
    }
    out
}

#[cfg(not(windows))]
pub fn read() -> Vec<GpuInfo> {
    Vec::new()
}
