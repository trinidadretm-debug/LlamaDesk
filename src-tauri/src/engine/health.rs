//! Salud del servidor y clasificación de fallos a partir del log.

use std::time::Duration;

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    Ready,
    Loading,
    Down,
}

pub async fn check(client: &reqwest::Client, base: &str) -> Health {
    match client.get(format!("{base}/health")).timeout(Duration::from_secs(2)).send().await {
        Ok(r) if r.status().is_success() => Health::Ready,
        Ok(r) if r.status().as_u16() == 503 => Health::Loading,
        Ok(_) => Health::Loading,
        Err(_) => Health::Down,
    }
}

pub async fn props(client: &reqwest::Client, base: &str) -> Option<Value> {
    let r = client.get(format!("{base}/props")).timeout(Duration::from_secs(5)).send().await.ok()?;
    r.json::<Value>().await.ok()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// Falta memoria (GPU o RAM).
    OutOfMemory,
    /// CUDA no arranca: driver antiguo, DLL ausente o sin GPU utilizable.
    CudaInit,
    /// El motor no entiende el modelo (arquitectura/cuantización no soportada).
    Unsupported,
    Other,
}

/// Código de Windows STATUS_DLL_NOT_FOUND (0xC0000135).
const DLL_NOT_FOUND: i32 = -1073741515;

pub fn classify(log: &str, exit_code: Option<i32>) -> Failure {
    let l = log.to_ascii_lowercase();
    if exit_code == Some(DLL_NOT_FOUND) {
        return Failure::CudaInit;
    }
    let any = |pats: &[&str]| pats.iter().any(|p| l.contains(p));
    if any(&["out of memory", "failed to allocate", "unable to allocate", "cudamalloc failed", "erroroutofdevicememory", "not enough memory"]) {
        return Failure::OutOfMemory;
    }
    if any(&["ggml_cuda_init: failed", "cuda driver version is insufficient", "no cuda-capable device", "cuda error: initialization", "failed to initialize cuda"]) {
        return Failure::CudaInit;
    }
    if any(&["unknown model architecture", "invalid ggml type", "unknown type", "unsupported model", "error loading model architecture", "failed to load model", "error loading model", "mmproj", "clip_init: failed", "failed to load multimodal"]) {
        return Failure::Unsupported;
    }
    Failure::Other
}

/// Cierre de un motor que ya funcionaba: el modelo es compatible, así que no se culpa al archivo.
pub fn explain_crash(f: &Failure) -> String {
    match f {
        Failure::OutOfMemory => "El motor se cerró por falta de memoria. Reduce el contexto o cierra otros programas y vuelve a cargar el modelo.".into(),
        _ => "El motor se cerró de repente; puede haberlo cerrado otro programa. Vuelve a cargar el modelo: si usas el servidor, se carga solo con la siguiente petición.".into(),
    }
}

/// Mensaje claro en español para cada fallo.
pub fn explain(f: &Failure) -> &'static str {
    match f {
        Failure::OutOfMemory => "Memoria insuficiente al cargar el modelo: reduce el contexto, usa una cuantización menor (p. ej. Q4_K_M) o manda más capas/expertos a la RAM.",
        Failure::CudaInit => "CUDA no pudo iniciarse (driver NVIDIA antiguo, DLL ausente o sin GPU compatible).",
        Failure::Unsupported => "Este motor no pudo cargar el modelo (arquitectura, cuantización o proyector de visión no soportados).",
        Failure::Other => "llama-server se cerró durante la carga. Revisa el visor de logs.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clasifica_fallos() {
        assert_eq!(classify("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000 MiB on device 0: cudaMalloc failed: out of memory", Some(1)), Failure::OutOfMemory);
        assert_eq!(classify("", Some(-1073741515)), Failure::CudaInit);
        assert_eq!(classify("ggml_cuda_init: failed to initialize CUDA: CUDA driver version is insufficient", Some(1)), Failure::CudaInit);
        assert_eq!(classify("llama_model_load: error loading model: error loading model architecture: unknown model architecture: 'foo'", Some(1)), Failure::Unsupported);
        assert_eq!(classify("algo raro", Some(3)), Failure::Other);
    }
}
