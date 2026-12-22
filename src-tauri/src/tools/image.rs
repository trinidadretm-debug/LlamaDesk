//! Herramientas de imagen:
//! - `crear_imagen`: genera una imagen con un backend local o compatible (stable-diffusion.cpp,
//!   Automatic1111/Forge, ComfyUI o API de imágenes compatible con OpenAI).
//! - `crear_diseno`: diseños «tipo Canva» (carteles, portadas, publicaciones). El modelo escribe
//!   un SVG con texto, formas, degradados e imágenes; la app lo convierte a PNG nítido.
//!
//! Con 8 GB de VRAM no caben a la vez el modelo de texto y el de imagen: si se activa
//! «liberar VRAM», el modelo de texto se expulsa mientras se genera y se vuelve a cargar después.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::engine::sidecar::EngineManager;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ImageSettings {
    /// Herramienta de diseño (SVG → PNG): siempre local, no necesita GPU.
    pub design_enabled: bool,
    /// "auto" (generador recomendado) | "none" | "sdcpp" | "a1111" | "comfyui" | "openai"
    pub backend: String,
    /// Carpeta de los modelos de imagen (aparte de los de chat).
    pub image_dir: String,
    pub output_dir: String,
    /// Expulsar el modelo de texto mientras se genera (y recargarlo después).
    pub free_vram: bool,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub negative: String,
    // stable-diffusion.cpp
    pub sd_exe: String,
    /// "checkpoint" (-m) | "diffusion" (--diffusion-model + vae/clip/t5)
    pub sd_model_kind: String,
    pub sd_model: String,
    pub sd_vae: String,
    pub sd_clip_l: String,
    pub sd_clip_g: String,
    pub sd_t5xxl: String,
    /// Codificador de texto LLM (Z-Image, FLUX.2/3, Qwen-Image).
    pub sd_llm: String,
    pub sd_extra_args: String,
    // servidores
    pub a1111_url: String,
    pub comfy_url: String,
    pub comfy_workflow: String,
    pub comfy_checkpoint: String,
    pub openai_url: String,
    pub openai_model: String,
}

impl Default for ImageSettings {
    fn default() -> Self {
        let out = dirs::picture_dir().unwrap_or_else(|| dirs::home_dir().unwrap_or_default()).join("LlamaDesk");
        Self {
            design_enabled: true,
            backend: "auto".into(),
            image_dir: dirs::home_dir().unwrap_or_default().join("LlamaDesk").join("imagen").to_string_lossy().into_owned(),
            output_dir: out.to_string_lossy().into_owned(),
            free_vram: true,
            width: 1024,
            height: 1024,
            steps: 20,
            cfg: 7.0,
            negative: "baja calidad, borroso, deformado, texto ilegible, marca de agua".into(),
            sd_exe: String::new(),
            sd_model_kind: "checkpoint".into(),
            sd_model: String::new(),
            sd_vae: String::new(),
            sd_clip_l: String::new(),
            sd_clip_g: String::new(),
            sd_t5xxl: String::new(),
            sd_llm: String::new(),
            sd_extra_args: String::new(),
            a1111_url: "http://127.0.0.1:7860".into(),
            comfy_url: "http://127.0.0.1:8188".into(),
            comfy_workflow: String::new(),
            comfy_checkpoint: "sd_xl_base_1.0.safetensors".into(),
            openai_url: "http://127.0.0.1:1234".into(),
            openai_model: String::new(),
        }
    }
}

impl ImageSettings {
    pub fn generation_ready(&self) -> bool {
        match self.backend.as_str() {
            "sdcpp" => Path::new(&self.sd_exe).is_file() && Path::new(&self.sd_model).is_file(),
            "a1111" | "comfyui" | "openai" => true,
            _ => false,
        }
    }
    fn local(&self) -> bool {
        let url = match self.backend.as_str() {
            "a1111" => &self.a1111_url,
            "comfyui" => &self.comfy_url,
            "openai" => &self.openai_url,
            _ => return self.backend == "sdcpp",
        };
        url.contains("127.0.0.1") || url.contains("localhost")
    }
}

pub fn definitions(s: &ImageSettings) -> Vec<Value> {
    let mut v = Vec::new();
    if s.generation_ready() {
        v.push(json!({
            "type": "function",
            "function": {
                "name": "crear_imagen",
                "description": "Genera una imagen (ilustración, foto, arte) a partir de una descripción. Escribe el prompt en inglés, detallado (sujeto, estilo, luz, composición). Si debe aparecer un texto corto, ponlo entre comillas en el prompt. Para carteles con varios textos usa crear_diseno con esta imagen de fondo.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string", "description": "Descripción detallada en inglés" },
                        "negativo": { "type": "string", "description": "Lo que NO debe aparecer (opcional)" },
                        "ancho": { "type": "integer", "description": "Píxeles (múltiplo de 64, p. ej. 1024)" },
                        "alto": { "type": "integer", "description": "Píxeles (múltiplo de 64, p. ej. 1024)" },
                        "semilla": { "type": "integer" }
                    },
                    "required": ["prompt"]
                }
            }
        }));
    }
    if s.design_enabled {
        v.push(json!({
            "type": "function",
            "function": {
                "name": "crear_diseno",
                "description": "Crea un diseño gráfico tipo Canva (cartel, portada, publicación para redes, tarjeta, banner, logotipo, infografía) y lo guarda como PNG. Escribe un SVG completo y válido con viewBox, usando texto grande y legible (font-family 'Segoe UI', Arial o Georgia), formas, degradados, sombras sencillas y buena jerarquía visual. Para usar una imagen generada antes, añade <image href=\"RUTA_DEL_PNG\" .../> con la ruta que devolvió crear_imagen.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "svg": { "type": "string", "description": "Documento SVG completo (<svg xmlns=... viewBox=...>...</svg>)" },
                        "ancho": { "type": "integer", "description": "Ancho del PNG en píxeles (p. ej. 1080)" },
                        "alto": { "type": "integer", "description": "Alto del PNG en píxeles (p. ej. 1350)" },
                        "nombre": { "type": "string", "description": "Nombre del archivo, sin extensión" }
                    },
                    "required": ["svg"]
                }
            }
        }));
    }
    v
}

fn out_path(dir: &str, name: &str) -> PathBuf {
    let safe: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).take(48).collect();
    let ts = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    PathBuf::from(dir).join(format!("{}-{ts}.png", if safe.is_empty() { "imagen".into() } else { safe }))
}

// ── Diseños (SVG → PNG) ────────────────────────────────────────────

fn fonts() -> &'static resvg::usvg::FontdbResolver {
    static F: OnceLock<resvg::usvg::FontdbResolver> = OnceLock::new();
    F.get_or_init(resvg::usvg::FontdbResolver::system)
}

pub fn render_svg(svg: &str, width: Option<u32>, height: Option<u32>, resources: &Path, out: &Path) -> Result<(u32, u32), String> {
    use resvg::{tiny_skia, usvg};
    let svg = svg.trim();
    let svg = svg.strip_prefix("```svg").or_else(|| svg.strip_prefix("```xml")).or_else(|| svg.strip_prefix("```")).unwrap_or(svg);
    let svg = svg.strip_suffix("```").unwrap_or(svg).trim();
    let opt = usvg::Options { resources_dir: Some(resources.to_path_buf()), font_family: "Segoe UI".into(), ..Default::default() };
    let resolvers = usvg::Resolvers { font: fonts(), ..Default::default() };
    let tree = usvg::Tree::from_str(svg, &opt, &resolvers).map_err(|e| format!("SVG inválido: {e}"))?;
    let size = tree.size();
    let (w, h) = match (width, height) {
        (Some(w), Some(h)) => (w, h),
        (Some(w), None) => (w, (w as f32 * size.height() / size.width()).round() as u32),
        (None, Some(h)) => ((h as f32 * size.width() / size.height()).round() as u32, h),
        (None, None) => (size.width().round() as u32, size.height().round() as u32),
    };
    let (w, h) = (w.clamp(16, 8192), h.clamp(16, 8192));
    let mut pixmap = tiny_skia::Pixmap::new(w, h).ok_or("Tamaño de imagen inválido")?;
    let t = tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height());
    resvg::render(&tree, t, &mut pixmap.as_mut());
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    pixmap.save_png(out).map_err(|e| format!("No se pudo guardar el PNG: {e}"))?;
    Ok((w, h))
}

// ── Generación ─────────────────────────────────────────────────────

pub struct GenRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub seed: i64,
}

async fn gen_sdcpp(s: &ImageSettings, r: &GenRequest, out: &Path, path_env: Option<std::ffi::OsString>) -> Result<(), String> {
    let mut cmd = tokio::process::Command::new(&s.sd_exe);
    if s.sd_model_kind == "diffusion" {
        cmd.arg("--diffusion-model").arg(&s.sd_model);
        for (flag, v) in [("--vae", &s.sd_vae), ("--clip_l", &s.sd_clip_l), ("--clip_g", &s.sd_clip_g), ("--t5xxl", &s.sd_t5xxl), ("--llm", &s.sd_llm)] {
            if !v.is_empty() {
                cmd.arg(flag).arg(v);
            }
        }
    } else {
        cmd.arg("-m").arg(&s.sd_model);
        if !s.sd_vae.is_empty() {
            cmd.arg("--vae").arg(&s.sd_vae);
        }
    }
    cmd.arg("-p").arg(&r.prompt);
    if !r.negative.is_empty() {
        cmd.arg("-n").arg(&r.negative);
    }
    cmd.args(["-W", &r.width.to_string(), "-H", &r.height.to_string(), "--steps", &s.steps.to_string(), "--cfg-scale", &s.cfg.to_string(), "-s", &r.seed.to_string(), "-o"])
        .arg(out);
    cmd.args(split_args(&s.sd_extra_args));
    if let Some(d) = Path::new(&s.sd_exe).parent() {
        cmd.current_dir(d);
    }
    // El runtime de CUDA es el mismo que usan los motores de texto.
    if let Some(p) = path_env {
        cmd.env("PATH", p);
    }
    cmd.kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let o = tokio::time::timeout(Duration::from_secs(30 * 60), cmd.output()).await.map_err(|_| "La generación tardó demasiado".to_string())?.map_err(|e| format!("No se pudo lanzar stable-diffusion.cpp: {e}"))?;
    if !o.status.success() || !out.is_file() {
        let err = String::from_utf8_lossy(&o.stderr);
        let last = err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
        return Err(format!("stable-diffusion.cpp falló: {last}"));
    }
    Ok(())
}

async fn gen_a1111(http: &reqwest::Client, s: &ImageSettings, r: &GenRequest) -> Result<Vec<u8>, String> {
    let v: Value = http
        .post(format!("{}/sdapi/v1/txt2img", s.a1111_url.trim_end_matches('/')))
        .json(&json!({ "prompt": r.prompt, "negative_prompt": r.negative, "width": r.width, "height": r.height, "steps": s.steps, "cfg_scale": s.cfg, "seed": r.seed }))
        .timeout(Duration::from_secs(30 * 60))
        .send()
        .await
        .map_err(|e| format!("No se pudo conectar con Automatic1111/Forge ({}): {e}", s.a1111_url))?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    let b64 = v["images"][0].as_str().ok_or("Automatic1111 no devolvió imagen")?;
    base64::engine::general_purpose::STANDARD.decode(b64.split(',').next_back().unwrap_or(b64)).map_err(|e| e.to_string())
}

/// Flujo mínimo de ComfyUI (texto → imagen con un checkpoint).
fn default_comfy_workflow(s: &ImageSettings, r: &GenRequest) -> Value {
    json!({
        "3": { "class_type": "KSampler", "inputs": { "seed": r.seed, "steps": s.steps, "cfg": s.cfg, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0, "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0] } },
        "4": { "class_type": "CheckpointLoaderSimple", "inputs": { "ckpt_name": s.comfy_checkpoint } },
        "5": { "class_type": "EmptyLatentImage", "inputs": { "width": r.width, "height": r.height, "batch_size": 1 } },
        "6": { "class_type": "CLIPTextEncode", "inputs": { "text": r.prompt, "clip": ["4", 1] } },
        "7": { "class_type": "CLIPTextEncode", "inputs": { "text": r.negative, "clip": ["4", 1] } },
        "8": { "class_type": "VAEDecode", "inputs": { "samples": ["3", 0], "vae": ["4", 2] } },
        "9": { "class_type": "SaveImage", "inputs": { "filename_prefix": "LlamaDesk", "images": ["8", 0] } }
    })
}

async fn gen_comfy(http: &reqwest::Client, s: &ImageSettings, r: &GenRequest) -> Result<Vec<u8>, String> {
    let base = s.comfy_url.trim_end_matches('/');
    let workflow = if s.comfy_workflow.is_empty() {
        default_comfy_workflow(s, r)
    } else {
        // Flujo propio (formato API) con marcadores.
        let txt = std::fs::read_to_string(&s.comfy_workflow).map_err(|e| format!("No se pudo leer el flujo de ComfyUI: {e}"))?;
        let esc = |x: &str| serde_json::to_string(x).unwrap_or_default().trim_matches('"').to_string();
        let txt = txt
            .replace("%PROMPT%", &esc(&r.prompt))
            .replace("%NEGATIVE%", &esc(&r.negative))
            .replace("\"%WIDTH%\"", &r.width.to_string())
            .replace("\"%HEIGHT%\"", &r.height.to_string())
            .replace("\"%SEED%\"", &r.seed.to_string())
            .replace("\"%STEPS%\"", &s.steps.to_string());
        serde_json::from_str(&txt).map_err(|e| format!("Flujo de ComfyUI inválido: {e}"))?
    };
    let v: Value = http
        .post(format!("{base}/prompt"))
        .json(&json!({ "prompt": workflow, "client_id": "llamadesk" }))
        .send()
        .await
        .map_err(|e| format!("No se pudo conectar con ComfyUI ({base}): {e}"))?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    let id = v["prompt_id"].as_str().ok_or_else(|| format!("ComfyUI rechazó el flujo: {}", v.get("error").unwrap_or(&v)))?.to_string();
    let started = Instant::now();
    loop {
        tokio::time::sleep(Duration::from_millis(800)).await;
        if started.elapsed() > Duration::from_secs(30 * 60) {
            return Err("ComfyUI tardó demasiado".into());
        }
        let h: Value = http.get(format!("{base}/history/{id}")).send().await.map_err(|e| e.to_string())?.json().await.map_err(|e| e.to_string())?;
        let Some(outputs) = h[&id]["outputs"].as_object() else { continue };
        for o in outputs.values() {
            if let Some(img) = o["images"].as_array().and_then(|a| a.first()) {
                let bytes = http
                    .get(format!("{base}/view"))
                    .query(&[("filename", img["filename"].as_str().unwrap_or("")), ("subfolder", img["subfolder"].as_str().unwrap_or("")), ("type", img["type"].as_str().unwrap_or("output"))])
                    .send()
                    .await
                    .map_err(|e| e.to_string())?
                    .bytes()
                    .await
                    .map_err(|e| e.to_string())?;
                return Ok(bytes.to_vec());
            }
        }
    }
}

async fn gen_openai(http: &reqwest::Client, s: &ImageSettings, r: &GenRequest) -> Result<Vec<u8>, String> {
    let mut req = http
        .post(format!("{}/v1/images/generations", s.openai_url.trim_end_matches('/').trim_end_matches("/v1")))
        .json(&json!({ "model": s.openai_model, "prompt": r.prompt, "n": 1, "size": format!("{}x{}", r.width, r.height), "response_format": "b64_json" }))
        .timeout(Duration::from_secs(30 * 60));
    if let Some(k) = crate::secret::get("image_api_key") {
        req = req.bearer_auth(k);
    }
    let v: Value = req.send().await.map_err(|e| format!("No se pudo conectar con la API de imágenes: {e}"))?.json().await.map_err(|e| e.to_string())?;
    if let Some(b64) = v["data"][0]["b64_json"].as_str() {
        return base64::engine::general_purpose::STANDARD.decode(b64).map_err(|e| e.to_string());
    }
    if let Some(url) = v["data"][0]["url"].as_str() {
        return Ok(http.get(url).send().await.map_err(|e| e.to_string())?.bytes().await.map_err(|e| e.to_string())?.to_vec());
    }
    Err(format!("La API de imágenes no devolvió imagen: {}", v.get("error").unwrap_or(&v)))
}

async fn run_backend(http: &reqwest::Client, s: &ImageSettings, engine: Option<&Arc<EngineManager>>, r: &GenRequest, out: &Path) -> Result<(), String> {
    let bytes = match s.backend.as_str() {
        "sdcpp" => return gen_sdcpp(s, r, out, engine.and_then(|e| e.child_path(Path::new(&s.sd_exe)))).await,
        "a1111" => gen_a1111(http, s, r).await?,
        "comfyui" => gen_comfy(http, s, r).await?,
        "openai" => gen_openai(http, s, r).await?,
        _ => return Err("No hay ningún generador de imágenes instalado (Configuración → Imágenes).".into()),
    };
    std::fs::write(out, bytes).map_err(|e| e.to_string())
}

/// Genera la imagen cambiando de motor: expulsa el modelo de texto, genera y lo vuelve a cargar.
/// Va en una tarea aparte: si se cancela el chat a mitad, se para el generador pero el modelo de
/// texto vuelve igualmente.
pub async fn generate(http: &reqwest::Client, s: &ImageSettings, engine: Option<&Arc<EngineManager>>, r: GenRequest) -> Result<PathBuf, String> {
    // Una imagen cada vez: dos a la vez no caben en la VRAM y se pisarían el cambio de motor.
    let out = out_path(&s.output_dir, &r.prompt.split_whitespace().take(5).collect::<Vec<_>>().join("-"));
    std::fs::create_dir_all(&s.output_dir).map_err(|e| format!("No se pudo crear la carpeta de imágenes: {e}"))?;
    let (http, s, engine) = (http.clone(), s.clone(), engine.cloned());
    // Al soltarse `_alive` (chat cancelado) la tarea recibe el aviso.
    let (_alive, cancelled) = tokio::sync::oneshot::channel::<()>();
    let task = tauri::async_runtime::spawn(async move {
        let _turn = BUSY.lock().await;
        // Sin cambios de contexto mientras el generador ocupa la GPU.
        let _use = match &engine {
            Some(e) => Some(e.usage().read_owned().await),
            None => None,
        };
        let mut reload = None;
        if let Some(e) = engine.as_ref().filter(|e| s.free_vram && s.local() && e.base_url().is_some()) {
            reload = e.last_load();
            e.push_log("Liberando la GPU: entra el generador de imágenes…");
            e.stop().await;
            e.set_notice(Some("Generando la imagen. El modelo de texto vuelve al terminar."));
        }
        let res = tokio::select! {
            r = run_backend(&http, &s, engine.as_ref(), &r, &out) => r,
            _ = cancelled => Err("Cancelado".to_string()),
        };
        if let (Some(e), Some((p, prefs))) = (&engine, reload) {
            e.set_notice(None);
            e.push_log("Vuelve el modelo de texto…");
            if let Err(err) = e.load(p, prefs).await {
                return Err(match res {
                    Ok(()) => format!("la imagen se guardó en {}, pero no se pudo recargar el modelo de texto: {err}", out.display()),
                    Err(x) => format!("{x}. Además, no se pudo recargar el modelo de texto: {err}"),
                });
            }
        }
        res.map(|_| out)
    });
    task.await.map_err(|e| e.to_string())?
}

// ── Generador recomendado (Z-Image-Turbo + stable-diffusion.cpp) ───

/// Release probada de stable-diffusion.cpp (sus opciones cambian a menudo: versión fija).
pub const SD_TAG: &str = "master-1281-b76a6c3";
const VAE: &str = "ae.safetensors";
const TEXT_ENCODER: &str = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf";

/// Una imagen cada vez; también impide mover el modelo mientras se usa.
pub static BUSY: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn preset_dir(image_dir: &str) -> PathBuf {
    Path::new(image_dir).join("z-image-turbo")
}

/// Cuantización según la VRAM: con --offload-to-cpu solo está en la GPU la parte que trabaja.
pub fn preset_quant(vram: u64) -> &'static str {
    match vram / (1024 * 1024 * 1024) {
        0..=5 => "Q3_K",
        6..=7 => "Q4_K",
        8..=11 => "Q6_K",
        _ => "Q8_0",
    }
}

/// Repo y archivo de Hugging Face de cada pieza.
pub fn preset_files(vram: u64) -> Vec<(&'static str, String)> {
    vec![
        ("leejet/Z-Image-Turbo-GGUF", format!("z_image_turbo-{}.gguf", preset_quant(vram))),
        ("unsloth/Qwen3-4B-Instruct-2507-GGUF", TEXT_ENCODER.into()),
        ("Comfy-Org/z_image_turbo", format!("split_files/vae/{VAE}")),
    ]
}

pub fn preset_dest(s: &ImageSettings) -> PathBuf {
    preset_dir(&s.image_dir)
}

pub fn sd_engine() -> Option<PathBuf> {
    let root = crate::engine::user_dir();
    ["sd-cuda", "sd-vulkan", "sd-cpu"]
        .iter()
        .map(|d| root.join(d).join(if cfg!(windows) { "sd-cli.exe" } else { "sd-cli" }))
        .find(|p| p.is_file())
}

impl ImageSettings {
    /// "auto": usa el generador recomendado si está instalado (motor + los tres archivos).
    pub fn resolved(&self) -> ImageSettings {
        let mut s = self.clone();
        if s.backend != "auto" {
            return s;
        }
        s.backend = "none".into();
        let dir = preset_dir(&s.image_dir);
        let model = ["Q8_0", "Q6_K", "Q5_0", "Q4_K", "Q4_0", "Q3_K", "Q2_K"].iter().map(|q| dir.join(format!("z_image_turbo-{q}.gguf"))).find(|p| p.is_file());
        let (vae, llm) = (dir.join(VAE), dir.join(TEXT_ENCODER));
        if let (Some(exe), Some(model), true, true) = (sd_engine(), model, vae.is_file(), llm.is_file()) {
            let t = |p: &Path| p.to_string_lossy().into_owned();
            s.backend = "sdcpp".into();
            s.sd_exe = t(&exe);
            s.sd_model_kind = "diffusion".into();
            s.sd_model = t(&model);
            s.sd_vae = t(&vae);
            s.sd_llm = t(&llm);
            s.sd_clip_l.clear();
            s.sd_clip_g.clear();
            s.sd_t5xxl.clear();
            s.sd_extra_args = "--offload-to-cpu --attn-type off,diffusion=flash".into();
            // Modelo destilado: 8 pasos y sin CFG (el prompt negativo no se usa).
            s.steps = 8;
            s.cfg = 1.0;
        }
        s
    }
}

fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote = false;
    for c in s.chars() {
        match c {
            '"' => quote = !quote,
            c if c.is_whitespace() && !quote => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderiza_svg_con_texto() {
        let dir = std::env::temp_dir().join("llamadesk-svg-test");
        let out = dir.join("cartel.png");
        let svg = r##"```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 500">
  <defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2f81ff"/><stop offset="1" stop-color="#0b0e14"/></linearGradient></defs>
  <rect width="400" height="500" fill="url(#g)"/>
  <text x="200" y="250" font-family="Segoe UI" font-size="48" fill="#fff" text-anchor="middle">Hola</text>
</svg>
```"##;
        let (w, h) = render_svg(svg, Some(800), None, &dir, &out).unwrap();
        assert_eq!((w, h), (800, 1000));
        assert!(std::fs::metadata(&out).unwrap().len() > 1000);
        assert!(render_svg("<no es svg", None, None, &dir, &out).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn argumentos() {
        assert_eq!(split_args(r#"--sampling-method euler_a --lora "C:/mis loras""#), vec!["--sampling-method", "euler_a", "--lora", "C:/mis loras"]);
        let vacio = ImageSettings { image_dir: "Z:/no-existe".into(), ..Default::default() };
        assert!(!vacio.generation_ready() && vacio.resolved().backend == "none");
        assert_eq!(preset_quant(8 * 1024 * 1024 * 1024), "Q6_K");
    }
}
