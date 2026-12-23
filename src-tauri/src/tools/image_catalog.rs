//! Modelos de imagen que se pueden descargar desde la app, con lo que necesita cada uno
//! (codificador de texto y VAE), sus ajustes y si van bien en la gráfica de este PC.
//!
//! Cada modelo vive en `<carpeta de imágenes>/<id>/`.

use std::path::{Path, PathBuf};

use serde::Serialize;

const GIB: f64 = 1_073_741_824.0;
/// Lo que Windows y las demás ventanas suelen ocupar de la gráfica.
const DESKTOP: f64 = 1.0;

/// (repo de Hugging Face, ruta en el repo, GB)
type Part = (&'static str, &'static str, f64);

pub struct Model {
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    pub license: &'static str,
    pub non_commercial: bool,
    pub repo: &'static str,
    /// (cuantización, archivo, GB), de más a menos calidad.
    pub quants: &'static [(&'static str, &'static str, f64)],
    pub llm: Option<Part>,
    pub vae: Option<Part>,
    /// Un solo archivo con todo (SD 1.5, SDXL) en vez de modelo + codificador + VAE.
    pub checkpoint: bool,
    pub steps: u32,
    pub cfg: f32,
    pub args: &'static str,
    /// VRAM de trabajo además de los pesos (GiB).
    pub work: f64,
    /// Máximo de píxeles para el que se entrenó.
    pub max_area: u32,
}

pub const MODELS: &[Model] = &[
    Model {
        id: "z-image-turbo",
        name: "Z-Image-Turbo",
        desc: "El más equilibrado: fotos realistas y textos cortos dentro de la imagen.",
        license: "Apache 2.0",
        non_commercial: false,
        repo: "leejet/Z-Image-Turbo-GGUF",
        quants: &[("Q8_0", "z_image_turbo-Q8_0.gguf", 6.58), ("Q6_K", "z_image_turbo-Q6_K.gguf", 5.26), ("Q4_K", "z_image_turbo-Q4_K.gguf", 3.86), ("Q3_K", "z_image_turbo-Q3_K.gguf", 3.14)],
        llm: Some(("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2.5)),
        vae: Some(("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", 0.34)),
        checkpoint: false,
        steps: 8,
        cfg: 1.0,
        args: "",
        work: 1.3,
        max_area: 2048 * 2048,
    },
    Model {
        id: "flux2-klein-4b",
        name: "FLUX.2 klein 4B",
        desc: "El más rápido: solo 4 pasos. Bueno para ilustración y pruebas.",
        license: "Apache 2.0",
        non_commercial: false,
        repo: "unsloth/FLUX.2-klein-4B-GGUF",
        quants: &[("Q8_0", "flux-2-klein-4b-Q8_0.gguf", 4.3), ("Q6_K", "flux-2-klein-4b-Q6_K.gguf", 3.41), ("Q4_K_M", "flux-2-klein-4b-Q4_K_M.gguf", 2.6), ("Q3_K_M", "flux-2-klein-4b-Q3_K_M.gguf", 2.12)],
        llm: Some(("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", 2.5)),
        vae: Some(("Comfy-Org/flux2-klein-4B", "split_files/vae/flux2-vae.safetensors", 0.34)),
        checkpoint: false,
        steps: 4,
        cfg: 1.0,
        args: "--sampling-method euler",
        work: 1.0,
        max_area: 2048 * 2048,
    },
    Model {
        id: "qwen-image-2.1-turbo",
        name: "Qwen-Image 2.1 Turbo",
        desc: "El mejor siguiendo instrucciones largas y escribiendo textos. Descarga grande.",
        license: "Qwen Research",
        non_commercial: true,
        repo: "unsloth/Qwen-Image-2.1-Turbo-GGUF",
        quants: &[("Q8_0", "qwen-image-2.1-turbo-Q8_0.gguf", 7.64), ("Q6_K", "qwen-image-2.1-turbo-Q6_K.gguf", 6.27), ("Q4_K_M", "qwen-image-2.1-turbo-Q4_K_M.gguf", 4.2), ("Q3_K_XL", "qwen-image-2.1-turbo-Q3_K_XL.gguf", 3.61)],
        llm: Some(("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-Q4_K_M.gguf", 5.03)),
        vae: Some(("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors", 0.68)),
        checkpoint: false,
        steps: 8,
        cfg: 1.0,
        args: "--sigmas qwen-image-2.1-turbo --sampling-method euler",
        work: 1.5,
        max_area: 2048 * 2048,
    },
    Model {
        id: "realvisxl-lightning",
        name: "RealVisXL V5 Lightning",
        desc: "Fotografía realista basada en SDXL: retratos, productos y paisajes.",
        license: "OpenRAIL++",
        non_commercial: false,
        repo: "SG161222/RealVisXL_V5.0_Lightning",
        quants: &[("fp16", "RealVisXL_V5.0_Lightning_fp16.safetensors", 6.94)],
        llm: None,
        vae: Some(("madebyollin/sdxl-vae-fp16-fix", "sdxl_vae.safetensors", 0.33)),
        checkpoint: true,
        steps: 6,
        cfg: 1.5,
        args: "--sampling-method euler --scheduler sgm_uniform",
        // El archivo incluye los codificadores (1,6 GB), que no están en la GPU a la vez.
        work: 0.3,
        max_area: 1152 * 1152,
    },
    Model {
        id: "dreamshaper-8",
        name: "DreamShaper 8",
        desc: "El más ligero (SD 1.5): para gráficas pequeñas o sin gráfica. Imágenes de hasta 768 × 512.",
        license: "CreativeML OpenRAIL-M",
        non_commercial: false,
        repo: "Lykon/DreamShaper",
        quants: &[("fp16", "DreamShaper_8_pruned.safetensors", 2.13)],
        llm: None,
        vae: None,
        checkpoint: true,
        steps: 25,
        cfg: 7.0,
        args: "--sampling-method dpm++2m --scheduler karras",
        work: 0.6,
        max_area: 768 * 512,
    },
];

/// Sin GPU: el único que termina en un tiempo razonable.
const CPU_MODEL: &str = "dreamshaper-8";
/// De mejor a peor: se recomienda el primero que vaya holgado en la gráfica.
const PREFERRED: &[&str] = &["z-image-turbo", "flux2-klein-4b", CPU_MODEL];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Fit {
    /// Cabe entero y con margen.
    Good,
    /// Se reparte entre la GPU y la RAM: funciona, más lento.
    Slow,
    /// No hay GPU con memoria conocida.
    Cpu,
    /// Ni sumando la RAM.
    None,
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

impl Model {
    pub fn find(id: &str) -> Option<&'static Model> {
        MODELS.iter().find(|m| m.id == id)
    }

    pub fn dir(&self, image_dir: &str) -> PathBuf {
        Path::new(image_dir).join(self.id)
    }

    pub fn total(&self, gb: f64) -> f64 {
        gb + self.llm.map_or(0.0, |p| p.2) + self.vae.map_or(0.0, |p| p.2)
    }

    /// Con los pesos en RAM, en la GPU solo está la parte que trabaja: manda la más grande.
    pub fn fit(&self, gb: f64, vram: u64, ram: u64) -> Fit {
        let gib = |g: f64| g * 1e9 / GIB;
        if ram > 0 && gib(self.total(gb)) + 4.0 > ram as f64 / GIB {
            return Fit::None;
        }
        if vram == 0 {
            return Fit::Cpu;
        }
        let need = (gib(gb) + self.work).max(self.llm.map_or(0.0, |p| gib(p.2) + 0.3));
        if need <= vram as f64 / GIB - DESKTOP { Fit::Good } else { Fit::Slow }
    }

    /// La de más calidad que va holgada; si ninguna, la más pequeña.
    pub fn best(&self, vram: u64, ram: u64) -> &'static str {
        self.quants.iter().find(|q| self.fit(q.2, vram, ram) == Fit::Good).or(self.quants.last()).map_or("", |q| q.0)
    }

    pub fn files(&self, quant: &str) -> Option<Vec<(&'static str, &'static str)>> {
        let q = self.quants.iter().find(|q| q.0 == quant)?;
        let mut v = vec![(self.repo, q.1)];
        v.extend([self.llm, self.vae].into_iter().flatten().map(|p| (p.0, p.1)));
        Some(v)
    }

    /// Cuantizaciones completas en disco (con su codificador y VAE).
    pub fn installed(&self, image_dir: &str) -> Vec<&'static str> {
        let dir = self.dir(image_dir);
        if ![self.llm, self.vae].iter().flatten().all(|p| dir.join(file_name(p.1)).is_file()) {
            return vec![];
        }
        self.quants.iter().filter(|q| dir.join(q.1).is_file()).map(|q| q.0).collect()
    }

    /// Rutas de (modelo, codificador, VAE).
    pub fn paths(&self, image_dir: &str, quant: &str) -> Option<(PathBuf, Option<PathBuf>, Option<PathBuf>)> {
        let dir = self.dir(image_dir);
        let q = self.quants.iter().find(|q| q.0 == quant)?;
        let part = |p: Option<Part>| p.map(|p| dir.join(file_name(p.1)));
        Some((dir.join(q.1), part(self.llm), part(self.vae)))
    }
}

pub fn recommended(vram: u64, ram: u64) -> &'static str {
    if vram == 0 {
        return CPU_MODEL;
    }
    PREFERRED.iter().copied().find(|id| Model::find(id).is_some_and(|m| m.quants.iter().any(|q| m.fit(q.2, vram, ram) == Fit::Good))).unwrap_or(CPU_MODEL)
}

/// Modelo en uso: el elegido («id:cuantización») si sigue instalado; si no, el primero que haya.
pub fn active(image_dir: &str, chosen: &str) -> Option<(&'static Model, &'static str)> {
    if let Some((m, q)) = chosen.split_once(':').and_then(|(id, q)| Some((Model::find(id)?, q))) {
        if let Some(q) = m.installed(image_dir).into_iter().find(|i| *i == q) {
            return Some((m, q));
        }
    }
    MODELS.iter().find_map(|m| m.installed(image_dir).first().map(|q| (m, *q)))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QuantRow {
    pub name: &'static str,
    /// Descarga completa en bytes (con codificador y VAE).
    pub size: u64,
    pub fit: Fit,
    pub installed: bool,
    pub active: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    pub id: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    pub license: &'static str,
    pub non_commercial: bool,
    pub repo: &'static str,
    pub dir: String,
    pub recommended: bool,
    pub best: &'static str,
    pub quants: Vec<QuantRow>,
}

pub fn rows(image_dir: &str, chosen: &str, vram: u64, ram: u64) -> Vec<Row> {
    let (rec, act) = (recommended(vram, ram), active(image_dir, chosen));
    let mut v: Vec<Row> = MODELS
        .iter()
        .map(|m| {
            let inst = m.installed(image_dir);
            Row {
                id: m.id,
                name: m.name,
                desc: m.desc,
                license: m.license,
                non_commercial: m.non_commercial,
                repo: m.repo,
                dir: m.dir(image_dir).to_string_lossy().into_owned(),
                recommended: m.id == rec,
                best: m.best(vram, ram),
                quants: m
                    .quants
                    .iter()
                    .map(|q| QuantRow { name: q.0, size: (m.total(q.2) * 1e9) as u64, fit: m.fit(q.2, vram, ram), installed: inst.contains(&q.0), active: act.is_some_and(|(a, aq)| a.id == m.id && aq == q.0) })
                    .collect(),
            }
        })
        .collect();
    v.sort_by_key(|r| !r.recommended);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    const G: u64 = 1 << 30;

    #[test]
    fn recomienda_segun_la_grafica() {
        let ram = 32 * G;
        let z = Model::find("z-image-turbo").unwrap();
        assert_eq!((z.best(6 * G, ram), z.best(8 * G, ram), z.best(12 * G, ram)), ("Q4_K", "Q6_K", "Q8_0"));
        assert_eq!((recommended(0, ram), recommended(4 * G, ram), recommended(8 * G, ram)), ("dreamshaper-8", "flux2-klein-4b", "z-image-turbo"));
        let q = Model::find("qwen-image-2.1-turbo").unwrap();
        assert_eq!(q.fit(7.64, 8 * G, ram), Fit::Slow);
        assert_eq!(q.fit(7.64, 24 * G, 12 * G), Fit::None);
        assert_eq!(q.fit(4.2, 0, ram), Fit::Cpu);
    }

    #[test]
    fn predeterminado_e_instalados() {
        let d = std::env::temp_dir().join(format!("llamadesk-img-{}", std::process::id()));
        let dir = d.to_string_lossy().into_owned();
        assert!(active(&dir, "").is_none());
        let put = |id: &str, f: &str| {
            std::fs::create_dir_all(d.join(id)).unwrap();
            std::fs::write(d.join(id).join(f), b"x").unwrap();
        };
        put("dreamshaper-8", "DreamShaper_8_pruned.safetensors");
        put("z-image-turbo", "z_image_turbo-Q6_K.gguf");
        // Falta el codificador: aún no cuenta como instalado.
        assert_eq!(active(&dir, "z-image-turbo:Q6_K").unwrap().0.id, "dreamshaper-8");
        put("z-image-turbo", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
        put("z-image-turbo", "ae.safetensors");
        assert_eq!(active(&dir, "").unwrap().0.id, "z-image-turbo");
        assert_eq!(active(&dir, "dreamshaper-8:fp16").unwrap().0.id, "dreamshaper-8");
        let _ = std::fs::remove_dir_all(d);
    }
}
