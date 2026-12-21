//! Lee el encabezado GGUF de un archivo de Hugging Face sin descargarlo:
//! pide los primeros 8 MB con `Range` y amplía si el encabezado es mayor.

use super::model_info::{self, ModelInfo};
use super::parser::{self, ParseError};

pub async fn fetch(http: &reqwest::Client, url: &str, token: Option<&str>, file_name: &str, file_size: u64) -> Result<ModelInfo, String> {
    let mut want: u64 = 8 * 1024 * 1024;
    let mut buf: Vec<u8> = Vec::new();
    loop {
        if (buf.len() as u64) < want {
            let mut req = http.get(url).header("Range", format!("bytes={}-{}", buf.len(), want - 1));
            if let Some(t) = token {
                req = req.bearer_auth(t);
            }
            let r = req.send().await.map_err(|e| e.to_string())?;
            let status = r.status();
            if status.as_u16() == 401 || status.as_u16() == 403 {
                return Err("Modelo con acceso restringido: añade tu token de Hugging Face y acepta la licencia en su página.".into());
            }
            if !status.is_success() {
                return Err(format!("Hugging Face respondió {status}"));
            }
            let partial = status.as_u16() == 206;
            let bytes = r.bytes().await.map_err(|e| e.to_string())?;
            if partial {
                buf.extend_from_slice(&bytes);
            } else {
                // El servidor ignoró Range y envió todo (o desde el principio).
                buf = bytes.to_vec();
            }
        }
        match parser::parse(&buf, Some(file_size)) {
            Ok(h) => return Ok(model_info::from_header(&h, file_name, file_size)),
            Err(ParseError::NeedMore(n)) if n <= 128 * 1024 * 1024 && (buf.len() as u64) < file_size => {
                want = n.max(want * 2).min(file_size.max(1));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}
