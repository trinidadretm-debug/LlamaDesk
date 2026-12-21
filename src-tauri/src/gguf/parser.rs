//! Lector de encabezados GGUF (v2/v3): metadatos y lista de tensores, sin leer los pesos.
//! Funciona sobre un búfer en memoria: sirve para archivos locales y para los primeros
//! megas descargados con `Range` desde Hugging Face. Si el búfer se queda corto devuelve
//! `NeedMore` para pedir más bytes.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    /// Arrays numéricos pequeños (p. ej. cabezas KV por capa).
    Nums(Vec<f64>),
    /// Arrays grandes o de texto (vocabulario): solo su longitud.
    Len(u64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U64(v) => Some(*v),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            MetaValue::F64(v) if *v >= 0.0 => Some(*v as u64),
            MetaValue::Bool(b) => Some(*b as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::U64(v) => Some(*v as f64),
            MetaValue::I64(v) => Some(*v as f64),
            MetaValue::F64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    /// Bytes que ocupa (por diferencia de offsets o por la tabla de tipos).
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufHeader {
    pub version: u32,
    pub meta: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    /// Inicio de los datos de tensores (alineado).
    pub data_offset: u64,
}

#[derive(Debug)]
pub enum ParseError {
    /// Hacen falta al menos estos bytes en total.
    NeedMore(u64),
    Invalid(String),
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::NeedMore(n) => write!(f, "encabezado incompleto (faltan datos hasta {n} bytes)"),
            ParseError::Invalid(s) => write!(f, "GGUF inválido: {s}"),
        }
    }
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

type R<T> = Result<T, ParseError>;

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or_else(|| ParseError::Invalid("desbordamiento".into()))?;
        if end > self.b.len() {
            return Err(ParseError::NeedMore(end as u64 + 64 * 1024));
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> R<String> {
        let n = self.u64()?;
        if n > 64 * 1024 * 1024 {
            return Err(ParseError::Invalid("cadena demasiado larga".into()));
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
    fn skip_string(&mut self) -> R<()> {
        let n = self.u64()?;
        self.take(n as usize).map(|_| ())
    }
}

fn scalar_size(t: u32) -> Option<usize> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

fn read_scalar(c: &mut Cur, t: u32) -> R<MetaValue> {
    Ok(match t {
        0 => MetaValue::U64(c.u8()? as u64),
        1 => MetaValue::I64(c.u8()? as i8 as i64),
        2 => MetaValue::U64(u16::from_le_bytes(c.take(2)?.try_into().unwrap()) as u64),
        3 => MetaValue::I64(i16::from_le_bytes(c.take(2)?.try_into().unwrap()) as i64),
        4 => MetaValue::U64(c.u32()? as u64),
        5 => MetaValue::I64(c.u32()? as i32 as i64),
        6 => MetaValue::F64(f32::from_le_bytes(c.take(4)?.try_into().unwrap()) as f64),
        7 => MetaValue::Bool(c.u8()? != 0),
        8 => MetaValue::Str(c.string()?),
        10 => MetaValue::U64(c.u64()?),
        11 => MetaValue::I64(c.u64()? as i64),
        12 => MetaValue::F64(f64::from_le_bytes(c.take(8)?.try_into().unwrap())),
        _ => return Err(ParseError::Invalid(format!("tipo de metadato desconocido {t}"))),
    })
}

fn read_value(c: &mut Cur, t: u32, key: &str) -> R<MetaValue> {
    if t != 9 {
        // La plantilla de chat puede ser larga; el resto de cadenas se guardan tal cual.
        return read_scalar(c, t);
    }
    let et = c.u32()?;
    let n = c.u64()?;
    if et == 8 {
        for _ in 0..n {
            c.skip_string()?;
        }
        return Ok(MetaValue::Len(n));
    }
    let sz = scalar_size(et).ok_or_else(|| ParseError::Invalid(format!("array de tipo {et} en {key}")))?;
    if n <= 4096 && !key.starts_with("tokenizer.") {
        let mut v = Vec::with_capacity(n as usize);
        for _ in 0..n {
            v.push(read_scalar(c, et)?.as_f64().unwrap_or(0.0));
        }
        Ok(MetaValue::Nums(v))
    } else {
        c.take(sz * n as usize)?;
        Ok(MetaValue::Len(n))
    }
}

/// (elementos por bloque, bytes por bloque) de los tipos ggml conocidos.
pub fn type_block(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        26 => (1, 4),
        27 | 28 => (1, 8),
        29 => (256, 56),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        _ => return None,
    })
}

/// Analiza el encabezado. `file_size` (si se conoce) permite calcular el tamaño del último tensor.
pub fn parse(buf: &[u8], file_size: Option<u64>) -> Result<GgufHeader, ParseError> {
    let mut c = Cur { b: buf, p: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(ParseError::Invalid("no empieza por GGUF".into()));
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        return Err(ParseError::Invalid(format!("versión GGUF {version} no soportada")));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    if n_tensors > 1_000_000 || n_kv > 1_000_000 {
        return Err(ParseError::Invalid("cabecera corrupta".into()));
    }
    let mut meta = BTreeMap::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let t = c.u32()?;
        let v = read_value(&mut c, t, &key)?;
        meta.insert(key, v);
    }
    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let nd = c.u32()?;
        if nd > 8 {
            return Err(ParseError::Invalid("tensor con demasiadas dimensiones".into()));
        }
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            dims.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        tensors.push(TensorInfo { name, dims, ggml_type, offset, bytes: 0 });
    }
    let align = meta.get("general.alignment").and_then(MetaValue::as_u64).unwrap_or(32).max(1);
    let data_offset = (c.p as u64).div_ceil(align) * align;

    // Tamaños: por diferencia de offsets (exacto, vale para tipos desconocidos como los de ik).
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    for (k, &i) in order.iter().enumerate() {
        let next = order.get(k + 1).map(|&j| tensors[j].offset);
        let by_type = type_block(tensors[i].ggml_type).map(|(be, bb)| {
            let n: u64 = tensors[i].dims.iter().product();
            n.div_ceil(be) * bb
        });
        tensors[i].bytes = match (next, file_size) {
            (Some(n), _) => n - tensors[i].offset,
            (None, Some(fs)) if fs > data_offset + tensors[i].offset => fs - data_offset - tensors[i].offset,
            _ => by_type.unwrap_or(0),
        };
    }
    Ok(GgufHeader { version, meta, tensors, data_offset })
}

/// Lee el encabezado de un archivo local leyendo solo lo necesario.
pub fn parse_file(path: &Path) -> Result<GgufHeader, String> {
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    let mut want: u64 = 4 * 1024 * 1024;
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let target = want.min(size) as usize;
        if buf.len() < target {
            let mut extra = vec![0u8; target - buf.len()];
            f.read_exact(&mut extra).map_err(|e| e.to_string())?;
            buf.extend_from_slice(&extra);
        }
        match parse(&buf, Some(size)) {
            Ok(h) => return Ok(h),
            Err(ParseError::NeedMore(n)) if (buf.len() as u64) < size && n <= 512 * 1024 * 1024 => want = (n.max(want * 2)).min(size),
            Err(e) => return Err(e.to_string()),
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Construye un GGUF mínimo en memoria (para tests del parser y del estimador).
    pub fn build_gguf(meta: &[(&str, MetaValue)], tensors: &[(&str, Vec<u64>, u32, u64)]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        let s = |b: &mut Vec<u8>, x: &str| {
            b.extend_from_slice(&(x.len() as u64).to_le_bytes());
            b.extend_from_slice(x.as_bytes());
        };
        for (k, v) in meta {
            s(&mut b, k);
            match v {
                MetaValue::U64(x) => {
                    b.extend_from_slice(&4u32.to_le_bytes());
                    b.extend_from_slice(&(*x as u32).to_le_bytes());
                }
                MetaValue::Str(x) => {
                    b.extend_from_slice(&8u32.to_le_bytes());
                    s(&mut b, x);
                }
                MetaValue::Nums(xs) => {
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&4u32.to_le_bytes());
                    b.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        b.extend_from_slice(&(*x as u32).to_le_bytes());
                    }
                }
                MetaValue::Len(n) => {
                    // array de cadenas vacías
                    b.extend_from_slice(&9u32.to_le_bytes());
                    b.extend_from_slice(&8u32.to_le_bytes());
                    b.extend_from_slice(&n.to_le_bytes());
                    for _ in 0..*n {
                        s(&mut b, "");
                    }
                }
                _ => unimplemented!(),
            }
        }
        for (name, dims, t, off) in tensors {
            s(&mut b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
        }
        b
    }

    #[test]
    fn lee_metadatos_y_tensores() {
        let bytes = build_gguf(
            &[
                ("general.architecture", MetaValue::Str("llama".into())),
                ("llama.block_count", MetaValue::U64(2)),
                ("llama.attention.head_count_kv", MetaValue::Nums(vec![8.0, 4.0])),
                ("tokenizer.ggml.tokens", MetaValue::Len(3)),
            ],
            &[("blk.0.attn_q.weight", vec![64, 64], 8, 0), ("blk.1.attn_q.weight", vec![64, 64], 8, 4352)],
        );
        let h = parse(&bytes, None).unwrap();
        assert_eq!(h.meta["general.architecture"].as_str(), Some("llama"));
        assert_eq!(h.meta["llama.block_count"].as_u64(), Some(2));
        assert_eq!(h.meta["llama.attention.head_count_kv"], MetaValue::Nums(vec![8.0, 4.0]));
        assert_eq!(h.meta["tokenizer.ggml.tokens"], MetaValue::Len(3));
        assert_eq!(h.tensors.len(), 2);
        assert_eq!(h.tensors[0].bytes, 4352); // diferencia de offsets
        assert_eq!(h.tensors[1].bytes, 64 * 64 / 32 * 34); // por tabla Q8_0
        assert_eq!(h.data_offset % 32, 0);
    }

    #[test]
    fn pide_mas_bytes_si_falta() {
        let bytes = build_gguf(&[("general.architecture", MetaValue::Str("llama".into()))], &[("t", vec![32], 8, 0)]);
        match parse(&bytes[..20], None) {
            Err(ParseError::NeedMore(n)) => assert!(n > 20),
            other => panic!("esperaba NeedMore, obtuve {other:?}"),
        }
        assert!(matches!(parse(b"NOPE1234", None), Err(ParseError::Invalid(_))));
    }
}
