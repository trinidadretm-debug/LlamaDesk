//! Búsqueda web (DuckDuckGo sin clave; Tavily o Brave con clave) y lectura de páginas.

use std::time::Duration;

use scraper::{Html, Selector};
use serde_json::{json, Value};

use crate::settings::ToolSettings;

const UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36";

pub struct Hit {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

fn format_hits(hits: &[Hit]) -> String {
    if hits.is_empty() {
        return "Sin resultados.".into();
    }
    hits.iter()
        .enumerate()
        .map(|(i, h)| format!("{}. {}\n   {}\n   {}", i + 1, h.title, h.url, h.snippet))
        .collect::<Vec<_>>()
        .join("\n")
}

pub async fn search(http: &reqwest::Client, s: &ToolSettings, q: &str, n: usize) -> Result<String, String> {
    let env_or = |opt: &Option<String>, var: &str| opt.clone().filter(|k| !k.is_empty()).or_else(|| std::env::var(var).ok());
    let hits = match s.search_provider.as_str() {
        "tavily" => match env_or(&s.tavily_key, "TAVILY_API_KEY") {
            Some(k) => tavily(http, &k, q, n).await,
            None => ddg(http, q, n).await,
        },
        "brave" => match env_or(&s.brave_key, "BRAVE_API_KEY") {
            Some(k) => brave(http, &k, q, n).await,
            None => ddg(http, q, n).await,
        },
        _ => ddg(http, q, n).await,
    }?;
    Ok(format_hits(&hits))
}

async fn ddg(http: &reqwest::Client, q: &str, n: usize) -> Result<Vec<Hit>, String> {
    let html = http
        .post("https://html.duckduckgo.com/html/")
        .header("User-Agent", UA)
        .form(&[("q", q), ("kl", "es-es")])
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| format!("no se pudo contactar con el buscador: {e}"))?
        .text()
        .await
        .map_err(|e| e.to_string())?;
    let hits = parse_ddg(&html, n);
    if hits.is_empty() && html.contains("anomaly") {
        return Err("DuckDuckGo bloqueó temporalmente la búsqueda. Prueba de nuevo o configura Tavily/Brave.".into());
    }
    Ok(hits)
}

pub fn parse_ddg(html: &str, n: usize) -> Vec<Hit> {
    let doc = Html::parse_document(html);
    let res = Selector::parse(".result").unwrap();
    let a = Selector::parse("a.result__a").unwrap();
    let sn = Selector::parse(".result__snippet").unwrap();
    let mut out = Vec::new();
    for r in doc.select(&res) {
        if r.value().attr("class").is_some_and(|c| c.contains("result--ad")) {
            continue;
        }
        let Some(link) = r.select(&a).next() else { continue };
        let href = link.value().attr("href").unwrap_or("");
        let url = ddg_target(href);
        if url.is_empty() {
            continue;
        }
        out.push(Hit {
            title: collapse(&link.text().collect::<String>()),
            url,
            snippet: r.select(&sn).next().map(|s| collapse(&s.text().collect::<String>())).unwrap_or_default(),
        });
        if out.len() >= n {
            break;
        }
    }
    out
}

/// Los enlaces de DuckDuckGo van por `//duckduckgo.com/l/?uddg=<url codificada>`.
fn ddg_target(href: &str) -> String {
    if let Some(i) = href.find("uddg=") {
        let enc = href[i + 5..].split('&').next().unwrap_or("");
        return percent_decode(enc);
    }
    if href.starts_with("http") { href.to_string() } else { String::new() }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
                out.push(b'%');
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn tavily(http: &reqwest::Client, key: &str, q: &str, n: usize) -> Result<Vec<Hit>, String> {
    let v: Value = http
        .post("https://api.tavily.com/search")
        .json(&json!({ "api_key": key, "query": q, "max_results": n }))
        .timeout(Duration::from_secs(25))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    Ok(v["results"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|r| Hit {
                    title: r["title"].as_str().unwrap_or("").into(),
                    url: r["url"].as_str().unwrap_or("").into(),
                    snippet: r["content"].as_str().unwrap_or("").chars().take(400).collect(),
                })
                .collect()
        })
        .unwrap_or_default())
}

async fn brave(http: &reqwest::Client, key: &str, q: &str, n: usize) -> Result<Vec<Hit>, String> {
    let v: Value = http
        .get("https://api.search.brave.com/res/v1/web/search")
        .query(&[("q", q), ("count", &n.to_string())])
        .header("X-Subscription-Token", key)
        .header("Accept", "application/json")
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    Ok(v["web"]["results"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|r| Hit {
                    title: r["title"].as_str().unwrap_or("").into(),
                    url: r["url"].as_str().unwrap_or("").into(),
                    snippet: collapse(&strip_tags(r["description"].as_str().unwrap_or(""))),
                })
                .collect()
        })
        .unwrap_or_default())
}

/// ¿Es una dirección de internet? Excluye este PC, la red local, Tailscale (100.64/10) y reservadas.
fn is_public_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v) => {
            let o = v.octets();
            !(v.is_private() || v.is_loopback() || v.is_link_local() || v.is_multicast() || o[0] == 0 || o[0] >= 240 || (o[0] == 100 && (64..128).contains(&o[1])) || (o[0] == 198 && (o[1] & 0xfe) == 18) || (o[0] == 192 && o[1] == 0 && o[2] == 0))
        }
        std::net::IpAddr::V6(v) => match v.to_ipv4() {
            // ::ffff:a.b.c.d y ::a.b.c.d (incluye ::1)
            Some(v4) => v.to_ipv4_mapped().is_some() && is_public_ip(v4.into()),
            // Solo direcciones globales 2000::/3, sin los prefijos que encapsulan IPv4 (6to4, Teredo).
            None => (v.segments()[0] & 0xe000) == 0x2000 && v.segments()[0] != 0x2002 && !(v.segments()[0] == 0x2001 && v.segments()[1] == 0),
        },
    }
}

/// GET que solo llega a internet. Una web o un cliente remoto no pueden usar el modelo para leer el
/// router, este PC u otros equipos. Se comprueba cada redirección y se fija la IP ya validada.
async fn get_public(url: &str) -> Result<reqwest::Response, String> {
    let mut url = reqwest::Url::parse(url).map_err(|e| format!("URL inválida: {e}"))?;
    for _ in 0..8 {
        if !matches!(url.scheme(), "http" | "https") {
            return Err("la página redirige a una dirección no permitida".into());
        }
        let host = url.host_str().ok_or("la URL no tiene dominio")?.trim_matches(['[', ']']).to_string();
        let port = url.port_or_known_default().unwrap_or(443);
        let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), port)).await.map_err(|e| format!("no se encontró {host}: {e}"))?.collect();
        if addrs.is_empty() || addrs.iter().any(|a| !is_public_ip(a.ip())) {
            return Err(format!("{host} es una dirección interna: por seguridad solo se pueden leer páginas de internet"));
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .resolve_to_addrs(&host, &addrs)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(25))
            .build()
            .map_err(|e| e.to_string())?;
        let r = client
            .get(url.clone())
            .header("User-Agent", UA)
            .header("Accept-Language", "es-ES,es;q=0.9,en;q=0.8")
            .send()
            .await
            .map_err(|e| format!("no se pudo abrir la página: {e}"))?;
        match r.headers().get("location").and_then(|l| l.to_str().ok()).filter(|_| r.status().is_redirection()) {
            Some(l) => url = url.join(l).map_err(|e| format!("redirección inválida: {e}"))?,
            None => return Ok(r),
        }
    }
    Err("la página redirige demasiadas veces".into())
}

pub async fn fetch(url: &str, max: usize) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("La URL debe empezar por http:// o https://".into());
    }
    let resp = get_public(url).await?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("la página respondió {status}"));
    }
    let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
    // Límite de 5 MB para no gastar memoria con descargas grandes.
    let bytes = resp.bytes().await.map_err(|e| e.to_string())?;
    if bytes.len() > 5 * 1024 * 1024 {
        return Err("la página es demasiado grande".into());
    }
    let body = String::from_utf8_lossy(&bytes);
    let text = if ctype.contains("html") || body.trim_start().starts_with('<') {
        html_to_text(&body)
    } else if ctype.starts_with("text/") || ctype.contains("json") || ctype.contains("xml") {
        body.into_owned()
    } else {
        return Err(format!("tipo de contenido no legible ({ctype})"));
    };
    let mut out: String = text.chars().take(max).collect();
    if text.chars().count() > max {
        out.push_str("\n[…texto recortado]");
    }
    Ok(format!("URL: {url}\n\n{out}"))
}

/// Texto principal de una página: título + bloques de texto, sin scripts, estilos ni navegación.
pub fn html_to_text(html: &str) -> String {
    let doc = Html::parse_document(html);
    let title = Selector::parse("title").unwrap();
    let root_sel = Selector::parse("article, main, [role=main], body").unwrap();
    let skip = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe", "button"];
    let block = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "pre", "blockquote", "tr", "dt", "dd", "td", "th", "div", "section", "br"];

    let mut out = String::new();
    if let Some(t) = doc.select(&title).next() {
        out.push_str("# ");
        out.push_str(&collapse(&t.text().collect::<String>()));
        out.push_str("\n\n");
    }
    let Some(root) = doc.select(&root_sel).next() else { return out };

    fn walk(node: ego_tree::NodeRef<scraper::Node>, skip: &[&str], block: &[&str], out: &mut String) {
        for child in node.children() {
            match child.value() {
                scraper::Node::Text(t) => {
                    let s = t.trim();
                    if !s.is_empty() {
                        if !out.ends_with(['\n', ' ']) && !out.is_empty() {
                            out.push(' ');
                        }
                        out.push_str(&collapse(s));
                    }
                }
                scraper::Node::Element(e) => {
                    let name = e.name();
                    if skip.contains(&name) {
                        continue;
                    }
                    let is_block = block.contains(&name);
                    if is_block && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    if name.starts_with('h') && name.len() == 2 {
                        out.push_str("## ");
                    } else if name == "li" {
                        out.push_str("- ");
                    }
                    walk(child, skip, block, out);
                    if is_block && !out.ends_with('\n') {
                        out.push('\n');
                    }
                }
                _ => {}
            }
        }
    }
    let mut body = String::new();
    walk(*root, &skip, &block, &mut body);
    // Quitar líneas vacías repetidas y líneas de una sola palabra suelta de menús.
    let mut last_blank = false;
    for line in body.lines() {
        let l = line.trim();
        if l.is_empty() {
            if !last_blank {
                out.push('\n');
            }
            last_blank = true;
        } else {
            out.push_str(l);
            out.push('\n');
            last_blank = false;
        }
    }
    out
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_tags(s: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for c in s.chars() {
        match c {
            '<' => inside = true,
            '>' => inside = false,
            c if !inside => out.push(c),
            _ => {}
        }
    }
    out
}

pub fn now_text() -> String {
    // Sin dependencias extra: fecha civil a partir del tiempo Unix (hora local no disponible sin chrono → UTC).
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02} UTC", rem / 3600, (rem % 3600) / 60)
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsea_resultados_ddg() {
        let html = r#"<div class="result results_links"><h2><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&rut=x">Título <b>uno</b></a></h2>
        <a class="result__snippet">Fragmento   de prueba</a></div>
        <div class="result result--ad"><a class="result__a" href="https://ads.example">Anuncio</a></div>"#;
        let hits = parse_ddg(html, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].url, "https://example.com/a?b=1");
        assert_eq!(hits[0].title, "Título uno");
        assert_eq!(hits[0].snippet, "Fragmento de prueba");
    }

    #[test]
    fn extrae_texto_principal() {
        let html = "<html><head><title>Hola</title><style>x{}</style></head><body><nav>Menú</nav><main><h1>Cabecera</h1><p>Primer <b>párrafo</b>.</p><script>alert(1)</script><ul><li>uno</li></ul></main></body></html>";
        let t = html_to_text(html);
        assert!(t.contains("# Hola"));
        assert!(t.contains("## Cabecera"));
        assert!(t.contains("Primer párrafo"));
        assert!(t.contains("- uno"));
        assert!(!t.contains("alert") && !t.contains("Menú"));
    }

    #[tokio::test]
    async fn no_lee_direcciones_internas() {
        for ip in ["127.0.0.1", "10.0.0.1", "192.168.1.1", "172.16.0.1", "169.254.169.254", "100.100.1.1", "0.0.0.0", "::1", "::ffff:192.168.1.1", "fd7a:115c::1", "fe80::1", "2002:c0a8:101::1"] {
            assert!(!is_public_ip(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["1.1.1.1", "140.82.121.4", "2606:4700::1111"] {
            assert!(is_public_ip(ip.parse().unwrap()), "{ip}");
        }
        for u in ["http://127.0.0.1:1/", "http://localhost:1/", "http://[::1]:1/", "http://2130706433/", "http://192.168.0.1/"] {
            assert!(fetch(u, 1000).await.unwrap_err().contains("interna"), "{u}");
        }
    }

    #[test]
    fn fecha() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_443), (2025, 12, 21));
    }
}
