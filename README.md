# LlamaDesk

App de escritorio para **Windows 10/11** (también compila en Linux) para ejecutar modelos **GGUF** en local, al estilo de LM Studio y Ollama. Interfaz en español, ligera, y con dos motores intercambiables:

- **llama.cpp oficial** (predeterminado): lee los mensajes mucho más rápido, carga antes y admite los modelos más nuevos.
- **ik_llama.cpp** (respaldo): escribe algo más rápido en algunos MoE con expertos en RAM, y es el único para cuantizaciones IQ_K. Entra solo si el oficial no puede con un modelo.

![Chat con un modelo local y el panel de rendimiento en vivo](docs/capturas/chat.png)

<details>
<summary><b>Más capturas: descargar modelos y servidor</b></summary>

**Descargar** — busca en Hugging Face y dice qué cabe en tu equipo:

![Buscador de modelos](docs/capturas/descargar.png)

**Modelos de imagen** — con la recomendación para tu gráfica y el predeterminado:

![Modelos de imagen](docs/capturas/modelos-de-imagen.png)

**Servidor** — para usar tus modelos desde otras apps y agentes:

![Página del servidor](docs/capturas/servidor.png)

</details>

## Qué incluye

| Área | Funciones |
|---|---|
| **Chat** | Streaming, detener, regenerar, editar y reenviar, continuar, copiar; prompt de sistema por conversación; imágenes (si el modelo tiene visión) y archivos de texto; bloque «Pensamiento»; tokens, tok/s y tiempo de cada respuesta; aviso al 90 % del contexto; autoguardado en SQLite; exportar a Markdown/JSON. |
| **Herramientas del modelo** | Buscar en internet (DuckDuckGo sin clave, o Tavily/Brave), leer páginas, fecha y hora, **generar imágenes** (stable-diffusion.cpp, Automatic1111/Forge, ComfyUI o API compatible con OpenAI) y **diseños tipo Canva** (SVG → PNG). También disponibles para agentes externos. |
| **Telemetría** | GPU (NVML; DXGI para AMD/Intel), CPU por núcleo, RAM, tok/s en vivo, contexto, capas en GPU, KV cache, Flash Attention, servidor. 1 s con la ventana activa, 5 s en segundo plano, en pausa si está minimizada. |
| **Modelos** | Escaneo de `.gguf` (también divididos), lectura del encabezado GGUF sin cargar pesos: arquitectura, parámetros totales/activos, cuantización, contexto, capas, MoE, visión, herramientas; compatibilidad 🟢🟡🟠🔴; perfiles por modelo; borrar a la papelera. |
| **Descargar** | Catálogo de Hugging Face con filtros, una fila por cuantización con etiquetas y la **recomendada** para tu equipo, metadatos remotos leídos con `Range` (sin descargar el modelo), proyector de visión automático, descargas reanudables con verificación SHA256, **carpeta de destino elegible en cualquier unidad**. |
| **Estimador** | «¿Cabe en mi GPU?» con KV cache por capa (SWA e híbridos incluidos) y **reparto automático**: capas a la GPU y expertos MoE a la RAM, verificado con el log del motor y reintentos ante falta de memoria; el reparto ganador se guarda por modelo. |
| **Configuración** | Contexto con medidor en vivo, KV cache, Flash Attention, capas, MoE, batch, hilos, mmap/mlock (o `--load-mode`), RoPE/YaRN, opciones de ik_llama.cpp, muestreo con presets, optimizar velocidad / calibrar hilos / comparar motores con benchmarks reales, actualización de llama.cpp y recompilación de ik_llama.cpp para tu PC. |
| **Servidor local** | Gateway propio (axum) con APIs **OpenAI**, **Ollama** y **Anthropic Messages**, **MCP** para las herramientas, claves API, CORS, límite de tasa, varios modelos con carga bajo demanda y `keep_alive`, alias, red local, log de peticiones, fragmentos de conexión, arranque con Windows en la bandeja y modo `--headless`. |

Las opciones de línea de comandos se detectan con `llama-server --help` en cada versión del motor: nunca se envía un flag que no exista.

## Requisitos para compilar

- [Node.js](https://nodejs.org) 20 o superior
- [Rust](https://rustup.rs) estable (MSVC)
- Visual Studio Build Tools con «Desarrollo de escritorio con C++» y WebView2 (incluido en Windows 11)
- Para compilar ik_llama.cpp: CMake y Ninja (vienen con las Build Tools), git y **CUDA Toolkit 12** (para la variante CUDA)

## Puesta en marcha

```powershell
npm install
# Motores oficiales de llama.cpp (CPU y CUDA 12) → src-tauri/binaries/engine
./scripts/fetch-engines.ps1
# ik_llama.cpp (CUDA y CPU) → src-tauri/binaries/engine/ik-*   (tarda bastante)
./scripts/build-ik-llama.ps1
# Desarrollo
npm run tauri dev
```

`fetch-engines.ps1` fija la versión en `engines.lock.json`; `build-ik-llama.ps1` añade el commit de ik_llama.cpp. Opciones útiles:

```powershell
./scripts/fetch-engines.ps1 -Tag latest                     # actualizar llama.cpp
./scripts/build-ik-llama.ps1 -Variant cpu -Native           # solo CPU, optimizado para este PC
./scripts/build-ik-llama.ps1 -SourceDir "D:\ik_llama.cpp"   # reutilizar un clon existente
```

## Instalador

```powershell
./scripts/build-installer.ps1       # instalador + paquete con todos los motores
./scripts/build-installer.ps1 -Lite # solo el instalador
./scripts/build-installer.ps1 -Bump minor # 0.1.x -> 0.2.0 (por defecto sube 0.1.0 -> 0.1.1)
```

Cada instalador sube la versión solo; está en `package.json` y de ahí la toman la app y el instalador. El resultado queda en `dist-installer/`: `LlamaDesk_x.y.z_x64-setup.exe` (~6 MB) y `LlamaDesk-motores.zip`. Van separados porque NSIS no admite más de 2 GB. **Deja los dos en la misma carpeta**: el instalador comprueba el SHA256 del paquete y lo instala. Sin él, la app ofrece descargar llama.cpp en Configuración → Motor. El usuario solo necesita el **driver de NVIDIA**; si CUDA no arranca, se usa la CPU y se avisa. Al desinstalar no se tocan los modelos.

## Perfil «Ultron»

`profiles/ultron.json` define el perfil predeterminado: llama.cpp oficial, reparto automático, el mayor contexto que quepa (8K–32K), KV `q8_0`, Flash Attention `auto`, `-b 2048 -ub 512` (2048 en MoE), hilos = núcleos físicos (solo P-cores en CPUs híbridas), mmap sí / mlock no, `--jinja`, prioridad alta del motor y herramientas de internet activadas. Edítalo para cambiar los valores.

## Carpeta de los modelos

En Configuración → General (o en Descargar) se elige la carpeta de los modelos de chat y la del modelo de imágenes, en cualquier unidad. Al cambiarla, la app ofrece mover lo que ya hay: copia, comprueba el tamaño, actualiza ajustes y proyectores, y solo entonces borra los originales. Si algo falla, todo sigue en su sitio.

## Contexto automático

Con «Contexto automático» (Configuración → Contexto y carga, activado por defecto), si una petición no cabe se recarga el modelo con más contexto antes de responder, hasta lo que permita la memoria. Tras 3 minutos en reposo baja si sobra al menos la mitad y se liberan 200 MB o más. Nunca recarga con otra respuesta en marcha. Vale para el chat y para el servidor.

## Visual Studio y VS Code

Inicia el servidor (pestaña Servidor) y usa el modelo **`auto`**: es siempre el que esté cargado en LlamaDesk y, si no hay ninguno, carga el último usado.

- Visual Studio 2026: Copilot Chat → Add model provider → Ollama, `http://127.0.0.1:11434`.
- VS Code: «Chat: Manage Language Models» → Custom Endpoint, `http://127.0.0.1:11434/v1/chat/completions`.

## Imágenes

En Configuración → Imágenes, «Automático» usa el modelo que elijas como predeterminado, con su propio motor (stable-diffusion.cpp). Se descargan en **Descargar → Modelos de imagen** (Z-Image-Turbo, FLUX.2 klein 4B, Qwen-Image 2.1 Turbo, RealVisXL V5 Lightning o DreamShaper 8): cada uno indica si va bien en tu gráfica, trae todo lo que necesita y se guarda en su propia carpeta. Al pedir una imagen en el chat se libera la GPU, entra el generador y, al terminar, fallar o cancelar, vuelve el modelo de texto. Se guarda en `<usuario>/LlamaDesk/imagen` y los motores del usuario en `<usuario>/LlamaDesk/engine` (tienen prioridad sobre los del instalador).

## Logo e instalador

`branding/logo.svg` es el original. Tras cambiarlo: `npx tauri icon branding/logo.svg` y `./scripts/build-installer-art.ps1` (imágenes de la ventana del instalador, desde `branding/installer.html`).

## Modo servidor

En la pestaña **Servidor**: interruptor de inicio, puerto (11434 por defecto, como Ollama), solo este PC o red local, claves, alias y modelo predeterminado. Endpoints:

```
/v1/models  /v1/chat/completions  /v1/completions  /v1/embeddings     (OpenAI)
/api/tags  /api/ps  /api/show  /api/chat  /api/generate  /api/embed    (Ollama)
/v1/messages  /v1/messages/count_tokens                                (Anthropic)
/mcp                                                                   (MCP: herramientas de LlamaDesk)
```

**Fuera de la red local** (sección «Acceso desde fuera de tu red»): publica el servidor por HTTPS con [Tailscale](https://tailscale.com), sin abrir puertos del router. «Solo mis dispositivos» (`tailscale serve`) o «Público en internet» (`tailscale funnel`). La clave API solo se exige a lo que llega desde internet; este PC, la red local y tus dispositivos de Tailscale entran sin clave (se puede exigir a todos en **Seguridad**). Se retira al detenerlo o cerrar la app, y nunca usa puertos de Tailscale que ya tengas ocupados.

Sin ventana, como servicio (`--tunnel private|public` lo publica fuera de la red):

```powershell
llamadesk.exe --headless --port 8080 --host 127.0.0.1 --model coder
```

## Rendimiento (objetivos)

| Métrica (sin contar llama-server) | Objetivo |
|---|---|
| RAM de la app en reposo | < 120 MB |
| CPU de la app en reposo | < 0.5 % |
| CPU de la app generando | < 3 % |
| Arranque hasta ventana usable | < 1.5 s |
| Instalador sin motores | < 15 MB |

Se comprueban en el panel oculto **Diagnóstico de rendimiento** (`Ctrl+Mayús+D`). La interfaz va con prioridad «por debajo de lo normal», el backend usa 2 hilos de tokio, el streaming se repinta como mucho una vez por frame, las listas están virtualizadas y las pestañas se cargan bajo demanda.

## Tests

```powershell
cd src-tauri
cargo test
```

Cubren el lector de flags, el constructor de argumentos de ambos motores, el parser GGUF, el estimador de memoria, el catálogo de Hugging Face, las descargas, las APIs de Ollama/Anthropic, las claves API, la base de datos y el render de diseños.

## Estructura

```
src-tauri/src/
  engine/      sidecar, args_builder (oficial + ik), flags_detect, health, job (Windows Job Object)
  telemetry/   gpu_nvml, gpu_dxgi, cpu_ram, inference_metrics
  gguf/        parser, remote_header, model_info, quant
  hub/         hf_api, catalog, downloader
  server/      gateway, openai_api, ollama_api, anthropic_api, mcp, auth, model_router
  estimator/   memory_estimator (+ tests)
  tools/       web (búsqueda, lectura), image (generación y diseños)
  db/          SQLite (WAL) y migraciones
src/
  components/  telemetry, chat, models, settings, ui, layout
  stores/  lib/  pages/
```

## Licencia

[MIT](LICENSE). Los motores (llama.cpp, ik_llama.cpp, stable-diffusion.cpp) y los modelos no forman parte de este repositorio y tienen sus propias licencias.
