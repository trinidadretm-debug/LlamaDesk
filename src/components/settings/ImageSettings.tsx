import { useEffect, useState, type ReactNode } from "react";
import { Check, Download, FolderOpen, Loader2 } from "lucide-react";
import { open } from "@tauri-apps/plugin-dialog";
import { api, type ImageSettings as Img } from "@/lib/api";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { Field, inputCls } from "@/components/models/LoadDialog";
import { useDownloads } from "@/stores/downloads";
import { cn, formatBytes } from "@/lib/utils";
import { FolderPicker } from "./FolderPicker";

function PathInput({ value, onChange, directory, filters }: { value: string; onChange: (v: string) => void; directory?: boolean; filters?: { name: string; extensions: string[] }[] }) {
  return (
    <div className="flex gap-1">
      <input value={value} onChange={(e) => onChange(e.target.value)} className={inputCls} />
      <Button
        size="icon"
        variant="outline"
        onClick={async () => {
          const r = await open({ directory, filters, defaultPath: value || undefined });
          if (typeof r === "string") onChange(r);
        }}
      >
        <FolderOpen className="h-4 w-4" />
      </Button>
    </div>
  );
}

function Box({ title, desc, children }: { title: string; desc?: string; children: ReactNode }) {
  return (
    <section className="mb-5 rounded-lg border border-border bg-panel-2 p-4">
      <h3 className="font-semibold">{title}</h3>
      {desc && <p className="mb-3 mt-0.5 text-xs text-muted">{desc}</p>}
      {children}
    </section>
  );
}

const BACKENDS: { id: Img["backend"]; label: string; desc: string }[] = [
  { id: "auto", label: "Automático", desc: "Recomendado: Z-Image-Turbo con su propio motor (stable-diffusion.cpp), a la medida de tu GPU." },
  { id: "none", label: "Ninguno", desc: "Solo diseños (SVG → PNG), sin generar imágenes." },
  { id: "sdcpp", label: "stable-diffusion.cpp", desc: "Local, como llama.cpp pero para imágenes (SD 1.5, SDXL, SD3.5, FLUX en GGUF o safetensors)." },
  { id: "a1111", label: "Automatic1111 / Forge", desc: "Usa un WebUI ya instalado (arrancado con --api)." },
  { id: "comfyui", label: "ComfyUI", desc: "Usa un ComfyUI ya instalado. Flujo propio opcional en formato API." },
  { id: "openai", label: "API compatible con OpenAI", desc: "Cualquier servidor con /v1/images/generations (LocalAI, sd-server, servicios en la nube)." },
];

/** Estado e instalación del generador recomendado. */
function AutoPanel() {
  const [st, setSt] = useState<Awaited<ReturnType<typeof api.imageStatus>> | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const { rows, live, init } = useDownloads();
  useEffect(() => void init(), [init]);
  const files = rows.filter((r) => r.kind === "image");
  const done = files.filter((r) => r.status === "done").length;
  useEffect(() => void api.imageStatus().then(setSt), [done, busy]);
  if (!st) return null;
  const total = files.reduce((n, r) => n + r.size, 0);
  const got = files.reduce((n, r) => n + (r.status === "done" ? r.size : (live[r.id]?.downloaded ?? r.downloaded)), 0);
  const active = files.some((r) => r.status !== "done");

  if (st.ready)
    return (
      <p className="mt-3 flex items-center gap-2 rounded-md border border-ok/40 bg-ok/10 p-3 text-sm">
        <Check className="h-4 w-4 text-ok" /> Listo: {st.model}. Pide una imagen en el chat y se usará solo.
      </p>
    );
  return (
    <div className="mt-3 rounded-md border border-border bg-panel p-3 text-sm">
      {active ? (
        <>
          <p>
            Descargando el generador… {formatBytes(got)} de {formatBytes(total)}
          </p>
          <div className="mt-2 h-1.5 overflow-hidden rounded bg-border">
            <div className="h-full bg-accent" style={{ width: `${total ? (got / total) * 100 : 0}%` }} />
          </div>
          <p className="mt-2 text-xs text-muted">Puedes pausarlo o reanudarlo en la pestaña Descargar.</p>
        </>
      ) : (
        <div className="flex items-center gap-3">
          <span className="flex-1">Aún no está instalado. Se descargan el motor y Z-Image-Turbo {st.quant} (licencia Apache 2.0), entre 6 y 11 GB.</span>
          <Button
            disabled={busy}
            onClick={async () => {
              setBusy(true);
              setErr(null);
              try {
                await api.imageInstall();
              } catch (e) {
                setErr(String(e));
              }
              setBusy(false);
            }}
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />} Instalar
          </Button>
        </div>
      )}
      {busy && active && <p className="mt-1 text-xs text-muted">Instalando también el motor de imágenes…</p>}
      {err && <p className="mt-2 text-xs text-danger">{err}</p>}
    </div>
  );
}

/** Configuración → Imágenes: generación (crear_imagen) y diseños tipo Canva (crear_diseno). */
export function ImageSettings() {
  const { settings, saveSettings } = useEngine();
  const [hasKey, setHasKey] = useState(false);
  useEffect(() => void api.secretHas("image_api_key").then(setHasKey), []);
  if (!settings) return null;
  const im = settings.image;
  const set = (patch: Partial<Img>) => void saveSettings({ image: { ...im, ...patch } });

  return (
    <>
      <Box title="Diseños tipo Canva" desc="El modelo crea carteles, portadas, publicaciones para redes, tarjetas o logotipos escribiendo un SVG (texto nítido, formas, degradados) que se convierte a PNG. No usa la GPU.">
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={im.designEnabled} onChange={(e) => set({ designEnabled: e.target.checked })} className="accent-[var(--color-accent)]" />
          Activar la herramienta crear_diseno
        </label>
        <div className="mt-3 max-w-xl">
          <Field label="Carpeta donde guardar imágenes y diseños">
            <PathInput value={im.outputDir} onChange={(v) => set({ outputDir: v })} directory />
          </Field>
        </div>
      </Box>

      <Box title="Generador de imágenes" desc="Para la herramienta crear_imagen. Los resultados aparecen dentro del chat.">
        <div className="grid grid-cols-6 gap-1 rounded-md bg-panel p-1">
          {BACKENDS.map((b) => (
            <button key={b.id} onClick={() => set({ backend: b.id })} title={b.desc} className={cn("rounded px-2 py-1.5 text-xs", im.backend === b.id ? "bg-accent text-accent-fg" : "text-muted hover:text-fg")}>
              {b.label}
            </button>
          ))}
        </div>
        <p className="mt-2 text-xs text-muted">{BACKENDS.find((b) => b.id === im.backend)?.desc}</p>

        {im.backend === "auto" && (
          <>
            <AutoPanel key={im.imageDir} />
            <div className="mt-3 max-w-xl">
              <Field label="Carpeta del modelo de imágenes">
                <FolderPicker image />
              </Field>
            </div>
          </>
        )}

        {im.backend !== "none" && (
          <>
            <label className="mt-3 flex items-start gap-2 text-sm">
              <input type="checkbox" checked={im.freeVram} onChange={(e) => set({ freeVram: e.target.checked })} className="mt-0.5 accent-[var(--color-accent)]" />
              <span>
                Liberar la VRAM del modelo de texto mientras se genera
                <span className="block text-xs text-muted">Entra el motor de imágenes, genera y vuelve solo el modelo que estabas usando.</span>
              </span>
            </label>
            <div className="mt-3 grid grid-cols-5 gap-3">
              <Field label="Ancho">
                <input type="number" step={64} value={im.width} onChange={(e) => set({ width: Number(e.target.value) || 1024 })} className={inputCls} />
              </Field>
              <Field label="Alto">
                <input type="number" step={64} value={im.height} onChange={(e) => set({ height: Number(e.target.value) || 1024 })} className={inputCls} />
              </Field>
              {im.backend !== "auto" && <Field label="Pasos">
                <input type="number" value={im.steps} onChange={(e) => set({ steps: Number(e.target.value) || 20 })} className={inputCls} />
              </Field>}
              {im.backend !== "auto" && <Field label="CFG">
                <input type="number" step={0.5} value={im.cfg} onChange={(e) => set({ cfg: Number(e.target.value) || 7 })} className={inputCls} />
              </Field>}
              <div />
            </div>
            <div className={cn("mt-3", im.backend === "auto" && "hidden")}>
              <Field label="Prompt negativo por defecto">
                <input value={im.negative} onChange={(e) => set({ negative: e.target.value })} className={inputCls} />
              </Field>
            </div>
          </>
        )}

        {im.backend === "sdcpp" && (
          <div className="mt-4 grid grid-cols-2 gap-3">
            <Field label="Ejecutable sd.exe (releases de leejet/stable-diffusion.cpp)">
              <PathInput value={im.sdExe} onChange={(v) => set({ sdExe: v })} filters={[{ name: "sd", extensions: ["exe"] }]} />
            </Field>
            <Field label="Tipo de modelo">
              <select value={im.sdModelKind} onChange={(e) => set({ sdModelKind: e.target.value as Img["sdModelKind"] })} className={inputCls}>
                <option value="checkpoint">Checkpoint completo (SD 1.5 / SDXL) · -m</option>
                <option value="diffusion">Modelo de difusión separado (FLUX / SD3.5) · --diffusion-model</option>
              </select>
            </Field>
            <Field label="Modelo">
              <PathInput value={im.sdModel} onChange={(v) => set({ sdModel: v })} filters={[{ name: "Modelos", extensions: ["safetensors", "gguf", "ckpt"] }]} />
            </Field>
            <Field label="VAE (opcional)">
              <PathInput value={im.sdVae} onChange={(v) => set({ sdVae: v })} />
            </Field>
            {im.sdModelKind === "diffusion" && (
              <>
                <Field label="CLIP-L">
                  <PathInput value={im.sdClipL} onChange={(v) => set({ sdClipL: v })} />
                </Field>
                <Field label="Codificador LLM (Z-Image, FLUX.2/3, Qwen-Image)">
                  <PathInput value={im.sdLlm} onChange={(v) => set({ sdLlm: v })} />
                </Field>
                <Field label="T5-XXL">
                  <PathInput value={im.sdT5xxl} onChange={(v) => set({ sdT5xxl: v })} />
                </Field>
                <Field label="CLIP-G (SD3.5)">
                  <PathInput value={im.sdClipG} onChange={(v) => set({ sdClipG: v })} />
                </Field>
              </>
            )}
            <Field label="Argumentos extra" hint="p. ej. --sampling-method euler_a">
              <input value={im.sdExtraArgs} onChange={(e) => set({ sdExtraArgs: e.target.value })} className={inputCls} />
            </Field>
          </div>
        )}

        {im.backend === "a1111" && (
          <div className="mt-4 max-w-xl">
            <Field label="URL de Automatic1111 / Forge">
              <input value={im.a1111Url} onChange={(e) => set({ a1111Url: e.target.value })} className={inputCls} />
            </Field>
          </div>
        )}

        {im.backend === "comfyui" && (
          <div className="mt-4 grid grid-cols-2 gap-3">
            <Field label="URL de ComfyUI">
              <input value={im.comfyUrl} onChange={(e) => set({ comfyUrl: e.target.value })} className={inputCls} />
            </Field>
            <Field label="Checkpoint (flujo básico)">
              <input value={im.comfyCheckpoint} onChange={(e) => set({ comfyCheckpoint: e.target.value })} className={inputCls} />
            </Field>
            <div className="col-span-2">
              <Field label="Flujo propio en formato API (opcional)" hint="marcadores: %PROMPT% %NEGATIVE% %WIDTH% %HEIGHT% %SEED% %STEPS%">
                <PathInput value={im.comfyWorkflow} onChange={(v) => set({ comfyWorkflow: v })} filters={[{ name: "JSON", extensions: ["json"] }]} />
              </Field>
            </div>
          </div>
        )}

        {im.backend === "openai" && (
          <div className="mt-4 grid grid-cols-3 gap-3">
            <Field label="URL base">
              <input value={im.openaiUrl} onChange={(e) => set({ openaiUrl: e.target.value })} className={inputCls} />
            </Field>
            <Field label="Modelo">
              <input value={im.openaiModel} onChange={(e) => set({ openaiModel: e.target.value })} className={inputCls} />
            </Field>
            <Field label="Clave API (opcional)" hint={hasKey ? "guardada" : "se guarda cifrada"}>
              <input
                type="password"
                placeholder={hasKey ? "••••••••" : ""}
                onBlur={async (e) => {
                  if (e.target.value) {
                    await api.secretSet("image_api_key", e.target.value);
                    setHasKey(true);
                    e.target.value = "";
                  }
                }}
                className={inputCls}
              />
            </Field>
          </div>
        )}
      </Box>
    </>
  );
}
