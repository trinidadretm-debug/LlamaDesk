import { useEffect, useState } from "react";
import { Check, Download, FolderOpen, Loader2, Star } from "lucide-react";
import { api, type ImageCatalog, type ImageFit, type ImageModel } from "@/lib/api";
import { useDownloads } from "@/stores/downloads";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { Chip } from "@/components/ui/chips";
import { FolderPicker } from "@/components/settings/FolderPicker";
import { cn, formatBytes } from "@/lib/utils";

const FIT: Record<ImageFit, { label: string; tone: "ok" | "warn" | "orange" | "danger"; tip: string }> = {
  good: { label: "🟢 Va bien en tu gráfica", tone: "ok", tip: "Cabe entero en la memoria de la gráfica." },
  slow: { label: "🟡 Funciona, pero más lento", tone: "warn", tip: "No cabe entero en la gráfica: se reparte con la RAM." },
  cpu: { label: "🟠 Sin gráfica NVIDIA: lento", tone: "orange", tip: "No se ha detectado una gráfica NVIDIA. Puede tardar varios minutos por imagen." },
  none: { label: "🔴 No recomendado: falta memoria", tone: "danger", tip: "No cabe ni sumando la RAM de este PC." },
};

function ModelCard({ m, onChanged }: { m: ImageModel; onChanged: () => void }) {
  const { settings, saveSettings } = useEngine();
  const { rows, live } = useDownloads();
  const [quant, setQuant] = useState(() => (m.quants.find((q) => q.active) ?? m.quants.find((q) => q.installed))?.name ?? m.best);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const q = m.quants.find((x) => x.name === quant) ?? m.quants[0];
  const norm = (p: string) => p.replace(/\//g, "\\").toLowerCase();
  const files = rows.filter((r) => r.kind === "image" && r.status !== "done" && norm(r.dest).startsWith(norm(m.dir) + "\\"));
  const total = files.reduce((n, r) => n + r.size, 0);
  const got = files.reduce((n, r) => n + (live[r.id]?.downloaded ?? r.downloaded), 0);

  const run = async (f: () => Promise<unknown>) => {
    setBusy(true);
    setErr(null);
    try {
      await f();
    } catch (e) {
      setErr(String(e));
    }
    setBusy(false);
    onChanged();
  };

  return (
    <div className={cn("rounded-lg border bg-panel-2 p-3", q.active ? "border-accent" : "border-border")}>
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-64 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            {m.recommended && <Star className="h-4 w-4 fill-accent text-accent" />}
            <a href={`https://huggingface.co/${m.repo}`} target="_blank" rel="noreferrer" className="font-semibold hover:text-accent">
              {m.name}
            </a>
            {m.recommended && <Chip tone="accent">Recomendado para tu equipo</Chip>}
            {q.active && (
              <Chip tone="ok">
                <Check className="h-3 w-3" /> Predeterminado
              </Chip>
            )}
            {q.installed && !q.active && <Chip>Descargado</Chip>}
          </div>
          <p className="mt-1 text-sm text-muted">{m.desc}</p>
          <div className="mt-2 flex flex-wrap gap-1.5">
            <Chip tone={FIT[q.fit].tone} title={FIT[q.fit].tip}>
              {FIT[q.fit].label}
            </Chip>
            <Chip title="Todo lo que necesita: modelo, codificador de texto y VAE">{formatBytes(q.size)} en total</Chip>
            <Chip tone={m.nonCommercial ? "warn" : "default"}>
              Licencia {m.license}
              {m.nonCommercial && " · uso no comercial"}
            </Chip>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {m.quants.length > 1 && (
            <select value={quant} onChange={(e) => setQuant(e.target.value)} aria-label={`Versión de ${m.name}`} className="h-8 rounded-md border border-border bg-panel px-2 text-sm outline-none">
              {m.quants.map((x) => (
                <option key={x.name} value={x.name}>
                  {x.name}
                  {x.name === m.best ? " (la mejor para ti)" : ""}
                  {x.installed ? " ✓" : ""}
                </option>
              ))}
            </select>
          )}
          {!q.installed && (
            <Button size="sm" disabled={busy || files.length > 0} onClick={() => void run(() => api.imageInstall(m.id, q.name))}>
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />} Descargar
            </Button>
          )}
          {q.installed && !q.active && settings && (
            <Button size="sm" variant="outline" disabled={busy} onClick={() => void run(() => saveSettings({ image: { ...settings.image, imageModel: `${m.id}:${q.name}` } }))}>
              Usar como predeterminado
            </Button>
          )}
        </div>
      </div>
      {files.length > 0 && (
        <div className="mt-2 text-xs text-muted">
          {files.some((r) => r.status === "error") ? "La descarga ha fallado" : files.every((r) => r.status === "paused") ? "Descarga en pausa" : "Descargando"}: {formatBytes(got)} de {formatBytes(total)}. Se controla en la pestaña Descargar.
          <div className="mt-1 h-1.5 overflow-hidden rounded bg-border">
            <div className="h-full bg-accent" style={{ width: `${total ? (got / total) * 100 : 0}%` }} />
          </div>
        </div>
      )}
      {err && <p className="mt-2 text-xs text-danger">{err}</p>}
    </div>
  );
}

/** Catálogo de modelos de imagen: descargar, ver si va bien en esta gráfica y elegir el predeterminado. */
export function ImageModels() {
  const { settings, saveSettings } = useEngine();
  const { rows, init } = useDownloads();
  const [cat, setCat] = useState<ImageCatalog | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const load = () => void api.imageCatalog().then(setCat).catch((e) => setErr(String(e)));
  useEffect(() => void init(), [init]);
  const done = rows.filter((r) => r.kind === "image" && r.status === "done").length;
  useEffect(load, [done, settings?.image.imageDir, settings?.image.imageModel]);
  if (err) return <p className="text-sm text-danger">{err}</p>;
  if (!cat || !settings) return null;
  const backend = settings.image.backend;

  return (
    <div className="space-y-3">
      <p className="text-sm text-muted">
        {cat.gpu ? (
          <>
            Recomendaciones para tu <span className="text-fg">{cat.gpu}</span> ({(cat.vram / 1024 ** 3).toFixed(0)} GB).
          </>
        ) : (
          "No se ha detectado una gráfica NVIDIA: se recomienda el modelo más ligero."
        )}{" "}
        El predeterminado es el que se usa al pedir una imagen en el chat o desde un agente.
      </p>
      <div className="flex items-center gap-2 text-xs">
        <FolderOpen className="h-3.5 w-3.5 text-muted" />
        <span className="text-muted">Guardar en:</span>
        <FolderPicker image compact />
      </div>
      {backend !== "auto" && (
        <div className="flex items-center gap-3 rounded-md border border-warn/40 bg-warn/10 p-3 text-sm">
          <span className="flex-1">Ahora las imágenes se hacen con otro generador, elegido en Configuración → Imágenes. Estos modelos no se usarán hasta que vuelvas a «Automático».</span>
          <Button size="sm" variant="outline" onClick={() => void saveSettings({ image: { ...settings.image, backend: "auto" } })}>
            Usar Automático
          </Button>
        </div>
      )}
      {!cat.engineInstalled && cat.models.some((m) => m.quants.some((q) => q.installed)) && <p className="text-xs text-warn">Falta el motor de imágenes: se instala al descargar un modelo.</p>}
      {cat.models.map((m) => (
        <ModelCard key={m.id} m={m} onChanged={load} />
      ))}
    </div>
  );
}
