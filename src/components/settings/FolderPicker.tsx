import { useEffect, useState } from "react";
import { FolderOpen, Loader2 } from "lucide-react";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { api } from "@/lib/api";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { ask } from "@/components/ui/dialog";
import { inputCls } from "@/components/models/LoadDialog";
import { cn, formatBytes } from "@/lib/utils";

/** Carpeta de los modelos (chat o imágenes): al cambiarla ofrece mover los que ya hay. */
export function FolderPicker({ image = false, compact = false }: { image?: boolean; compact?: boolean }) {
  const { settings, saveSettings, scan, refreshSettings } = useEngine();
  const [moving, setMoving] = useState<{ file: string; done: number; total: number } | null>(null);
  const [msg, setMsg] = useState<{ text: string; bad?: boolean } | null>(null);
  useEffect(() => {
    const un = listen<{ file: string; done: number; total: number }>("move://progress", (e) => setMoving((m) => (m ? e.payload : m)));
    return () => void un.then((f) => f());
  }, []);
  if (!settings) return null;
  const dir = image ? settings.image.imageDir : settings.downloadDir;

  const change = async () => {
    const to = await open({ directory: true, defaultPath: dir || undefined, title: image ? "Carpeta del modelo de imágenes" : "Carpeta donde guardar los modelos" });
    if (typeof to !== "string" || to.toLowerCase() === dir.toLowerCase()) return;
    setMsg(null);
    try {
      const plan = await api.modelsMovePlan(image, to);
      const free = plan.free != null ? ` En el destino hay ${formatBytes(plan.free)} libres.` : "";
      const what = `${plan.files} ${plan.files === 1 ? "archivo" : "archivos"} (${formatBytes(plan.bytes)})`;
      if (plan.files && (await ask(`Los modelos nuevos se guardarán en:\n${to}\n\n¿Mover también lo que ya tienes, ${what}?${free}`, { ok: "Mover", cancel: "Dejarlos donde están" }))) {
        setMoving({ file: "", done: 0, total: plan.bytes });
        const left = await api.modelsMove(image, to);
        await refreshSettings();
        setMsg(left.length ? { text: `Movidos, pero no se pudieron borrar los originales:\n${left.join("\n")}`, bad: true } : { text: `Movidos ${what}.` });
      } else {
        // Sin mover, la carpeta anterior se sigue buscando para no perder de vista sus modelos.
        const dirs = settings.modelDirs.some((d) => d.toLowerCase() === dir.toLowerCase()) || !plan.files ? settings.modelDirs : [...settings.modelDirs, dir];
        await saveSettings(image ? { image: { ...settings.image, imageDir: to } } : { downloadDir: to, modelDirs: dirs });
      }
      await scan();
    } catch (e) {
      setMsg({ text: String(e), bad: true });
    }
    setMoving(null);
  };

  return (
    <div className={cn(!compact && "w-full")}>
      <div className="flex items-center gap-2">
        {compact ? <span className="max-w-[340px] truncate font-mono" title={dir}>{dir || "—"}</span> : <input readOnly value={dir} className={inputCls} />}
        <Button variant="outline" size={compact ? "sm" : undefined} className={cn(compact && "h-6 px-2 text-xs")} disabled={!!moving} onClick={() => void change()}>
          {moving ? <Loader2 className="h-4 w-4 animate-spin" /> : !compact && <FolderOpen className="h-4 w-4" />} Cambiar…
        </Button>
      </div>
      {moving && (
        <div className="mt-2 text-xs text-muted">
          Moviendo {moving.file} · {formatBytes(moving.done)} de {formatBytes(moving.total)}. No cierres la app.
          <div className="mt-1 h-1.5 overflow-hidden rounded bg-border">
            <div className="h-full bg-accent" style={{ width: `${moving.total ? (moving.done / moving.total) * 100 : 0}%` }} />
          </div>
        </div>
      )}
      {msg && <p className={cn("mt-2 whitespace-pre-line text-xs", msg.bad ? "text-danger" : "text-ok")}>{msg.text}</p>}
    </div>
  );
}
