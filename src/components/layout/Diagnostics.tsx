import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { invoke } from "@tauri-apps/api/core";
import { useTelemetry } from "@/stores/telemetry";
import { Button } from "@/components/ui/button";
import { cn, formatBytes } from "@/lib/utils";

let startupMs: number | null = null;

/** Se llama una vez cuando la interfaz ya es usable. */
export async function markReady() {
  if (startupMs === null) startupMs = await invoke<number>("app_ready").catch(() => null);
}

/** Panel oculto «Diagnóstico de rendimiento» (Ctrl+Mayús+D): comprueba los objetivos de la sección 8.5. */
export function Diagnostics() {
  const [open, setOpen] = useState(false);
  const { cpu, inference } = useTelemetry();
  const idle = useRef<{ cpu: number[]; ram: number[] }>({ cpu: [], ram: [] });
  const gen = useRef<number[]>([]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "d") {
        e.preventDefault();
        setOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Muestras de la propia app en reposo y durante la generación.
  useEffect(() => {
    if (!cpu) return;
    if (inference?.busy) gen.current = [...gen.current.slice(-59), cpu.appCpu];
    else {
      idle.current.cpu = [...idle.current.cpu.slice(-59), cpu.appCpu];
      idle.current.ram = [...idle.current.ram.slice(-59), cpu.appRam];
    }
  }, [cpu, inference?.busy]);

  if (!open) return null;
  const avg = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
  const idleCpu = avg(idle.current.cpu);
  const idleRam = avg(idle.current.ram);
  const genCpu = avg(gen.current);
  const rows: { k: string; v: string; target: string; ok: boolean | null }[] = [
    { k: "RAM de la app en reposo", v: idleRam ? formatBytes(idleRam) : "—", target: "< 120 MB", ok: idleRam ? idleRam < 120 * 1024 ** 2 : null },
    { k: "CPU de la app en reposo", v: idleCpu != null ? `${idleCpu.toFixed(2)} %` : "—", target: "< 0.5 %", ok: idleCpu != null ? idleCpu < 0.5 : null },
    { k: "CPU de la app generando", v: genCpu != null ? `${genCpu.toFixed(2)} %` : "genera algo para medir", target: "< 3 %", ok: genCpu != null ? genCpu < 3 : null },
    { k: "Arranque hasta ventana usable", v: startupMs != null ? `${(startupMs / 1000).toFixed(2)} s` : "—", target: "< 1.5 s", ok: startupMs != null ? startupMs < 1500 : null },
  ];

  return (
    <div className="fixed bottom-4 right-4 z-50 w-[420px] rounded-lg border border-border bg-panel p-4 text-xs">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-semibold">Diagnóstico de rendimiento</span>
        <Button size="icon" variant="ghost" className="h-6 w-6" onClick={() => setOpen(false)}>
          <X className="h-3.5 w-3.5" />
        </Button>
      </div>
      <table className="w-full">
        <tbody>
          {rows.map((r) => (
            <tr key={r.k} className="border-b border-border last:border-0">
              <td className="py-1">{r.k}</td>
              <td className="text-right font-mono">{r.v}</td>
              <td className="pl-2 text-right text-muted">{r.target}</td>
              <td className={cn("pl-2 text-right", r.ok === null ? "text-muted" : r.ok ? "text-ok" : "text-danger")}>{r.ok === null ? "·" : r.ok ? "OK" : "NO"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="mt-3 grid grid-cols-2 gap-2 font-mono">
        <div className="rounded border border-border p-2">
          <div className="text-muted">LlamaDesk (UI + WebView2)</div>
          {cpu ? `${formatBytes(cpu.appRam)} · ${cpu.appCpu.toFixed(1)} % CPU` : "—"}
        </div>
        <div className="rounded border border-border p-2">
          <div className="text-muted">Motor (llama-server)</div>
          {cpu?.engineRam ? `${formatBytes(cpu.engineRam)} · ${cpu.engineCpu.toFixed(1)} % CPU` : "sin modelo"}
        </div>
      </div>
      <p className="mt-2 text-muted">La CPU se expresa sobre el total del equipo. El tamaño del instalador se mide al compilarlo (scripts/build-installer.ps1).</p>
    </div>
  );
}
