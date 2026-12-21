import { useEffect, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { Copy, X } from "lucide-react";
import { useUi } from "@/stores/ui";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";

/** Visor de logs de llama-server (las últimas 3000 líneas). */
export function LogsPanel() {
  const { logsOpen, toggleLogs } = useUi();
  const logs = useEngine((s) => s.logs);
  const state = useEngine((s) => s.state);
  const [filter, setFilter] = useState("");
  const ref = useRef<HTMLDivElement>(null);
  const lines = filter ? logs.filter((l) => l.toLowerCase().includes(filter.toLowerCase())) : logs;
  // Lista virtualizada: miles de líneas sin coste.
  const virt = useVirtualizer({ count: lines.length, getScrollElement: () => ref.current, estimateSize: () => 15, overscan: 20 });

  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [lines.length, logsOpen]);

  if (!logsOpen) return null;

  return (
    <div className="flex h-72 shrink-0 flex-col border-t border-border bg-panel">
      <div className="flex h-9 items-center gap-2 border-b border-border px-3 text-xs">
        <span className="font-semibold">Logs del motor</span>
        {state?.version && <span className="text-muted">{state.version}</span>}
        <input
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filtrar…"
          className="ml-auto h-6 w-48 rounded border border-border bg-panel-2 px-2 outline-none focus:border-accent"
        />
        <Button size="icon" variant="ghost" title="Copiar todo" onClick={() => void navigator.clipboard.writeText(logs.join("\n"))}>
          <Copy className="h-3.5 w-3.5" />
        </Button>
        <Button size="icon" variant="ghost" title="Cerrar" onClick={toggleLogs}>
          <X className="h-3.5 w-3.5" />
        </Button>
      </div>
      <div ref={ref} className="selectable flex-1 overflow-auto px-3 py-2 font-mono text-[11px] text-muted">
        {lines.length ? (
          <div className="relative" style={{ height: virt.getTotalSize() }}>
            {virt.getVirtualItems().map((it) => (
              <div key={it.index} className="absolute left-0 top-0 h-[15px] whitespace-pre leading-[15px]" style={{ transform: `translateY(${it.start}px)` }}>
                {lines[it.index]}
              </div>
            ))}
          </div>
        ) : (
          "Sin actividad todavía."
        )}
      </div>
    </div>
  );
}
