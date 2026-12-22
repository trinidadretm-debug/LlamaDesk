import { X } from "lucide-react";
import { useUi } from "@/stores/ui";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { EngineKind, Sampling, ToolSettings } from "@/lib/api";

const PRESETS: Record<string, Sampling> = {
  Preciso: { temperature: 0.2, top_p: 0.9, top_k: 20, min_p: 0.05, repeat_penalty: 1.05 },
  Equilibrado: { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.05 },
  Creativo: { temperature: 1.0, top_p: 0.98, top_k: 80, min_p: 0.02, repeat_penalty: 1.0 },
};

function Slider({ label, value, min, max, step, onChange, fmt }: { label: string; value: number | undefined; min: number; max: number; step: number; onChange: (v: number) => void; fmt?: (v: number) => string }) {
  const v = value ?? min;
  return (
    <label className="block">
      <div className="mb-1 flex justify-between text-xs">
        <span className="text-muted">{label}</span>
        <span className="font-mono">{value === undefined ? "—" : fmt ? fmt(v) : v}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => onChange(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
    </label>
  );
}

function Toggle({ label, checked, onChange, hint }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-2 py-1 text-sm" title={hint}>
      <span>{label}</span>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="h-4 w-4 accent-[var(--color-accent)]" />
    </label>
  );
}

/** Panel deslizable de ajustes rápidos: motor, muestreo (sin recargar) y herramientas. */
export function QuickSettings() {
  const { quickSettingsOpen, toggleQuickSettings } = useUi();
  const { settings, saveSettings, state } = useEngine();
  if (!quickSettingsOpen) return null;

  const sampling = settings?.sampling ?? {};
  const setS = (patch: Sampling) => void saveSettings({ sampling: { ...sampling, ...patch } });
  const tools = settings?.tools;
  const setT = (patch: Partial<ToolSettings>) => tools && void saveSettings({ tools: { ...tools, ...patch } });
  const engine = settings?.engine ?? "official";

  return (
    <aside className="flex w-[300px] shrink-0 flex-col border-l border-border bg-panel">
      <div className="flex h-11 items-center justify-between border-b border-border px-3">
        <h3 className="text-sm font-semibold">Ajustes rápidos</h3>
        <Button variant="ghost" size="icon" onClick={toggleQuickSettings} title="Cerrar">
          <X className="h-4 w-4" />
        </Button>
      </div>
      <div className="space-y-5 overflow-y-auto p-3 text-sm">
        <section>
          <div className="mb-1 text-xs text-muted">Perfil</div>
          <div className="rounded-md border border-accent/40 bg-accent/10 px-3 py-2">Ultron · recomendado</div>
        </section>

        <section>
          <div className="mb-1 text-xs text-muted">Motor (se aplica en la próxima carga)</div>
          <div className="grid grid-cols-2 gap-1 rounded-md bg-panel-2 p-1">
            {(["ik", "official"] as EngineKind[]).map((k) => (
              <button
                key={k}
                onClick={() => void saveSettings({ engine: k })}
                className={cn("rounded px-2 py-1.5 text-xs", engine === k ? "bg-accent text-accent-fg" : "text-muted hover:text-fg")}
              >
                {k === "ik" ? "ik_llama.cpp" : "llama.cpp oficial"}
              </button>
            ))}
          </div>
          <p className="mt-1 text-[11px] text-muted">
            Si el modelo no funciona en el motor elegido, se usa el otro automáticamente.
            {state?.engine && ` Activo: ${state.engine === "ik" ? "ik_llama.cpp" : "llama.cpp"} (${state.backend?.toUpperCase()}).`}
          </p>
        </section>

        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs text-muted">Muestreo (sin recargar)</span>
          </div>
          <div className="flex gap-1">
            {Object.entries(PRESETS).map(([name, p]) => (
              <Button key={name} size="sm" variant="outline" className="flex-1 px-1" onClick={() => setS(p)}>
                {name}
              </Button>
            ))}
          </div>
          <Slider label="Temperatura" value={sampling.temperature} min={0} max={2} step={0.05} onChange={(v) => setS({ temperature: v })} />
          <Slider label="Top-p" value={sampling.top_p} min={0} max={1} step={0.01} onChange={(v) => setS({ top_p: v })} />
          <Slider label="Top-k" value={sampling.top_k} min={0} max={200} step={1} onChange={(v) => setS({ top_k: v })} />
          <Slider label="Min-p" value={sampling.min_p} min={0} max={0.5} step={0.01} onChange={(v) => setS({ min_p: v })} />
          <Slider label="Penalización de repetición" value={sampling.repeat_penalty} min={0.8} max={1.5} step={0.01} onChange={(v) => setS({ repeat_penalty: v })} />
          <Slider
            label="Máximo de tokens"
            value={sampling.max_tokens ?? -1}
            min={-1}
            max={16384}
            step={256}
            onChange={(v) => setS({ max_tokens: v <= 0 ? undefined : v })}
            fmt={(v) => (v <= 0 ? "sin límite" : String(v))}
          />
        </section>

        {tools && (
          <section>
            <div className="mb-1 text-xs text-muted">Herramientas del modelo</div>
            <Toggle label="Usar herramientas" checked={tools.enabled} onChange={(v) => setT({ enabled: v })} hint="Requiere un modelo con soporte de herramientas (tool calling)" />
            <div className={cn("pl-3", !tools.enabled && "pointer-events-none opacity-50")}>
              <Toggle label="Buscar en internet" checked={tools.webSearch} onChange={(v) => setT({ webSearch: v })} />
              <Toggle label="Leer páginas web" checked={tools.fetchUrl} onChange={(v) => setT({ fetchUrl: v })} />
              <Toggle label="Fecha y hora" checked={tools.dateTime} onChange={(v) => setT({ dateTime: v })} />
              <label className="mt-1 flex items-center justify-between text-sm">
                <span>Buscador</span>
                <select
                  value={tools.searchProvider}
                  onChange={(e) => setT({ searchProvider: e.target.value as ToolSettings["searchProvider"] })}
                  className="h-7 rounded border border-border bg-panel-2 px-1 text-xs outline-none"
                >
                  <option value="duckduckgo">DuckDuckGo (sin clave)</option>
                  <option value="tavily">Tavily</option>
                  <option value="brave">Brave</option>
                </select>
              </label>
              {tools.searchProvider !== "duckduckgo" && (
                <input
                  type="password"
                  placeholder={`Clave de ${tools.searchProvider === "tavily" ? "Tavily" : "Brave"}`}
                  value={(tools.searchProvider === "tavily" ? tools.tavilyKey : tools.braveKey) ?? ""}
                  onChange={(e) => setT(tools.searchProvider === "tavily" ? { tavilyKey: e.target.value } : { braveKey: e.target.value })}
                  className="mt-1 h-7 w-full rounded border border-border bg-panel-2 px-2 text-xs outline-none focus:border-accent"
                />
              )}
            </div>
          </section>
        )}
      </div>
    </aside>
  );
}
