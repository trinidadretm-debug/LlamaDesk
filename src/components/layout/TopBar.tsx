import { useEffect, useState } from "react";
import {
  Boxes,
  Download,
  FolderOpen,
  Loader2,
  MessageSquare,
  Moon,
  PanelLeft,
  Power,
  RefreshCw,
  ScrollText,
  Server,
  Settings,
  SlidersHorizontal,
  Sun,
  TriangleAlert,
} from "lucide-react";
import { open } from "@tauri-apps/plugin-dialog";
import { useUi, type Tab } from "@/stores/ui";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { cn, formatBytes } from "@/lib/utils";
import { useVersion } from "@/lib/version";
import type { EngineStatus } from "@/lib/api";

const TABS: { id: Tab; label: string; icon: typeof MessageSquare }[] = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "models", label: "Modelos", icon: Boxes },
  { id: "download", label: "Descargar", icon: Download },
  { id: "server", label: "Servidor", icon: Server },
  { id: "settings", label: "Configuración", icon: Settings },
];

const STATUS: Record<EngineStatus, { label: string; color: string }> = {
  stopped: { label: "Detenido", color: "bg-muted" },
  loading: { label: "Cargando", color: "bg-warn animate-pulse" },
  ready: { label: "Listo", color: "bg-ok" },
  error: { label: "Error", color: "bg-danger" },
};

function Elapsed({ since }: { since: number | null }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, []);
  if (!since) return null;
  return <span className="font-mono">{Math.max(0, Math.round((Date.now() - since) / 1000))} s</span>;
}

function ModelPicker() {
  const { state, models, settings, scanning, scan, load, stop } = useEngine();
  const busy = state?.status === "loading";
  const current = state?.model ?? "";
  const known = models.some((m) => m.path === current);

  const pick = async (path: string) => {
    if (!path || path === current) return;
    await load({ model: path });
  };

  return (
    <div className="flex items-center gap-1">
      <select
        className="h-8 w-72 rounded-md border border-border bg-panel-2 px-2 text-sm text-fg outline-none focus:border-accent disabled:opacity-60"
        value={current}
        disabled={busy}
        onChange={(e) => void pick(e.target.value)}
        title={current || "Elige un modelo para cargarlo"}
      >
        <option value="">{models.length ? "Elegir modelo…" : "No hay modelos en las carpetas"}</option>
        {current && !known && <option value={current}>{state?.alias}</option>}
        {models.map((m) => (
          <option key={m.path} value={m.path}>
            {m.name} · {formatBytes(m.size + 0)}
            {m.mmproj ? " · 👁" : ""}
            {m.moeHint ? " · MoE" : ""}
            {m.ikOnly ? " · solo ik" : ""}
          </option>
        ))}
      </select>
      <Button
        variant="ghost"
        size="icon"
        title="Abrir un archivo .gguf"
        disabled={busy}
        onClick={async () => {
          const f = await open({ multiple: false, filters: [{ name: "Modelos GGUF", extensions: ["gguf"] }], defaultPath: settings?.modelDirs[0] });
          if (typeof f === "string") await load({ model: f });
        }}
      >
        <FolderOpen className="h-4 w-4" />
      </Button>
      <Button variant="ghost" size="icon" title="Volver a buscar modelos" onClick={() => void scan()}>
        <RefreshCw className={cn("h-4 w-4", scanning && "animate-spin")} />
      </Button>
      {(state?.status === "ready" || busy) && (
        <Button variant="ghost" size="icon" title="Expulsar modelo" onClick={() => void stop()}>
          <Power className="h-4 w-4" />
        </Button>
      )}
    </div>
  );
}

export function TopBar() {
  const version = useVersion();
  const { tab, setTab, theme, toggleTheme, toggleTelemetry, toggleQuickSettings, toggleLogs } = useUi();
  const state = useEngine((s) => s.state);
  const status = STATUS[state?.status ?? "stopped"];
  const engineLabel = state?.engine ? `${state.engine === "ik" ? "ik_llama.cpp" : "llama.cpp"} · ${state.backend === "cuda" ? "CUDA" : "CPU"}` : null;

  return (
    <header className="shrink-0 border-b border-border bg-panel">
      <div className="flex h-12 items-center gap-2 px-2">
        <Button variant="ghost" size="icon" onClick={toggleTelemetry} title="Mostrar/ocultar telemetría">
          <PanelLeft className="h-4 w-4" />
        </Button>
        <div className="mr-2 flex items-center gap-2 font-semibold">
          <img src="/logo.svg" alt="" className="h-7 w-7" />
          <span className="hidden xl:inline">LlamaDesk</span>
          <span className="hidden text-[10px] font-normal text-muted lg:inline" title={`LlamaDesk ${version}`}>{version && `v${version}`}</span>
        </div>

        <nav className="flex items-center gap-1">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={cn(
                "flex h-8 items-center gap-1.5 rounded-md px-3 text-sm transition-colors",
                tab === id ? "bg-accent/15 text-accent" : "text-muted hover:bg-panel-2 hover:text-fg",
              )}
            >
              <Icon className="h-4 w-4" />
              <span className="hidden lg:inline">{label}</span>
            </button>
          ))}
        </nav>

        <div className="ml-auto flex items-center gap-2">
          <ModelPicker />
          <button
            onClick={toggleLogs}
            className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs text-muted hover:bg-panel-2 hover:text-fg"
            title={state?.error ?? "Estado del motor · clic para ver los logs"}
          >
            {state?.status === "loading" ? <Loader2 className="h-3 w-3 animate-spin" /> : <span className={cn("h-2 w-2 rounded-full", status.color)} />}
            {status.label}
            {state?.status === "loading" && <Elapsed since={state.loadStartedMs} />}
            {engineLabel && <span className="hidden text-fg/70 2xl:inline">· {engineLabel}</span>}
          </button>
          <Button variant="ghost" size="icon" onClick={toggleLogs} title="Visor de logs">
            <ScrollText className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" onClick={toggleTheme} title="Cambiar tema">
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <Button variant="ghost" size="icon" onClick={toggleQuickSettings} title="Ajustes rápidos">
            <SlidersHorizontal className="h-4 w-4" />
          </Button>
        </div>
      </div>
      {(state?.notice || (state?.status === "error" && state.error)) && (
        <div
          className={cn(
            "flex items-start gap-2 border-t px-4 py-1.5 text-xs",
            state.status === "error" ? "border-danger/30 bg-danger/10 text-danger" : "border-warn/30 bg-warn/10 text-warn",
          )}
        >
          <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span className="selectable">
            {state.notice}
            {state.notice && state.status === "error" && state.error ? " — " : ""}
            {state.status === "error" ? state.error : ""}
          </span>
        </div>
      )}
    </header>
  );
}
