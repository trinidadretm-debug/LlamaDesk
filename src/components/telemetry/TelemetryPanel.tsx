import { useEffect, type ReactNode } from "react";
import { Cpu, Gauge, MemoryStick, MonitorCog, Server } from "lucide-react";
import { listen } from "@tauri-apps/api/event";
import { useState } from "react";
import { api, type RequestLog, type ServerStatus } from "@/lib/api";
import { useTelemetry, type EngineTele } from "@/stores/telemetry";
import { useEngine } from "@/stores/engine";
import { useChat } from "@/stores/chat";
import { Sparkline } from "./Sparkline";
import { cn, formatBytes } from "@/lib/utils";
import { useVersion } from "@/lib/version";

function Card({ title, icon, right, children }: { title: string; icon: ReactNode; right?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-lg border border-border bg-panel-2 p-3">
      <h3 className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-muted">
        {icon}
        {title}
        <span className="ml-auto font-normal normal-case tracking-normal">{right}</span>
      </h3>
      {children}
    </section>
  );
}

function Bar({ label, value, pct, tone }: { label: string; value: string; pct: number; tone?: "auto" | "accent" }) {
  const p = Math.max(0, Math.min(100, pct));
  const color = tone === "auto" ? (p < 70 ? "bg-ok" : p < 90 ? "bg-warn" : "bg-danger") : "bg-accent";
  return (
    <div className="mb-2 last:mb-0">
      <div className="mb-1 flex justify-between text-xs">
        <span className="text-muted">{label}</span>
        <span className="font-mono">{value}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded bg-border">
        <div className={cn("h-full rounded transition-[width] duration-300", color)} style={{ width: `${p}%` }} />
      </div>
    </div>
  );
}

const gb = (b: number) => (b / 1024 ** 3).toFixed(1);

/** Color del mapa de calor de núcleos según su uso. */
const heat = (v: number) => `hsl(${Math.max(0, 215 - v * 2.15)}, 85%, ${18 + v * 0.35}%)`;

/** Capas enteras en RAM o, en modelos MoE, capas de la GPU que tienen sus expertos en RAM. */
function ramLayers(e: EngineTele | null): string {
  const [gpu, total] = (e?.offload ?? "").split("/").map(Number);
  if (!e || !total) return "—";
  const whole = total - gpu;
  const experts = e.cpuMoe ? total - 1 : Number(e.nCpuMoe ?? e.partialLayers ?? 0);
  if (!experts) return `${whole}/${total}`;
  return whole ? `${whole}/${total} + expertos de ${experts}` : `expertos de ${experts}/${total}`;
}

/** Métricas del modo servidor (solo si está en marcha). */
function ServerCard() {
  const [st, setSt] = useState<ServerStatus | null>(null);
  /** Momento en que terminó cada petición del último minuto. */
  const [times, setTimes] = useState<number[]>([]);
  useEffect(() => {
    const recent = (t: number[]) => t.filter((x) => Date.now() - x < 60_000);
    const refresh = () => {
      void api.serverStatus().then(setSt).catch(() => {});
      setTimes(recent);
    };
    refresh();
    void api.serverLogs().then((l) => setTimes(recent(l.map((r) => r.ts + r.latencyMs)))).catch(() => {});
    // El modelo cargado y las peticiones en curso cambian sin avisar.
    const timer = setInterval(refresh, 2000);
    const a = listen<ServerStatus>("server://status", (e) => setSt(e.payload));
    const b = listen<RequestLog>("server://request", () => setTimes((t) => [...recent(t), Date.now()]));
    return () => {
      clearInterval(timer);
      void a.then((f) => f());
      void b.then((f) => f());
    };
  }, []);
  if (!st?.running) return null;
  return (
    <Card title="Servidor" icon={<Server className="h-3.5 w-3.5" />} right={<span className="text-ok">activo</span>}>
      <div className="space-y-1 text-xs">
        <Row k="URL" v={st.url ?? "—"} />
        <Row k="Peticiones/min" v={`${times.length}${st.active ? ` · ${st.active} en curso` : ""}`} />
        <Row k="Modelos" v={st.loaded.join(", ") || "—"} />
      </div>
    </Card>
  );
}

export function TelemetryPanel() {
  const version = useVersion();
  const { gpus, cpu, inference, engine, hist, init } = useTelemetry();
  const state = useEngine((s) => s.state);
  const lastStats = useChat((s) => s.messages.findLast((m) => m.meta?.stats)?.meta?.stats);
  const chatContext = useChat((s) => s.contextUsed);
  useEffect(() => void init(), [init]);

  const g = gpus[0];
  // Lo que mide el motor incluye a los agentes externos; el chat propio solo sirve de respaldo.
  const contextUsed = inference?.ctxUsed ?? chatContext;
  const promptTps = inference?.promptTps ?? lastStats?.promptPerSecond;
  const ttftMs = inference?.ttftMs ?? lastStats?.ttftMs;
  const nCtx = engine?.nCtx ?? state?.nCtx ?? 0;
  const ctxPct = nCtx ? (contextUsed / nCtx) * 100 : 0;
  const tps = inference?.genTps ?? inference?.lastGenTps ?? lastStats?.tokensPerSecond;

  return (
    <aside className="flex w-[280px] shrink-0 flex-col gap-3 overflow-y-auto border-r border-border bg-panel p-3">
      <Card title="GPU" icon={<MonitorCog className="h-3.5 w-3.5" />} right={g?.tempC != null ? `${g.tempC.toFixed(0)} °C` : undefined}>
        {g ? (
          <>
            <p className="mb-2 truncate text-sm" title={g.name}>
              {g.name}
            </p>
            <Bar label="Uso" value={g.util != null ? `${g.util.toFixed(0)} %` : "—"} pct={g.util ?? 0} />
            <Bar
              label={g.approximate ? "VRAM (aprox.)" : "VRAM"}
              value={`${gb(g.vramUsed)} / ${gb(g.vramTotal)} GB`}
              pct={(g.vramUsed / g.vramTotal) * 100}
              tone="auto"
            />
            <Sparkline data={hist.gpu} max={100} />
            <div className="mt-1 flex justify-between font-mono text-[11px] text-muted">
              <span>{g.powerW != null ? `${g.powerW.toFixed(0)} W` : ""}</span>
              <span>{g.clockMhz ? `${g.clockMhz} MHz` : ""}</span>
            </div>
          </>
        ) : (
          <p className="text-xs text-muted">No se detectó GPU compatible.</p>
        )}
      </Card>

      <Card title="CPU" icon={<Cpu className="h-3.5 w-3.5" />} right={cpu ? `${cpu.physicalCores}C / ${cpu.logicalCores}H` : undefined}>
        {cpu && (
          <>
            <p className="mb-2 truncate text-xs text-muted" title={cpu.cpuName}>
              {cpu.cpuName}
            </p>
            <Bar label="Uso total" value={`${cpu.cpuTotal.toFixed(0)} %`} pct={cpu.cpuTotal} />
            <div className="mb-2 grid gap-0.5" style={{ gridTemplateColumns: `repeat(${Math.min(16, cpu.cpuCores.length)}, 1fr)` }}>
              {cpu.cpuCores.map((v, i) => (
                <div key={i} className="h-3 rounded-sm" style={{ background: heat(v) }} title={`Núcleo ${i}: ${v.toFixed(0)} %`} />
              ))}
            </div>
            <Sparkline data={hist.cpu} max={100} color="#22c55e" />
            {engine?.threads && <p className="mt-1 text-[11px] text-muted">Hilos de llama.cpp: {engine.threads}</p>}
          </>
        )}
      </Card>

      <Card title="RAM" icon={<MemoryStick className="h-3.5 w-3.5" />}>
        {cpu && (
          <>
            <Bar label="Sistema" value={`${gb(cpu.ramUsed)} / ${gb(cpu.ramTotal)} GB`} pct={(cpu.ramUsed / cpu.ramTotal) * 100} tone="auto" />
            <div className="flex justify-between text-xs">
              <span className="text-muted">llama-server</span>
              <span className="font-mono">{cpu.engineRam ? formatBytes(cpu.engineRam) : "—"}</span>
            </div>
          </>
        )}
      </Card>

      <Card title="Inferencia" icon={<Gauge className="h-3.5 w-3.5" />} right={inference?.busy ? <span className="text-ok">generando</span> : undefined}>
        <div className="grid grid-cols-2 gap-2 text-xs">
          <div>
            <div className="text-muted">Generación</div>
            <div className="font-mono text-base">{tps != null ? tps.toFixed(1) : "—"} <span className="text-xs text-muted">tok/s</span></div>
          </div>
          <div>
            <div className="text-muted">Prompt</div>
            <div className="font-mono text-base">
              {promptTps ? promptTps.toFixed(0) : "—"} <span className="text-xs text-muted">tok/s</span>
            </div>
          </div>
        </div>
        <Sparkline data={hist.tps} color="#eab308" />
        <div className="mt-2 space-y-1 text-xs">
          <Bar label="Contexto" value={nCtx ? `${contextUsed.toLocaleString("es")} / ${nCtx.toLocaleString("es")}` : "—"} pct={ctxPct} tone="auto" />
          <Row k="1.er token" v={ttftMs ? `${(ttftMs / 1000).toFixed(2)} s` : "—"} />
          <Row k="Capas en GPU" v={engine?.offload ?? (state?.backend === "cpu" ? "0 (CPU)" : "—")} />
          <Row k="Capas en RAM" v={ramLayers(engine)} />
          {engine?.modelMib && (
            <Row k="Modelo GPU / RAM" v={`${(engine.modelGpuMib / 1024).toFixed(1)} / ${(Math.max(0, engine.modelMib - engine.modelGpuMib) / 1024).toFixed(1)} GB`} />
          )}
          <Row k="KV cache" v={engine?.cacheType ?? "f16"} />
          <Row k="Flash Attention" v={engine?.flashAttn ?? "—"} />
          <Row k="Visión" v={state?.status === "ready" ? (state.vision ? "activa" : "no") : "—"} />
          <Row k="Motor" v={state?.engine ? `${state.engine === "ik" ? "ik_llama.cpp" : "llama.cpp"} · ${state.backend?.toUpperCase()}` : "—"} />
        </div>
      </Card>

      <ServerCard />

      <p className="mt-auto font-mono text-[11px] text-muted">
        LlamaDesk {version}: {cpu ? formatBytes(cpu.appRam, 0) : "—"} · {cpu ? cpu.appCpu.toFixed(1) : "—"} % CPU
      </p>
    </aside>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex justify-between">
      <span className="text-muted">{k}</span>
      <span className="font-mono">{v}</span>
    </div>
  );
}
