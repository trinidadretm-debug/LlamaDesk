import { useEffect, useRef, useState, type ReactNode } from "react";
import { Cpu, Download, FolderOpen, Gauge, Hammer, Image as ImageIcon, Layers, Loader2, Plus, RefreshCw, Save, Settings2, SlidersHorizontal, Trash2, Upload, Wrench, Zap } from "lucide-react";
import { open } from "@tauri-apps/plugin-dialog";
import { listen } from "@tauri-apps/api/event";
import { api, type AppSettings, type BenchResult, type CpuTopology, type EngineKind, type Estimate, type InstalledEngine, type LoadParams, type ModelInfo, type Sampling } from "@/lib/api";
import { useEngine } from "@/stores/engine";
import { useVersion } from "@/lib/version";
import { useUi } from "@/stores/ui";
import { Button } from "@/components/ui/button";
import { ask } from "@/components/ui/dialog";
import { Chip, FitBadge, fmtCtx } from "@/components/ui/chips";
import { Field, inputCls } from "@/components/models/LoadDialog";
import { cn } from "@/lib/utils";
import { ImageSettings } from "@/components/settings/ImageSettings";

type Section = "load" | "split" | "engine" | "sampling" | "tools" | "image" | "general";

const SECTIONS: { id: Section; label: string; icon: typeof Cpu }[] = [
  { id: "load", label: "Contexto y carga", icon: Layers },
  { id: "split", label: "Reparto y rendimiento", icon: Gauge },
  { id: "engine", label: "Motor", icon: Cpu },
  { id: "sampling", label: "Muestreo", icon: SlidersHorizontal },
  { id: "tools", label: "Herramientas", icon: Wrench },
  { id: "image", label: "Imágenes", icon: ImageIcon },
  { id: "general", label: "General", icon: Settings2 },
];

function Box({ title, desc, children }: { title: string; desc?: string; children: ReactNode }) {
  return (
    <section className="mb-5 rounded-lg border border-border bg-panel-2 p-4">
      <h3 className="font-semibold">{title}</h3>
      {desc && <p className="mb-3 mt-0.5 text-xs text-muted">{desc}</p>}
      <div className={cn(!desc && "mt-3")}>{children}</div>
    </section>
  );
}

function Toggle({ label, checked, onChange, hint, disabled }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string; disabled?: boolean }) {
  return (
    <label className={cn("flex cursor-pointer items-start gap-2 py-1 text-sm", disabled && "opacity-50")}>
      <input type="checkbox" disabled={disabled} checked={checked} onChange={(e) => onChange(e.target.checked)} className="mt-0.5 h-4 w-4 accent-[var(--color-accent)]" />
      <span>
        {label}
        {hint && <span className="block text-xs text-muted">{hint}</span>}
      </span>
    </label>
  );
}

const CTX = [2048, 4096, 8192, 16384, 32768, 65536, 131072];
const RELOAD_KEYS: (keyof LoadParams)[] = ["ctxSize", "cacheTypeK", "cacheTypeV", "flashAttn", "gpuLayers", "nCpuMoe", "cpuMoe", "batch", "ubatch", "threads", "threadsBatch", "mmap", "mlock", "parallel", "jinja", "contextShift", "ropeScaling", "ropeFreqScale", "yarnOrigCtx", "ik"];

/** 8.1 Contexto y carga del modelo actual, con medidor en vivo. */
function LoadSection() {
  const { state, settings, load, saveSettings } = useEngine();
  const model = state?.model ?? settings?.lastModel ?? null;
  const [orig, setOrig] = useState<LoadParams | null>(null);
  const [p, setP] = useState<LoadParams | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [est, setEst] = useState<Estimate | null>(null);
  const [flags, setFlags] = useState<string[]>([]);
  /** Motor fijado para este modelo (null = el predeterminado). */
  const [eng, setEng] = useState<EngineKind | null>(null);
  const [origEng, setOrigEng] = useState<EngineKind | null>(null);
  const timer = useRef(0);

  useEffect(() => {
    if (!model) return;
    void api.profileGet(model).then((r) => {
      setEng(r.engine);
      setOrigEng(r.engine);
    });
    void api.modelEstimate(model).then((r) => {
      setOrig(r.params);
      setP(r.params);
      setInfo(r.info);
      setEst(r.estimate);
    });
  }, [model]);
  useEffect(() => {
    void api.enginesInfo().then(async (list) => {
      const k = state?.engine ?? settings?.engine ?? "official";
      if (list.some((e) => e.kind === k)) setFlags(await import("@tauri-apps/api/core").then((c) => c.invoke<string[]>("engine_flags", { engine: k })));
    });
  }, [state?.engine, settings?.engine]);

  if (!model) return <p className="text-sm text-muted">Carga un modelo (o elige uno en la barra superior) para ajustar su contexto y su carga.</p>;
  if (!p || !orig) return <Loader2 className="h-5 w-5 animate-spin text-muted" />;

  const upd = (patch: Partial<LoadParams>) => {
    const next = { ...p, ...patch };
    setP(next);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void api.modelEstimate(model, next).then((r) => setEst(r.estimate)), 200);
  };
  const changed = RELOAD_KEYS.filter((k) => JSON.stringify(p[k]) !== JSON.stringify(orig[k]));
  const engChanged = eng !== origEng;
  const maxCtx = info?.contextLength ?? 131072;
  const moe = (info?.expertCount ?? 0) > 1;
  const isIk = (state?.engine ?? settings?.engine) === "ik";
  const has = (f: string) => flags.length === 0 || flags.includes(f);

  return (
    <>
      <Box title="Tamaño de contexto" desc={`Modelo: ${model.split(/[\\/]/).pop()} · contexto entrenado ${fmtCtx(info?.contextLength)}`}>
        <Toggle
          label="Contexto automático"
          checked={settings?.autoContext ?? true}
          onChange={(v) => void saveSettings({ autoContext: v })}
          hint="Sube solo cuando la conversación lo necesita y baja tras 3 minutos en reposo si sobra. Cada cambio recarga el modelo. El tamaño de abajo es el de partida."
        />
        {state?.nCtx && state.nCtx * (p.parallel ?? 1) !== p.ctxSize ? <p className="mb-2 text-xs text-muted">Ahora mismo: {fmtCtx(state.nCtx)}</p> : null}
        <div className="flex items-center gap-3">
          <input type="range" min={1024} max={Math.max(maxCtx, 8192)} step={1024} value={p.ctxSize ?? 8192} onChange={(e) => upd({ ctxSize: Number(e.target.value) })} className="flex-1 accent-[var(--color-accent)]" />
          <input type="number" value={p.ctxSize ?? 8192} onChange={(e) => upd({ ctxSize: Number(e.target.value) })} className={cn(inputCls, "w-28")} />
        </div>
        <div className="mt-2 flex flex-wrap gap-1">
          {CTX.map((c) => (
            <button key={c} disabled={c > Math.max(maxCtx, 8192)} onClick={() => upd({ ctxSize: c })} className={cn("rounded border px-2 py-0.5 text-xs disabled:opacity-30", p.ctxSize === c ? "border-accent text-accent" : "border-border text-muted hover:text-fg")}>
              {fmtCtx(c)}
            </button>
          ))}
        </div>
        {(p.ctxSize ?? 0) > maxCtx && <p className="mt-2 text-xs text-warn">Supera el máximo entrenado: activa RoPE scaling (YaRN) en Avanzado.</p>}
        {est && (
          <div className="mt-3 rounded-md border border-border bg-panel p-3 text-xs">
            <div className="mb-1 flex items-center justify-between">
              <span>
                Este contexto usa <b>~{(est.kvCache / 1024 ** 3).toFixed(2)} GB</b> · Total estimado <b>{(est.total / 1024 ** 3).toFixed(1)} GB</b> de {(est.vramFree / 1024 ** 3).toFixed(1)} GB de VRAM libre
              </span>
              <FitBadge e={est} />
            </div>
            <div className="h-2 overflow-hidden rounded bg-border">
              <div className={cn("h-full", est.fit === "gpu" ? "bg-ok" : est.fit === "hybrid" ? "bg-warn" : est.fit === "cpu" ? "bg-orange" : "bg-danger")} style={{ width: `${Math.min(100, (est.total / Math.max(1, est.vramFree)) * 100)}%` }} />
            </div>
            <p className="mt-1 text-muted">{est.message}</p>
          </div>
        )}
      </Box>

      <Box title="Motor para este modelo" desc="Predeterminado: el general de la app. Compáralos en Reparto GPU/RAM → Comparar motores.">
        <div className="grid max-w-lg grid-cols-3 gap-1 rounded-md bg-panel p-1">
          {([[null, "Predeterminado"], ["ik", "ik_llama.cpp"], ["official", "llama.cpp oficial"]] as const).map(([k, l]) => (
            <button key={l} disabled={k === "official" && info?.ikOnly} onClick={() => setEng(k)} className={cn("rounded px-2 py-1.5 text-xs disabled:opacity-40", eng === k ? "bg-accent text-accent-fg" : "text-muted hover:text-fg")}>
              {l}
            </button>
          ))}
        </div>
      </Box>

      <Box title="Memoria y atención">
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-3">
          <Field label="KV cache K (--cache-type-k)">
            <select value={p.cacheTypeK ?? "f16"} onChange={(e) => upd({ cacheTypeK: e.target.value })} className={inputCls}>
              {["f16", "q8_0", "q4_0"].map((t) => <option key={t}>{t}</option>)}
            </select>
          </Field>
          <Field label="KV cache V (--cache-type-v)" hint="cuantizar V requiere Flash Attention">
            <select value={p.cacheTypeV ?? "f16"} onChange={(e) => upd({ cacheTypeV: e.target.value })} className={inputCls}>
              {["f16", "q8_0", "q4_0"].map((t) => <option key={t}>{t}</option>)}
            </select>
          </Field>
          <Field label="Flash Attention (-fa)">
            <select value={p.flashAttn} onChange={(e) => upd({ flashAttn: e.target.value })} className={inputCls}>
              <option value="auto">auto</option>
              <option value="on">on</option>
              <option value="off">off</option>
            </select>
          </Field>
          <Field label="Capas en GPU (-ngl)" hint="auto · all · número">
            <div className="flex gap-1">
              <input value={p.gpuLayers} onChange={(e) => upd({ gpuLayers: e.target.value })} className={inputCls} />
              <Button size="sm" variant="outline" title="Auto-ajustar con el estimador" onClick={() => est && upd({ gpuLayers: est.fit === "gpu" ? "all" : String(est.gpuLayers), nCpuMoe: est.nCpuMoe })}>
                Auto-ajustar
              </Button>
            </div>
          </Field>
          {moe && (
            <>
              <Field label="Expertos en RAM (--n-cpu-moe)" hint={`de ${info?.blockCount} capas`}>
                <input type="number" min={0} max={info?.blockCount} value={p.nCpuMoe ?? 0} onChange={(e) => upd({ nCpuMoe: Number(e.target.value) || null })} className={inputCls} />
              </Field>
              <Field label="Todos los expertos en RAM">
                <Toggle label="--cpu-moe" checked={p.cpuMoe} onChange={(v) => upd({ cpuMoe: v })} />
              </Field>
            </>
          )}
        </div>
      </Box>

      <Box title="Lotes, hilos y carga">
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          <Field label="Batch (-b)">
            <input type="number" value={p.batch ?? ""} onChange={(e) => upd({ batch: Number(e.target.value) || null })} className={inputCls} />
          </Field>
          <Field label="Micro-batch (-ub)">
            <input type="number" value={p.ubatch ?? ""} onChange={(e) => upd({ ubatch: Number(e.target.value) || null })} className={inputCls} />
          </Field>
          <Field label="Hilos generación (-t)">
            <input type="number" value={p.threads ?? ""} onChange={(e) => upd({ threads: Number(e.target.value) || null })} className={inputCls} />
          </Field>
          <Field label="Hilos prompt (-tb)">
            <input type="number" value={p.threadsBatch ?? ""} onChange={(e) => upd({ threadsBatch: Number(e.target.value) || null })} className={inputCls} />
          </Field>
          <Field label="Slots paralelos (-np)">
            <input type="number" min={1} max={16} value={p.parallel ?? 1} onChange={(e) => upd({ parallel: Number(e.target.value) || 1 })} className={inputCls} />
          </Field>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-x-6">
          <Toggle label="Mapear el modelo en memoria (mmap)" checked={p.mmap} onChange={(v) => upd({ mmap: v })} hint={has("--load-mode") ? "Se envía como --load-mode (esta versión del motor)." : undefined} />
          <Toggle label="Fijar en RAM (mlock)" checked={p.mlock} onChange={(v) => upd({ mlock: v })} hint="Evita que Windows pagine el modelo; necesita RAM suficiente." />
          <Toggle label="Plantilla del GGUF (--jinja)" checked={p.jinja} onChange={(v) => upd({ jinja: v })} hint="Necesaria para herramientas y agentes." />
          <Toggle label="Desplazamiento de contexto (context shift)" checked={p.contextShift ?? false} onChange={(v) => upd({ contextShift: v })} />
        </div>
      </Box>

      {isIk && (
        <Box title="Opciones de ik_llama.cpp" desc="Solo se aplican cuando el motor activo es ik_llama.cpp.">
          <div className="grid grid-cols-2 gap-x-6">
            <Toggle label="MoE fusionado (-fmoe)" checked={p.ik.fusedMoe} onChange={(v) => upd({ ik: { ...p.ik, fusedMoe: v } })} hint="Activado por defecto en modelos MoE." />
            <Toggle label="Reempaquetar tensores en RAM (-rtr)" checked={p.ik.runTimeRepack} onChange={(v) => upd({ ik: { ...p.ik, runTimeRepack: v } })} hint="Acelera la CPU; desactiva mmap y tarda más en cargar." />
          </div>
          <div className="mt-3 grid grid-cols-3 gap-4">
            <Field label="Búfer de atención (-amb, MB)">
              <input type="number" value={p.ik.attnMaxBatch ?? ""} onChange={(e) => upd({ ik: { ...p.ik, attnMaxBatch: Number(e.target.value) || null } })} className={inputCls} />
            </Field>
            <Field label="MLA (-mla)" hint="solo DeepSeek / MLA">
              <select value={p.ik.mla ?? ""} onChange={(e) => upd({ ik: { ...p.ik, mla: e.target.value ? Number(e.target.value) : null } })} className={inputCls}>
                <option value="">auto</option>
                {[1, 2, 3].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </Field>
            <Field label="Prompt en GPU desde (-cuda offload-batch-size)">
              <input type="number" value={p.ik.offloadBatchSize ?? ""} onChange={(e) => upd({ ik: { ...p.ik, offloadBatchSize: Number(e.target.value) || null } })} className={inputCls} />
            </Field>
          </div>
        </Box>
      )}

      <details className="mb-5 rounded-lg border border-border bg-panel-2 p-4">
        <summary className="cursor-pointer font-semibold">Avanzado: RoPE scaling / YaRN</summary>
        <div className="mt-3 grid grid-cols-3 gap-4">
          <Field label="--rope-scaling">
            <select value={p.ropeScaling ?? ""} onChange={(e) => upd({ ropeScaling: e.target.value || null })} className={inputCls}>
              <option value="">(del modelo)</option>
              <option value="yarn">yarn</option>
              <option value="linear">linear</option>
              <option value="none">none</option>
            </select>
          </Field>
          <Field label="--rope-freq-scale">
            <input type="number" step="0.05" value={p.ropeFreqScale ?? ""} onChange={(e) => upd({ ropeFreqScale: e.target.value ? Number(e.target.value) : null })} className={inputCls} />
          </Field>
          <Field label="--yarn-orig-ctx">
            <input type="number" value={p.yarnOrigCtx ?? ""} onChange={(e) => upd({ yarnOrigCtx: Number(e.target.value) || null })} className={inputCls} />
          </Field>
        </div>
      </details>

      <div className="sticky bottom-0 flex items-center gap-3 rounded-lg border border-border bg-panel p-3">
        <span className="flex-1 text-xs text-muted">
          {changed.length || engChanged ? `Requieren recargar el modelo: ${[...(engChanged ? ["motor"] : []), ...changed].join(", ")}. El muestreo se aplica sin recargar.` : "Sin cambios pendientes."}
        </span>
        <Button variant="ghost" disabled={!changed.length && !engChanged}
          onClick={() => {
            setP(orig);
            setEng(origEng);
          }}
       >
          Descartar
        </Button>
        <Button
          disabled={(!changed.length && !engChanged) || state?.status === "loading"}
          onClick={async () => {
            if (engChanged) await api.profileSet(model, { ...(await api.profileGet(model)), engine: eng });
            await load({ model, params: p, engine: eng ?? undefined });
            setOrig(p);
            setOrigEng(eng);
          }}
        >
          <RefreshCw className="h-4 w-4" /> Aplicar y recargar modelo
        </Button>
      </div>
    </>
  );
}

function SplitSection({ s, save }: { s: AppSettings; save: (p: Partial<AppSettings>) => void }) {
  const state = useEngine((x) => x.state);
  const [cpu, setCpu] = useState<CpuTopology | null>(null);
  const [bench, setBench] = useState<{ kind: string; running: boolean; label?: string; results?: BenchResult[]; error?: string } | null>(null);
  useEffect(() => void api.cpuInfo().then(setCpu), []);
  useEffect(() => {
    const un = listen<{ step: number; total: number; label: string }>("bench://progress", (e) => setBench((b) => (b ? { ...b, label: `${e.payload.step}/${e.payload.total} · ${e.payload.label}` } : b)));
    return () => void un.then((f) => f());
  }, []);

  const run = async (kind: "moe" | "threads" | "engines") => {
    setBench({ kind, running: true });
    try {
      const results = await api.benchOptimize(kind);
      setBench({ kind, running: false, results });
    } catch (e) {
      setBench({ kind, running: false, error: String(e) });
    }
  };
  const ready = state?.status === "ready";

  return (
    <>
      <Box title="Reparto de capas y expertos" desc="Automático: el motor ajusta solo; si se queda sin memoria se prueba el plan del estimador (MoE: expertos a la RAM) con hasta 6 reintentos, y el reparto ganador se guarda en el perfil del modelo.">
        <div className="grid grid-cols-4 gap-1 rounded-md bg-panel p-1">
          {(
            [
              ["auto", "Automático (recomendado)"],
              ["gpu", "Solo GPU"],
              ["manual", "Manual"],
              ["cpu", "Solo CPU"],
            ] as const
          ).map(([k, l]) => (
            <button key={k} onClick={() => save({ splitMode: k })} className={cn("rounded px-2 py-1.5 text-xs", s.splitMode === k ? "bg-accent text-accent-fg" : "text-muted hover:text-fg")}>
              {l}
            </button>
          ))}
        </div>
        <div className="mt-3 grid grid-cols-3 gap-4">
          <Field label="Margen de seguridad de VRAM (MB)">
            <input type="number" value={s.vramMarginMb} onChange={(e) => save({ vramMarginMb: Number(e.target.value) || 0 })} className={inputCls} />
          </Field>
          <Field label="Ancho de banda RAM (GB/s)" hint="para estimar tok/s">
            <input type="number" value={s.ramBwGbs} onChange={(e) => save({ ramBwGbs: Number(e.target.value) || 50 })} className={inputCls} />
          </Field>
          <Field label="Ancho de banda GPU (GB/s)" hint="vacío = según el modelo de GPU">
            <input type="number" value={s.gpuBwGbs ?? ""} onChange={(e) => save({ gpuBwGbs: e.target.value ? Number(e.target.value) : null })} className={inputCls} />
          </Field>
        </div>
      </Box>

      <Box title="Optimizar con pruebas reales" desc="Cada prueba carga el modelo con varias opciones, mide (leer 2000 tokens y generar 128) y se queda con la más rápida en conjunto para este modelo: leer 2000 y escribir 400.">
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" disabled={!ready || bench?.running} onClick={() => void run("moe")} title="Solo modelos MoE">
            <Zap className="h-4 w-4" /> Optimizar velocidad (MoE)
          </Button>
          <Button variant="outline" disabled={!ready || bench?.running} onClick={() => void run("threads")}>
            <Cpu className="h-4 w-4" /> Calibrar hilos
          </Button>
          <Button variant="outline" disabled={!ready || bench?.running} onClick={() => void run("engines")}>
            <Gauge className="h-4 w-4" /> Comparar motores (ik vs oficial)
          </Button>
        </div>
        {!ready && <p className="mt-2 text-xs text-muted">Carga un modelo para poder medir.</p>}
        {bench && (
          <div className="mt-3 rounded-md border border-border bg-panel p-3 text-xs">
            {bench.running && (
              <p className="flex items-center gap-2">
                <Loader2 className="h-3.5 w-3.5 animate-spin" /> Midiendo… {bench.label}
              </p>
            )}
            {bench.error && <p className="text-danger">{bench.error}</p>}
            {bench.results && (
              <table className="w-full">
                <thead className="text-muted">
                  <tr>
                    <th className="text-left font-normal">Opción</th>
                    <th className="text-right font-normal">Generación</th>
                    <th className="text-right font-normal">Prompt</th>
                  </tr>
                </thead>
                <tbody className="font-mono">
                  {bench.results.map((r) => {
                    const best = r.ok && r.seconds === Math.min(...bench.results!.filter((x) => x.ok).map((x) => x.seconds));
                    return (
                      <tr key={r.label} className={best ? "text-ok" : r.ok ? "" : "text-danger"}>
                        <td>{r.label}{best ? " ★ guardado" : ""}</td>
                        <td className="text-right">{r.ok ? `${r.genTps} tok/s` : r.error}</td>
                        <td className="text-right">{r.ok ? `${r.promptTps} tok/s` : ""}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        )}
      </Box>

      <Box title="Rendimiento" desc="La interfaz gasta lo mínimo para dejar CPU, RAM y GPU a la IA.">
        <Toggle label="Interfaz con prioridad «por debajo de lo normal»" checked={s.uiLowPriority} onChange={(v) => save({ uiLowPriority: v })} hint="llama-server va con prioridad alta (--prio 2)." />
        <Toggle label="Modo rendimiento al generar" checked={s.perfMode} onChange={(v) => save({ perfMode: v })} hint="Plan de energía de alto rendimiento y sin suspensión mientras genera; se restaura al terminar." />
        <Toggle label="NUMA (--numa distribute)" checked={s.numa} disabled={(cpu?.numaNodes ?? 1) < 2} onChange={(v) => save({ numa: v })} hint={`Nodos NUMA detectados: ${cpu?.numaNodes ?? "—"}`} />
        {cpu && (
          <div className="mt-3 flex flex-wrap gap-1.5 text-xs">
            <Chip>{cpu.physical} núcleos físicos · {cpu.logical} hilos</Chip>
            {cpu.eCores > 0 && (
              <Chip tone="accent" title="En CPUs híbridas se genera solo con los P-cores (--cpu-range)">
                Híbrida: {cpu.pCores} P-cores + {cpu.eCores} E-cores
              </Chip>
            )}
            {cpu.features.map((f) => <Chip key={f}>{f}</Chip>)}
          </div>
        )}
      </Box>
    </>
  );
}

function EngineSection({ s, save }: { s: AppSettings; save: (p: Partial<AppSettings>) => void }) {
  const [list, setList] = useState<InstalledEngine[] | null>(null);
  const [upd, setUpd] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const toggleLogs = useUi((x) => x.toggleLogs);
  const refresh = () => void api.enginesInfo().then(setList);
  const installOfficial = async () => {
                if (!(await ask("Se descargará la última versión oficial de llama.cpp (CPU y CUDA, unos 800 MB) desde GitHub. ¿Continuar?", { ok: "Descargar" }))) return;
                setBusy("update");
                toggleLogs();
                try {
                  setUpd(`Actualizado a ${await api.engineUpdateOfficial()}.`);
                } catch (e) {
                  setUpd(String(e));
                }
                setBusy(null);
                refresh();
              };
  useEffect(refresh, []);

  return (
    <>
      <Box title="Motor predeterminado" desc="llama.cpp oficial es el predeterminado (lee mucho más rápido y carga antes). Si un modelo no funciona en él, se usa ik_llama.cpp automáticamente; las cuantizaciones IQ_K usan siempre ik. Cada modelo puede tener su propio motor (se guarda en su perfil).">
        <div className="grid max-w-md grid-cols-2 gap-1 rounded-md bg-panel p-1">
          {(["ik", "official"] as const).map((k) => (
            <button key={k} onClick={() => save({ engine: k })} className={cn("rounded px-2 py-1.5 text-xs", s.engine === k ? "bg-accent text-accent-fg" : "text-muted hover:text-fg")}>
              {k === "ik" ? "ik_llama.cpp" : "llama.cpp oficial"}
            </button>
          ))}
        </div>
        <div className="mt-3 max-w-md">
          <Field label="Backend">
            <select value={s.backend ?? ""} onChange={(e) => save({ backend: (e.target.value || null) as AppSettings["backend"] })} className={inputCls}>
              <option value="">Automático (CUDA si hay NVIDIA; si falla, CPU)</option>
              <option value="cuda">Forzar CUDA</option>
              <option value="cpu">Forzar CPU</option>
            </select>
          </Field>
        </div>
      </Box>

      <Box title="Motores instalados">
        {!list ? (
          <Loader2 className="h-4 w-4 animate-spin" />
        ) : list.length === 0 ? (
          <div className="flex items-center gap-3">
            <p className="flex-1 text-sm text-warn">No hay motores instalados: sin uno no se pueden cargar modelos.</p>
            <Button disabled={!!busy} onClick={() => void installOfficial()}>
              {busy === "update" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />} Instalar llama.cpp
            </Button>
          </div>
        ) : (
          <table className="w-full text-xs">
            <tbody>
              {list.map((e) => (
                <tr key={e.path} className="border-b border-border last:border-0">
                  <td className="py-1.5">{e.kind === "ik" ? "ik_llama.cpp" : "llama.cpp"}</td>
                  <td>{e.backend.toUpperCase()}</td>
                  <td className="font-mono text-muted">{e.version || "—"}</td>
                  <td>{e.user ? <Chip tone="accent">compilado/actualizado aquí</Chip> : <Chip>incluido</Chip>}</td>
                  <td className="max-w-[260px] truncate font-mono text-muted" title={e.path}>
                    {e.path}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <div className="mt-3 flex flex-wrap gap-2">
          <Button
            variant="outline"
            disabled={!!busy}
            onClick={async () => {
              setBusy("check");
              try {
                const u = await api.engineCheckUpdate();
                setUpd(u.newer ? `Hay una versión nueva de llama.cpp: ${u.latest} (tienes ${u.current ?? "—"}).` : `Llama.cpp está al día (${u.latest}).`);
              } catch (e) {
                setUpd(String(e));
              }
              setBusy(null);
            }}
          >
            <RefreshCw className="h-4 w-4" /> Buscar actualización
          </Button>
          {upd?.startsWith("Hay una versión") && (
            <Button disabled={!!busy} onClick={() => void installOfficial()}>
              <Download className="h-4 w-4" /> Actualizar llama.cpp
            </Button>
          )}
          <Button
            variant="outline"
            disabled={!!busy}
            title="Compila ik_llama.cpp con las instrucciones exactas de tu CPU y tu GPU. Necesita Visual Studio Build Tools, CMake, git y CUDA Toolkit."
            onClick={async () => {
              if (!(await ask("Recompilar ik_llama.cpp optimizado para este PC (CPU y CUDA). Puede tardar entre 20 y 90 minutos. ¿Continuar?", { ok: "Recompilar" }))) return;
              setBusy("rebuild");
              toggleLogs();
              try {
                await api.engineRebuildIk("all");
                setUpd("ik_llama.cpp recompilado para este PC.");
              } catch (e) {
                setUpd(String(e));
              }
              setBusy(null);
              refresh();
            }}
          >
            {busy === "rebuild" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Hammer className="h-4 w-4" />} Recompilar ik_llama.cpp para este PC
          </Button>
        </div>
        {upd && <p className="mt-2 text-xs">{upd}</p>}
      </Box>
    </>
  );
}

function SamplingSection({ s, save }: { s: AppSettings; save: (p: Partial<AppSettings>) => void }) {
  const sm = s.sampling ?? {};
  const set = (patch: Sampling) => save({ sampling: { ...sm, ...patch } });
  const num = (k: keyof Sampling, label: string, step = 0.01, hint?: string) => (
    <Field label={label} hint={hint}>
      <input
        type="number"
        step={step}
        value={(sm[k] as number | undefined) ?? ""}
        onChange={(e) => set({ [k]: e.target.value === "" ? undefined : Number(e.target.value) } as Sampling)}
        className={inputCls}
      />
    </Field>
  );
  const presets: Record<string, Sampling> = {
    Preciso: { temperature: 0.2, top_p: 0.9, top_k: 20, min_p: 0.05, repeat_penalty: 1.05 },
    Equilibrado: { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05, repeat_penalty: 1.05 },
    Creativo: { temperature: 1.0, top_p: 0.98, top_k: 80, min_p: 0.02, repeat_penalty: 1.0 },
  };
  return (
    <Box title="Muestreo" desc="Se aplica en cada petición, sin recargar el modelo. Vacío = valor recomendado por el modelo/motor.">
      <div className="mb-3 flex gap-2">
        {Object.entries(presets).map(([n, p]) => (
          <Button key={n} size="sm" variant="outline" onClick={() => set(p)}>
            {n}
          </Button>
        ))}
        <Button size="sm" variant="ghost" onClick={() => save({ sampling: {} })} title="Deja que el modelo use sus valores recomendados">
          Usar valores del modelo
        </Button>
      </div>
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {num("temperature", "Temperatura")}
        {num("top_k", "Top-k", 1)}
        {num("top_p", "Top-p")}
        {num("min_p", "Min-p")}
        {num("repeat_penalty", "Penalización de repetición")}
        {num("presence_penalty", "Presence penalty")}
        {num("frequency_penalty", "Frequency penalty")}
        {num("seed", "Semilla", 1, "vacío = aleatoria")}
        {num("max_tokens", "Máximo de tokens", 1, "vacío = sin límite")}
      </div>
      <div className="mt-3">
        <Field label="Secuencias de parada (una por línea)">
          <textarea
            value={(sm.stop ?? []).join("\n")}
            onChange={(e) => set({ stop: e.target.value.split("\n").filter(Boolean) })}
            className="h-20 w-full rounded-md border border-border bg-panel-2 p-2 text-sm outline-none focus:border-accent"
          />
        </Field>
      </div>
    </Box>
  );
}

function ToolsSection({ s, save }: { s: AppSettings; save: (p: Partial<AppSettings>) => void }) {
  const t = s.tools;
  const set = (patch: Partial<AppSettings["tools"]>) => save({ tools: { ...t, ...patch } });
  return (
    <Box title="Herramientas del modelo" desc="El modelo puede buscar en internet y leer páginas. Funcionan en el chat y también para los agentes que se conecten al modo servidor.">
      <Toggle label="Usar herramientas" checked={t.enabled} onChange={(v) => set({ enabled: v })} hint="Necesita un modelo con soporte de herramientas (etiqueta 🛠 en Modelos) y --jinja." />
      <div className={cn("ml-6", !t.enabled && "pointer-events-none opacity-50")}>
        <Toggle label="Buscar en internet (buscar_web)" checked={t.webSearch} onChange={(v) => set({ webSearch: v })} />
        <Toggle label="Leer páginas web (leer_pagina)" checked={t.fetchUrl} onChange={(v) => set({ fetchUrl: v })} />
        <Toggle label="Fecha y hora (fecha_hora)" checked={t.dateTime} onChange={(v) => set({ dateTime: v })} />
        <div className="mt-3 grid max-w-2xl grid-cols-3 gap-4">
          <Field label="Buscador">
            <select value={t.searchProvider} onChange={(e) => set({ searchProvider: e.target.value as typeof t.searchProvider })} className={inputCls}>
              <option value="duckduckgo">DuckDuckGo (sin clave)</option>
              <option value="tavily">Tavily</option>
              <option value="brave">Brave Search</option>
            </select>
          </Field>
          <Field label="Clave de Tavily" hint="se guarda cifrada en Windows">
            <input type="password" value={t.tavilyKey ?? ""} onChange={(e) => set({ tavilyKey: e.target.value })} className={inputCls} />
          </Field>
          <Field label="Clave de Brave">
            <input type="password" value={t.braveKey ?? ""} onChange={(e) => set({ braveKey: e.target.value })} className={inputCls} />
          </Field>
          <Field label="Máximo de rondas de herramientas">
            <input type="number" min={1} max={20} value={t.maxRounds} onChange={(e) => set({ maxRounds: Number(e.target.value) || 6 })} className={inputCls} />
          </Field>
        </div>
      </div>
    </Box>
  );
}

function GeneralSection({ s, save }: { s: AppSettings; save: (p: Partial<AppSettings>) => void }) {
  const version = useVersion();
  const { theme, toggleTheme, toggleLogs } = useUi();
  const scan = useEngine((x) => x.scan);
  const fileRef = useRef<HTMLInputElement>(null);
  const pick = async (title: string) => {
    const d = await open({ directory: true, title });
    return typeof d === "string" ? d : null;
  };
  return (
    <>
      <Box title={`LlamaDesk ${version}`} desc="Versión instalada. Para actualizar, cierra la app y abre el instalador nuevo: se conservan tus modelos, chats y ajustes.">
        {null}
      </Box>

      <Box title="Carpetas de modelos" desc="Puedes usar cualquier unidad o carpeta. La de descargas también se escanea.">
        <Field label="Guardar las descargas en">
          <div className="flex gap-2">
            <input readOnly value={s.downloadDir} className={inputCls} />
            <Button
              variant="outline"
              onClick={async () => {
                const d = await pick("Carpeta donde guardar los modelos descargados");
                if (d) {
                  save({ downloadDir: d });
                  setTimeout(() => void scan(), 300);
                }
              }}
            >
              <FolderOpen className="h-4 w-4" /> Cambiar…
            </Button>
          </div>
        </Field>
        <div className="mt-3 space-y-1">
          <div className="text-xs text-muted">Otras carpetas donde buscar modelos</div>
          {s.modelDirs.map((d) => (
            <div key={d} className="flex items-center gap-2 text-sm">
              <span className="flex-1 truncate font-mono text-xs">{d}</span>
              <Button size="icon" variant="ghost" onClick={() => save({ modelDirs: s.modelDirs.filter((x) => x !== d) })}>
                <Trash2 className="h-3.5 w-3.5" />
              </Button>
            </div>
          ))}
          <Button
            size="sm"
            variant="outline"
            onClick={async () => {
              const d = await pick("Añadir carpeta de modelos");
              if (d && !s.modelDirs.includes(d)) {
                save({ modelDirs: [...s.modelDirs, d] });
                setTimeout(() => void scan(), 300);
              }
            }}
          >
            <Plus className="h-3.5 w-3.5" /> Añadir carpeta
          </Button>
        </div>
      </Box>

      <Box title="Descargas">
        <div className="grid max-w-2xl grid-cols-3 gap-4">
          <Field label="Descargas simultáneas">
            <input type="number" min={1} max={6} value={s.maxDownloads} onChange={(e) => save({ maxDownloads: Number(e.target.value) || 2 })} className={inputCls} />
          </Field>
          <Field label="Límite de velocidad (KB/s)" hint="0 = sin límite">
            <input type="number" min={0} value={s.speedLimitKbps} onChange={(e) => save({ speedLimitKbps: Number(e.target.value) || 0 })} className={inputCls} />
          </Field>
          <Field label="Proyector de visión preferido">
            <select value={s.mmprojPref} onChange={(e) => save({ mmprojPref: e.target.value as AppSettings["mmprojPref"] })} className={inputCls}>
              <option value="f16">F16 (mejor calidad)</option>
              <option value="bf16">BF16</option>
              <option value="q8_0">Q8_0 (menos VRAM)</option>
            </select>
          </Field>
        </div>
      </Box>

      <Box title="Interfaz">
        <div className="grid max-w-2xl grid-cols-3 gap-4">
          <Field label="Tema">
            <select value={theme} onChange={() => toggleTheme()} className={inputCls}>
              <option value="dark">Oscuro</option>
              <option value="light">Claro</option>
            </select>
          </Field>
          <Field label="Idioma">
            <select disabled className={inputCls}>
              <option>Español</option>
            </select>
          </Field>
          <Field label="Intervalo de telemetría (ms)" hint="en segundo plano: 5 s">
            <input type="number" min={250} max={10000} step={250} value={s.telemetryIntervalMs} onChange={(e) => save({ telemetryIntervalMs: Number(e.target.value) || 1000 })} className={inputCls} />
          </Field>
        </div>
      </Box>

      <Box title="Configuración y diagnóstico">
        <div className="flex flex-wrap gap-2">
          <Button
            variant="outline"
            onClick={() => {
              const a = document.createElement("a");
              a.href = URL.createObjectURL(new Blob([JSON.stringify(s, null, 2)], { type: "application/json" }));
              a.download = "llamadesk-config.json";
              a.click();
            }}
          >
            <Save className="h-4 w-4" /> Exportar configuración
          </Button>
          <Button variant="outline" onClick={() => fileRef.current?.click()}>
            <Upload className="h-4 w-4" /> Importar configuración
          </Button>
          <input
            ref={fileRef}
            type="file"
            accept="application/json"
            hidden
            onChange={async (e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              try {
                const data = JSON.parse(await f.text()) as Partial<AppSettings>;
                save({ ...data, tools: { ...s.tools, ...(data.tools ?? {}), tavilyKey: null, braveKey: null } });
                alert("Configuración importada.");
              } catch {
                alert("El archivo no es una configuración válida.");
              }
            }}
          />
          <Button variant="outline" onClick={toggleLogs}>
            Visor de logs
          </Button>
        </div>
        <p className="mt-2 text-xs text-muted">Diagnóstico de rendimiento: Ctrl+Mayús+D.</p>
      </Box>
    </>
  );
}

export default function SettingsPage() {
  const { settings, saveSettings } = useEngine();
  const [sec, setSec] = useState<Section>("load");
  if (!settings) return <Loader2 className="m-6 h-5 w-5 animate-spin" />;
  const save = (p: Partial<AppSettings>) => void saveSettings(p);

  return (
    <div className="flex h-full">
      <nav className="w-52 shrink-0 border-r border-border bg-panel p-2">
        <div className="mb-2 rounded-md border border-accent/40 bg-accent/10 px-3 py-2 text-xs">
          Perfil activo: <b>Ultron</b>
          <span className="block text-muted">recomendado · profiles/ultron.json</span>
        </div>
        {SECTIONS.map(({ id, label, icon: Icon }) => (
          <button key={id} onClick={() => setSec(id)} className={cn("flex w-full items-center gap-2 rounded-md px-3 py-2 text-left text-sm", sec === id ? "bg-accent/15 text-accent" : "text-muted hover:bg-panel-2 hover:text-fg")}>
            <Icon className="h-4 w-4" /> {label}
          </button>
        ))}
      </nav>
      <div className="flex-1 overflow-y-auto p-6">
        <div className="mx-auto max-w-4xl">
          {sec === "load" && <LoadSection />}
          {sec === "split" && <SplitSection s={settings} save={save} />}
          {sec === "engine" && <EngineSection s={settings} save={save} />}
          {sec === "sampling" && <SamplingSection s={settings} save={save} />}
          {sec === "tools" && <ToolsSection s={settings} save={save} />}
          {sec === "image" && <ImageSettings />}
          {sec === "general" && <GeneralSection s={settings} save={save} />}
        </div>
      </div>
    </div>
  );
}
