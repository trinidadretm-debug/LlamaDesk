import { useEffect, useRef, useState } from "react";
import { Loader2, X } from "lucide-react";
import { api, type Estimate, type EngineKind, type LoadParams, type ModelInfo } from "@/lib/api";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { FitBadge, fmtCtx } from "@/components/ui/chips";
import { cn } from "@/lib/utils";

const CTX = [2048, 4096, 8192, 16384, 32768, 65536, 131072];
const KV = ["f16", "q8_0", "q4_0"];

export function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <div className="mb-1 flex items-baseline justify-between text-xs">
        <span className="text-muted">{label}</span>
        {hint && <span className="text-[11px] text-muted/80">{hint}</span>}
      </div>
      {children}
    </label>
  );
}

export const inputCls = "h-8 w-full rounded-md border border-border bg-panel-2 px-2 text-sm outline-none focus:border-accent";

/** Diálogo previo a la carga: parámetros del perfil (o Ultron) con el estimador en vivo. */
export function LoadDialog({ path, name, onClose }: { path: string; name: string; onClose: () => void }) {
  const load = useEngine((s) => s.load);
  const settings = useEngine((s) => s.settings);
  const [params, setParams] = useState<LoadParams | null>(null);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [est, setEst] = useState<Estimate | null>(null);
  const [touched, setTouched] = useState(false);
  const [engine, setEngine] = useState<EngineKind>(settings?.engine ?? "ik");
  const [busy, setBusy] = useState(false);
  const [origMmproj, setOrigMmproj] = useState<string | null>(null);
  const timer = useRef<number>(0);

  useEffect(() => {
    void api.modelEstimate(path).then((r) => {
      setParams(r.params);
      setOrigMmproj(r.params.mmproj);
      setInfo(r.info);
      setEst(r.estimate);
    });
    void api.profileGet(path).then((p) => p.engine && setEngine(p.engine));
  }, [path]);

  // Recalcular el estimador en vivo (con un pequeño retardo).
  const update = (patch: Partial<LoadParams>) => {
    if (!params) return;
    const next = { ...params, ...patch };
    setParams(next);
    setTouched(true);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void api.modelEstimate(path, next).then((r) => setEst(r.estimate)), 200);
  };

  const maxCtx = info?.contextLength ?? 131072;
  const moe = (info?.expertCount ?? 0) > 1;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-6" onClick={onClose}>
      <div className="max-h-full w-[560px] overflow-y-auto rounded-lg border border-border bg-panel p-5" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="truncate font-semibold">{name}</h3>
            <p className="text-xs text-muted">Parámetros del perfil del modelo (o del perfil Ultron). Ajusta y carga.</p>
          </div>
          <Button size="icon" variant="ghost" onClick={onClose}>
            <X className="h-4 w-4" />
          </Button>
        </div>
        {!params ? (
          <div className="flex items-center gap-2 py-10 text-sm text-muted">
            <Loader2 className="h-4 w-4 animate-spin" /> Leyendo el modelo…
          </div>
        ) : (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-1 rounded-md bg-panel-2 p-1">
              {(["ik", "official"] as EngineKind[]).map((k) => (
                <button
                  key={k}
                  onClick={() => setEngine(k)}
                  disabled={info?.ikOnly && k === "official"}
                  className={cn("rounded px-2 py-1.5 text-xs disabled:opacity-40", engine === k ? "bg-accent text-accent-fg" : "text-muted hover:text-fg")}
                >
                  {k === "ik" ? "ik_llama.cpp" : "llama.cpp oficial"}
                </button>
              ))}
            </div>
            {info?.unslothDynamic && engine === "ik" && (
              <p className="text-xs text-warn">Este GGUF de Unsloth («_XL») puede no funcionar en ik_llama.cpp; si falla se cargará con llama.cpp oficial.</p>
            )}

            <Field label="Tamaño de contexto (-c)" hint={`máximo entrenado: ${fmtCtx(info?.contextLength)}`}>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={1024}
                  max={Math.max(maxCtx, 8192)}
                  step={1024}
                  value={params.ctxSize ?? 8192}
                  onChange={(e) => update({ ctxSize: Number(e.target.value) })}
                  className="flex-1 accent-[var(--color-accent)]"
                />
                <input type="number" value={params.ctxSize ?? 8192} onChange={(e) => update({ ctxSize: Number(e.target.value) })} className={cn(inputCls, "w-24")} />
              </div>
              <div className="mt-1 flex flex-wrap gap-1">
                {CTX.filter((c) => c <= Math.max(maxCtx, 8192)).map((c) => (
                  <button key={c} onClick={() => update({ ctxSize: c })} className={cn("rounded border px-1.5 py-0.5 text-[11px]", params.ctxSize === c ? "border-accent text-accent" : "border-border text-muted hover:text-fg")}>
                    {fmtCtx(c)}
                  </button>
                ))}
              </div>
              {(params.ctxSize ?? 0) > maxCtx && <p className="mt-1 text-xs text-warn">Supera el contexto entrenado: requiere RoPE scaling (YaRN) y puede degradar la calidad.</p>}
            </Field>

            {est && (
              <div className="rounded-md border border-border bg-panel-2 p-3 text-xs">
                <div className="mb-1 flex items-center justify-between">
                  <FitBadge e={est} />
                  <span className="font-mono text-muted">
                    {(est.total / 1024 ** 3).toFixed(1)} GB · VRAM libre {(est.vramFree / 1024 ** 3).toFixed(1)} GB
                  </span>
                </div>
                <div className="mb-1 h-2 overflow-hidden rounded bg-border">
                  <div
                    className={cn("h-full", est.fit === "gpu" ? "bg-ok" : est.fit === "hybrid" ? "bg-warn" : est.fit === "cpu" ? "bg-orange" : "bg-danger")}
                    style={{ width: `${Math.min(100, (est.vramNeeded / Math.max(1, est.vramFree)) * 100)}%` }}
                  />
                </div>
                <p className="text-muted">
                  Este contexto usa ~{(est.kvCache / 1024 ** 3).toFixed(2)} GB de KV cache. {est.message}
                </p>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <Field label="KV cache K / V" hint="q8_0 ≈ mitad que f16">
                <div className="flex gap-1">
                  {(["cacheTypeK", "cacheTypeV"] as const).map((k) => (
                    <select key={k} value={params[k] ?? "f16"} onChange={(e) => update({ [k]: e.target.value })} className={inputCls}>
                      {KV.map((t) => (
                        <option key={t}>{t}</option>
                      ))}
                    </select>
                  ))}
                </div>
              </Field>
              <Field label="Flash Attention (-fa)">
                <select value={params.flashAttn} onChange={(e) => update({ flashAttn: e.target.value })} className={inputCls}>
                  <option value="auto">auto</option>
                  <option value="on">on</option>
                  <option value="off">off</option>
                </select>
              </Field>
              <Field label="Capas en GPU (-ngl)" hint="auto = reparto automático">
                <input value={params.gpuLayers} onChange={(e) => update({ gpuLayers: e.target.value })} className={inputCls} placeholder="auto | all | número" />
              </Field>
              {moe ? (
                <Field label="Expertos MoE en RAM (--n-cpu-moe)" hint={`${info?.expertUsedCount}/${info?.expertCount} activos`}>
                  <input
                    type="number"
                    min={0}
                    max={info?.blockCount}
                    value={params.nCpuMoe ?? 0}
                    onChange={(e) => update({ nCpuMoe: Number(e.target.value) || null })}
                    className={inputCls}
                  />
                </Field>
              ) : (
                <Field label="Hilos (-t / -tb)">
                  <div className="flex gap-1">
                    <input type="number" value={params.threads ?? ""} onChange={(e) => update({ threads: Number(e.target.value) || null })} className={inputCls} />
                    <input type="number" value={params.threadsBatch ?? ""} onChange={(e) => update({ threadsBatch: Number(e.target.value) || null })} className={inputCls} />
                  </div>
                </Field>
              )}
            </div>

            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={!!params.mmproj}
                disabled={!origMmproj}
                onChange={(e) => update({ mmproj: e.target.checked ? origMmproj : null })}
                className="accent-[var(--color-accent)]"
              />
              Visión (proyector mmproj){origMmproj ? "" : " — no hay proyector para este modelo"}
            </label>

            <div className="flex justify-end gap-2 pt-2">
              <Button variant="ghost" onClick={onClose}>
                Cancelar
              </Button>
              <Button
                disabled={busy || est?.fit === "none"}
                onClick={async () => {
                  setBusy(true);
                  onClose();
                  // Sin cambios: carga automática (perfil + reparto que ya funcionó). Con cambios: exactamente esto.
                  await load({ model: path, engine, params: touched ? params : undefined, noVision: !!origMmproj && !params.mmproj });
                }}
              >
                Cargar
              </Button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
