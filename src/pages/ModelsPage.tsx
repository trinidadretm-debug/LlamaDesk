import { useEffect, useMemo, useState } from "react";
import { Eye, EyeOff, FolderOpen, Layers, Loader2, Play, Power, RefreshCw, Search, Trash2, Wrench } from "lucide-react";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { api, type Estimate, type LocalModel, type ModelInfo } from "@/lib/api";
import { useEngine } from "@/stores/engine";
import { Button } from "@/components/ui/button";
import { ask } from "@/components/ui/dialog";
import { Chip, FitBadge, fmtCtx, fmtParams } from "@/components/ui/chips";
import { LoadDialog } from "@/components/models/LoadDialog";
import { formatBytes } from "@/lib/utils";

interface Detail {
  info?: ModelInfo;
  estimate?: Estimate;
  error?: string;
}

/** Lee la información de varios modelos con concurrencia limitada (no satura el disco). */
async function loadDetails(models: LocalModel[], onOne: (path: string, d: Detail) => void) {
  const queue = [...models];
  const worker = async () => {
    for (let m = queue.shift(); m; m = queue.shift()) {
      try {
        const r = await api.modelEstimate(m.path);
        onOne(m.path, { info: r.info, estimate: r.estimate });
      } catch (e) {
        onOne(m.path, { error: String(e) });
      }
    }
  };
  await Promise.all([worker(), worker()]);
}

export default function ModelsPage() {
  const { models, scan, scanning, state, stop, settings } = useEngine();
  const [details, setDetails] = useState<Record<string, Detail>>({});
  const [q, setQ] = useState("");
  const [dialog, setDialog] = useState<LocalModel | null>(null);

  useEffect(() => {
    const missing = models.filter((m) => !details[m.path]);
    if (missing.length) void loadDetails(missing, (path, d) => setDetails((x) => ({ ...x, [path]: d })));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [models]);

  const list = useMemo(() => models.filter((m) => m.name.toLowerCase().includes(q.toLowerCase())), [models, q]);
  const loaded = state?.model?.toLowerCase();

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 border-b border-border bg-panel px-4 py-2">
        <h2 className="font-semibold">Modelos locales</h2>
        <span className="text-xs text-muted">{models.length} encontrados</span>
        <div className="relative ml-4 w-72">
          <Search className="absolute left-2 top-2 h-4 w-4 text-muted" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filtrar por nombre" className="h-8 w-full rounded-md border border-border bg-panel-2 pl-8 pr-2 text-sm outline-none focus:border-accent" />
        </div>
        <Button
          size="sm"
          variant="ghost"
          className="ml-auto"
          onClick={() => {
            setDetails({});
            void scan();
          }}
        >
          <RefreshCw className={scanning ? "h-4 w-4 animate-spin" : "h-4 w-4"} /> Volver a buscar
        </Button>
      </div>
      <div className="border-b border-border bg-panel px-4 py-1.5 text-[11px] text-muted">
        Carpetas: {[settings?.downloadDir, ...(settings?.modelDirs ?? [])].filter((d, i, a) => d && a.indexOf(d) === i).join(" · ")} — se cambian en Configuración.
      </div>

      <div className="flex-1 overflow-y-auto p-4">
        {list.length === 0 && (
          <p className="py-16 text-center text-sm text-muted">{scanning ? "Buscando modelos…" : "No hay modelos .gguf en las carpetas configuradas. Descarga uno en la pestaña Descargar."}</p>
        )}
        <div className="grid gap-2">
          {list.map((m) => {
            const d = details[m.path];
            const i = d?.info;
            const isLoaded = loaded === m.path.toLowerCase();
            const moe = (i?.expertCount ?? 0) > 1 || (!i && m.moeHint);
            return (
              <div key={m.path} className={`rounded-lg border bg-panel-2 p-3 ${isLoaded ? "border-accent/60" : "border-border"}`}>
                <div className="flex items-start gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-medium" title={m.path}>
                        {m.name}
                      </span>
                      {isLoaded && <Chip tone="accent">{state?.status === "ready" ? "Cargado" : "Cargando…"}</Chip>}
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                      {i ? (
                        <>
                          <Chip>{i.arch}</Chip>
                          <Chip title="Parámetros totales">{fmtParams(i.paramsTotal)}</Chip>
                          {i.quant && (
                            <Chip tone="accent" title={i.quantNote ?? undefined}>
                              {i.quant} · {i.quantBits?.toFixed(1)} bpw
                            </Chip>
                          )}
                          <Chip>
                            {formatBytes(m.size)}
                            {m.parts > 1 ? ` · ${m.parts} partes` : ""}
                          </Chip>
                          <Chip title="Contexto máximo entrenado">ctx {fmtCtx(i.contextLength)}</Chip>
                          <Chip title="Capas">
                            <Layers className="h-3 w-3" /> {i.blockCount}
                          </Chip>
                        </>
                      ) : d?.error ? (
                        <Chip tone="danger" title={d.error}>
                          No se pudo leer el encabezado
                        </Chip>
                      ) : (
                        <Chip>
                          <Loader2 className="h-3 w-3 animate-spin" /> leyendo…
                        </Chip>
                      )}
                      {moe && (
                        <Chip tone="violet" title="Mixture of Experts">
                          🧩 MoE{i ? ` · ${i.expertCount} expertos · ${i.expertUsedCount} activos · ${fmtParams(i.paramsActive)} activos` : ""}
                        </Chip>
                      )}
                      {m.mmproj ? (
                        <Chip tone="ok" title={m.mmproj}>
                          <Eye className="h-3 w-3" /> Visión
                        </Chip>
                      ) : null}
                      {i?.supportsTools && (
                        <Chip tone="accent" title="La plantilla de chat admite herramientas (tool calling)">
                          <Wrench className="h-3 w-3" /> Herramientas
                        </Chip>
                      )}
                      {i?.supportsThinking && <Chip title="Modelo con razonamiento">🧠 Razona</Chip>}
                      {(i?.ikOnly ?? m.ikOnly) && <Chip tone="warn">Solo ik_llama.cpp</Chip>}
                      {(i?.unslothDynamic ?? m.ikRisky) && (
                        <Chip tone="orange" title="Los GGUF de Unsloth con _XL pueden no funcionar en ik_llama.cpp">
                          _XL · ojo con ik
                        </Chip>
                      )}
                      <FitBadge e={d?.estimate} />
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    {isLoaded ? (
                      <Button size="sm" variant="outline" onClick={() => void stop()}>
                        <Power className="h-3.5 w-3.5" /> Expulsar
                      </Button>
                    ) : (
                      <Button size="sm" onClick={() => setDialog(m)} disabled={state?.status === "loading"}>
                        <Play className="h-3.5 w-3.5" /> Cargar
                      </Button>
                    )}
                    <Button size="icon" variant="ghost" title="Abrir carpeta" onClick={() => void revealItemInDir(m.path)}>
                      <FolderOpen className="h-4 w-4" />
                    </Button>
                    <Button
                      size="icon"
                      variant="ghost"
                      title="Borrar (a la papelera)"
                      onClick={async () => {
                        if (!(await ask(`¿Mover «${m.name}» a la papelera?${m.parts > 1 ? ` (${m.parts} partes)` : ""}\nPodrás recuperarlo desde la papelera de Windows.`, { ok: "Mover a la papelera", danger: true }))) return;
                        try {
                          await api.modelDelete(m.path);
                        } catch (e) {
                          alert(String(e));
                        }
                        void scan();
                      }}
                    >
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
                {!m.mmproj && i && !i.isProjector && /gemma-?[34]|[-_]vl[-_.]|llava|pixtral|vision/i.test(m.name) && (
                  <p className="mt-2 flex items-center gap-1.5 text-xs text-warn">
                    <EyeOff className="h-3.5 w-3.5" /> Falta el proyector de visión (mmproj). Búscalo en la pestaña Descargar para usar imágenes.
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </div>
      {dialog && <LoadDialog path={dialog.path} name={dialog.name} onClose={() => setDialog(null)} />}
    </div>
  );
}
