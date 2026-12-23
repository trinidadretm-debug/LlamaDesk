import { useEffect, useMemo, useState } from "react";
import { Download, Eye, FolderOpen, Heart, Image, KeyRound, MessageSquare, Loader2, Pause, Play, Search, Star, Trash2, TriangleAlert, X } from "lucide-react";
import { api, type NewFile, type DownloadRow, type QuantEntry, type RepoDetail, type RepoSummary } from "@/lib/api";
import { useDownloads } from "@/stores/downloads";
import { Button } from "@/components/ui/button";
import { ask, askText } from "@/components/ui/dialog";
import { Chip, FitBadge, fmtCtx, fmtParams } from "@/components/ui/chips";
import { cn, formatBytes } from "@/lib/utils";
import { FolderPicker } from "@/components/settings/FolderPicker";
import { ImageModels } from "@/components/models/ImageModels";

const SORTS = [
  { id: "downloads", label: "Más descargados" },
  { id: "trending", label: "Tendencia" },
  { id: "likes", label: "Me gusta" },
  { id: "recent", label: "Recientes" },
];

const fmtNum = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)} k` : String(n));
const isVisionRepo = (r: RepoSummary) => r.pipeline === "image-text-to-text" || r.tags.includes("image-text-to-text") || /vl\b|-vl-|vlm|vision|llava|gemma-?[34]/i.test(r.id);
const isMoeRepo = (r: RepoSummary) => /a\d+(\.\d+)?b|moe|mixtral|\dx\d+b|gpt-oss/i.test(r.id);

/** Carpeta de descargas: se puede elegir cualquier unidad o carpeta. */
function DownloadFolder() {
  return (
    <div className="flex items-center gap-2 text-xs">
      <FolderOpen className="h-3.5 w-3.5 text-muted" />
      <span className="text-muted">Guardar en:</span>
      <FolderPicker compact />
    </div>
  );
}

function TokenButton() {
  const [has, setHas] = useState(false);
  useEffect(() => void api.secretHas("hf_token").then(setHas), []);
  return (
    <Button
      size="sm"
      variant="ghost"
      title="Token de Hugging Face (para modelos con acceso restringido). Se guarda en el Administrador de credenciales de Windows."
      onClick={async () => {
        const t = await askText(has ? "Token de Hugging Face (déjalo vacío para borrarlo):" : "Pega tu token de Hugging Face (hf_…):", { password: true, ok: "Guardar" });
        if (t === null) return;
        await api.secretSet("hf_token", t);
        setHas(!!t.trim());
      }}
    >
      <KeyRound className="h-4 w-4" /> {has ? "Token guardado" : "Token HF"}
    </Button>
  );
}

function RepoTable({ repo, onClose }: { repo: string; onClose: () => void }) {
  const [d, setD] = useState<RepoDetail | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [withVision, setWithVision] = useState(true);
  const [onlyFit, setOnlyFit] = useState(false);
  const [queued, setQueued] = useState<string | null>(null);

  useEffect(() => {
    setD(null);
    setErr(null);
    void api.hfRepo(repo).then(setD).catch((e) => setErr(String(e)));
  }, [repo]);

  const download = async (e: QuantEntry) => {
    const files: NewFile[] = e.files.map((f) => ({ repo, path: f.path, size: f.size, sha256: f.sha256, kind: "model" }));
    if (withVision && e.mmproj) files.push({ repo: e.mmproj.repo, path: e.mmproj.path, size: e.mmproj.size, sha256: e.mmproj.sha256, kind: "mmproj" });
    try {
      await api.dlEnqueue(files);
      setQueued(e.name);
    } catch (x) {
      alert(String(x));
    }
  };

  const rows = (d?.entries ?? []).filter((e) => !onlyFit || e.estimate?.fit === "gpu" || e.estimate?.fit === "hybrid");
  const i = d?.info;

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-start gap-3 border-b border-border p-3">
        <div className="min-w-0 flex-1">
          <a href={`https://huggingface.co/${repo}`} target="_blank" rel="noreferrer" className="font-semibold hover:text-accent">
            {repo}
          </a>
          {i && (
            <div className="mt-1 flex flex-wrap gap-1.5">
              <Chip>{i.arch}</Chip>
              <Chip>{fmtParams(i.paramsTotal)} parámetros</Chip>
              <Chip>ctx {fmtCtx(i.contextLength)}</Chip>
              <Chip>{i.blockCount} capas</Chip>
              {d?.moe && (
                <Chip tone="violet">
                  🧩 MoE · {i.expertCount} expertos · {i.expertUsedCount} activos · {fmtParams(i.paramsActive)} activos
                </Chip>
              )}
              {d?.vision && (
                <Chip tone="ok">
                  <Eye className="h-3 w-3" /> Visión
                </Chip>
              )}
              {i.supportsTools && <Chip tone="accent">🛠 Herramientas</Chip>}
            </div>
          )}
          {d?.infoError && <p className="mt-1 text-xs text-warn">No se pudieron leer los metadatos: {d.infoError}</p>}
        </div>
        <Button size="icon" variant="ghost" onClick={onClose}>
          <X className="h-4 w-4" />
        </Button>
      </div>
      <div className="flex items-center gap-4 border-b border-border px-3 py-2 text-xs">
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={withVision} disabled={!d?.vision} onChange={(e) => setWithVision(e.target.checked)} className="accent-[var(--color-accent)]" />
          Incluir proyector de visión
        </label>
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={onlyFit} onChange={(e) => setOnlyFit(e.target.checked)} className="accent-[var(--color-accent)]" />
          Solo los que caben en mi equipo
        </label>
        {queued && <span className="text-ok">«{queued}» añadido a la cola.</span>}
      </div>
      <div className="flex-1 overflow-y-auto">
        {!d && !err && (
          <div className="flex items-center gap-2 p-6 text-sm text-muted">
            <Loader2 className="h-4 w-4 animate-spin" /> Leyendo el repo y los metadatos del modelo (sin descargarlo)…
          </div>
        )}
        {err && <p className="p-6 text-sm text-danger">{err}</p>}
        {rows.map((e) => (
          <div key={e.name} className={cn("flex items-center gap-3 border-b border-border px-3 py-2", e.recommended && "bg-accent/5")}>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                {e.recommended && <Star className="h-3.5 w-3.5 fill-accent text-accent" />}
                <span className="truncate text-sm" title={e.files.map((f) => f.path).join("\n")}>
                  {e.name}
                </span>
                {e.recommended && <Chip tone="accent">Recomendada para tu equipo</Chip>}
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-1.5">
                {e.quant && (
                  <Chip tone="accent" title={e.quant.note}>
                    {e.quant.name} · {e.quant.bits.toFixed(1)} bpw · {e.quant.note}
                  </Chip>
                )}
                <Chip>
                  {formatBytes(e.size)}
                  {e.files.length > 1 ? ` · ${e.files.length} partes` : ""}
                  {withVision && e.mmproj ? ` + ${formatBytes(e.mmproj.size)} proyector ${e.mmproj.kind.toUpperCase()}` : ""}
                </Chip>
                {e.quant?.ikOnly && <Chip tone="warn">Solo ik_llama.cpp</Chip>}
                <FitBadge e={e.estimate} />
              </div>
              {withVision && e.mmprojNote && <p className="mt-1 text-[11px] text-warn">{e.mmprojNote}</p>}
            </div>
            <Button size="sm" onClick={() => void download(e)} disabled={e.estimate?.fit === "none" && false}>
              <Download className="h-3.5 w-3.5" /> Descargar
            </Button>
          </div>
        ))}
      </div>
    </div>
  );
}

function Queue() {
  const { rows, live, init } = useDownloads();
  useEffect(() => void init(), [init]);
  const groups = useMemo(() => {
    const m = new Map<string, DownloadRow[]>();
    rows.forEach((r) => m.set(r.groupId, [...(m.get(r.groupId) ?? []), r]));
    return [...m.values()];
  }, [rows]);
  if (!groups.length) return null;
  const interrupted = rows.filter((r) => r.status === "paused" || r.status === "error").length;

  return (
    <div className="max-h-[40%] shrink-0 overflow-y-auto border-t border-border bg-panel">
      <div className="sticky top-0 flex items-center gap-2 border-b border-border bg-panel px-3 py-1.5 text-xs">
        <span className="font-semibold">Descargas</span>
        {interrupted > 0 && (
          <Button size="sm" variant="outline" className="h-6 px-2 text-xs" onClick={() => void api.dlAction("resume_all")}>
            <Play className="h-3 w-3" /> Reanudar pendientes ({interrupted})
          </Button>
        )}
        <Button size="sm" variant="ghost" className="ml-auto h-6 px-2 text-xs" onClick={() => void api.dlAction("clear")}>
          Quitar terminadas
        </Button>
      </div>
      {groups.map((g) => {
        const model = g.find((r) => r.kind === "model") ?? g[g.length - 1]; // la lista va de nuevo a antiguo: el último es el modelo
        const total = g.reduce((n, r) => n + r.size, 0);
        const done = g.reduce((n, r) => n + (r.status === "done" ? r.size : (live[r.id]?.downloaded ?? r.downloaded)), 0);
        const speed = g.reduce((n, r) => n + (live[r.id]?.speed ?? 0), 0);
        const pct = total ? (done / total) * 100 : 0;
        const eta = speed > 0 ? (total - done) / speed : 0;
        const st = g.some((r) => r.status === "downloading") ? "downloading" : g.some((r) => r.status === "verifying") ? "verifying" : g.every((r) => r.status === "done") ? "done" : g.some((r) => r.status === "error") ? "error" : g.some((r) => r.status === "paused") ? "paused" : "queued";
        const label = { downloading: "Descargando", verifying: "Verificando SHA256", done: "Completado", error: "Error", paused: "En pausa", queued: "En cola" }[st];
        const err = g.find((r) => r.error)?.error;
        const hasMm = g.some((r) => r.kind === "mmproj");
        return (
          <div key={model.groupId} className="border-b border-border px-3 py-2 text-xs">
            <div className="flex items-center gap-2">
              <span className="min-w-0 flex-1 truncate font-medium" title={model.dest}>
                {model.file.split("/").pop()?.replace(/-0000\d-of-0000\d/, "")}
                {model.kind === "image" && <span className="text-muted"> · generador de imágenes</span>}
                {hasMm && <span className="text-muted"> + proyector de visión</span>}
              </span>
              <span className={cn(st === "error" ? "text-danger" : st === "done" ? "text-ok" : "text-muted")}>{label}</span>
              <span className="w-40 text-right font-mono text-muted">
                {formatBytes(done)} / {formatBytes(total)}
              </span>
              <span className="w-28 text-right font-mono text-muted">
                {st === "downloading" ? `${formatBytes(speed)}/s` : ""}
                {st === "downloading" && eta ? ` · ${eta > 3600 ? `${(eta / 3600).toFixed(1)} h` : eta > 60 ? `${Math.round(eta / 60)} min` : `${Math.round(eta)} s`}` : ""}
              </span>
              <div className="flex gap-0.5">
                {g.map((r) =>
                  r.status === "downloading" || r.status === "queued" ? (
                    <Button key={r.id} size="icon" variant="ghost" className="h-6 w-6" title="Pausar" onClick={() => void api.dlAction("pause", r.id)}>
                      <Pause className="h-3 w-3" />
                    </Button>
                  ) : r.status === "paused" || r.status === "error" ? (
                    <Button key={r.id} size="icon" variant="ghost" className="h-6 w-6" title="Reanudar" onClick={() => void api.dlAction("resume", r.id)}>
                      <Play className="h-3 w-3" />
                    </Button>
                  ) : null,
                )}
                {st !== "done" && (
                  <Button
                    size="icon"
                    variant="ghost"
                    className="h-6 w-6"
                    title="Cancelar y borrar lo descargado"
                    onClick={async () => {
                      if (await ask("¿Cancelar la descarga y borrar lo descargado?", { ok: "Cancelar descarga", danger: true })) g.forEach((r) => void api.dlAction("cancel", r.id));
                    }}
                  >
                    <Trash2 className="h-3 w-3" />
                  </Button>
                )}
              </div>
            </div>
            <div className="mt-1 h-1.5 overflow-hidden rounded bg-border">
              <div className={cn("h-full", st === "error" ? "bg-danger" : st === "done" ? "bg-ok" : "bg-accent")} style={{ width: `${pct}%` }} />
            </div>
            {err && st !== "done" && (
              <p className="mt-1 flex items-center gap-1 text-warn">
                <TriangleAlert className="h-3 w-3" /> {err}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
}

export default function DownloadPage() {
  const [tab, setTab] = useState<"text" | "image">("text");
  return (
    <div className="flex h-full flex-col">
      <div className="flex gap-1 border-b border-border bg-panel px-4 py-2">
        {(
          [
            ["text", "Modelos de chat", MessageSquare],
            ["image", "Modelos de imagen", Image],
          ] as const
        ).map(([id, label, Icon]) => (
          <button key={id} onClick={() => setTab(id)} aria-pressed={tab === id} className={cn("flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm", tab === id ? "bg-accent/15 text-accent" : "text-muted hover:text-fg")}>
            <Icon className="h-4 w-4" /> {label}
          </button>
        ))}
      </div>
      <div className={cn("min-h-0 flex-1", tab !== "text" && "hidden")}>
        <TextModels />
      </div>
      {tab === "image" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-4">
          <div className="mx-auto max-w-4xl">
            <ImageModels />
          </div>
        </div>
      )}
      <Queue />
    </div>
  );
}

/** Buscador de modelos GGUF en Hugging Face. */
function TextModels() {
  const [q, setQ] = useState("");
  const [sort, setSort] = useState("downloads");
  const [results, setResults] = useState<RepoSummary[]>([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [fVision, setFVision] = useState<"" | "yes" | "no">("");
  const [fMoe, setFMoe] = useState<"" | "yes" | "no">("");

  const search = async () => {
    setLoading(true);
    setErr(null);
    try {
      setResults(await api.hfSearch(q, sort));
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void search();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sort]);

  const list = results.filter(
    (r) => (fVision === "" || (fVision === "yes") === isVisionRepo(r)) && (fMoe === "" || (fMoe === "yes") === isMoeRepo(r)),
  );

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-border bg-panel px-4 py-2">
        <div className="relative w-80">
          <Search className="absolute left-2 top-2 h-4 w-4 text-muted" />
          <input
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && void search()}
            placeholder="Buscar modelos GGUF en Hugging Face (p. ej. qwen, gemma, llama)"
            className="h-8 w-full rounded-md border border-border bg-panel-2 pl-8 pr-2 text-sm outline-none focus:border-accent"
          />
        </div>
        <select value={sort} onChange={(e) => setSort(e.target.value)} className="h-8 rounded-md border border-border bg-panel-2 px-2 text-sm outline-none">
          {SORTS.map((s) => (
            <option key={s.id} value={s.id}>
              {s.label}
            </option>
          ))}
        </select>
        <select value={fVision} onChange={(e) => setFVision(e.target.value as "" | "yes" | "no")} className="h-8 rounded-md border border-border bg-panel-2 px-2 text-sm outline-none">
          <option value="">Visión: todos</option>
          <option value="yes">Con visión</option>
          <option value="no">Sin visión</option>
        </select>
        <select value={fMoe} onChange={(e) => setFMoe(e.target.value as "" | "yes" | "no")} className="h-8 rounded-md border border-border bg-panel-2 px-2 text-sm outline-none">
          <option value="">MoE: todos</option>
          <option value="yes">Solo MoE</option>
          <option value="no">Solo densos</option>
        </select>
        <Button size="sm" onClick={() => void search()}>
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />} Buscar
        </Button>
        <div className="ml-auto flex items-center gap-2">
          <TokenButton />
        </div>
      </div>
      <div className="flex items-center border-b border-border bg-panel px-4 py-1.5">
        <DownloadFolder />
      </div>

      <div className="flex min-h-0 flex-1">
        <div className={cn("overflow-y-auto border-r border-border", selected ? "w-[38%]" : "flex-1")}>
          {err && <p className="p-4 text-sm text-danger">{err}</p>}
          {!loading && !err && list.length === 0 && <p className="p-8 text-center text-sm text-muted">Sin resultados.</p>}
          {list.map((r) => (
            <button
              key={r.id}
              onClick={() => setSelected(r.id)}
              aria-label={`Ver archivos de ${r.id}`}
              className={cn("flex w-full items-center gap-3 border-b border-border px-4 py-2 text-left hover:bg-panel-2", selected === r.id && "bg-accent/10")}
            >
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm">{r.id}</div>
                <div className="mt-1 flex flex-wrap gap-1">
                  {isVisionRepo(r) && (
                    <Chip tone="ok">
                      <Eye className="h-3 w-3" /> Visión
                    </Chip>
                  )}
                  {isMoeRepo(r) && <Chip tone="violet">🧩 MoE</Chip>}
                  {r.gated && <Chip tone="warn">Acceso restringido</Chip>}
                </div>
              </div>
              <div className="shrink-0 text-right font-mono text-[11px] text-muted">
                <div className="flex items-center justify-end gap-1">
                  <Download className="h-3 w-3" /> {fmtNum(r.downloads)}
                </div>
                <div className="flex items-center justify-end gap-1">
                  <Heart className="h-3 w-3" /> {fmtNum(r.likes)}
                </div>
              </div>
            </button>
          ))}
        </div>
        {selected && (
          <div className="min-w-0 flex-1">
            <RepoTable repo={selected} onClose={() => setSelected(null)} />
          </div>
        )}
      </div>
    </div>
  );
}
