import { useEffect, useMemo, useState } from "react";
import { Check, Copy, Globe, KeyRound, Loader2, Network, Plus, Power, ShieldAlert, Trash2 } from "lucide-react";
import { listen } from "@tauri-apps/api/event";
import { openUrl } from "@tauri-apps/plugin-opener";
import { api, type ApiKey, type RequestLog, type ServedModel, type ServerSettings, type ServerStatus } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { ask, askText } from "@/components/ui/dialog";
import { Chip } from "@/components/ui/chips";
import { Field, inputCls } from "@/components/models/LoadDialog";
import { Sparkline } from "@/components/telemetry/Sparkline";
import { cn } from "@/lib/utils";

function CopyBtn({ text }: { text: string }) {
  const [ok, setOk] = useState(false);
  return (
    <Button
      size="icon"
      variant="ghost"
      className="h-7 w-7"
      title="Copiar"
      onClick={() => {
        void navigator.clipboard.writeText(text);
        setOk(true);
        setTimeout(() => setOk(false), 1200);
      }}
    >
      {ok ? <Check className="h-3.5 w-3.5 text-ok" /> : <Copy className="h-3.5 w-3.5" />}
    </Button>
  );
}

function Box({ title, desc, children, className }: { title: string; desc?: string; children: React.ReactNode; className?: string }) {
  return (
    <section className={cn("rounded-lg border border-border bg-panel-2 p-4", className)}>
      <h3 className="font-semibold">{title}</h3>
      {desc && <p className="mb-3 mt-0.5 text-xs text-muted">{desc}</p>}
      <div className={cn(!desc && "mt-3")}>{children}</div>
    </section>
  );
}

const SNIPPETS: { id: string; label: string; make: (url: string, key: string, model: string) => string }[] = [
  {
    id: "curl",
    label: "curl",
    make: (u, k, m) => `curl ${u}/v1/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -H "Authorization: Bearer ${k}" \\\n  -d '{"model": "${m}", "messages": [{"role": "user", "content": "Hola"}]}'`,
  },
  {
    id: "python",
    label: "Python (openai)",
    make: (u, k, m) => `from openai import OpenAI\n\nclient = OpenAI(base_url="${u}/v1", api_key="${k}")\nr = client.chat.completions.create(\n    model="${m}",\n    messages=[{"role": "user", "content": "Hola"}],\n)\nprint(r.choices[0].message.content)`,
  },
  {
    id: "js",
    label: "JavaScript",
    make: (u, k, m) => `import OpenAI from "openai";\n\nconst client = new OpenAI({ baseURL: "${u}/v1", apiKey: "${k}" });\nconst r = await client.chat.completions.create({\n  model: "${m}",\n  messages: [{ role: "user", content: "Hola" }],\n});\nconsole.log(r.choices[0].message.content);`,
  },
  {
    id: "langchain",
    label: "LangChain",
    make: (u, k, m) => `from langchain_openai import ChatOpenAI\n\nllm = ChatOpenAI(base_url="${u}/v1", api_key="${k}", model="${m}")\nprint(llm.invoke("Hola").content)`,
  },
  {
    id: "vs",
    label: "Visual Studio / VS Code",
    make: (u, k, m) =>
      `# Modelo «${m}» = el que tengas cargado en LlamaDesk.\n\n# Visual Studio 2026 (Copilot Chat → selector de modelo → Add model provider)\n#   Proveedor: Ollama\n#   Endpoint:  ${u}\n#   Modelo:    ${m}\n\n# VS Code (Ctrl+Mayús+P → «Chat: Manage Language Models» → Custom Endpoint)\n#   URL:     ${u}/v1/chat/completions\n#   API Key: ${k}\n#   Tipo:    Chat Completions\n#   Modelo:  ${m}`,
  },
  {
    id: "continue",
    label: "Continue / Cline",
    make: (u, k, m) =>
      `# Continue (config.yaml)\nmodels:\n  - name: LlamaDesk\n    provider: openai\n    model: ${m}\n    apiBase: ${u}/v1\n    apiKey: ${k}\n\n# Cline: proveedor «OpenAI Compatible»\n#   Base URL: ${u}/v1\n#   API Key:  ${k}\n#   Model ID: ${m}`,
  },
  {
    id: "openwebui",
    label: "Open WebUI",
    make: (u, k) => `# Como servidor Ollama:\nOLLAMA_BASE_URL=${u}\n\n# o como conexión OpenAI (Ajustes → Conexiones):\n#   URL: ${u}/v1\n#   Clave: ${k}`,
  },
  {
    id: "n8n",
    label: "n8n",
    make: (u, k, m) => `Credencial «OpenAI»:\n  API Key: ${k}\n  Base URL: ${u}/v1\nNodo «OpenAI Chat Model» → modelo: ${m}\n\n(o credencial «Ollama» con Base URL ${u})`,
  },
  {
    id: "anthropic",
    label: "Anthropic / Claude Code",
    make: (u, k, m) => `# Agentes que usan la API de Anthropic Messages:\nANTHROPIC_BASE_URL=${u}\nANTHROPIC_AUTH_TOKEN=${k}\nANTHROPIC_MODEL=${m}\n\n# Herramientas de LlamaDesk (internet, imágenes) por MCP en Claude Code:\nclaude mcp add --transport http llamadesk ${u}/mcp --header "Authorization: Bearer ${k}"`,
  },
];

export default function ServerPage() {
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [cfg, setCfg] = useState<ServerSettings | null>(null);
  const [logs, setLogs] = useState<RequestLog[]>([]);
  const [keys, setKeys] = useState<ApiKey[]>([]);
  const [models, setModels] = useState<ServedModel[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [newKey, setNewKey] = useState<string | null>(null);
  const [tunnelBusy, setTunnelBusy] = useState(false);
  const [tunnelErr, setTunnelErr] = useState<string | null>(null);
  const [snippet, setSnippet] = useState("curl");
  const [portUser, setPortUser] = useState<string | null>(null);
  const [alias, setAlias] = useState({ name: "", target: "" });

  const refreshKeys = () => void api.apiKeysList().then(setKeys);
  useEffect(() => {
    void api.serverStatus().then(setStatus);
    void api.serverSettingsGet().then(setCfg);
    void api.serverLogs().then(setLogs);
    void api.servedModels().then(setModels);
    refreshKeys();
    const un1 = listen<ServerStatus>("server://status", (e) => setStatus(e.payload));
    const un2 = listen<RequestLog>("server://request", (e) => setLogs((l) => [...l.slice(-499), e.payload]));
    const t = setInterval(() => void api.serverStatus().then(setStatus), 3000);
    return () => {
      void un1.then((f) => f());
      void un2.then((f) => f());
      clearInterval(t);
    };
  }, []);

  useEffect(() => {
    if (!cfg || status?.running) return;
    // Se repite: el puerto puede quedar libre al cerrar el otro programa.
    const check = () => void api.serverPortUser(cfg.host, cfg.port).then(setPortUser);
    check();
    const t = setInterval(check, 4000);
    return () => clearInterval(t);
  }, [cfg?.host, cfg?.port, status?.running]);

  const perMinute = useMemo(() => {
    const now = Date.now();
    const buckets = new Array(30).fill(0);
    logs.forEach((l) => {
      const ago = Math.floor((now - l.ts) / 60000);
      if (ago >= 0 && ago < 30) buckets[29 - ago]++;
    });
    return buckets;
  }, [logs]);

  if (!cfg) return <Loader2 className="m-6 h-5 w-5 animate-spin" />;
  const save = (patch: Partial<ServerSettings>) => {
    const next = { ...cfg, ...patch };
    setCfg(next);
    void api.serverSettingsSet(next).catch((e) => setErr(String(e)));
  };
  const lan = cfg.host === "0.0.0.0";
  const activeKeys = keys.filter((k) => !k.revoked);
  const url = status?.tunnelUrl ?? status?.lanUrl ?? status?.url ?? `http://127.0.0.1:${cfg.port}`;
  // «auto» = el modelo cargado en LlamaDesk; el servidor lo ofrece siempre que haya alguno.
  const model = models.find((m) => m.id === "auto")?.id ?? models[0]?.id ?? "auto";
  // En este PC, la red local y Tailscale no hace falta: solo se pone si de verdad se va a pedir.
  const keyText = !status?.needsKey && !cfg.requireKey ? "sin-clave" : newKey ?? (activeKeys.length ? `${activeKeys[0].prefix}… (tu clave)` : "sin-clave");

  const publish = async (isPublic: boolean) => {
    if (isPublic && !(await ask("Cualquiera en internet podrá llegar a tu servidor si tiene la URL y una clave API válida. Se cierra al detenerlo o al salir de LlamaDesk.\n\n¿Publicarlo?", { ok: "Publicar en internet", danger: true }))) return;
    setTunnelBusy(true);
    setTunnelErr(null);
    try {
      setStatus(await api.tunnelStart(isPublic));
    } catch (e) {
      setTunnelErr(String(e));
    }
    setTunnelBusy(false);
  };

  const toggle = async () => {
    setBusy(true);
    setErr(null);
    try {
      if (status?.running) await api.serverStop();
      else await api.serverStart();
      setStatus(await api.serverStatus());
    } catch (e) {
      setErr(String(e));
    }
    setBusy(false);
  };

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="mx-auto grid max-w-6xl grid-cols-1 gap-4 xl:grid-cols-2">
        <Box title="Servidor local" desc="Usa LlamaDesk como backend de IA para otros agentes y apps (OpenAI, Ollama y Anthropic en el mismo puerto, y MCP para las herramientas).">
          <div className="flex items-center gap-4">
            <button
              onClick={() => void toggle()}
              disabled={busy}
              className={cn(
                "flex h-16 w-16 items-center justify-center rounded-full border-2 transition-colors disabled:opacity-50",
                status?.running ? "border-ok bg-ok/15 text-ok" : "border-border bg-panel text-muted hover:border-accent hover:text-accent",
              )}
              title={status?.running ? "Detener servidor" : "Iniciar servidor"}
            >
              {busy ? <Loader2 className="h-7 w-7 animate-spin" /> : <Power className="h-7 w-7" />}
            </button>
            <div className="min-w-0 flex-1 text-sm">
              <div className="font-semibold">{status?.running ? "Servidor en marcha" : "Servidor detenido"}</div>
              {status?.running ? (
                <>
                  <div className="flex items-center gap-1 font-mono text-xs">
                    {status.url} <CopyBtn text={status.url ?? ""} />
                  </div>
                  {status.lanUrl && (
                    <div className="flex items-center gap-1 font-mono text-xs">
                      <Network className="h-3 w-3" /> {status.lanUrl} <CopyBtn text={status.lanUrl} />
                    </div>
                  )}
                  <div className="text-xs text-muted">
                    {status.active} peticiones activas · modelos cargados: {status.loaded.join(", ") || "ninguno"}
                  </div>
                </>
              ) : (
                <div className="text-xs text-muted">{portUser ? `El puerto ${cfg.port} lo está usando «${portUser}». Ciérralo o elige otro puerto.` : `Puerto ${cfg.port} libre.`}</div>
              )}
            </div>
          </div>
          {err && <p className="mt-2 text-xs text-danger">{err}</p>}

          <div className="mt-4 grid grid-cols-2 gap-3">
            <Field label="Escuchar en">
              <select value={cfg.host} disabled={status?.running} onChange={(e) => save({ host: e.target.value })} className={inputCls}>
                <option value="127.0.0.1">Solo este PC (127.0.0.1)</option>
                <option value="0.0.0.0">Red local (0.0.0.0)</option>
              </select>
            </Field>
            <Field label="Puerto" hint="11434 = como Ollama">
              <input type="number" disabled={status?.running} value={cfg.port} onChange={(e) => save({ port: Number(e.target.value) || 11434 })} className={inputCls} />
            </Field>
          </div>
          {lan && (
            <p className="mt-2 flex items-start gap-2 rounded-md border border-warn/40 bg-warn/10 p-2 text-xs text-warn">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
              Abierto a la red local: cualquier equipo de tu red podrá conectarse ({status?.localIp ?? "tu IP"}:{cfg.port}) sin clave.
            </p>
          )}
          <div className="mt-3 space-y-1 text-sm">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={cfg.serverTools} onChange={(e) => save({ serverTools: e.target.checked })} className="accent-[var(--color-accent)]" />
              Herramientas de LlamaDesk en el servidor (internet, imágenes) si la petición no trae las suyas
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={cfg.autoStart} onChange={(e) => save({ autoStart: e.target.checked })} className="accent-[var(--color-accent)]" />
              Iniciar el servidor al abrir LlamaDesk
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={cfg.startWithWindows} onChange={(e) => save({ startWithWindows: e.target.checked })} className="accent-[var(--color-accent)]" />
              Arrancar con Windows (en la bandeja, con el servidor y el modelo predeterminado)
            </label>
          </div>
        </Box>

        <Box title="Modelos" desc="El campo «model» de cada petición elige el modelo; si no está cargado, se carga bajo demanda.">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Modelo predeterminado">
              <select value={cfg.defaultModel ?? ""} onChange={(e) => save({ defaultModel: e.target.value || null })} className={inputCls}>
                <option value="">(el cargado en el chat)</option>
                {models.filter((m) => !m.aliasOf).map((m) => (
                  <option key={m.path} value={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Modelos a la vez" hint="según tu VRAM/RAM">
              <input type="number" min={1} max={4} value={cfg.maxModels} onChange={(e) => save({ maxModels: Number(e.target.value) || 1 })} className={inputCls} />
            </Field>
            <Field label="Mantener en memoria (min)" hint="modelos extra">
              <input type="number" min={1} value={cfg.keepAliveMin} onChange={(e) => save({ keepAliveMin: Number(e.target.value) || 5 })} className={inputCls} />
            </Field>
            <Field label="Slots paralelos (-np)" hint="el contexto se reparte entre ellos">
              <input type="number" min={1} max={8} value={cfg.parallel} onChange={(e) => save({ parallel: Number(e.target.value) || 2 })} className={inputCls} />
            </Field>
            <Field label="Peticiones simultáneas">
              <input type="number" min={1} value={cfg.maxConcurrent} onChange={(e) => save({ maxConcurrent: Number(e.target.value) || 4 })} className={inputCls} />
            </Field>
            <Field label="Por cliente">
              <input type="number" min={1} value={cfg.perClient} onChange={(e) => save({ perClient: Number(e.target.value) || 2 })} className={inputCls} />
            </Field>
          </div>
          <div className="mt-3">
            <div className="mb-1 text-xs text-muted">Alias (p. ej. «coder» → Qwen-Coder-Q4_K_M)</div>
            {Object.entries(cfg.aliases).map(([a, t]) => (
              <div key={a} className="flex items-center gap-2 text-sm">
                <Chip tone="accent">{a}</Chip> → <span className="flex-1 truncate text-xs">{t}</span>
                <Button
                  size="icon"
                  variant="ghost"
                  className="h-6 w-6"
                  onClick={() => {
                    const n = { ...cfg.aliases };
                    delete n[a];
                    save({ aliases: n });
                  }}
                >
                  <Trash2 className="h-3 w-3" />
                </Button>
              </div>
            ))}
            <div className="mt-1 flex gap-2">
              <input placeholder="alias" value={alias.name} onChange={(e) => setAlias({ ...alias, name: e.target.value })} className={cn(inputCls, "w-28")} />
              <select value={alias.target} onChange={(e) => setAlias({ ...alias, target: e.target.value })} className={inputCls}>
                <option value="">Modelo…</option>
                {models.filter((m) => !m.aliasOf).map((m) => (
                  <option key={m.path} value={m.id}>
                    {m.id}
                  </option>
                ))}
              </select>
              <Button
                size="sm"
                variant="outline"
                disabled={!alias.name.trim() || !alias.target}
                onClick={() => {
                  save({ aliases: { ...cfg.aliases, [alias.name.trim()]: alias.target } });
                  setAlias({ name: "", target: "" });
                }}
              >
                <Plus className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>
        </Box>

        <Box title="Acceso desde fuera de tu red" desc="Usa tu servidor desde cualquier sitio por HTTPS con Tailscale, sin abrir puertos del router. Tus dispositivos entran sin clave; desde internet la clave API es obligatoria.">
          {status?.tunnelUrl ? (
            <div className="space-y-2 text-sm">
              <div className="flex items-center gap-2">
                <Chip tone={status.tunnelPublic ? "warn" : "ok"}>
                  <Globe className="h-3 w-3" /> {status.tunnelPublic ? "Público en internet" : "Solo mis dispositivos"}
                </Chip>
                <Button size="sm" variant="outline" className="ml-auto" onClick={() => void api.tunnelStop().then(setStatus)}>
                  Dejar de publicar
                </Button>
              </div>
              <div className="flex items-center gap-1 break-all font-mono text-xs">
                {status.tunnelUrl} <CopyBtn text={status.tunnelUrl} />
              </div>
            </div>
          ) : !status?.tailscale ? (
            <p className="text-sm text-muted">
              Necesitas{" "}
              <button className="text-accent underline" onClick={() => void openUrl("https://tailscale.com/download")}>
                Tailscale
              </button>{" "}
              (gratis para uso personal) instalado y con la sesión iniciada.
            </p>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-2">
                <Button variant="outline" disabled={!status.running || tunnelBusy} onClick={() => void publish(false)}>
                  {tunnelBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldAlert className="h-4 w-4" />} Solo mis dispositivos
                </Button>
                <Button variant="outline" disabled={!status.running || !activeKeys.length || tunnelBusy} onClick={() => void publish(true)}>
                  <Globe className="h-4 w-4" /> Público en internet
                </Button>
              </div>
              <p className="mt-2 text-xs text-muted">
                {!status.running
                  ? "Inicia primero el servidor."
                  : `«Solo mis dispositivos» es lo recomendado: funciona sin clave en los equipos con tu cuenta de Tailscale. Usa «Público» si el agente está en un servicio externo${activeKeys.length ? "" : "; antes, crea una clave API en Seguridad"}.`}
              </p>
            </>
          )}
          {tunnelErr && <p className="selectable mt-2 break-words text-xs text-danger">{tunnelErr}</p>}
        </Box>

        <Box title="Seguridad" desc="La clave API solo se pide a lo que llega desde internet: en este PC, la red local y Tailscale no hace falta. Se envía como Authorization: Bearer … o x-api-key. Solo se guarda su huella; la clave se muestra una vez.">
          <label className="mb-2 flex items-center gap-2 text-sm">
            <input type="checkbox" checked={cfg.requireKey} onChange={(e) => save({ requireKey: e.target.checked })} className="accent-[var(--color-accent)]" />
            Exigir la clave también en este PC, la red local y Tailscale
          </label>
          {newKey && (
            <div className="mb-2 rounded-md border border-ok/40 bg-ok/10 p-2 text-xs">
              Copia la clave ahora, no se volverá a mostrar:
              <div className="mt-1 flex items-center gap-1 font-mono">
                {newKey} <CopyBtn text={newKey} />
              </div>
            </div>
          )}
          {keys.map((k) => (
            <div key={k.id} className={cn("flex items-center gap-2 border-b border-border py-1 text-xs last:border-0", k.revoked && "opacity-40")}>
              <KeyRound className="h-3.5 w-3.5" />
              <span className="font-medium">{k.name}</span>
              <span className="font-mono text-muted">{k.prefix}…</span>
              <span className="text-muted">{k.ratePerMin ? `${k.ratePerMin}/min` : "sin límite"}</span>
              <span className="ml-auto">{k.revoked ? "revocada" : ""}</span>
              {!k.revoked && (
                <Button size="sm" variant="ghost" className="h-6 px-2 text-xs" onClick={() => void api.apiKeyRevoke(k.id).then(refreshKeys)}>
                  Revocar
                </Button>
              )}
            </div>
          ))}
          <Button
            size="sm"
            variant="outline"
            className="mt-2"
            onClick={async () => {
              const name = await askText("Nombre de la clave (p. ej. «n8n» o «portátil»):", { ok: "Siguiente" });
              if (!name?.trim()) return;
              const limit = await askText("Límite de peticiones por minuto (0 = sin límite):", { value: "0", ok: "Crear clave" });
              if (limit === null) return;
              const rate = Math.max(0, Math.floor(Number(limit)) || 0);
              setNewKey(await api.apiKeyCreate(name, rate));
              refreshKeys();
            }}
          >
            <Plus className="h-3.5 w-3.5" /> Crear clave
          </Button>
          <div className="mt-3">
            <Field label="CORS: orígenes permitidos (separados por comas; * = todos)">
              <input value={cfg.corsOrigins.join(", ")} onChange={(e) => save({ corsOrigins: e.target.value.split(",").map((x) => x.trim()).filter(Boolean) })} className={inputCls} />
            </Field>
          </div>
        </Box>

        <Box title="Conectar un agente" desc="Configuración lista para copiar con la URL y la clave actuales.">
          <div className="mb-2 flex flex-wrap gap-1">
            {SNIPPETS.map((s) => (
              <button key={s.id} onClick={() => setSnippet(s.id)} className={cn("rounded border px-2 py-0.5 text-xs", snippet === s.id ? "border-accent text-accent" : "border-border text-muted hover:text-fg")}>
                {s.label}
              </button>
            ))}
          </div>
          {(() => {
            const text = SNIPPETS.find((s) => s.id === snippet)!.make(url, keyText, model);
            return (
              <div className="relative">
                <pre className="selectable max-h-60 overflow-auto rounded-md border border-border bg-[#0d1117] p-3 font-mono text-[12px] text-[#e6edf3]">{text}</pre>
                <div className="absolute right-1 top-1">
                  <CopyBtn text={text} />
                </div>
              </div>
            );
          })()}
          <p className="mt-2 text-[11px] text-muted">
            Endpoints: /v1/chat/completions · /v1/completions · /v1/embeddings · /v1/models · /api/chat · /api/generate · /api/tags · /api/ps · /v1/messages · /mcp
          </p>
        </Box>

        <Box title="Peticiones" desc="Últimos 30 minutos y registro en vivo." className="xl:col-span-2">
          <Sparkline data={perMinute} height={40} color="#22c55e" />
          <div className="mt-2 max-h-72 overflow-y-auto">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-panel-2 text-left text-muted">
                <tr>
                  <th className="py-1 font-normal">Hora</th>
                  <th className="font-normal">Cliente</th>
                  <th className="font-normal">Endpoint</th>
                  <th className="font-normal">Modelo</th>
                  <th className="text-right font-normal">Entrada</th>
                  <th className="text-right font-normal">Salida</th>
                  <th className="text-right font-normal">tok/s</th>
                  <th className="text-right font-normal">Latencia</th>
                  <th className="text-right font-normal">Estado</th>
                </tr>
              </thead>
              <tbody className="font-mono">
                {[...logs].reverse().map((l, i) => (
                  <tr key={i} className="border-t border-border">
                    <td className="py-0.5">{new Date(l.ts).toLocaleTimeString("es")}</td>
                    <td>
                      {l.client}
                      {l.keyName ? ` · ${l.keyName}` : ""}
                    </td>
                    <td>{l.endpoint}</td>
                    <td className="max-w-[180px] truncate">{l.model}</td>
                    <td className="text-right">{l.tokensIn || ""}</td>
                    <td className="text-right">{l.tokensOut || ""}</td>
                    <td className="text-right">{l.tps ? l.tps.toFixed(1) : ""}</td>
                    <td className="text-right">{(l.latencyMs / 1000).toFixed(1)} s</td>
                    <td className={cn("text-right", l.status >= 400 ? "text-danger" : "text-ok")}>{l.status}</td>
                  </tr>
                ))}
                {!logs.length && (
                  <tr>
                    <td colSpan={9} className="py-6 text-center text-muted">
                      Sin peticiones todavía.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Box>
      </div>
    </div>
  );
}
