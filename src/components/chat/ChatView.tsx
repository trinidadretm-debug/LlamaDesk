import { useCallback, useEffect, useMemo, useRef, useState, type ClipboardEvent, type DragEvent } from "react";
import {
  Download,
  FileJson,
  FileText,
  ImagePlus,
  MessageSquarePlus,
  Paperclip,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Scissors,
  Search,
  Send,
  Settings2,
  Square,
  Trash2,
  TriangleAlert,
  X,
} from "lucide-react";
import { useUi } from "@/stores/ui";
import { useEngine } from "@/stores/engine";
import { useChat, type Attachment } from "@/stores/chat";
import { estimateTokens, type Conversation, type Message } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { ask } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { MessageItem, splitThink } from "./MessageItem";
import { useVirtualizer } from "@tanstack/react-virtual";

const TEXT_EXT = /\.(txt|md|markdown|json|jsonl|csv|tsv|xml|html?|css|js|jsx|ts|tsx|py|rs|go|java|kt|c|cc|cpp|h|hpp|cs|php|rb|sh|ps1|bat|sql|ya?ml|toml|ini|cfg|log|env|lua|swift|dart|vue|svelte)$/i;
const MAX_FILE = 2 * 1024 * 1024;

function download(name: string, text: string, type: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function exportConversation(conv: Conversation, messages: Message[], format: "md" | "json") {
  const safe = conv.title.replace(/[\\/:*?"<>|]/g, "_").slice(0, 60) || "chat";
  if (format === "json") {
    download(`${safe}.json`, JSON.stringify({ conversation: conv, messages }, null, 2), "application/json");
    return;
  }
  let md = `# ${conv.title}\n\n`;
  if (conv.systemPrompt) md += `> **Sistema:** ${conv.systemPrompt}\n\n`;
  for (const m of messages) {
    const body = m.role === "assistant" ? splitThink(m.content, m.reasoning).answer : m.content;
    md += `## ${m.role === "user" ? "Usuario" : "Asistente"}\n\n${body}\n\n`;
  }
  download(`${safe}.md`, md, "text/markdown");
}

function ConversationList() {
  const { conversations, currentId, select, newChat, rename, togglePin, remove } = useChat();
  const [q, setQ] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const list = useMemo(() => conversations.filter((c) => c.title.toLowerCase().includes(q.toLowerCase())), [conversations, q]);

  return (
    <div className="flex w-60 shrink-0 flex-col border-r border-border bg-panel">
      <div className="p-2">
        <Button size="sm" className="w-full" onClick={newChat}>
          <Plus className="h-4 w-4" /> Nuevo chat
        </Button>
      </div>
      <div className="relative px-2 pb-2">
        <Search className="absolute left-4 top-2 h-4 w-4 text-muted" />
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Buscar conversaciones"
          className="h-8 w-full rounded-md border border-border bg-panel-2 pl-8 pr-2 text-sm outline-none focus:border-accent"
        />
      </div>
      <div className="flex-1 overflow-y-auto px-1 pb-2">
        {list.length === 0 && <p className="p-4 text-center text-xs text-muted">{q ? "Sin resultados." : "Aún no hay conversaciones."}</p>}
        {list.map((c) => (
          <div
            key={c.id}
            onClick={() => editing !== c.id && void select(c.id)}
            className={cn(
              "group flex cursor-pointer items-center gap-1 rounded-md px-2 py-1.5 text-sm",
              c.id === currentId ? "bg-accent/15 text-fg" : "text-muted hover:bg-panel-2 hover:text-fg",
            )}
          >
            {c.pinned && <Pin className="h-3 w-3 shrink-0 text-accent" />}
            {editing === c.id ? (
              <input
                autoFocus
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                onBlur={() => {
                  if (title.trim()) void rename(c.id, title.trim());
                  setEditing(null);
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                  if (e.key === "Escape") setEditing(null);
                }}
                className="min-w-0 flex-1 rounded border border-accent bg-panel-2 px-1 text-sm outline-none"
              />
            ) : (
              <span className="min-w-0 flex-1 truncate">{c.title}</span>
            )}
            <div className="hidden shrink-0 gap-0.5 group-hover:flex" onClick={(e) => e.stopPropagation()}>
              <button title="Renombrar" className="p-0.5 hover:text-fg" onClick={() => (setEditing(c.id), setTitle(c.title))}>
                <Pencil className="h-3 w-3" />
              </button>
              <button title={c.pinned ? "Desfijar" : "Fijar"} className="p-0.5 hover:text-fg" onClick={() => void togglePin(c.id)}>
                {c.pinned ? <PinOff className="h-3 w-3" /> : <Pin className="h-3 w-3" />}
              </button>
              <button
                title="Borrar"
                className="p-0.5 hover:text-danger"
                onClick={async () => {
                  if (await ask(`¿Borrar «${c.title}»? No se puede deshacer.`, { ok: "Borrar", danger: true })) void remove(c.id);
                }}
              >
                <Trash2 className="h-3 w-3" />
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function SystemPromptBar({ conv }: { conv: Conversation | undefined }) {
  const setSystemPrompt = useChat((s) => s.setSystemPrompt);
  const [open, setOpen] = useState(false);
  const [text, setText] = useState(conv?.systemPrompt ?? "");
  useEffect(() => setText(conv?.systemPrompt ?? ""), [conv?.id, conv?.systemPrompt]);
  const messages = useChat((s) => s.messages);

  return (
    <div className="border-b border-border bg-panel px-4 py-2">
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate text-sm font-medium">{conv?.title ?? "Nuevo chat"}</span>
        <Button size="sm" variant="ghost" onClick={() => setOpen(!open)} title="Prompt del sistema de esta conversación">
          <Settings2 className="h-3.5 w-3.5" /> Sistema{conv?.systemPrompt ? " ●" : ""}
        </Button>
        {conv && (
          <>
            <Button size="icon" variant="ghost" title="Exportar a Markdown" onClick={() => exportConversation(conv, messages, "md")}>
              <Download className="h-3.5 w-3.5" />
            </Button>
            <Button size="icon" variant="ghost" title="Exportar a JSON" onClick={() => exportConversation(conv, messages, "json")}>
              <FileJson className="h-3.5 w-3.5" />
            </Button>
          </>
        )}
      </div>
      {open && (
        <div className="mt-2">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Instrucciones para el modelo en esta conversación (p. ej. «Responde siempre en español y de forma breve»)"
            className="h-24 w-full resize-y rounded-md border border-border bg-panel-2 p-2 text-sm outline-none focus:border-accent"
          />
          <div className="mt-1 flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={() => setOpen(false)}>
              Cerrar
            </Button>
            <Button
              size="sm"
              onClick={() => {
                void setSystemPrompt(text);
                setOpen(false);
              }}
            >
              Guardar
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}

function readFile(file: File): Promise<Attachment | string> {
  return new Promise((resolve) => {
    const r = new FileReader();
    if (file.type.startsWith("image/")) {
      r.onload = () => resolve({ kind: "image", name: file.name, data: String(r.result) });
      r.readAsDataURL(file);
    } else if (TEXT_EXT.test(file.name) || file.type.startsWith("text/")) {
      if (file.size > MAX_FILE) return resolve(`«${file.name}» supera 2 MB.`);
      r.onload = () => resolve({ kind: "file", name: file.name, data: String(r.result) });
      r.readAsText(file);
    } else {
      resolve(`«${file.name}»: solo se admiten imágenes y archivos de texto o código.`);
    }
  });
}

function Composer() {
  const engine = useEngine((s) => s.state);
  const { send, stop, streamId } = useChat();
  const [text, setText] = useState("");
  const [atts, setAtts] = useState<Attachment[]>([]);
  const [warn, setWarn] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const imgRef = useRef<HTMLInputElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);
  const ready = engine?.status === "ready";
  const vision = !!engine?.vision;
  const busy = !!streamId;

  const add = async (files: FileList | File[]) => {
    const out: Attachment[] = [];
    for (const f of Array.from(files)) {
      const r = await readFile(f);
      if (typeof r === "string") setWarn(r);
      else if (r.kind === "image" && !vision) setWarn("El modelo cargado no tiene visión: carga uno con proyector (mmproj) para enviar imágenes.");
      else out.push(r);
    }
    setAtts((a) => [...a, ...out]);
  };

  const fileTokens = atts.filter((a) => a.kind === "file").reduce((n, a) => n + estimateTokens(a.data), 0);

  const submit = () => {
    if (!ready || busy || (!text.trim() && !atts.length)) return;
    void send(text, atts);
    setText("");
    setAtts([]);
    setWarn(null);
  };

  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 220)}px`;
  }, [text]);

  return (
    <div
      className="border-t border-border bg-panel p-3"
      onDragOver={(e: DragEvent) => {
        e.preventDefault();
        setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e: DragEvent) => {
        e.preventDefault();
        setDrag(false);
        void add(e.dataTransfer.files);
      }}
    >
      <div className="mx-auto max-w-3xl">
        {(atts.length > 0 || warn) && (
          <div className="mb-2 flex flex-wrap items-center gap-2">
            {atts.map((a, i) => (
              <span key={i} className="flex items-center gap-1.5 rounded-md border border-border bg-panel-2 px-2 py-1 text-xs">
                {a.kind === "image" ? <img src={a.data} className="h-6 w-6 rounded object-cover" /> : <FileText className="h-3.5 w-3.5" />}
                <span className="max-w-40 truncate">{a.name}</span>
                {a.kind === "file" && <span className="text-muted">~{estimateTokens(a.data).toLocaleString("es")} tok</span>}
                <button onClick={() => setAtts(atts.filter((_, j) => j !== i))} className="text-muted hover:text-fg">
                  <X className="h-3 w-3" />
                </button>
              </span>
            ))}
            {fileTokens > 0 && engine?.nCtx && fileTokens > engine.nCtx * 0.5 && (
              <span className="text-xs text-warn">Los archivos ocupan más de la mitad del contexto ({engine.nCtx.toLocaleString("es")} tok).</span>
            )}
            {warn && <span className="text-xs text-warn">{warn}</span>}
          </div>
        )}
        <div
          className={cn(
            "flex items-end gap-2 rounded-lg border bg-panel-2 p-2",
            drag ? "border-accent" : "border-border focus-within:border-accent",
          )}
        >
          <input ref={fileRef} type="file" multiple hidden onChange={(e) => e.target.files && void add(e.target.files)} />
          <input ref={imgRef} type="file" accept="image/*" multiple hidden onChange={(e) => e.target.files && void add(e.target.files)} />
          <Button variant="ghost" size="icon" title="Adjuntar archivo de texto o código" onClick={() => fileRef.current?.click()}>
            <Paperclip className="h-4 w-4" />
          </Button>
          <Button
            variant="ghost"
            size="icon"
            disabled={!vision}
            title={vision ? "Adjuntar imagen (también puedes arrastrarla o pegarla)" : "El modelo cargado no tiene visión (falta el proyector mmproj)"}
            onClick={() => imgRef.current?.click()}
          >
            <ImagePlus className="h-4 w-4" />
          </Button>
          <textarea
            ref={taRef}
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onPaste={(e: ClipboardEvent) => {
              const files = Array.from(e.clipboardData.files);
              if (files.length) {
                e.preventDefault();
                void add(files);
              }
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            placeholder={busy && !ready ? (engine?.notice ?? "Preparando el modelo…") : ready ? "Escribe un mensaje… (Mayús+Intro para salto de línea)" : "Carga un modelo para chatear"}
            className="max-h-56 min-h-8 flex-1 resize-none bg-transparent py-1.5 text-sm outline-none placeholder:text-muted"
          />
          {busy ? (
            <Button size="icon" variant="danger" title="Detener" onClick={() => void stop()}>
              <Square className="h-4 w-4" />
            </Button>
          ) : (
            <Button size="icon" disabled={!ready || (!text.trim() && !atts.length)} title="Enviar" onClick={submit}>
              <Send className="h-4 w-4" />
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}

function ContextWarning() {
  const nCtx = useEngine((s) => s.state?.nCtx ?? 0);
  const auto = useEngine((s) => s.settings?.autoContext ?? true);
  const { contextUsed, newChat, trimOld } = useChat();
  // En automático crece solo antes de la siguiente respuesta.
  if (auto || !nCtx || contextUsed < nCtx * 0.9) return null;
  return (
    <div className="mx-auto mb-2 flex max-w-3xl items-center gap-3 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs">
      <TriangleAlert className="h-4 w-4 shrink-0 text-warn" />
      <span className="flex-1">
        El contexto está al {Math.round((contextUsed / nCtx) * 100)} % ({contextUsed.toLocaleString("es")} de {nCtx.toLocaleString("es")} tokens).
      </span>
      <Button size="sm" variant="outline" onClick={trimOld}>
        <Scissors className="h-3.5 w-3.5" /> Recortar antiguos
      </Button>
      <Button size="sm" variant="outline" onClick={newChat}>
        <MessageSquarePlus className="h-3.5 w-3.5" /> Chat nuevo
      </Button>
    </div>
  );
}

export default function ChatView() {
  const conversationsOpen = useUi((s) => s.conversationsOpen);
  const engine = useEngine((s) => s.state);
  const { conversations, currentId, messages, live, streamId, error, trimBefore, regenerate, continueLast, editAndResend, loadConversations } = useChat();
  const conv = conversations.find((c) => c.id === currentId);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    void loadConversations();
  }, [loadConversations]);

  // Lista virtualizada: en conversaciones largas solo se pintan los mensajes visibles.
  const virt = useVirtualizer({
    count: messages.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 140,
    overscan: 6,
    getItemKey: (i) => messages[i]?.id ?? i,
  });

  // Auto-desplazamiento solo si el usuario está al final.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [messages.length, live, virt.getTotalSize()]);

  const busy = !!streamId;
  const onRegenerate = useCallback(() => void regenerate(), [regenerate]);
  const onContinue = useCallback(() => void continueLast(), [continueLast]);
  const onEdit = useCallback((id: string, t: string) => void editAndResend(id, t), [editAndResend]);

  return (
    <div className="flex h-full min-w-0">
      {conversationsOpen && <ConversationList />}
      <div className="flex min-w-0 flex-1 flex-col">
        <SystemPromptBar conv={conv} />
        <div
          ref={scrollRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
          className="flex-1 overflow-y-auto px-6 py-4"
        >
          {messages.length === 0 ? (
            <div className="flex h-full items-center justify-center">
              <div className="max-w-md text-center">
                <h2 className="mb-2 text-xl font-semibold">Bienvenido a LlamaDesk</h2>
                <p className="text-sm text-muted">
                  {engine?.status === "ready"
                    ? `Modelo listo: ${engine.alias}. Escribe tu primera pregunta; puede buscar en internet si lo necesita.`
                    : "Elige un modelo en la barra superior para empezar a chatear."}
                </p>
              </div>
            </div>
          ) : (
            <div className="relative mx-auto max-w-3xl" style={{ height: virt.getTotalSize() }}>
              {virt.getVirtualItems().map((it) => {
                const m = messages[it.index];
                return (
                  <div key={it.key} data-index={it.index} ref={virt.measureElement} className="absolute left-0 top-0 w-full pb-5" style={{ transform: `translateY(${it.start}px)` }}>
                    <MessageItem
                      message={m}
                      live={live?.messageId === m.id ? live : null}
                      isLast={it.index === messages.length - 1}
                      busy={busy}
                      trimmed={m.seq < trimBefore}
                      onRegenerate={onRegenerate}
                      onContinue={onContinue}
                      onEdit={onEdit}
                    />
                  </div>
                );
              })}
            </div>
          )}
          {messages.length > 0 && error && !live && <p className="text-center text-xs text-danger">{error}</p>}
        </div>
        <ContextWarning />
        <Composer />
      </div>
    </div>
  );
}
