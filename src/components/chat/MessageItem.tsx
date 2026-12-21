import { memo, useState } from "react";
import { Brain, Check, ChevronRight, Copy, FileText, Globe, Image as ImageIcon, Pencil, Play, RotateCcw, TriangleAlert, Wrench } from "lucide-react";
import type { Message, ToolTraceItem } from "@/lib/api";
import { convertFileSrc } from "@tauri-apps/api/core";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { Markdown } from "./Markdown";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/** Separa `<think>…</think>` del contenido (si el motor no lo envía como reasoning_content). */
export function splitThink(content: string, reasoning: string | null): { think: string; answer: string; thinking: boolean } {
  let think = reasoning ?? "";
  let answer = content;
  const open = answer.indexOf("<think>");
  if (open >= 0) {
    const close = answer.indexOf("</think>", open);
    if (close >= 0) {
      think += answer.slice(open + 7, close);
      answer = answer.slice(0, open) + answer.slice(close + 8);
    } else {
      think += answer.slice(open + 7);
      answer = answer.slice(0, open);
      return { think: think.trim(), answer: answer.trim(), thinking: true };
    }
  }
  return { think: think.trim(), answer: answer.trim(), thinking: false };
}

function ThinkBlock({ text, active }: { text: string; active: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="mb-2 rounded-md border border-border bg-panel-2/60">
      <button className="flex w-full items-center gap-2 px-3 py-1.5 text-xs text-muted hover:text-fg" onClick={() => setOpen(!open)}>
        <ChevronRight className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-90")} />
        <Brain className="h-3.5 w-3.5" />
        {active ? "Pensando…" : "Pensamiento"}
        <span className="ml-auto font-mono">{text.length.toLocaleString("es")} car.</span>
      </button>
      {open && <div className="selectable max-h-80 overflow-y-auto whitespace-pre-wrap border-t border-border px-3 py-2 text-xs text-muted">{text}</div>}
    </div>
  );
}

const TOOL_LABEL: Record<string, string> = {
  buscar_web: "Buscó en internet",
  leer_pagina: "Leyó una página",
  fecha_hora: "Consultó la fecha",
  crear_imagen: "Generó una imagen",
  crear_diseno: "Creó un diseño",
};

function ToolTrace({ tools }: { tools: ToolTraceItem[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <div className="mb-2 space-y-1">
      {tools.map((t) => {
        let args = "";
        try {
          const a = JSON.parse(t.arguments || "{}");
          args = a.consulta ?? a.url ?? a.prompt ?? a.nombre ?? "";
        } catch {
          args = t.arguments;
        }
        const pending = t.ok === undefined;
        return (
          <div key={t.id} className="rounded-md border border-border bg-panel-2/60 text-xs">
            <button className="flex w-full items-center gap-2 px-3 py-1.5 text-left text-muted hover:text-fg" onClick={() => setOpen(open === t.id ? null : t.id)}>
              {t.name === "buscar_web" || t.name === "leer_pagina" ? (
                <Globe className="h-3.5 w-3.5" />
              ) : t.name.startsWith("crear_") ? (
                <ImageIcon className="h-3.5 w-3.5" />
              ) : (
                <Wrench className="h-3.5 w-3.5" />
              )}
              <span className={cn("shrink-0 whitespace-nowrap", pending && "animate-pulse")}>
                {pending ? (t.name === "crear_imagen" ? "Generando la imagen…" : "Usando herramienta…") : t.ok ? (TOOL_LABEL[t.name] ?? t.name) : "No se completó"}
              </span>
              <span className="truncate font-mono text-fg/80">{args}</span>
              {t.ok === false && <TriangleAlert className="ml-auto h-3.5 w-3.5 text-warn" />}
            </button>
            {open === t.id && t.preview && <div className="selectable max-h-60 overflow-y-auto whitespace-pre-wrap border-t border-border px-3 py-2 text-muted">{t.preview}</div>}
            {t.image && (
              <div className="border-t border-border p-2">
                <img
                  src={convertFileSrc(t.image)}
                  className="max-h-[480px] cursor-pointer rounded-md border border-border"
                  title={`${t.image}\nClic para abrir la carpeta`}
                  onClick={() => void revealItemInDir(t.image!)}
                />
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

interface Props {
  message: Message;
  live?: { content: string; reasoning: string; tools: ToolTraceItem[] } | null;
  isLast: boolean;
  busy: boolean;
  trimmed: boolean;
  onRegenerate: () => void;
  onContinue: () => void;
  onEdit: (id: string, text: string) => void;
}

function MessageItemImpl({ message, live, isLast, busy, trimmed, onRegenerate, onContinue, onEdit }: Props) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";
  const content = live ? live.content : message.content;
  const reasoning = live ? live.reasoning : message.reasoning;
  const tools = live ? live.tools : (message.meta?.tools ?? []);
  const { think, answer, thinking } = splitThink(content, reasoning);
  const stats = message.meta?.stats;

  const copy = () => {
    void navigator.clipboard.writeText(isUser ? message.content : answer);
    setCopied(true);
    setTimeout(() => setCopied(false), 1200);
  };

  if (isUser) {
    return (
      <div className={cn("group flex flex-col items-end", trimmed && "opacity-40")}>
        {editing ? (
          <div className="w-full max-w-[85%]">
            <textarea
              autoFocus
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              className="min-h-24 w-full rounded-lg border border-accent bg-panel-2 p-3 text-sm outline-none"
            />
            <div className="mt-1 flex justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={() => setEditing(false)}>
                Cancelar
              </Button>
              <Button
                size="sm"
                onClick={() => {
                  setEditing(false);
                  onEdit(message.id, draft);
                }}
              >
                Enviar
              </Button>
            </div>
          </div>
        ) : (
          <div className="max-w-[85%] rounded-2xl rounded-br-sm bg-accent/15 px-4 py-2.5">
            {message.meta?.images?.length ? (
              <div className="mb-2 flex flex-wrap gap-2">
                {message.meta.images.map((src, i) => (
                  <img key={i} src={src} className="max-h-40 rounded-md border border-border" />
                ))}
              </div>
            ) : null}
            {message.meta?.files?.length ? (
              <div className="mb-2 flex flex-wrap gap-1">
                {message.meta.files.map((f) => (
                  <span key={f.name} className="flex items-center gap-1 rounded bg-panel-2 px-2 py-0.5 text-xs text-muted">
                    <FileText className="h-3 w-3" />
                    {f.name}
                  </span>
                ))}
              </div>
            ) : null}
            <div className="selectable whitespace-pre-wrap text-[14px]">{message.content}</div>
          </div>
        )}
        {!editing && (
          <div className="mt-1 flex gap-1 opacity-0 transition-opacity group-hover:opacity-100">
            <Button size="icon" variant="ghost" title="Copiar" onClick={copy}>
              {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
            </Button>
            <Button size="icon" variant="ghost" title="Editar y reenviar" disabled={busy} onClick={() => setEditing(true)}>
              <Pencil className="h-3.5 w-3.5" />
            </Button>
          </div>
        )}
      </div>
    );
  }

  const streaming = !!live;
  return (
    <div className={cn("group", trimmed && "opacity-40")}>
      {tools.length > 0 && <ToolTrace tools={tools} />}
      {think && <ThinkBlock text={think} active={streaming && thinking} />}
      {answer ? (
        <Markdown text={answer} />
      ) : streaming && !think && !tools.length ? (
        <div className="flex gap-1 py-2">
          {[0, 1, 2].map((i) => (
            <span key={i} className="h-1.5 w-1.5 animate-pulse rounded-full bg-muted" style={{ animationDelay: `${i * 150}ms` }} />
          ))}
        </div>
      ) : null}
      {message.meta?.error && (
        <div className="mt-2 flex items-start gap-2 rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger">
          <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          {message.meta.error}
        </div>
      )}
      {!streaming && (
        <div className="mt-1 flex items-center gap-1">
          <Button size="icon" variant="ghost" title="Copiar" onClick={copy}>
            {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
          </Button>
          {isLast && (
            <>
              <Button size="icon" variant="ghost" title="Regenerar" disabled={busy} onClick={onRegenerate}>
                <RotateCcw className="h-3.5 w-3.5" />
              </Button>
              <Button size="icon" variant="ghost" title="Continuar" disabled={busy} onClick={onContinue}>
                <Play className="h-3.5 w-3.5" />
              </Button>
            </>
          )}
          {stats && (
            <span className="ml-2 font-mono text-[11px] text-muted">
              {stats.completionTokens ?? "?"} tok
              {stats.tokensPerSecond ? ` · ${stats.tokensPerSecond.toFixed(1)} tok/s` : ""}
              {stats.totalMs ? ` · ${(stats.totalMs / 1000).toFixed(1)} s` : ""}
              {stats.ttftMs ? ` · 1.er token ${(stats.ttftMs / 1000).toFixed(2)} s` : ""}
              {stats.finishReason === "length" ? " · cortado por límite" : ""}
              {stats.finishReason === "cancelled" ? " · detenido" : ""}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

export const MessageItem = memo(MessageItemImpl);
