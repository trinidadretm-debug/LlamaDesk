import { useEffect, useRef, useState } from "react";
import { create } from "zustand";
import { Button } from "./button";
import { inputCls } from "@/components/models/LoadDialog";

/**
 * Diálogos propios que esperan la respuesta. No usar window.confirm/prompt: tauri-plugin-dialog
 * los sustituye por versiones asíncronas y `if (confirm(...))` sería siempre verdadero.
 */
interface Request {
  message: string;
  ok: string;
  cancel?: string;
  danger?: boolean;
  input?: { value: string; password?: boolean };
  resolve: (v: string | null) => void;
}

const useDialog = create<{ queue: Request[] }>(() => ({ queue: [] }));

const push = (r: Omit<Request, "resolve">) => new Promise<string | null>((resolve) => useDialog.setState((s) => ({ queue: [...s.queue, { ...r, resolve }] })));

/** true solo si se pulsa el botón de aceptar. */
export const ask = async (message: string, opts: { ok?: string; cancel?: string; danger?: boolean } = {}) =>
  (await push({ message, ok: opts.ok ?? "Aceptar", cancel: opts.cancel, danger: opts.danger })) !== null;

/** Texto escrito, o null si se cancela. */
export const askText = (message: string, opts: { value?: string; password?: boolean; ok?: string } = {}) =>
  push({ message, ok: opts.ok ?? "Aceptar", input: { value: opts.value ?? "", password: opts.password } });

function Modal({ r }: { r: Request }) {
  const [text, setText] = useState(r.input?.value ?? "");
  const cancelRef = useRef<HTMLButtonElement>(null);
  const close = (v: string | null) => {
    useDialog.setState((s) => ({ queue: s.queue.filter((x) => x !== r) }));
    r.resolve(v);
  };
  // El foco empieza en Cancelar: pulsar Intro sin leer no borra nada.
  useEffect(() => {
    if (!r.input) cancelRef.current?.focus();
  }, [r]);

  return (
    <div role="dialog" aria-modal="true" className="fixed inset-0 z-[60] flex items-center justify-center bg-black/60 p-6" onKeyDown={(e) => e.key === "Escape" && close(null)}>
      <form
        className="w-[440px] rounded-lg border border-border bg-panel p-5"
        onSubmit={(e) => {
          e.preventDefault();
          close(text);
        }}
      >
        <p className="whitespace-pre-line text-sm">{r.message}</p>
        {r.input && <input autoFocus type={r.input.password ? "password" : "text"} value={text} onChange={(e) => setText(e.target.value)} className={`${inputCls} mt-3`} />}
        <div className="mt-4 flex justify-end gap-2">
          <Button ref={cancelRef} type="button" variant="ghost" onClick={() => close(null)}>
            {r.cancel ?? "Cancelar"}
          </Button>
          <Button type="submit" variant={r.danger ? "danger" : "default"}>
            {r.ok}
          </Button>
        </div>
      </form>
    </div>
  );
}

let nextKey = 0;
const keys = new WeakMap<Request, number>();
const keyOf = (r: Request) => keys.get(r) ?? (keys.set(r, ++nextKey), nextKey);

export function DialogHost() {
  const r = useDialog((s) => s.queue[0]);
  return r ? <Modal key={keyOf(r)} r={r} /> : null;
}
