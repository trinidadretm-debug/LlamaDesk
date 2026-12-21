import { create } from "zustand";
import { api, uid, type Conversation, type Message, type ToolTraceItem } from "@/lib/api";
import { useEngine } from "./engine";

export interface Attachment {
  kind: "image" | "file";
  name: string;
  /** data URL (imagen) o texto (archivo) */
  data: string;
}

interface Live {
  messageId: string;
  content: string;
  reasoning: string;
  tools: ToolTraceItem[];
}

interface ChatStore {
  conversations: Conversation[];
  currentId: string | null;
  messages: Message[];
  live: Live | null;
  streamId: string | null;
  error: string | null;
  /** Tokens del último intercambio (prompt + respuesta), para el uso de contexto. */
  contextUsed: number;
  /** Mensajes con seq < trimBefore no se envían al modelo. */
  trimBefore: number;
  loadConversations: () => Promise<void>;
  select: (id: string | null) => Promise<void>;
  newChat: () => void;
  rename: (id: string, title: string) => Promise<void>;
  togglePin: (id: string) => Promise<void>;
  remove: (id: string) => Promise<void>;
  setSystemPrompt: (prompt: string) => Promise<void>;
  send: (text: string, attachments: Attachment[]) => Promise<void>;
  stop: () => Promise<void>;
  regenerate: () => Promise<void>;
  editAndResend: (messageId: string, text: string) => Promise<void>;
  continueLast: () => Promise<void>;
  trimOld: () => void;
}

const SAVE_EVERY_MS = 1500;

function buildUserContent(m: Message): unknown {
  const files = m.meta?.fileTexts ?? [];
  let text = m.content;
  (m.meta?.files ?? []).forEach((f, i) => {
    text += `\n\n<archivo nombre="${f.name}">\n${files[i] ?? ""}\n</archivo>`;
  });
  const images = m.meta?.images ?? [];
  if (!images.length) return text;
  return [{ type: "text", text }, ...images.map((url) => ({ type: "image_url", image_url: { url } }))];
}

/** Quita bloques <think> del contenido al reenviarlo como historial. */
const stripThink = (s: string) => s.replace(/<think>[\s\S]*?<\/think>/g, "").trim();

export const useChat = create<ChatStore>((set, get) => {
  async function persist(m: Message) {
    try {
      await api.msgUpsert(m);
    } catch (e) {
      console.error("No se pudo guardar el mensaje", e);
    }
  }

  async function ensureConversation(firstText: string): Promise<string> {
    const cur = get().currentId;
    if (cur) return cur;
    const now = Date.now();
    const conv: Conversation = {
      id: uid(),
      title: firstText.trim().replace(/\s+/g, " ").slice(0, 48) || "Nuevo chat",
      systemPrompt: null,
      pinned: false,
      model: useEngine.getState().state?.alias ?? null,
      createdAt: now,
      updatedAt: now,
    };
    await api.convCreate(conv);
    set((s) => ({ conversations: [conv, ...s.conversations], currentId: conv.id, messages: [], trimBefore: 0 }));
    return conv.id;
  }

  /** Lanza la generación de la respuesta para el historial actual. */
  async function generate(assistant: Message) {
    const { messages, conversations, currentId, trimBefore } = get();
    const conv = conversations.find((c) => c.id === currentId);
    const settings = useEngine.getState().settings;
    const history = messages
      .filter((m) => m.id !== assistant.id && m.seq >= trimBefore)
      .map((m) => ({ role: m.role, content: m.role === "user" ? buildUserContent(m) : stripThink(m.content) }));
    // "Continuar": el mensaje parcial del asistente va al final como prefijo.
    if (assistant.content) history.push({ role: "assistant", content: assistant.content });
    if (conv?.systemPrompt?.trim()) history.unshift({ role: "system", content: conv.systemPrompt.trim() });

    const streamId = uid();
    const live: Live = { messageId: assistant.id, content: assistant.content, reasoning: assistant.reasoning ?? "", tools: [...(assistant.meta?.tools ?? [])] };
    set({ live: { ...live }, streamId, error: null });

    // Repintado como mucho una vez por frame; guardado parcial periódico.
    let dirty = false;
    let raf = 0;
    let lastSave = Date.now();
    const paint = () => {
      raf = 0;
      if (dirty) {
        dirty = false;
        set({ live: { ...live, tools: [...live.tools] } });
      }
    };
    const snapshot = (extra?: Partial<Message>): Message => ({
      ...assistant,
      content: live.content,
      reasoning: live.reasoning || null,
      meta: { ...assistant.meta, tools: live.tools.length ? live.tools : undefined, model: useEngine.getState().state?.alias ?? undefined },
      ...extra,
    });

    let final: Message | null = null;
    try {
      await api.chatStream(
        streamId,
        { messages: history, sampling: settings?.sampling ?? {}, useTools: settings?.tools.enabled ?? true },
        (ev) => {
          switch (ev.type) {
            case "delta":
              live.content += ev.content;
              live.reasoning += ev.reasoning;
              break;
            case "toolCall":
              live.tools.push({ id: ev.id, name: ev.name, arguments: ev.arguments });
              break;
            case "toolResult": {
              const t = live.tools.find((x) => x.id === ev.id);
              if (t) Object.assign(t, { ok: ev.ok, preview: ev.preview, image: ev.image });
              break;
            }
            case "done": {
              const t = ev.timings ?? {};
              final = snapshot({
                meta: {
                  ...snapshot().meta,
                  stats: {
                    completionTokens: ev.completionTokens ?? t.predicted_n,
                    promptTokens: ev.promptTokens ?? t.prompt_n,
                    tokensPerSecond: t.predicted_per_second,
                    promptPerSecond: t.prompt_per_second,
                    ttftMs: ev.ttftMs ?? undefined,
                    totalMs: ev.totalMs,
                    finishReason: ev.finishReason,
                  },
                },
              });
              const used = (ev.promptTokens ?? t.prompt_n ?? 0) + (ev.completionTokens ?? t.predicted_n ?? 0);
              if (used) set({ contextUsed: used });
              break;
            }
            case "error":
              final = snapshot({ meta: { ...snapshot().meta, error: ev.message } });
              set({ error: ev.message });
              break;
          }
          dirty = true;
          if (!raf) raf = requestAnimationFrame(paint);
          if (Date.now() - lastSave > SAVE_EVERY_MS) {
            lastSave = Date.now();
            void persist(snapshot());
          }
        },
      );
    } catch (e) {
      final = snapshot({ meta: { ...snapshot().meta, error: String(e) } });
      set({ error: String(e) });
    }
    if (raf) cancelAnimationFrame(raf);
    const done = final ?? snapshot();
    await persist(done);
    set((s) => ({
      messages: s.messages.map((m) => (m.id === done.id ? done : m)),
      live: null,
      streamId: null,
    }));
  }

  function newAssistant(conversationId: string, seq: number): Message {
    return { id: uid(), conversationId, seq, role: "assistant", content: "", reasoning: null, meta: null, createdAt: Date.now() };
  }

  return {
    conversations: [],
    currentId: null,
    messages: [],
    live: null,
    streamId: null,
    error: null,
    contextUsed: 0,
    trimBefore: 0,

    loadConversations: async () => set({ conversations: await api.convList() }),

    select: async (id) => {
      if (get().streamId) await get().stop();
      if (!id) return set({ currentId: null, messages: [], contextUsed: 0, trimBefore: 0, error: null });
      const messages = await api.msgList(id);
      const last = [...messages].reverse().find((m) => m.meta?.stats);
      const st = last?.meta?.stats;
      set({ currentId: id, messages, error: null, trimBefore: 0, contextUsed: st ? (st.promptTokens ?? 0) + (st.completionTokens ?? 0) : 0 });
    },

    newChat: () => void get().select(null),

    rename: async (id, title) => {
      await api.convUpdate(id, { title });
      set((s) => ({ conversations: s.conversations.map((c) => (c.id === id ? { ...c, title } : c)) }));
    },

    togglePin: async (id) => {
      const c = get().conversations.find((x) => x.id === id);
      if (!c) return;
      await api.convUpdate(id, { pinned: !c.pinned });
      await get().loadConversations();
    },

    remove: async (id) => {
      await api.convDelete(id);
      if (get().currentId === id) await get().select(null);
      set((s) => ({ conversations: s.conversations.filter((c) => c.id !== id) }));
    },

    setSystemPrompt: async (prompt) => {
      const id = await ensureConversation("Nuevo chat");
      await api.convUpdate(id, { systemPrompt: prompt || null });
      set((s) => ({ conversations: s.conversations.map((c) => (c.id === id ? { ...c, systemPrompt: prompt || null } : c)) }));
    },

    send: async (text, attachments) => {
      if (get().streamId || (!text.trim() && !attachments.length)) return;
      const convId = await ensureConversation(text || attachments[0]?.name || "");
      const seq = (get().messages.at(-1)?.seq ?? -1) + 1;
      const files = attachments.filter((a) => a.kind === "file");
      const images = attachments.filter((a) => a.kind === "image").map((a) => a.data);
      const user: Message = {
        id: uid(),
        conversationId: convId,
        seq,
        role: "user",
        content: text,
        reasoning: null,
        meta: files.length || images.length
          ? { images: images.length ? images : undefined, files: files.map((f) => ({ name: f.name, chars: f.data.length })), fileTexts: files.map((f) => f.data) }
          : null,
        createdAt: Date.now(),
      };
      const assistant = newAssistant(convId, seq + 1);
      set((s) => ({ messages: [...s.messages, user, assistant] }));
      await persist(user);
      await generate(assistant);
    },

    stop: async () => {
      const id = get().streamId;
      if (id) await api.chatCancel(id);
    },

    regenerate: async () => {
      const { messages, currentId, streamId } = get();
      const last = messages.at(-1);
      if (!currentId || streamId || !last || last.role !== "assistant") return;
      await api.msgDeleteFrom(currentId, last.seq);
      const assistant = newAssistant(currentId, last.seq);
      set({ messages: [...messages.slice(0, -1), assistant] });
      await generate(assistant);
    },

    editAndResend: async (messageId, text) => {
      const { messages, currentId, streamId } = get();
      const idx = messages.findIndex((m) => m.id === messageId);
      if (!currentId || streamId || idx < 0) return;
      const edited = { ...messages[idx], content: text };
      await api.msgDeleteFrom(currentId, edited.seq + 1);
      await persist(edited);
      const assistant = newAssistant(currentId, edited.seq + 1);
      set({ messages: [...messages.slice(0, idx), edited, assistant] });
      await generate(assistant);
    },

    continueLast: async () => {
      const { messages, streamId } = get();
      const last = messages.at(-1);
      if (streamId || !last || last.role !== "assistant") return;
      await generate({ ...last, meta: { ...last.meta, error: undefined } });
    },

    trimOld: () => {
      // Deja fuera del contexto la mitad más antigua de la conversación.
      const msgs = get().messages;
      if (msgs.length < 4) return;
      const cut = msgs[Math.floor(msgs.length / 2)];
      set({ trimBefore: cut.seq, contextUsed: Math.round(get().contextUsed / 2) });
    },
  };
});
