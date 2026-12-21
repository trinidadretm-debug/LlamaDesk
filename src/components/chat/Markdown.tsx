import { memo, useEffect, useRef, useState, type ComponentProps } from "react";
import ReactMarkdown, { type Options } from "react-markdown";
import remarkGfm from "remark-gfm";
type PluggableList = NonNullable<Options["remarkPlugins"]>;
import { Check, Copy } from "lucide-react";

// highlight.js y KaTeX se cargan solo cuando un mensaje los necesita (requisito 8.5).
type Hljs = typeof import("highlight.js/lib/common").default;
let hljsPromise: Promise<Hljs> | null = null;
const loadHljs = () => (hljsPromise ??= import("highlight.js/lib/common").then((m) => m.default));

let mathPromise: Promise<{ remark: PluggableList; rehype: PluggableList }> | null = null;
const loadMath = () =>
  (mathPromise ??= Promise.all([import("remark-math"), import("rehype-katex"), import("katex/dist/katex.min.css")]).then(([rm, rk]) => ({
    remark: [rm.default],
    rehype: [rk.default],
  })));

const HAS_MATH = /\$\$[\s\S]+?\$\$|\\\(|\\\[|(^|[^\\$])\$[^$\n]+\$/;

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const ref = useRef<HTMLElement>(null);
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    let alive = true;
    loadHljs().then((hljs) => {
      if (!alive || !ref.current) return;
      const language = lang && hljs.getLanguage(lang) ? lang : undefined;
      const res = language ? hljs.highlight(code, { language }) : hljs.highlightAuto(code);
      ref.current.innerHTML = res.value;
    });
    return () => {
      alive = false;
    };
  }, [lang, code]);
  return (
    <div className="group relative my-2 overflow-hidden rounded-md border border-border bg-[#0d1117]">
      <div className="flex items-center justify-between border-b border-border px-3 py-1 text-[11px] text-muted">
        <span>{lang || "código"}</span>
        <button
          className="flex items-center gap-1 hover:text-fg"
          onClick={() => {
            void navigator.clipboard.writeText(code);
            setCopied(true);
            setTimeout(() => setCopied(false), 1200);
          }}
        >
          {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copiado" : "Copiar"}
        </button>
      </div>
      <pre className="selectable overflow-x-auto p-3 text-[13px] leading-relaxed">
        <code ref={ref} className="hljs font-mono">
          {code}
        </code>
      </pre>
    </div>
  );
}

const components: ComponentProps<typeof ReactMarkdown>["components"] = {
  code({ className, children }) {
    const text = String(children ?? "");
    const lang = /language-(\S+)/.exec(className ?? "")?.[1] ?? "";
    if (!className && !text.includes("\n")) {
      return <code className="rounded bg-panel-2 px-1 py-0.5 font-mono text-[0.9em]">{children}</code>;
    }
    return <CodeBlock lang={lang} code={text.replace(/\n$/, "")} />;
  },
  pre: ({ children }) => <>{children}</>,
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noreferrer" className="text-accent underline underline-offset-2">
      {children}
    </a>
  ),
  table: ({ children }) => (
    <div className="my-2 overflow-x-auto">
      <table className="w-full border-collapse text-sm">{children}</table>
    </div>
  ),
  th: ({ children }) => <th className="border border-border bg-panel-2 px-2 py-1 text-left">{children}</th>,
  td: ({ children }) => <td className="border border-border px-2 py-1">{children}</td>,
};

function MarkdownImpl({ text }: { text: string }) {
  const needsMath = HAS_MATH.test(text);
  const [math, setMath] = useState<{ remark: PluggableList; rehype: PluggableList } | null>(null);
  useEffect(() => {
    if (needsMath && !math) void loadMath().then(setMath);
  }, [needsMath, math]);
  return (
    <div className="markdown selectable text-[14px] leading-relaxed">
      <ReactMarkdown remarkPlugins={[remarkGfm, ...(math?.remark ?? [])]} rehypePlugins={math?.rehype ?? []} components={components}>
        {text}
      </ReactMarkdown>
    </div>
  );
}

/** Los mensajes terminados no se vuelven a renderizar si su texto no cambia. */
export const Markdown = memo(MarkdownImpl);
