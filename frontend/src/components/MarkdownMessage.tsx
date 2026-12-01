"use client";

import * as React from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { cn } from "@/lib/utils";

export interface MarkdownMessageProps {
  content: string;
  className?: string;
}

const MARKDOWN_COMPONENTS: Components = {
  p: ({ children }) => (
    <p className="leading-relaxed text-slate-200 [&:not(:last-child)]:mb-2.5">
      {children}
    </p>
  ),
  strong: ({ children }) => (
    <strong className="font-semibold text-white">{children}</strong>
  ),
  em: ({ children }) => (
    <em className="italic text-pink-100/90">{children}</em>
  ),
  h1: ({ children }) => (
    <h1 className="mb-2 mt-3 text-base font-bold text-white first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mb-1.5 mt-2.5 text-sm font-bold text-white first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mb-1 mt-2 text-xs font-bold uppercase tracking-wide text-pink-200 first:mt-0">
      {children}
    </h3>
  ),
  ol: ({ children }) => (
    <ol className="my-2 list-decimal space-y-1.5 pl-5 marker:font-semibold marker:text-pink-300">
      {children}
    </ol>
  ),
  ul: ({ children }) => (
    <ul className="my-2 list-disc space-y-1.5 pl-5 marker:text-pink-300">
      {children}
    </ul>
  ),
  li: ({ children }) => (
    <li className="leading-relaxed text-slate-200">{children}</li>
  ),
  blockquote: ({ children }) => (
    <blockquote className="my-2 border-l-2 border-pink-400/50 pl-3 text-xs italic text-slate-300">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-3 border-white/[0.08]" />,
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="font-medium text-pink-300 underline decoration-pink-400/50 underline-offset-2 transition-colors hover:text-pink-200"
    >
      {children}
    </a>
  ),
  pre: ({ children }) => (
    <pre className="shield-scroll my-2.5 overflow-x-auto rounded-2xl border border-white/[0.08] bg-[#140a1e]/90 p-3 font-mono text-xs text-pink-100">
      {children}
    </pre>
  ),
  code: ({ className, children, ...props }) => {
    const isBlock = Boolean(className?.includes("language-"));
    if (isBlock) {
      return (
        <code className={cn("font-mono text-xs", className)} {...props}>
          {children}
        </code>
      );
    }
    return (
      <code
        className="rounded-md bg-white/[0.08] px-1.5 py-0.5 font-mono text-[11px] text-pink-200"
        {...props}
      >
        {children}
      </code>
    );
  },
  table: ({ children }) => (
    <div className="shield-scroll my-2.5 overflow-x-auto rounded-xl border border-white/[0.08]">
      <table className="w-full border-collapse text-left text-xs">
        {children}
      </table>
    </div>
  ),
  thead: ({ children }) => (
    <thead className="bg-white/[0.05] text-pink-200">{children}</thead>
  ),
  th: ({ children }) => (
    <th className="border-b border-white/[0.08] px-3 py-2 font-semibold">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border-b border-white/[0.05] px-3 py-2 text-slate-200">
      {children}
    </td>
  ),
};

export const MarkdownMessage = React.memo(function MarkdownMessage({
  content,
  className,
}: MarkdownMessageProps) {
  return (
    <div
      className={cn(
        "text-xs sm:text-sm leading-relaxed text-slate-200 break-words",
        className
      )}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={MARKDOWN_COMPONENTS}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
});
