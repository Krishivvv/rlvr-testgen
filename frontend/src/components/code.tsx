import { useMemo, useState } from "react";
import CodeMirror from "@uiw/react-codemirror";
import { python, pythonLanguage } from "@codemirror/lang-python";
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { EditorView } from "@codemirror/view";
import { highlightCode, tags as t } from "@lezer/highlight";
import { Button } from "./ui";

const highlight = HighlightStyle.define([
  { tag: [t.keyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword], class: "tok-keyword" },
  { tag: [t.string, t.special(t.string)], class: "tok-string" },
  { tag: [t.number, t.bool, t.null], class: "tok-number" },
  { tag: t.comment, class: "tok-comment" },
  { tag: [t.function(t.definition(t.variableName)), t.definition(t.variableName)], class: "tok-def" },
  { tag: t.operator, class: "tok-operator" },
]);

const base = EditorView.theme({
  "&": { backgroundColor: "transparent", color: "var(--ink)" },
  ".cm-content": { caretColor: "var(--orange)", padding: "10px 0" },
  ".cm-line": { padding: "0 14px 0 10px" },
  ".cm-gutterElement": { padding: "0 8px 0 12px !important", fontSize: "11.5px" },
});

const extensions = [python(), syntaxHighlighting(highlight), base];

export function CodeEditor({
  value,
  onChange,
  disabled,
  height = "320px",
}: {
  value: string;
  onChange: (v: string) => void;
  disabled?: boolean;
  height?: string;
}) {
  return (
    <div className={disabled ? "opacity-70" : ""} aria-label="Python function under test">
      <CodeMirror
        value={value}
        onChange={onChange}
        height={height}
        readOnly={disabled}
        extensions={extensions}
        theme="none"
        basicSetup={{ foldGutter: false, highlightSelectionMatches: false, autocompletion: false }}
      />
    </div>
  );
}

export function CodeView({
  code,
  maxHeight = "420px",
  numbers = true,
}: {
  code: string;
  maxHeight?: string;
  numbers?: boolean;
}) {
  const lines = useMemo(() => {
    const text = code.trim();
    const out: { text: string; classes: string }[][] = [[]];
    highlightCode(
      text,
      pythonLanguage.parser.parse(text),
      highlight,
      (part, classes) => out[out.length - 1].push({ text: part, classes }),
      () => out.push([]),
    );
    return out;
  }, [code]);
  return (
    <div className="overflow-auto py-2.5 font-mono text-[12.5px] leading-[1.5]" style={{ maxHeight }} tabIndex={0} role="region" aria-label="Code">
      <table className="border-collapse">
        <tbody>
          {lines.map((line, i) => (
            <tr key={i}>
              {numbers && <td className="pr-3 pl-3.5 text-right align-top text-[11.5px] text-faint select-none">{i + 1}</td>}
              <td className={`pr-5 whitespace-pre ${numbers ? "" : "pl-4"}`}>
                {line.length === 0 ? " " : line.map((part, j) => <span key={j} className={part.classes}>{part.text}</span>)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <Button
      onClick={async () => {
        await navigator.clipboard.writeText(text);
        setCopied(true);
        setTimeout(() => setCopied(false), 1600);
      }}
    >
      {copied ? "Copied" : "Copy"}
    </Button>
  );
}
