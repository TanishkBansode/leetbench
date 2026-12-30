import React from "react";
import CodeMirror from "@uiw/react-codemirror";
import { python } from "@codemirror/lang-python";
import { EditorView } from "@codemirror/view";

interface CodeEditorProps {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  minHeight?: string;
  testId?: string;
  readOnly?: boolean;
}

const editorTheme = EditorView.theme({
  "&": {
    fontSize: "13px",
    fontFamily:
      "'JetBrains Mono', 'SFMono-Regular', ui-monospace, Menlo, Consolas, monospace",
    backgroundColor: "#ffffff",
    color: "#14181f",
  },
  ".cm-gutters": {
    backgroundColor: "#f7f7f4",
    color: "#6b7280",
    borderRight: "1px solid #e2e4de",
  },
  ".cm-activeLineGutter": {
    backgroundColor: "#ecece6",
  },
  ".cm-activeLine": {
    backgroundColor: "rgba(15, 82, 186, 0.04)",
  },
  "&.cm-focused": {
    outline: "none",
  },
});

const extensions = [python(), editorTheme];

export const CodeEditor: React.FC<CodeEditorProps> = ({
  id,
  label,
  value,
  onChange,
  minHeight = "240px",
  testId,
  readOnly = false,
}) => {
  return (
    <div className="code-editor-shell" data-testid={testId}>
      <div className="code-editor-header">
        <label htmlFor={id} className="code-editor-label">
          {label}
        </label>
        <span className="code-editor-lang">Python 3</span>
      </div>
      <div className="code-editor-surface">
        <CodeMirror
          id={id}
          value={value}
          height={minHeight}
          extensions={extensions}
          readOnly={readOnly}
          onChange={(val) => onChange(val)}
          basicSetup={{
            lineNumbers: true,
            foldGutter: true,
            highlightActiveLine: true,
            autocompletion: false,
            bracketMatching: true,
            indentOnInput: true,
          }}
        />
      </div>
    </div>
  );
};
