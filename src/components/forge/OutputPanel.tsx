import { AlertTriangle, Check, CheckCircle2, Copy, Download, XCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { CheckStatus, ValidationResult } from "@/lib/halo-validation";
import { tokenizeYamlLine, type YamlTokenKind } from "@/lib/halo-yaml";

interface OutputPanelProps {
  yaml: string;
  filename: string;
  launchCommand: string;
  validation: ValidationResult;
  copiedYamlFeedback: boolean;
  copiedCmdFeedback: boolean;
  onCopyYaml: () => void;
  onDownloadYaml: () => void;
  onCopyCommand: () => void;
}

const TOKEN_CLASSES: Record<YamlTokenKind, string> = {
  comment: "text-yaml-comment",
  key: "text-yaml-key",
  punct: "text-yaml-punct",
  bool: "text-yaml-bool",
  number: "text-yaml-number",
  string: "text-yaml-string",
  plain: "text-foreground",
};

function StatusIcon({ status }: { status: CheckStatus }) {
  if (status === "error") {
    return <XCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-error" aria-hidden="true" />;
  }
  if (status === "warning") {
    return (
      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-warn" aria-hidden="true" />
    );
  }
  return <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-ok" aria-hidden="true" />;
}

export function OutputPanel({
  yaml,
  filename,
  launchCommand,
  validation,
  copiedYamlFeedback,
  copiedCmdFeedback,
  onCopyYaml,
  onDownloadYaml,
  onCopyCommand,
}: OutputPanelProps) {
  const yamlLines = yaml.replace(/\n$/, "").split("\n");

  const summaryStatus: CheckStatus =
    validation.errorCount > 0 ? "error" : validation.warningCount > 0 ? "warning" : "ok";

  const summaryToneClass =
    summaryStatus === "error"
      ? "border-status-error/40 bg-status-error/10 text-status-error"
      : summaryStatus === "warning"
        ? "border-status-warn/40 bg-status-warn/10 text-status-warn"
        : "border-status-ok/40 bg-status-ok/10 text-status-ok";

  return (
    <div className="space-y-4 lg:sticky lg:top-[76px]">
      {/* Live YAML preview */}
      <section className="forge-panel overflow-hidden" aria-labelledby="yaml-preview-heading">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-2.5">
          <div className="min-w-0">
            <h2 id="yaml-preview-heading" className="text-xs font-semibold text-foreground">
              Live YAML
            </h2>
            <p className="truncate font-mono text-[11px] text-muted-foreground">{filename}</p>
          </div>
          <div className="flex items-center gap-1.5">
            <Button
              variant="outline"
              size="sm"
              className="h-7 gap-1.5 text-xs"
              disabled={!validation.canCopyYaml}
              onClick={onCopyYaml}
            >
              {copiedYamlFeedback ? (
                <Check className="h-3.5 w-3.5 text-status-ok" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>
                {copiedYamlFeedback
                  ? "Copied"
                  : validation.errorCount > 0
                    ? "Copy YAML (has errors)"
                    : "Copy YAML"}
              </span>
            </Button>
            <Button
              variant="default"
              size="sm"
              className="h-7 gap-1.5 text-xs"
              disabled={!validation.canExport}
              onClick={onDownloadYaml}
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download .yaml</span>
            </Button>
          </div>
        </div>

        <div className="max-h-[620px] overflow-auto bg-surface-inset p-3.5 font-mono text-xs leading-relaxed">
          <pre className="m-0">
            <code>
              {yamlLines.map((line, i) => {
                const tokens = tokenizeYamlLine(line);
                return (
                  <div key={i} className="flex">
                    <span
                      className="mr-3 inline-block w-6 shrink-0 select-none text-right text-muted-foreground/45"
                      aria-hidden="true"
                    >
                      {i + 1}
                    </span>
                    <span className="whitespace-pre">
                      {tokens.map((tok, j) => (
                        <span key={j} className={TOKEN_CLASSES[tok.kind]}>
                          {tok.text}
                        </span>
                      ))}
                    </span>
                  </div>
                );
              })}
            </code>
          </pre>
        </div>
      </section>

      {/* Validation panel */}
      <section className="forge-panel p-4" aria-labelledby="validation-heading">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 id="validation-heading" className="text-xs font-semibold text-foreground">
            Validation
          </h2>
          <div
            data-testid="validation-summary"
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-xs font-medium ${summaryToneClass}`}
          >
            <StatusIcon status={summaryStatus} />
            <span>{validation.summary}</span>
          </div>
        </div>

        <ul className="space-y-2">
          {validation.checks.map((check) => (
            <li
              key={check.id}
              className="flex items-start gap-2 rounded border border-border/70 bg-surface-inset px-2.5 py-2 text-xs"
            >
              <StatusIcon status={check.status} />
              <div className="min-w-0">
                <div className="font-medium text-foreground">{check.label}</div>
                <div className="mt-0.5 font-mono text-[11px] text-muted-foreground">
                  {check.detail}
                </div>
              </div>
            </li>
          ))}
        </ul>
      </section>

      {/* Launch command */}
      <section className="forge-panel p-4" aria-labelledby="launch-command-heading">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <h2 id="launch-command-heading" className="text-xs font-semibold text-foreground">
            Launch command
          </h2>
          <Button
            variant="outline"
            size="sm"
            className="h-7 gap-1.5 text-xs"
            disabled={!validation.canExport}
            onClick={onCopyCommand}
          >
            {copiedCmdFeedback ? (
              <Check className="h-3.5 w-3.5 text-status-ok" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
            <span>{copiedCmdFeedback ? "Copied" : "Copy"}</span>
          </Button>
        </div>

        <div className="forge-code-surface overflow-x-auto px-3 py-2.5 text-xs text-primary">
          <code data-testid="launch-command" className="whitespace-pre">
            {launchCommand}
          </code>
        </div>
        <p className="mt-2 text-xs text-muted-foreground">
          Run inside the Halo Docker container — see whitecircle/halo README.
        </p>
      </section>
    </div>
  );
}
