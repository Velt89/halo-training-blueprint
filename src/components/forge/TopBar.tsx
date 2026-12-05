import { Check, ChevronDown, Copy, Download, FolderOpen, Save, Terminal } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { STARTER_TEMPLATES, type HaloTemplate } from "@/lib/halo-config";

interface TopBarProps {
  activeTemplateId: string | null;
  hasSavedConfig: boolean;
  canExport: boolean;
  savedFeedback: boolean;
  copiedCmdFeedback: boolean;
  onSelectTemplate: (template: HaloTemplate) => void;
  onLoadSaved: () => void;
  onSave: () => void;
  onExportYaml: () => void;
  onCopyLaunchCommand: () => void;
}

export function TopBar({
  activeTemplateId,
  hasSavedConfig,
  canExport,
  savedFeedback,
  copiedCmdFeedback,
  onSelectTemplate,
  onLoadSaved,
  onSave,
  onExportYaml,
  onCopyLaunchCommand,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="min-w-0">
          <div className="flex items-center gap-2.5">
            <span
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-primary/40 bg-primary/15 text-primary"
              aria-hidden="true"
            >
              <Terminal className="h-4 w-4" />
            </span>
            <h1 className="truncate text-base font-semibold tracking-tight text-foreground sm:text-lg">
              Halo Config Forge
            </h1>
          </div>
          <p className="mt-0.5 text-xs text-muted-foreground">
            Visual builder for valid Halo SFT / GRPO configs
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="outline" size="sm" className="h-8 gap-1.5 text-xs">
                <FolderOpen className="h-3.5 w-3.5" />
                <span>Load template</span>
                <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-72">
              <DropdownMenuLabel className="text-xs text-muted-foreground">
                Starter templates
              </DropdownMenuLabel>
              {STARTER_TEMPLATES.map((tpl) => (
                <DropdownMenuItem
                  key={tpl.id}
                  onClick={() => onSelectTemplate(tpl)}
                  className="flex cursor-pointer flex-col items-start gap-0.5 py-2"
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="font-medium text-foreground">{tpl.name}</span>
                    {activeTemplateId === tpl.id && (
                      <Check className="h-3.5 w-3.5 shrink-0 text-primary" />
                    )}
                  </div>
                  <span className="font-mono text-[11px] text-muted-foreground">{tpl.summary}</span>
                </DropdownMenuItem>
              ))}
              <DropdownMenuSeparator />
              <DropdownMenuItem
                disabled={!hasSavedConfig}
                onClick={onLoadSaved}
                className="flex cursor-pointer flex-col items-start gap-0.5 py-2"
              >
                <span className="font-medium text-foreground">Restore saved config</span>
                <span className="text-[11px] text-muted-foreground">
                  {hasSavedConfig ? "Saved locally in this browser" : "No saved config yet"}
                </span>
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>

          <Button variant="outline" size="sm" className="h-8 gap-1.5 text-xs" onClick={onSave}>
            {savedFeedback ? (
              <Check className="h-3.5 w-3.5 text-status-ok" />
            ) : (
              <Save className="h-3.5 w-3.5" />
            )}
            <span>{savedFeedback ? "Saved" : "Save"}</span>
          </Button>

          <Button
            variant="default"
            size="sm"
            className="h-8 gap-1.5 text-xs"
            disabled={!canExport}
            onClick={onExportYaml}
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export YAML</span>
          </Button>

          <Button
            variant="secondary"
            size="sm"
            className="h-8 gap-1.5 text-xs"
            disabled={!canExport}
            onClick={onCopyLaunchCommand}
          >
            {copiedCmdFeedback ? (
              <Check className="h-3.5 w-3.5 text-status-ok" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
            <span>{copiedCmdFeedback ? "Copied" : "Copy launch command"}</span>
          </Button>
        </div>
      </div>
    </header>
  );
}
