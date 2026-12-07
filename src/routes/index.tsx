import { createFileRoute } from "@tanstack/react-router";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { OutputPanel } from "@/components/forge/OutputPanel";
import { StepHardware } from "@/components/forge/StepHardware";
import { StepMethod } from "@/components/forge/StepMethod";
import { StepModel } from "@/components/forge/StepModel";
import { TopBar } from "@/components/forge/TopBar";
import {
  DEFAULT_CONFIG,
  STARTER_TEMPLATES,
  loadConfigFromStorage,
  saveConfigToStorage,
  type HaloConfig,
  type HaloTemplate,
} from "@/lib/halo-config";
import { validateHaloConfig } from "@/lib/halo-validation";
import { generateHaloYaml, getConfigFilename, getLaunchCommand } from "@/lib/halo-yaml";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Halo Config Forge — Visual Halo YAML Builder" },
      {
        name: "description",
        content:
          "Visual builder for valid Halo SFT, LoRA, and Async GRPO post-training YAML configs with live parallelism validation.",
      },
      { property: "og:title", content: "Halo Config Forge — Visual Halo YAML Builder" },
      {
        property: "og:description",
        content:
          "Visual builder for valid Halo SFT, LoRA, and Async GRPO post-training YAML configs with live parallelism validation.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: Index,
});

async function copyText(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall through to legacy textarea copy.
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function Index() {
  const [config, setConfig] = useState<HaloConfig>(DEFAULT_CONFIG);
  const [activeTemplateId, setActiveTemplateId] = useState<string | null>(
    STARTER_TEMPLATES[0]?.id ?? null,
  );
  const [hasSavedConfig, setHasSavedConfig] = useState(false);
  const [showRestoreNotice, setShowRestoreNotice] = useState(false);
  const [savedFeedback, setSavedFeedback] = useState(false);
  const [copiedYamlFeedback, setCopiedYamlFeedback] = useState(false);
  const [copiedCmdFeedback, setCopiedCmdFeedback] = useState(false);
  const timersRef = useRef<Record<string, number>>({});

  useEffect(() => {
    const saved = loadConfigFromStorage();
    if (saved) {
      setHasSavedConfig(true);
      setConfig(saved);
      setActiveTemplateId(null);
      setShowRestoreNotice(true);
    }
    return () => {
      Object.values(timersRef.current).forEach((id) => window.clearTimeout(id));
    };
  }, []);

  const flashFlag = useCallback((key: string, setter: (v: boolean) => void) => {
    const prev = timersRef.current[key];
    if (prev) window.clearTimeout(prev);
    setter(true);
    timersRef.current[key] = window.setTimeout(() => setter(false), 1800);
  }, []);

  const handlePatch = useCallback((patch: Partial<HaloConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
    setActiveTemplateId(null);
  }, []);

  const handleSelectTemplate = useCallback((template: HaloTemplate) => {
    setConfig({ ...template.config });
    setActiveTemplateId(template.id);
    setShowRestoreNotice(false);
  }, []);

  const handleSave = useCallback(() => {
    if (saveConfigToStorage(config)) {
      setHasSavedConfig(true);
      flashFlag("saved", setSavedFeedback);
    }
  }, [config, flashFlag]);

  const handleLoadSaved = useCallback(() => {
    const saved = loadConfigFromStorage();
    if (saved) {
      setConfig(saved);
      setActiveTemplateId(null);
    }
  }, []);

  const yaml = useMemo(() => generateHaloYaml(config), [config]);
  const filename = useMemo(
    () => getConfigFilename(config, activeTemplateId),
    [config, activeTemplateId],
  );
  const launchCommand = useMemo(() => getLaunchCommand(config, filename), [config, filename]);
  const validation = useMemo(() => validateHaloConfig(config), [config]);
  const validationStatus =
    validation.errorCount > 0 ? "error" : validation.warningCount > 0 ? "warning" : "ok";

  const handleCopyYaml = useCallback(() => {
    if (!validation.canCopyYaml) return;
    void copyText(yaml).then((ok) => {
      if (ok) flashFlag("yaml", setCopiedYamlFeedback);
    });
  }, [yaml, flashFlag, validation.canCopyYaml]);

  const handleCopyCommand = useCallback(() => {
    if (!validation.canExport) return;
    void copyText(launchCommand).then((ok) => {
      if (ok) flashFlag("cmd", setCopiedCmdFeedback);
    });
  }, [launchCommand, flashFlag, validation.canExport]);

  const handleDownloadYaml = useCallback(() => {
    if (!validation.canExport) return;
    const blob = new Blob([yaml], { type: "text/yaml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, [yaml, filename, validation.canExport]);

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <TopBar
        activeTemplateId={activeTemplateId}
        hasSavedConfig={hasSavedConfig}
        canExport={validation.canExport}
        savedFeedback={savedFeedback}
        copiedCmdFeedback={copiedCmdFeedback}
        onSelectTemplate={handleSelectTemplate}
        onLoadSaved={handleLoadSaved}
        onSave={handleSave}
        onExportYaml={handleDownloadYaml}
        onCopyLaunchCommand={handleCopyCommand}
      />

      {showRestoreNotice && (
        <div className="border-b border-border bg-secondary/40" role="status">
          <div className="mx-auto flex max-w-[1440px] flex-wrap items-center gap-3 px-4 py-2 sm:px-6">
            <p className="min-w-0 flex-1 text-xs text-muted-foreground">
              Restored your saved config from this browser.
            </p>
            <Button
              variant="outline"
              size="sm"
              className="h-8 text-xs"
              onClick={() => {
                const glmTemplate = STARTER_TEMPLATES[0];
                if (glmTemplate) handleSelectTemplate(glmTemplate);
              }}
            >
              Reset to GLM template
            </Button>
            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              aria-label="Dismiss restored config notice"
              title="Dismiss restored config notice"
              onClick={() => setShowRestoreNotice(false)}
            >
              <X className="h-4 w-4" />
            </Button>
          </div>
        </div>
      )}

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-6 xl:col-span-6">
            <StepModel config={config} onChange={handlePatch} />
            <StepMethod config={config} onChange={handlePatch} />
            <StepHardware
              config={config}
              validationStatus={validationStatus}
              onChange={handlePatch}
            />
          </div>
          <div className="lg:col-span-6 xl:col-span-6">
            <OutputPanel
              yaml={yaml}
              filename={filename}
              launchCommand={launchCommand}
              validation={validation}
              copiedYamlFeedback={copiedYamlFeedback}
              copiedCmdFeedback={copiedCmdFeedback}
              onCopyYaml={handleCopyYaml}
              onDownloadYaml={handleDownloadYaml}
              onCopyCommand={handleCopyCommand}
            />
          </div>
        </div>
      </main>

      <footer className="border-t border-border bg-background/80 px-4 py-3 text-center text-xs text-muted-foreground sm:px-6">
        Built with Lovable for the Halo Competition (White Circle). Halo:{" "}
        <a
          href="https://github.com/whitecircle/halo"
          target="_blank"
          rel="noreferrer"
          className="font-mono text-foreground underline underline-offset-2 hover:text-primary"
        >
          github.com/whitecircle/halo
        </a>{" "}
        — configs are generated locally in your browser.
      </footer>
    </div>
  );
}
