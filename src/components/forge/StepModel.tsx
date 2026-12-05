import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  MODEL_FAMILIES,
  MOE_BALANCING_OPTIONS,
  type HaloConfig,
  type ModelArchitecture,
  type ModelFamily,
  type MoeBalancing,
} from "@/lib/halo-config";

interface StepModelProps {
  config: HaloConfig;
  onChange: (patch: Partial<HaloConfig>) => void;
}

export function StepModel({ config, onChange }: StepModelProps) {
  const modelPathEmpty = config.model_name_or_path.trim() === "";

  function handleFamilyChange(value: string) {
    const family = MODEL_FAMILIES.find((f) => f.id === value);
    if (!family) return;
    const arch: ModelArchitecture = family.defaultArchitecture;
    onChange({
      model_family: family.id as ModelFamily,
      architecture: arch,
      expert_parallel_size: arch === "dense" ? 1 : config.expert_parallel_size,
      fp32_router: arch === "dense" ? false : config.fp32_router,
      ...(config.architecture !== "moe" && arch === "moe" ? { moe_balancing: "auto" as const } : {}),
    });
  }

  function handleArchitectureToggle(arch: ModelArchitecture) {
    onChange({
      architecture: arch,
      expert_parallel_size: arch === "dense" ? 1 : Math.max(1, config.expert_parallel_size),
      fp32_router: arch === "dense" ? false : config.fp32_router,
      ...(config.architecture !== "moe" && arch === "moe" ? { moe_balancing: "auto" as const } : {}),
    });
  }

  return (
    <section className="forge-panel p-4 sm:p-5" aria-labelledby="step-model-heading">
      <div className="mb-4 flex items-center gap-2.5 border-b border-border pb-3">
        <span className="font-mono text-xs font-semibold text-primary">01</span>
        <h2 id="step-model-heading" className="text-sm font-semibold text-foreground">
          Model
        </h2>
      </div>

      <div className="space-y-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="space-y-1.5">
            <Label htmlFor="model-family" className="forge-label">
              Model family
            </Label>
            <Select value={config.model_family} onValueChange={handleFamilyChange}>
              <SelectTrigger id="model-family" className="h-9 bg-surface-inset font-mono text-xs">
                <SelectValue placeholder="Select family" />
              </SelectTrigger>
              <SelectContent>
                {MODEL_FAMILIES.map((family) => (
                  <SelectItem key={family.id} value={family.id} className="font-mono text-xs">
                    {family.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-1.5">
            <span className="forge-label block">Architecture</span>
            <div
              className="grid h-9 grid-cols-2 rounded-md border border-input bg-surface-inset p-0.5"
              role="group"
              aria-label="Model architecture"
            >
              {(["dense", "moe"] as const).map((arch) => {
                const active = config.architecture === arch;
                return (
                  <button
                    key={arch}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleArchitectureToggle(arch)}
                    className={
                      active
                        ? "rounded-sm bg-primary px-2.5 text-xs font-semibold text-primary-foreground transition-colors"
                        : "rounded-sm px-2.5 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground"
                    }
                  >
                    {arch === "dense" ? "Dense" : "MoE"}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="space-y-1.5">
          <Label htmlFor="model-name-or-path" className="forge-label font-mono">
            model_name_or_path
          </Label>
          <Input
            id="model-name-or-path"
            value={config.model_name_or_path}
            onChange={(e) => onChange({ model_name_or_path: e.target.value })}
            placeholder="zai-org/GLM-4.7-Flash"
            aria-invalid={modelPathEmpty}
            className="h-9 bg-surface-inset font-mono text-xs"
          />
          {modelPathEmpty && (
            <p className="text-xs text-status-error">
              Required Hugging Face repo ID or local path.
            </p>
          )}
        </div>

        <div className="space-y-1.5">
          <Label htmlFor="chat-template" className="forge-label font-mono">
            chat_template <span className="font-sans text-muted-foreground/70">(optional)</span>
          </Label>
          <Input
            id="chat-template"
            value={config.chat_template}
            onChange={(e) => onChange({ chat_template: e.target.value })}
            placeholder="jinja-templates/glm/glm-chat.jinja"
            className="h-9 bg-surface-inset font-mono text-xs"
          />
        </div>

        {config.architecture === "moe" && (
          <div className="space-y-3 rounded-md border border-border bg-surface-inset/70 p-3">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="moe-balancing" className="forge-label font-mono">
                  moe_balancing
                </Label>
                <Select
                  value={config.moe_balancing}
                  onValueChange={(v) => onChange({ moe_balancing: v as MoeBalancing })}
                >
                  <SelectTrigger
                    id="moe-balancing"
                    className="h-9 bg-surface-inset font-mono text-xs"
                  >
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {MOE_BALANCING_OPTIONS.map((option) => (
                      <SelectItem key={option} value={option} className="font-mono text-xs">
                        {option}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="model-ep-size" className="forge-label font-mono">
                  expert_parallel_size
                </Label>
                <Input
                  id="model-ep-size"
                  type="number"
                  min={1}
                  max={16}
                  step={1}
                  value={config.expert_parallel_size}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ expert_parallel_size: Number.isNaN(n) ? 1 : Math.max(1, n) });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
            </div>

            <div className="flex items-center justify-between gap-3 pt-1">
              <Label htmlFor="fp32-router" className="forge-label font-mono">
                fp32_router
              </Label>
              <Switch
                id="fp32-router"
                checked={config.fp32_router}
                onCheckedChange={(checked) => onChange({ fp32_router: checked })}
              />
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
