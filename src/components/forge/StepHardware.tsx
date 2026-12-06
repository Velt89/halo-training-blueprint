import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import {
  ATTN_IMPLEMENTATIONS,
  GPU_COUNTS,
  GPU_TYPES,
  LR_SCHEDULERS,
  getDefaultAttnForGpuType,
  type AttnImplementation,
  type GpuCount,
  type GpuType,
  type HaloConfig,
  type ReportTo,
} from "@/lib/halo-config";
import type { CheckStatus } from "@/lib/halo-validation";
import { GpuTopologyDiagram } from "./GpuTopologyDiagram";

interface StepHardwareProps {
  config: HaloConfig;
  validationStatus: CheckStatus;
  onChange: (patch: Partial<HaloConfig>) => void;
}

const PARALLEL_AXES = [
  { key: "expert_parallel_size", label: "expert_parallel_size", tag: "EP" },
  {
    key: "expert_tensor_parallel_size",
    label: "expert_tensor_parallel_size (ETP)",
    tag: "ETP",
  },
  { key: "context_parallel_size", label: "context_parallel_size", tag: "CP" },
  { key: "tensor_parallel_size", label: "tensor_parallel_size", tag: "TP" },
  { key: "pipeline_parallel_size", label: "pipeline_parallel_size", tag: "PP" },
] as const;

export function StepHardware({ config, validationStatus, onChange }: StepHardwareProps) {
  return (
    <section className="forge-panel p-4 sm:p-5" aria-labelledby="step-hardware-heading">
      <div className="mb-4 flex items-center gap-2.5 border-b border-border pb-3">
        <span className="font-mono text-xs font-semibold text-primary">03</span>
        <h2 id="step-hardware-heading" className="text-sm font-semibold text-foreground">
          Hardware &amp; parallelism
        </h2>
      </div>

      <div className="space-y-5">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="space-y-1.5">
            <span className="forge-label block">GPU count</span>
            <div
              className="grid h-9 grid-cols-4 rounded-md border border-input bg-surface-inset p-0.5"
              role="group"
              aria-label="GPU count"
            >
              {GPU_COUNTS.map((count) => {
                const active = config.gpu_count === count;
                return (
                  <button
                    key={count}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onChange({ gpu_count: count as GpuCount })}
                    className={
                      active
                        ? "rounded-sm bg-primary font-mono text-xs font-semibold text-primary-foreground transition-colors"
                        : "rounded-sm font-mono text-xs text-muted-foreground transition-colors hover:text-foreground"
                    }
                  >
                    {count}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="forge-label block">GPU type</span>
            <div
              className="grid h-9 grid-cols-3 rounded-md border border-input bg-surface-inset p-0.5"
              role="group"
              aria-label="GPU type"
            >
              {GPU_TYPES.map((gpu) => {
                const active = config.gpu_type === gpu;
                return (
                  <button
                    key={gpu}
                    type="button"
                    aria-pressed={active}
                    onClick={() =>
                      onChange({
                        gpu_type: gpu as GpuType,
                        attn_implementation: getDefaultAttnForGpuType(gpu as GpuType),
                      })
                    }
                    className={
                      active
                        ? "rounded-sm bg-primary font-mono text-xs font-semibold text-primary-foreground transition-colors"
                        : "rounded-sm font-mono text-xs text-muted-foreground transition-colors hover:text-foreground"
                    }
                  >
                    {gpu}
                  </button>
                );
              })}
            </div>
            <p className="text-xs text-muted-foreground">
              Guides defaults and the diagram. Halo auto-selects kernels at launch — GPU type is not
              written to YAML.
            </p>
          </div>
        </div>

        <div className="space-y-3">
          {PARALLEL_AXES.map((axis) => {
            const value = config[axis.key];
            return (
              <div key={axis.key} className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <Label htmlFor={`hw-${axis.key}`} className="forge-label font-mono">
                    {axis.label}
                  </Label>
                  <Input
                    id={`hw-${axis.key}`}
                    type="number"
                    min={1}
                    max={16}
                    step={1}
                    value={value}
                    onChange={(e) => {
                      const n = Number.parseInt(e.target.value, 10);
                      onChange({ [axis.key]: Number.isNaN(n) ? 1 : Math.max(1, Math.min(16, n)) });
                    }}
                    className="h-7 w-16 bg-surface-inset text-right font-mono text-xs"
                  />
                </div>
                <Slider
                  aria-label={axis.label}
                  min={1}
                  max={16}
                  step={1}
                  value={[Math.max(1, Math.min(16, value))]}
                  onValueChange={(vals) => {
                    const next = vals[0];
                    if (typeof next === "number") {
                      onChange({ [axis.key]: next });
                    }
                  }}
                />
              </div>
            );
          })}
        </div>

        <GpuTopologyDiagram config={config} validationStatus={validationStatus} />

        <div className="border-t border-border pt-4">
          <h3 className="mb-3 text-xs font-semibold tracking-wide text-muted-foreground uppercase">
            Training hyperparameters
          </h3>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor="batch-size" className="forge-label font-mono">
                per_device_train_batch_size
              </Label>
              <Input
                id="batch-size"
                type="number"
                min={1}
                step={1}
                value={config.per_device_train_batch_size}
                onChange={(e) => {
                  const n = Number.parseInt(e.target.value, 10);
                  onChange({ per_device_train_batch_size: Number.isNaN(n) ? 0 : n });
                }}
                className="h-9 bg-surface-inset font-mono text-xs"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="grad-accum" className="forge-label font-mono">
                gradient_accumulation_steps
              </Label>
              <Input
                id="grad-accum"
                type="number"
                min={1}
                step={1}
                value={config.gradient_accumulation_steps}
                onChange={(e) => {
                  const n = Number.parseInt(e.target.value, 10);
                  onChange({ gradient_accumulation_steps: Number.isNaN(n) ? 0 : n });
                }}
                className="h-9 bg-surface-inset font-mono text-xs"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="learning-rate" className="forge-label font-mono">
                learning_rate
              </Label>
              <Input
                id="learning-rate"
                value={config.learning_rate}
                onChange={(e) => onChange({ learning_rate: e.target.value })}
                placeholder="5.0e-06"
                className="h-9 bg-surface-inset font-mono text-xs"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="lr-scheduler" className="forge-label font-mono">
                lr_scheduler_type
              </Label>
              <Select
                value={config.lr_scheduler_type}
                onValueChange={(v) => onChange({ lr_scheduler_type: v })}
              >
                <SelectTrigger id="lr-scheduler" className="h-9 bg-surface-inset font-mono text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {LR_SCHEDULERS.map((sched) => (
                    <SelectItem key={sched} value={sched} className="font-mono text-xs">
                      {sched}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="warmup-steps" className="forge-label font-mono">
                warmup_steps
              </Label>
              <Input
                id="warmup-steps"
                type="number"
                min={0}
                step={1}
                value={config.warmup_steps}
                onChange={(e) => {
                  const n = Number.parseInt(e.target.value, 10);
                  onChange({ warmup_steps: Number.isNaN(n) ? 0 : n });
                }}
                className="h-9 bg-surface-inset font-mono text-xs"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="save-steps" className="forge-label font-mono">
                save_steps
              </Label>
              <Input
                id="save-steps"
                type="number"
                min={1}
                step={100}
                value={config.save_steps}
                onChange={(e) => {
                  const n = Number.parseInt(e.target.value, 10);
                  onChange({ save_steps: Number.isNaN(n) ? 0 : n });
                }}
                className="h-9 bg-surface-inset font-mono text-xs"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="report-to" className="forge-label font-mono">
                report_to
              </Label>
              <Select
                value={config.report_to}
                onValueChange={(v) => onChange({ report_to: v as ReportTo })}
              >
                <SelectTrigger id="report-to" className="h-9 bg-surface-inset font-mono text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="wandb" className="font-mono text-xs">
                    wandb
                  </SelectItem>
                  <SelectItem value="none" className="font-mono text-xs">
                    none
                  </SelectItem>
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="attn-impl" className="forge-label font-mono">
                attn_implementation
              </Label>
              <Select
                value={config.attn_implementation}
                onValueChange={(v) => onChange({ attn_implementation: v as AttnImplementation })}
              >
                <SelectTrigger id="attn-impl" className="h-9 bg-surface-inset font-mono text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {ATTN_IMPLEMENTATIONS.map((value) => (
                    <SelectItem key={value} value={value} className="font-mono text-xs">
                      {value}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="space-y-1.5 sm:col-span-2">
              <Label htmlFor="output-dir" className="forge-label font-mono">
                output_dir
              </Label>
              <Input
                id="output-dir"
                value={config.output_dir}
                onChange={(e) => onChange({ output_dir: e.target.value })}
                placeholder="checkpoints/my-halo-run"
                className="h-9 bg-surface-inset font-mono text-xs"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
