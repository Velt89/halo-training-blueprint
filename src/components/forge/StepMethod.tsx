import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  GRPO_ENVIRONMENTS,
  MAX_LENGTH_PRESETS,
  PRESET_DATASETS,
  type HaloConfig,
  type TrainingMethod,
} from "@/lib/halo-config";

interface StepMethodProps {
  config: HaloConfig;
  onChange: (patch: Partial<HaloConfig>) => void;
}

const METHOD_OPTIONS: { value: TrainingMethod; label: string; hint: string }[] = [
  { value: "sft", label: "SFT", hint: "Full fine-tuning" },
  { value: "lora", label: "LoRA adapter", hint: "use_peft: true" },
  { value: "grpo", label: "Async GRPO", hint: "Multi-turn RL" },
];

const UNSET_SELECT_VALUE = "__unset__";

export function StepMethod({ config, onChange }: StepMethodProps) {
  return (
    <section className="forge-panel p-4 sm:p-5" aria-labelledby="step-method-heading">
      <div className="mb-4 flex items-center gap-2.5 border-b border-border pb-3">
        <span className="font-mono text-xs font-semibold text-primary">02</span>
        <h2 id="step-method-heading" className="text-sm font-semibold text-foreground">
          Method
        </h2>
      </div>

      <div className="space-y-4">
        <RadioGroup
          value={config.method}
          onValueChange={(v) => onChange({ method: v as TrainingMethod })}
          className="grid grid-cols-1 gap-2 sm:grid-cols-3"
          aria-label="Training method"
        >
          {METHOD_OPTIONS.map((opt) => {
            const selected = config.method === opt.value;
            return (
              <label
                key={opt.value}
                htmlFor={`method-${opt.value}`}
                className={
                  selected
                    ? "flex cursor-pointer items-start gap-2.5 rounded-md border border-primary bg-primary/10 px-3 py-2.5 transition-colors"
                    : "flex cursor-pointer items-start gap-2.5 rounded-md border border-border bg-surface-inset px-3 py-2.5 transition-colors hover:border-muted-foreground/50"
                }
              >
                <RadioGroupItem value={opt.value} id={`method-${opt.value}`} className="mt-0.5" />
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-foreground">{opt.label}</div>
                  <div className="font-mono text-[11px] text-muted-foreground">{opt.hint}</div>
                </div>
              </label>
            );
          })}
        </RadioGroup>

        <div className="space-y-2">
          <Label htmlFor="dataset-input" className="forge-label font-mono">
            dataset
          </Label>
          <div className="flex flex-wrap gap-1.5">
            {PRESET_DATASETS.map((ds) => {
              const active = config.dataset === ds;
              const shortLabel = ds.startsWith("HuggingFaceH4/")
                ? "ultrachat_200k@train_sft"
                : "swe-rebench-v2-glm-5.1";
              return (
                <button
                  key={ds}
                  type="button"
                  onClick={() => onChange({ dataset: ds })}
                  className={
                    active
                      ? "rounded border border-primary bg-primary/15 px-2 py-1 font-mono text-[11px] text-primary"
                      : "rounded border border-border bg-surface-inset px-2 py-1 font-mono text-[11px] text-muted-foreground hover:text-foreground"
                  }
                >
                  {shortLabel}
                </button>
              );
            })}
          </div>
          <Input
            id="dataset-input"
            value={config.dataset}
            onChange={(e) => onChange({ dataset: e.target.value })}
            placeholder="org/dataset@split or custom path"
            aria-invalid={config.dataset.trim() === ""}
            className="h-9 bg-surface-inset font-mono text-xs"
          />
          {config.method === "grpo" && (
            <p className="text-xs text-muted-foreground">
              GRPO needs a prompt/answer dataset — set prompt_field and answer_field to its columns.
            </p>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="space-y-1.5">
            <Label htmlFor="conversation-field" className="forge-label font-mono">
              conversation_field
            </Label>
            <Input
              id="conversation-field"
              value={config.conversation_field}
              onChange={(e) => onChange({ conversation_field: e.target.value })}
              aria-invalid={config.method !== "grpo" && config.conversation_field.trim() === ""}
              className="h-9 bg-surface-inset font-mono text-xs"
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="test-size" className="forge-label font-mono">
              test_size
            </Label>
            <Input
              id="test-size"
              type="number"
              min={0}
              max={0.99}
              step={0.01}
              value={config.test_size}
              onChange={(e) => {
                const n = Number.parseFloat(e.target.value);
                onChange({ test_size: Number.isNaN(n) ? 0 : n });
              }}
              className="h-9 bg-surface-inset font-mono text-xs"
            />
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <Label htmlFor="max-length" className="forge-label font-mono">
              max_length
            </Label>
            <div className="flex flex-wrap gap-1">
              {MAX_LENGTH_PRESETS.map((len) => {
                const active = config.max_length === len;
                return (
                  <button
                    key={len}
                    type="button"
                    onClick={() => onChange({ max_length: len })}
                    className={
                      active
                        ? "rounded border border-primary bg-primary/15 px-2 py-0.5 font-mono text-[11px] text-primary"
                        : "rounded border border-border bg-surface-inset px-2 py-0.5 font-mono text-[11px] text-muted-foreground hover:text-foreground"
                    }
                  >
                    {len}
                  </button>
                );
              })}
            </div>
          </div>
          <Input
            id="max-length"
            type="number"
            min={128}
            step={1024}
            value={config.max_length}
            onChange={(e) => {
              const n = Number.parseInt(e.target.value, 10);
              onChange({ max_length: Number.isNaN(n) ? 0 : n });
            }}
            className="h-9 bg-surface-inset font-mono text-xs"
          />
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="space-y-1.5">
            <Label htmlFor="num-train-epochs" className="forge-label font-mono">
              num_train_epochs
            </Label>
            <Input
              id="num-train-epochs"
              type="number"
              min={0.1}
              step={0.5}
              value={config.num_train_epochs}
              onChange={(e) => {
                const n = Number.parseFloat(e.target.value);
                onChange({ num_train_epochs: Number.isNaN(n) ? 0 : n });
              }}
              className="h-9 bg-surface-inset font-mono text-xs"
            />
          </div>

          <div className="flex items-center justify-between rounded-md border border-border bg-surface-inset px-3 py-2 sm:self-end sm:h-9">
            <Label htmlFor="packing-toggle" className="forge-label font-mono">
              packing
            </Label>
            <Switch
              id="packing-toggle"
              checked={config.packing}
              onCheckedChange={(checked) => onChange({ packing: checked })}
            />
          </div>
        </div>

        {config.method === "lora" && (
          <div className="space-y-3 rounded-md border border-primary/35 bg-surface-inset/80 p-3">
            <div className="font-mono text-xs font-medium text-primary">use_peft: true</div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label htmlFor="lora-r" className="forge-label font-mono">
                  lora_r
                </Label>
                <Input
                  id="lora-r"
                  type="number"
                  min={0}
                  step={1}
                  value={config.lora_r}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ lora_r: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="lora-alpha" className="forge-label font-mono">
                  lora_alpha
                </Label>
                <Input
                  id="lora-alpha"
                  type="number"
                  min={0}
                  step={1}
                  value={config.lora_alpha}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ lora_alpha: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="lora-dropout" className="forge-label font-mono">
                  lora_dropout
                </Label>
                <Input
                  id="lora-dropout"
                  type="number"
                  min={0}
                  max={0.99}
                  step={0.01}
                  value={config.lora_dropout}
                  onChange={(e) => {
                    const n = Number.parseFloat(e.target.value);
                    onChange({ lora_dropout: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
            </div>
          </div>
        )}

        {config.method === "grpo" && (
          <div className="space-y-3 rounded-md border border-primary/35 bg-surface-inset/80 p-3">
            <div className="font-mono text-xs font-medium text-primary">Async GRPO rollout</div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="space-y-1.5">
                <Label htmlFor="prompt-field" className="forge-label font-mono">
                  prompt_field
                </Label>
                <Input
                  id="prompt-field"
                  value={config.prompt_field}
                  onChange={(e) => onChange({ prompt_field: e.target.value })}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="answer-field" className="forge-label font-mono">
                  answer_field
                </Label>
                <Input
                  id="answer-field"
                  value={config.answer_field}
                  onChange={(e) => onChange({ answer_field: e.target.value })}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="max-prompt-length" className="forge-label font-mono">
                  max_prompt_length <span className="text-muted-foreground">(optional)</span>
                </Label>
                <Input
                  id="max-prompt-length"
                  type="number"
                  min={1}
                  step={128}
                  value={config.max_prompt_length ?? ""}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ max_prompt_length: Number.isNaN(n) ? null : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="environment-type" className="forge-label font-mono">
                  environment_type
                </Label>
                <Select
                  value={config.environment_type.trim() === "" ? "" : config.environment_type}
                  onValueChange={(v) =>
                    onChange({ environment_type: v === UNSET_SELECT_VALUE ? "" : v })
                  }
                >
                  <SelectTrigger
                    id="environment-type"
                    aria-invalid={config.environment_type.trim() === ""}
                    className="h-9 bg-surface-inset font-mono text-xs"
                  >
                    <SelectValue placeholder="Select…" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem
                      value={UNSET_SELECT_VALUE}
                      className="font-mono text-xs text-muted-foreground"
                    >
                      Select…
                    </SelectItem>
                    {GRPO_ENVIRONMENTS.map((env) => (
                      <SelectItem key={env} value={env} className="font-mono text-xs">
                        {env}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-1.5">
                <Label htmlFor="rollout-backend" className="forge-label font-mono">
                  rollout_backend
                </Label>
                <Select
                  value={config.rollout_backend.trim() === "" ? "" : config.rollout_backend}
                  onValueChange={(v) =>
                    onChange({ rollout_backend: v === UNSET_SELECT_VALUE ? "" : v })
                  }
                >
                  <SelectTrigger
                    id="rollout-backend"
                    aria-invalid={config.rollout_backend.trim() === ""}
                    className="h-9 bg-surface-inset font-mono text-xs"
                  >
                    <SelectValue placeholder="Select…" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem
                      value={UNSET_SELECT_VALUE}
                      className="font-mono text-xs text-muted-foreground"
                    >
                      Select…
                    </SelectItem>
                    <SelectItem value="vllm" className="font-mono text-xs">
                      vllm
                    </SelectItem>
                    <SelectItem value="sglang" className="font-mono text-xs">
                      sglang
                    </SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="max-turns" className="forge-label font-mono">
                  max_turns
                </Label>
                <Input
                  id="max-turns"
                  type="number"
                  min={1}
                  step={1}
                  value={config.max_turns}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ max_turns: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="rollout-temperature" className="forge-label font-mono">
                  rollout_temperature
                </Label>
                <Input
                  id="rollout-temperature"
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  value={config.rollout_temperature}
                  onChange={(e) => {
                    const n = Number.parseFloat(e.target.value);
                    onChange({ rollout_temperature: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="rollout-max-tokens" className="forge-label font-mono">
                  rollout_max_tokens
                </Label>
                <Input
                  id="rollout-max-tokens"
                  type="number"
                  min={128}
                  step={512}
                  value={config.rollout_max_tokens}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ rollout_max_tokens: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="num-generations" className="forge-label font-mono">
                  num_generations
                </Label>
                <Input
                  id="num-generations"
                  type="number"
                  min={1}
                  step={1}
                  value={config.num_generations}
                  onChange={(e) => {
                    const n = Number.parseInt(e.target.value, 10);
                    onChange({ num_generations: Number.isNaN(n) ? 0 : n });
                  }}
                  className="h-9 bg-surface-inset font-mono text-xs"
                />
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
