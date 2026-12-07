import { STARTER_TEMPLATES, type HaloConfig } from "./halo-config";

function formatYamlString(value: string): string {
  const trimmed = value.trim();
  if (trimmed === "") return '""';
  if (
    /^[a-zA-Z0-9._/@-]+$/.test(trimmed) &&
    trimmed !== "true" &&
    trimmed !== "false" &&
    trimmed !== "null" &&
    trimmed !== "none" &&
    Number.isNaN(Number(trimmed))
  ) {
    return trimmed;
  }
  if (trimmed === "none") return "none";
  return JSON.stringify(trimmed);
}

function formatFloat(value: number, minDecimals = 1): string {
  if (!Number.isFinite(value)) return "0";
  const s = String(value);
  if (s.includes(".") || s.includes("e")) return s;
  return value.toFixed(minDecimals);
}

export function getConfigFilename(config: HaloConfig, activeTemplateId: string | null = null): string {
  const template = STARTER_TEMPLATES.find((item) => item.id === activeTemplateId);
  if (template) return template.filename;
  const raw = config.model_name_or_path.trim();
  const tail = raw.includes("/") ? (raw.split("/").pop() ?? raw) : raw;
  const slug = tail
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  const base = slug || "halo-config";
  const suffix = config.method === "grpo" ? "grpo" : config.method === "lora" ? "lora" : "sft";
  return `${base}-${suffix}.yaml`;
}

export function getLaunchCommand(config: HaloConfig, filename = getConfigFilename(config)): string {
  const subcommand = config.method === "grpo" ? "grpo/environmental" : "sft";
  return `halo launch ${subcommand} ${filename} -n ${config.gpu_count}`;
}

export function generateHaloYaml(config: HaloConfig): string {
  const lines: string[] = [];

  // Model
  lines.push("# Model");
  lines.push(`model_name_or_path: ${formatYamlString(config.model_name_or_path)}`);
  lines.push(`attn_implementation: ${formatYamlString(config.attn_implementation)}`);
  if (config.chat_template.trim() !== "") {
    lines.push(`chat_template: ${formatYamlString(config.chat_template)}`);
    lines.push("force_chat_template: true");
  }
  if (config.architecture === "moe") {
    if (config.moe_balancing !== "auto") {
      lines.push(`moe_balancing: ${formatYamlString(config.moe_balancing)}`);
    }
    if (config.fp32_router) {
      lines.push("fp32_router: true");
    }
  }

  // Method-specific: PEFT or Async GRPO
  if (config.method === "sft") {
    lines.push("");
    lines.push("# PEFT");
    lines.push("use_peft: false");
  } else if (config.method === "lora") {
    lines.push("");
    lines.push("# PEFT (LoRA)");
    lines.push("use_peft: true");
    lines.push(`lora_r: ${config.lora_r}`);
    lines.push(`lora_alpha: ${config.lora_alpha}`);
    lines.push(`lora_dropout: ${config.lora_dropout}`);
  } else if (config.method === "grpo") {
    lines.push("");
    lines.push("# Async GRPO");
    if (config.environment_type.trim() !== "") {
      lines.push(`environment_type: ${formatYamlString(config.environment_type)}`);
    }
    lines.push(`max_turns: ${config.max_turns}`);
    if (config.rollout_backend.trim() !== "") {
      lines.push(`rollout_backend: ${formatYamlString(config.rollout_backend)}`);
    }
    lines.push(`rollout_temperature: ${formatFloat(config.rollout_temperature)}`);
    lines.push(`rollout_max_tokens: ${config.rollout_max_tokens}`);
  }

  // Data
  lines.push("");
  lines.push("# Data");
  if (config.dataset.trim() !== "") {
    lines.push("dataset:");
    lines.push(`  - ${formatYamlString(config.dataset)}`);
  }
  if (config.method === "grpo") {
    lines.push(`prompt_field: ${formatYamlString(config.prompt_field)}`);
    lines.push(`answer_field: ${formatYamlString(config.answer_field)}`);
    lines.push(`test_size: ${config.test_size}`);
    if (config.max_prompt_length != null) {
      lines.push(`max_prompt_length: ${config.max_prompt_length}`);
    }
    lines.push(`num_train_epochs: ${formatFloat(config.num_train_epochs)}`);
    lines.push(`num_generations: ${config.num_generations}`);
  } else {
    lines.push(`conversation_field: ${formatYamlString(config.conversation_field)}`);
    lines.push(`test_size: ${config.test_size}`);
    lines.push(`max_length: ${config.max_length}`);
    lines.push(`packing: ${config.packing ? "true" : "false"}`);
    lines.push(`num_train_epochs: ${formatFloat(config.num_train_epochs)}`);
  }

  // Parallelism
  const parallelLines: string[] = [];
  if (config.architecture === "moe") {
    parallelLines.push(`expert_parallel_size: ${config.expert_parallel_size}`);
  }
  if (config.expert_tensor_parallel_size > 1) {
    parallelLines.push(`expert_tensor_parallel_size: ${config.expert_tensor_parallel_size}`);
  }
  if (config.context_parallel_size > 1) {
    parallelLines.push(`context_parallel_size: ${config.context_parallel_size}`);
  }
  if (config.tensor_parallel_size > 1) {
    parallelLines.push(`tensor_parallel_size: ${config.tensor_parallel_size}`);
  }
  if (config.pipeline_parallel_size > 1) {
    parallelLines.push(`pipeline_parallel_size: ${config.pipeline_parallel_size}`);
  }
  if (parallelLines.length > 0) {
    lines.push("");
    lines.push("# Parallelism");
    lines.push(...parallelLines);
  }

  // Training
  lines.push("");
  lines.push("# Training");
  lines.push(`per_device_train_batch_size: ${config.per_device_train_batch_size}`);
  lines.push(`gradient_accumulation_steps: ${config.gradient_accumulation_steps}`);
  lines.push(`learning_rate: ${config.learning_rate.trim() || "5.0e-06"}`);
  lines.push(`lr_scheduler_type: ${formatYamlString(config.lr_scheduler_type)}`);
  lines.push(`warmup_steps: ${config.warmup_steps}`);
  lines.push(`save_steps: ${config.save_steps}`);
  lines.push(`output_dir: ${formatYamlString(config.output_dir)}`);
  lines.push(`report_to: ${formatYamlString(config.report_to)}`);

  return lines.join("\n") + "\n";
}

export type YamlTokenKind = "comment" | "key" | "punct" | "bool" | "number" | "string" | "plain";

export interface YamlToken {
  kind: YamlTokenKind;
  text: string;
}

function classifyValue(val: string): YamlTokenKind {
  const trimmed = val.trim();
  if (trimmed === "true" || trimmed === "false") return "bool";
  if (/^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(trimmed)) return "number";
  return "string";
}

export function tokenizeYamlLine(line: string): YamlToken[] {
  if (line.trim() === "") return [{ kind: "plain", text: line }];
  if (line.trimStart().startsWith("#")) {
    return [{ kind: "comment", text: line }];
  }
  const listMatch = /^(\s*-\s+)(.*)$/.exec(line);
  if (listMatch) {
    const prefix = listMatch[1] ?? "";
    const value = listMatch[2] ?? "";
    return [
      { kind: "punct", text: prefix },
      { kind: classifyValue(value), text: value },
    ];
  }
  const kvMatch = /^([a-zA-Z0-9_]+)(:)(\s*)(.*)$/.exec(line);
  if (kvMatch) {
    const key = kvMatch[1] ?? "";
    const colon = kvMatch[2] ?? ":";
    const space = kvMatch[3] ?? "";
    const value = kvMatch[4] ?? "";
    const tokens: YamlToken[] = [
      { kind: "key", text: key },
      { kind: "punct", text: colon + space },
    ];
    if (value !== "") {
      tokens.push({ kind: classifyValue(value), text: value });
    }
    return tokens;
  }
  return [{ kind: "plain", text: line }];
}
