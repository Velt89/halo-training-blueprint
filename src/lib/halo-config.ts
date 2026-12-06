export const MODEL_FAMILIES = [
  { id: "gptoss", label: "gptoss", defaultArchitecture: "moe" as const },
  { id: "gemma4", label: "gemma4", defaultArchitecture: "dense" as const },
  { id: "glm4", label: "glm4", defaultArchitecture: "moe" as const },
  { id: "glm5_next", label: "glm5_next", defaultArchitecture: "moe" as const },
  { id: "qwen3", label: "qwen3", defaultArchitecture: "dense" as const },
  { id: "qwen3_5", label: "qwen3_5", defaultArchitecture: "dense" as const },
  { id: "qwen3_next", label: "qwen3_next", defaultArchitecture: "moe" as const },
  { id: "qwen4_exp", label: "qwen4_exp", defaultArchitecture: "moe" as const },
  { id: "mistral4", label: "mistral4", defaultArchitecture: "moe" as const },
  { id: "ministral3", label: "ministral3", defaultArchitecture: "dense" as const },
  { id: "nemotron_h", label: "nemotron_h", defaultArchitecture: "moe" as const },
  { id: "inkling", label: "inkling", defaultArchitecture: "dense" as const },
  { id: "inkling2", label: "inkling2", defaultArchitecture: "dense" as const },
  { id: "deepseek_v4", label: "deepseek_v4", defaultArchitecture: "moe" as const },
  { id: "cohere2_moe", label: "cohere2_moe", defaultArchitecture: "moe" as const },
  { id: "bailing", label: "bailing", defaultArchitecture: "moe" as const },
  { id: "laguna", label: "laguna", defaultArchitecture: "dense" as const },
  { id: "lfm2", label: "lfm2", defaultArchitecture: "dense" as const },
  { id: "step3p7", label: "step3p7", defaultArchitecture: "moe" as const },
  { id: "zaya", label: "zaya", defaultArchitecture: "dense" as const },
] as const;

export type ModelFamily = (typeof MODEL_FAMILIES)[number]["id"];
export type ModelArchitecture = "dense" | "moe";
export const MOE_BALANCING_OPTIONS = [
  "auto",
  "bias_update",
  "bias_update_transient",
  "aux_loss",
  "none",
] as const;
export type MoeBalancing = (typeof MOE_BALANCING_OPTIONS)[number];
export type TrainingMethod = "sft" | "lora" | "grpo";
export type RolloutBackend = "vllm" | "sglang";
export type GpuCount = 1 | 4 | 8 | 16;
export type GpuType = "H100" | "B200" | "B300";
export type ReportTo = "wandb" | "none";
export type AttnImplementation = "flash_attention_2" | "flash_attention_3" | "flash_attention_4";

export const ATTN_IMPLEMENTATIONS: readonly AttnImplementation[] = [
  "flash_attention_2",
  "flash_attention_3",
  "flash_attention_4",
];

/** Halo never accepted this key; configs saved before the fix map onto flash_attention_4. */
const LEGACY_ATTN_IMPLEMENTATIONS: Record<string, AttnImplementation> = {
  flash_attention_4_hybrid: "flash_attention_4",
};

export const PRESET_DATASETS = [
  "HuggingFaceH4/ultrachat_200k@train_sft",
  "whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces",
] as const;

export const GRPO_ENVIRONMENTS = [
  "react_math",
  "react_search",
  "native_math",
  "native_coding",
  "native_combined",
  "swe",
  "codeforces",
  "mcp",
  "qa_search",
  "code_contests",
  "exam_qa",
] as const;

export type GrpoEnvironment = (typeof GRPO_ENVIRONMENTS)[number];

export const MAX_LENGTH_PRESETS = [4096, 8192, 30720, 32768] as const;
export const GPU_COUNTS: readonly GpuCount[] = [1, 4, 8, 16];
export const GPU_TYPES: readonly GpuType[] = ["H100", "B200", "B300"];
export const LR_SCHEDULERS = ["cosine", "linear", "constant", "constant_with_warmup"] as const;

export interface HaloConfig {
  // Step 1: Model
  model_family: ModelFamily;
  model_name_or_path: string;
  architecture: ModelArchitecture;
  moe_balancing: MoeBalancing;
  fp32_router: boolean;
  chat_template: string;

  // Step 2: Method & Data
  method: TrainingMethod;
  dataset: string;
  conversation_field: string;
  test_size: number;
  max_length: number;
  packing: boolean;
  num_train_epochs: number;

  // LoRA (PEFT)
  lora_r: number;
  lora_alpha: number;
  lora_dropout: number;

  // Async GRPO
  environment_type: string;
  max_turns: number;
  rollout_backend: string;
  rollout_temperature: number;
  rollout_max_tokens: number;
  prompt_field: string;
  answer_field: string;
  num_generations: number;
  max_prompt_length?: number | null;

  // Step 3: Hardware & Parallelism
  gpu_count: GpuCount;
  gpu_type: GpuType;
  expert_parallel_size: number;
  expert_tensor_parallel_size: number;
  context_parallel_size: number;
  tensor_parallel_size: number;
  pipeline_parallel_size: number;

  // Training
  per_device_train_batch_size: number;
  gradient_accumulation_steps: number;
  learning_rate: string;
  lr_scheduler_type: string;
  warmup_steps: number;
  save_steps: number;
  output_dir: string;
  report_to: ReportTo;
  attn_implementation: AttnImplementation;
}

export interface HaloTemplate {
  id: string;
  name: string;
  summary: string;
  filename: string;
  config: HaloConfig;
}

export const STARTER_TEMPLATES: readonly HaloTemplate[] = [
  {
    id: "glm47-flash-ep8-sft",
    name: "GLM-4.7-Flash EP8 SFT",
    summary: "MoE · 8 GPUs · EP8 · 30k context",
    filename: "glm47-flash-ep8-sft.yaml",
    config: {
      model_family: "glm4",
      model_name_or_path: "zai-org/GLM-4.7-Flash",
      architecture: "moe",
      moe_balancing: "bias_update",
      fp32_router: true,
      chat_template: "jinja-templates/glm/glm-chat.jinja",
      method: "sft",
      dataset: "HuggingFaceH4/ultrachat_200k@train_sft",
      conversation_field: "messages",
      test_size: 0.01,
      max_length: 30720,
      packing: true,
      num_train_epochs: 1.0,
      lora_r: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      environment_type: "react_math",
      max_turns: 10,
      rollout_backend: "vllm",
      rollout_temperature: 0.7,
      rollout_max_tokens: 8192,
      prompt_field: "prompt",
      answer_field: "answer",
      num_generations: 4,
      gpu_count: 8,
      gpu_type: "H100",
      expert_parallel_size: 8,
      expert_tensor_parallel_size: 1,
      context_parallel_size: 1,
      tensor_parallel_size: 1,
      pipeline_parallel_size: 1,
      per_device_train_batch_size: 2,
      gradient_accumulation_steps: 8,
      learning_rate: "5.0e-06",
      lr_scheduler_type: "cosine",
      warmup_steps: 32,
      save_steps: 1000,
      output_dir: "checkpoints/glm-4.7-flash-ultrachat-ep",
      report_to: "wandb",
      attn_implementation: "flash_attention_2",
    },
  },
  {
    id: "gpt-oss-20b-ep-sft",
    name: "gpt-oss-20b EP SFT",
    summary: "MoE · 8 GPUs · EP8 · 8k context",
    filename: "gpt-oss-20b-ep-sft.yaml",
    config: {
      model_family: "gptoss",
      model_name_or_path: "openai/gpt-oss-20b",
      architecture: "moe",
      moe_balancing: "auto",
      fp32_router: false,
      chat_template: "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
      method: "sft",
      dataset: "HuggingFaceH4/ultrachat_200k@train_sft",
      conversation_field: "messages",
      test_size: 0.01,
      max_length: 8192,
      packing: true,
      num_train_epochs: 1.0,
      lora_r: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      environment_type: "react_math",
      max_turns: 10,
      rollout_backend: "vllm",
      rollout_temperature: 0.7,
      rollout_max_tokens: 8192,
      prompt_field: "prompt",
      answer_field: "answer",
      num_generations: 4,
      gpu_count: 8,
      gpu_type: "H100",
      expert_parallel_size: 8,
      expert_tensor_parallel_size: 1,
      context_parallel_size: 1,
      tensor_parallel_size: 1,
      pipeline_parallel_size: 1,
      per_device_train_batch_size: 2,
      gradient_accumulation_steps: 8,
      learning_rate: "5.0e-06",
      lr_scheduler_type: "cosine",
      warmup_steps: 32,
      save_steps: 1000,
      output_dir: "checkpoints/gpt-oss-20b-sft",
      report_to: "wandb",
      attn_implementation: "flash_attention_2",
    },
  },
  {
    id: "qwen3-4b-async-grpo",
    name: "Qwen3-4B Async GRPO",
    summary: "Dense · 4 GPUs · react_math · vllm",
    filename: "qwen3-4b-async-grpo.yaml",
    config: {
      model_family: "qwen3",
      model_name_or_path: "Qwen/Qwen3-4B-Instruct-2507",
      architecture: "dense",
      moe_balancing: "auto",
      fp32_router: false,
      chat_template: "",
      method: "grpo",
      dataset: "openai/gsm8k@main",
      conversation_field: "messages",
      test_size: 0.05,
      max_length: 8192,
      packing: false,
      num_train_epochs: 1.0,
      lora_r: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      environment_type: "react_math",
      max_turns: 10,
      rollout_backend: "vllm",
      rollout_temperature: 0.7,
      rollout_max_tokens: 8192,
      prompt_field: "question",
      answer_field: "answer",
      num_generations: 4,
      gpu_count: 4,
      gpu_type: "H100",
      expert_parallel_size: 1,
      expert_tensor_parallel_size: 1,
      context_parallel_size: 1,
      tensor_parallel_size: 1,
      pipeline_parallel_size: 1,
      per_device_train_batch_size: 2,
      gradient_accumulation_steps: 8,
      learning_rate: "5.0e-06",
      lr_scheduler_type: "cosine",
      warmup_steps: 32,
      save_steps: 1000,
      output_dir: "checkpoints/qwen3-4b-grpo",
      report_to: "wandb",
      attn_implementation: "flash_attention_2",
    },
  },
];

export const DEFAULT_CONFIG: HaloConfig = STARTER_TEMPLATES[0]!.config;

export const SAVED_CONFIG_STORAGE_KEY = "halo-config-forge:saved-config:v1";
const STORAGE_KEY = SAVED_CONFIG_STORAGE_KEY;

export function saveConfigToStorage(config: HaloConfig): boolean {
  if (typeof window === "undefined") return false;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
    return true;
  } catch {
    return false;
  }
}

export function loadConfigFromStorage(): HaloConfig | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const parsedObj = parsed as Partial<HaloConfig>;
    const merged = { ...DEFAULT_CONFIG, ...parsedObj };
    return {
      ...merged,
      moe_balancing: normalizeMoeBalancing(parsedObj.moe_balancing),
      attn_implementation: normalizeAttnImplementation(merged.attn_implementation),
    };
  } catch {
    return null;
  }
}

export function normalizeMoeBalancing(value: unknown): MoeBalancing {
  if (typeof value === "string" && (MOE_BALANCING_OPTIONS as readonly string[]).includes(value)) {
    return value as MoeBalancing;
  }
  return "auto";
}

export function normalizeAttnImplementation(value: unknown): AttnImplementation {
  if (typeof value === "string") {
    const mapped = LEGACY_ATTN_IMPLEMENTATIONS[value];
    if (mapped) return mapped;
    if ((ATTN_IMPLEMENTATIONS as readonly string[]).includes(value))
      return value as AttnImplementation;
  }
  return DEFAULT_CONFIG.attn_implementation;
}

export function getDefaultAttnForGpuType(gpuType: GpuType): AttnImplementation {
  return gpuType === "B200" || gpuType === "B300" ? "flash_attention_4" : "flash_attention_2";
}
