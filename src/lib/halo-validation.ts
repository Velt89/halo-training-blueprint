import type { HaloConfig } from "./halo-config";

export type CheckStatus = "ok" | "warning" | "error";

export interface ValidationCheck {
  id: string;
  status: CheckStatus;
  label: string;
  detail: string;
}

export interface ValidationResult {
  checks: ValidationCheck[];
  errorCount: number;
  warningCount: number;
  canExport: boolean;
  canCopyYaml: boolean;
  summary: string;
}

const VALID_PARALLELISM_PAIRINGS: readonly (readonly string[])[] = [
  [],
  ["EP"],
  ["ETP"],
  ["TP"],
  ["CP"],
  ["PP"],
  ["EP", "TP"],
  ["EP", "CP"],
  ["EP", "ETP"],
  ["PP", "EP"],
  ["PP", "ETP"],
];

export function isValidParallelismPairing(
  ep: number,
  etp: number,
  cp: number,
  tp: number,
  pp: number,
): { valid: boolean; active: string[] } {
  const axes = [
    { name: "EP", value: ep },
    { name: "ETP", value: etp },
    { name: "CP", value: cp },
    { name: "TP", value: tp },
    { name: "PP", value: pp },
  ];
  const activeAxes = new Set(axes.filter((axis) => axis.value > 1).map((axis) => axis.name));
  const active = axes.filter((axis) => axis.value > 1).map((axis) => `${axis.name}${axis.value}`);
  const valid = VALID_PARALLELISM_PAIRINGS.some(
    (pairing) =>
      pairing.length === activeAxes.size && pairing.every((axis) => activeAxes.has(axis)),
  );

  return { valid, active };
}

export function validateHaloConfig(config: HaloConfig): ValidationResult {
  const checks: ValidationCheck[] = [];

  // 1. Model path required
  const hasModelPath = config.model_name_or_path.trim().length > 0;
  if (!hasModelPath) {
    checks.push({
      id: "model_path",
      status: "error",
      label: "Model path required",
      detail: "Set model_name_or_path (e.g. zai-org/GLM-4.7-Flash). Export is disabled until set.",
    });
  } else {
    checks.push({
      id: "model_path",
      status: "ok",
      label: "Model checkpoint set",
      detail: config.model_name_or_path.trim(),
    });
  }

  // 1b. Dataset & SFT/LoRA conversation_field required
  if (config.dataset.trim() === "") {
    checks.push({
      id: "dataset_required",
      status: "error",
      label: "Dataset required",
      detail: "Set dataset (e.g. HuggingFaceH4/ultrachat_200k@train_sft or openai/gsm8k@main).",
    });
  }
  if (
    (config.method === "sft" || config.method === "lora") &&
    config.conversation_field.trim() === ""
  ) {
    checks.push({
      id: "conversation_field_required",
      status: "error",
      label: "conversation_field required",
      detail: "Set conversation_field (e.g. messages) for SFT and LoRA datasets.",
    });
  }

  // 2. Expert parallelism requires routed experts
  if (
    config.architecture === "dense" &&
    (config.expert_parallel_size > 1 || config.expert_tensor_parallel_size > 1)
  ) {
    checks.push({
      id: "expert_parallelism_requires_moe",
      status: "error",
      label: "Expert parallelism needs a MoE model",
      detail:
        "Set expert_parallel_size and expert_tensor_parallel_size to 1, or switch Architecture to MoE.",
    });
  }

  // 3. Expert parallelism divisibility vs GPU count
  const ep = config.expert_parallel_size;
  const gpus = config.gpu_count;
  if (!Number.isInteger(ep) || ep < 1) {
    checks.push({
      id: "ep_divisibility",
      status: "error",
      label: "Invalid expert_parallel_size",
      detail: "expert_parallel_size must be an integer ≥ 1.",
    });
  } else if (ep > gpus) {
    checks.push({
      id: "ep_divisibility",
      status: "error",
      label: "expert_parallel_size exceeds GPU count",
      detail: `expert_parallel_size (${ep}) must be ≤ ${gpus} GPUs.`,
    });
  } else if (gpus % ep !== 0) {
    checks.push({
      id: "ep_divisibility",
      status: "warning",
      label: "EP does not divide GPU count",
      detail: `expert_parallel_size (${ep}) should divide ${gpus} GPUs evenly.`,
    });
  } else {
    checks.push({
      id: "ep_divisibility",
      status: "ok",
      label: "Expert parallelism fits GPU count",
      detail: `EP=${ep} evenly divides ${gpus} ${config.gpu_type} GPU${gpus === 1 ? "" : "s"}.`,
    });
  }

  // 3. Parallelism pairings
  const pairing = isValidParallelismPairing(
    config.expert_parallel_size,
    config.expert_tensor_parallel_size,
    config.context_parallel_size,
    config.tensor_parallel_size,
    config.pipeline_parallel_size,
  );
  if (!pairing.valid) {
    checks.push({
      id: "parallelism_pairing",
      status: "error",
      label: `Invalid parallelism pairing (${pairing.active.join(" + ")})`,
      detail:
        "Halo supports EP, ETP, TP, CP, PP alone, plus EP+TP, EP+CP, EP+ETP, PP+EP, PP+ETP. Other combinations are rejected.",
    });
  } else {
    checks.push({
      id: "parallelism_pairing",
      status: "ok",
      label: "Parallelism pairing valid",
      detail: pairing.active.length === 0 ? "Data parallel (DP/FSDP)" : pairing.active.join(" + "),
    });
  }

  // 4. Parallelism composition within the GPU layout
  const etp = config.expert_tensor_parallel_size;
  const tp = config.tensor_parallel_size;
  const pp = config.pipeline_parallel_size;
  const stageSize = gpus / pp;

  if (pp > 1) {
    const stageAxes = [
      { key: "expert_parallel_size", value: ep },
      { key: "expert_tensor_parallel_size", value: etp },
      { key: "tensor_parallel_size", value: tp },
      { key: "context_parallel_size", value: config.context_parallel_size },
    ];
    for (const axis of stageAxes) {
      if (axis.value > stageSize || stageSize % axis.value !== 0) {
        checks.push({
          id: `pipeline_stage_${axis.key}`,
          status: "error",
          label: "Parallelism does not fit pipeline stage",
          detail: `${axis.key} (${axis.value}) must divide stage_size (${stageSize}) and be ≤ ${stageSize}.`,
        });
      }
    }
  }

  if (ep > 1 && tp > 1 && ep % tp !== 0) {
    checks.push({
      id: "ep_tp_relation",
      status: "error",
      label: "expert_parallel_size must be a multiple of tensor_parallel_size",
      detail: `expert_parallel_size (${ep}) must be divisible by tensor_parallel_size (${tp}) when both are greater than 1.`,
    });
  }

  const epGroupSize = ep * etp;
  const epGroupTarget = pp > 1 ? `stage_size (${stageSize})` : `gpu_count (${gpus})`;
  if (ep > 1) {
    if (epGroupSize > stageSize) {
      checks.push({
        id: "ep_group_fit",
        status: "error",
        label: "EP × ETP does not fit GPU layout",
        detail: `expert_parallel_size × expert_tensor_parallel_size = ${epGroupSize} must be ≤ ${epGroupTarget}.`,
      });
    } else if (stageSize % epGroupSize !== 0) {
      checks.push({
        id: "ep_group_fit",
        status: "warning",
        label: "EP × ETP does not divide GPU layout",
        detail: `expert_parallel_size × expert_tensor_parallel_size = ${epGroupSize} should divide ${epGroupTarget} evenly.`,
      });
    }
  }

  // Additional GPU divisibility checks for ETP / CP / TP / PP
  const otherAxes = [
    { key: "expert_tensor_parallel_size", val: config.expert_tensor_parallel_size },
    { key: "context_parallel_size", val: config.context_parallel_size },
    { key: "tensor_parallel_size", val: config.tensor_parallel_size },
    { key: "pipeline_parallel_size", val: config.pipeline_parallel_size },
  ];
  for (const axis of otherAxes) {
    if (!Number.isInteger(axis.val) || axis.val < 1) {
      checks.push({
        id: `${axis.key}_bounds`,
        status: "error",
        label: `Invalid ${axis.key}`,
        detail: `${axis.key} must be an integer ≥ 1.`,
      });
    } else if (axis.val > gpus) {
      checks.push({
        id: `${axis.key}_div`,
        status: "error",
        label: `${axis.key} exceeds GPU count`,
        detail: `${axis.key} (${axis.val}) must be ≤ ${gpus} GPUs.`,
      });
    } else if (gpus % axis.val !== 0) {
      checks.push({
        id: `${axis.key}_div`,
        status: "warning",
        label: `${axis.key} does not divide GPU count`,
        detail: `${axis.key} (${axis.val}) should divide ${gpus} GPUs evenly.`,
      });
    }
  }

  // 4. Long context warning
  if (config.max_length > 16384 && config.context_parallel_size === 1) {
    checks.push({
      id: "long_context",
      status: "warning",
      label: "Long context — consider context_parallel_size ≥ 2.",
      detail: `max_length is ${config.max_length.toLocaleString("en-US")} with context_parallel_size=1. Halo's GLM-4.7-Flash reference config runs this way on EP8.`,
    });
  } else {
    checks.push({
      id: "long_context",
      status: "ok",
      label: "Sequence length & context parallelism",
      detail: `max_length=${config.max_length.toLocaleString("en-US")}, CP=${config.context_parallel_size}`,
    });
  }

  // 5. GRPO requirements
  if (config.method === "grpo") {
    const missingEnv = config.environment_type.trim() === "";
    const missingBackend = config.rollout_backend.trim() === "";
    if (missingEnv || missingBackend) {
      const missing = [
        missingEnv ? "environment_type" : null,
        missingBackend ? "rollout_backend" : null,
      ].filter(Boolean);
      checks.push({
        id: "grpo_required",
        status: "error",
        label: "GRPO configuration incomplete",
        detail: `Async GRPO requires ${missing.join(" and ")} to be set.`,
      });
    } else {
      checks.push({
        id: "grpo_required",
        status: "ok",
        label: "GRPO environment & rollout ready",
        detail: `${config.environment_type} via ${config.rollout_backend} (${config.max_turns} turns)`,
      });
    }
    if (config.max_turns < 1 || config.rollout_max_tokens < 1 || config.rollout_temperature < 0) {
      checks.push({
        id: "grpo_bounds",
        status: "error",
        label: "Invalid GRPO numeric values",
        detail: "max_turns and rollout_max_tokens must be ≥ 1; rollout_temperature must be ≥ 0.",
      });
    }
  }

  // 6. LoRA / PEFT requirements
  if (config.method === "lora") {
    if (
      config.lora_r <= 0 ||
      config.lora_alpha <= 0 ||
      !Number.isFinite(config.lora_r) ||
      !Number.isFinite(config.lora_alpha)
    ) {
      checks.push({
        id: "peft_params",
        status: "error",
        label: "Invalid LoRA rank or alpha",
        detail: "When use_peft is enabled, lora_r and lora_alpha must both be > 0.",
      });
    } else {
      checks.push({
        id: "peft_params",
        status: "ok",
        label: "LoRA adapter parameters valid",
        detail: `r=${config.lora_r}, alpha=${config.lora_alpha}, dropout=${config.lora_dropout}`,
      });
    }
    if (config.lora_dropout < 0 || config.lora_dropout >= 1) {
      checks.push({
        id: "peft_dropout",
        status: "error",
        label: "Invalid lora_dropout",
        detail: "lora_dropout must be in [0, 1).",
      });
    }
  }

  // 7. Training & data numeric bounds
  const parsedLr = Number(config.learning_rate);
  const invalidTrainingFields: string[] = [];
  if (!Number.isFinite(parsedLr) || parsedLr <= 0) {
    invalidTrainingFields.push("learning_rate (must be > 0)");
  }
  if (
    !Number.isFinite(config.per_device_train_batch_size) ||
    config.per_device_train_batch_size < 1
  ) {
    invalidTrainingFields.push("per_device_train_batch_size (must be ≥ 1)");
  }
  if (
    !Number.isFinite(config.gradient_accumulation_steps) ||
    config.gradient_accumulation_steps < 1
  ) {
    invalidTrainingFields.push("gradient_accumulation_steps (must be ≥ 1)");
  }
  if (!Number.isFinite(config.max_length) || config.max_length < 1) {
    invalidTrainingFields.push("max_length (must be ≥ 1)");
  }
  if (!Number.isFinite(config.num_train_epochs) || config.num_train_epochs <= 0) {
    invalidTrainingFields.push("num_train_epochs (must be > 0)");
  }
  if (!Number.isFinite(config.test_size) || config.test_size < 0 || config.test_size >= 1) {
    invalidTrainingFields.push("test_size (must be in [0, 1))");
  }
  if (!Number.isFinite(config.warmup_steps) || config.warmup_steps < 0) {
    invalidTrainingFields.push("warmup_steps (must be ≥ 0)");
  }
  if (!Number.isFinite(config.save_steps) || config.save_steps < 1) {
    invalidTrainingFields.push("save_steps (must be ≥ 1)");
  }
  if (invalidTrainingFields.length > 0) {
    checks.push({
      id: "training_bounds",
      status: "error",
      label: "Invalid training hyperparameter",
      detail: `Invalid: ${invalidTrainingFields.join(", ")}.`,
    });
  }

  const errorCount = checks.filter((c) => c.status === "error").length;
  const warningCount = checks.filter((c) => c.status === "warning").length;
  const canExport = errorCount === 0;
  const canCopyYaml = hasModelPath;

  const summary =
    errorCount === 0 && warningCount === 0
      ? "Valid — ready to launch"
      : `${errorCount} ${errorCount === 1 ? "error" : "errors"}, ${warningCount} ${warningCount === 1 ? "warning" : "warnings"}`;

  return { checks, errorCount, warningCount, canExport, canCopyYaml, summary };
}
