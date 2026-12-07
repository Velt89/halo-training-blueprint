import { describe, expect, it } from "vitest";
import {
  ATTN_IMPLEMENTATIONS,
  DEFAULT_CONFIG,
  MOE_BALANCING_OPTIONS,
  SAVED_CONFIG_STORAGE_KEY,
  STARTER_TEMPLATES,
  getDefaultAttnForGpuType,
  loadConfigFromStorage,
  normalizeAttnImplementation,
  normalizeMoeBalancing,
  type HaloConfig,
} from "@/lib/halo-config";
import { isValidParallelismPairing, validateHaloConfig } from "@/lib/halo-validation";
import { generateHaloYaml, getConfigFilename, getLaunchCommand } from "@/lib/halo-yaml";

function makeConfig(overrides: Partial<HaloConfig> = {}): HaloConfig {
  return { ...DEFAULT_CONFIG, ...overrides };
}

describe("Halo validation rules", () => {
  it("warns when expert_parallel_size exceeds GPU count or does not divide evenly", () => {
    const tooLarge = validateHaloConfig(makeConfig({ gpu_count: 4, expert_parallel_size: 8 }));
    expect(tooLarge.checks.find((c) => c.id === "ep_divisibility")?.status).toBe("error");
    expect(tooLarge.canExport).toBe(false);

    const nonDivisor = validateHaloConfig(makeConfig({ gpu_count: 8, expert_parallel_size: 3 }));
    expect(nonDivisor.checks.find((c) => c.id === "ep_divisibility")?.status).toBe("warning");
    expect(nonDivisor.checks.find((c) => c.id === "ep_group_fit")?.status).toBe("warning");
    expect(nonDivisor.errorCount).toBe(0);
    expect(nonDivisor.canExport).toBe(true);

    const warningOnly = validateHaloConfig(
      makeConfig({ max_length: 32768, context_parallel_size: 1 }),
    );
    expect(warningOnly.errorCount).toBe(0);
    expect(warningOnly.warningCount).toBeGreaterThan(0);
    expect(warningOnly.canExport).toBe(true);

    const valid = validateHaloConfig(makeConfig({ gpu_count: 8, expert_parallel_size: 8 }));
    expect(valid.checks.find((c) => c.id === "ep_divisibility")?.status).toBe("ok");
  });

  it("accepts only Halo's parallelism pairing allowlist", () => {
    // Arguments: EP, ETP, CP, TP, PP.
    expect(isValidParallelismPairing(1, 1, 1, 1, 1).valid).toBe(true); // none
    expect(isValidParallelismPairing(2, 1, 1, 1, 1).valid).toBe(true); // EP
    expect(isValidParallelismPairing(1, 2, 1, 1, 1).valid).toBe(true); // ETP
    expect(isValidParallelismPairing(1, 1, 1, 2, 1).valid).toBe(true); // TP
    expect(isValidParallelismPairing(1, 1, 2, 1, 1).valid).toBe(true); // CP
    expect(isValidParallelismPairing(1, 1, 1, 1, 2).valid).toBe(true); // PP
    expect(isValidParallelismPairing(4, 1, 2, 1, 1).valid).toBe(true); // EP + CP
    expect(isValidParallelismPairing(4, 1, 1, 2, 1).valid).toBe(true); // EP + TP
    expect(isValidParallelismPairing(4, 2, 1, 1, 1).valid).toBe(true); // EP + ETP
    expect(isValidParallelismPairing(4, 1, 1, 1, 2).valid).toBe(true); // PP + EP
    expect(isValidParallelismPairing(1, 2, 1, 1, 2).valid).toBe(true); // PP + ETP

    expect(isValidParallelismPairing(1, 1, 2, 2, 1).valid).toBe(false); // CP + TP
    expect(isValidParallelismPairing(4, 1, 2, 2, 1).valid).toBe(false); // EP + CP + TP
    expect(isValidParallelismPairing(1, 1, 2, 1, 2).valid).toBe(false); // PP + CP
    expect(isValidParallelismPairing(1, 1, 1, 2, 2).valid).toBe(false); // PP + TP
    expect(isValidParallelismPairing(4, 1, 1, 2, 2).valid).toBe(false); // PP + EP + TP
    expect(isValidParallelismPairing(1, 2, 1, 2, 1).valid).toBe(false); // TP + ETP
    expect(isValidParallelismPairing(1, 2, 2, 1, 1).valid).toBe(false); // ETP + CP
  });

  it("rejects EP+TP+PP and accepts PP+ETP with EP disabled", () => {
    const invalid = validateHaloConfig(
      makeConfig({
        gpu_count: 8,
        expert_parallel_size: 4,
        tensor_parallel_size: 2,
        pipeline_parallel_size: 2,
      }),
    );
    const invalidPairing = invalid.checks.find((check) => check.id === "parallelism_pairing");
    expect(invalidPairing?.status).toBe("error");
    expect(invalidPairing?.detail).toBe(
      "Halo supports EP, ETP, TP, CP, PP alone, plus EP+TP, EP+CP, EP+ETP, PP+EP, PP+ETP. Other combinations are rejected.",
    );

    const valid = validateHaloConfig(
      makeConfig({
        gpu_count: 8,
        expert_parallel_size: 1,
        expert_tensor_parallel_size: 2,
        pipeline_parallel_size: 2,
      }),
    );
    expect(valid.checks.find((check) => check.id === "parallelism_pairing")?.status).toBe("ok");
  });

  it("requires every parallelism axis to fit its pipeline stage", () => {
    const tooLarge = validateHaloConfig(
      makeConfig({ gpu_count: 8, expert_parallel_size: 8, pipeline_parallel_size: 2 }),
    );
    const stageCheck = tooLarge.checks.find(
      (check) => check.id === "pipeline_stage_expert_parallel_size",
    );
    expect(stageCheck?.status).toBe("error");
    expect(stageCheck?.label).toBe("Parallelism does not fit pipeline stage");
    expect(stageCheck?.detail).toContain("expert_parallel_size (8)");
    expect(stageCheck?.detail).toContain("stage_size (4)");
    expect(tooLarge.checks.find((check) => check.id === "ep_group_fit")?.status).toBe("error");
    expect(tooLarge.canExport).toBe(false);

    const fits = validateHaloConfig(
      makeConfig({ gpu_count: 8, expert_parallel_size: 4, pipeline_parallel_size: 2 }),
    );
    expect(fits.errorCount).toBe(0);
    expect(fits.canExport).toBe(true);
  });

  it("requires EP to be a multiple of TP when both are active", () => {
    const invalid = validateHaloConfig(
      makeConfig({ gpu_count: 16, expert_parallel_size: 4, tensor_parallel_size: 8 }),
    );
    const relation = invalid.checks.find((check) => check.id === "ep_tp_relation");
    expect(relation?.status).toBe("error");
    expect(relation?.label).toBe("expert_parallel_size must be a multiple of tensor_parallel_size");

    const valid = validateHaloConfig(
      makeConfig({ gpu_count: 8, expert_parallel_size: 8, tensor_parallel_size: 2 }),
    );
    expect(valid.errorCount).toBe(0);
  });

  it("errors when EP × ETP exceeds the stage or GPU count and warns on non-divisors that fit", () => {
    const exceedsGpus = validateHaloConfig(
      makeConfig({ gpu_count: 8, expert_parallel_size: 4, expert_tensor_parallel_size: 4 }),
    );
    expect(exceedsGpus.checks.find((check) => check.id === "ep_group_fit")?.status).toBe("error");
    expect(exceedsGpus.canExport).toBe(false);

    const exceedsStage = validateHaloConfig(
      makeConfig({
        gpu_count: 8,
        expert_parallel_size: 4,
        expert_tensor_parallel_size: 2,
        pipeline_parallel_size: 2,
      }),
    );
    expect(exceedsStage.checks.find((check) => check.id === "ep_group_fit")?.status).toBe("error");
    expect(exceedsStage.canExport).toBe(false);

    const fitsNonDivisor = validateHaloConfig(
      makeConfig({ gpu_count: 8, expert_parallel_size: 3, expert_tensor_parallel_size: 2 }),
    );
    expect(fitsNonDivisor.checks.find((check) => check.id === "ep_group_fit")?.status).toBe(
      "warning",
    );
    expect(fitsNonDivisor.errorCount).toBe(0);
    expect(fitsNonDivisor.canExport).toBe(true);

    const valid = validateHaloConfig(
      makeConfig({ gpu_count: 8, expert_parallel_size: 4, expert_tensor_parallel_size: 2 }),
    );
    expect(valid.errorCount).toBe(0);
    expect(valid.checks.find((check) => check.id === "ep_group_fit")).toBe(undefined);
    expect(valid.canExport).toBe(true);
  });

  it("rejects expert parallelism on dense models and omits dense EP from YAML", () => {
    const dense = validateHaloConfig(
      makeConfig({ architecture: "dense", expert_parallel_size: 8 }),
    );
    const denseCheck = dense.checks.find((check) => check.id === "expert_parallelism_requires_moe");
    expect(denseCheck?.status).toBe("error");
    expect(denseCheck?.label).toBe("Expert parallelism needs a MoE model");
    expect(denseCheck?.detail).toBe(
      "Set expert_parallel_size and expert_tensor_parallel_size to 1, or switch Architecture to MoE.",
    );

    const denseWithEtp = validateHaloConfig(
      makeConfig({
        architecture: "dense",
        expert_parallel_size: 1,
        expert_tensor_parallel_size: 2,
      }),
    );
    expect(
      denseWithEtp.checks.find((check) => check.id === "expert_parallelism_requires_moe")?.status,
    ).toBe("error");

    const moe = validateHaloConfig(makeConfig({ architecture: "moe", expert_parallel_size: 8 }));
    expect(moe.checks.find((check) => check.id === "expert_parallelism_requires_moe")).toBe(
      undefined,
    );

    expect(
      generateHaloYaml(makeConfig({ architecture: "dense", expert_parallel_size: 8 })),
    ).not.toContain("expert_parallel_size:");
    expect(
      generateHaloYaml(makeConfig({ architecture: "moe", expert_parallel_size: 8 })),
    ).toContain("expert_parallel_size: 8");
  });

  it("warns on long context (> 16384) when context_parallel_size is 1", () => {
    const longCtx = validateHaloConfig(makeConfig({ max_length: 30720, context_parallel_size: 1 }));
    const check = longCtx.checks.find((c) => c.id === "long_context");
    expect(check?.status).toBe("warning");
    expect(check?.label).toBe("Long context — consider context_parallel_size ≥ 2.");
    expect(check?.detail).toContain(
      "Halo's GLM-4.7-Flash reference config runs this way on EP8.",
    );

    const withCp2 = validateHaloConfig(makeConfig({ max_length: 30720, context_parallel_size: 2 }));
    expect(withCp2.checks.find((c) => c.id === "long_context")?.status).toBe("ok");
  });

  it("requires environment_type and rollout_backend for GRPO", () => {
    const missing = validateHaloConfig(
      makeConfig({ method: "grpo", environment_type: "", rollout_backend: "" }),
    );
    expect(missing.checks.find((c) => c.id === "grpo_required")?.status).toBe("error");
    expect(missing.canExport).toBe(false);

    localStorage.setItem(
      SAVED_CONFIG_STORAGE_KEY,
      JSON.stringify({
        ...STARTER_TEMPLATES[2]!.config,
        environment_type: "",
        rollout_backend: "",
      }),
    );
    const loaded = loadConfigFromStorage();
    localStorage.removeItem(SAVED_CONFIG_STORAGE_KEY);
    expect(loaded?.environment_type).toBe("");
    expect(loaded?.rollout_backend).toBe("");
    expect(validateHaloConfig(loaded!).checks.find((c) => c.id === "grpo_required")?.status).toBe(
      "error",
    );

    const valid = validateHaloConfig(
      makeConfig({ method: "grpo", environment_type: "react_math", rollout_backend: "vllm" }),
    );
    expect(valid.checks.find((c) => c.id === "grpo_required")?.status).toBe("ok");
  });

  it("requires lora_r > 0 and lora_alpha > 0 when use_peft (LoRA) is enabled", () => {
    const badR = validateHaloConfig(makeConfig({ method: "lora", lora_r: 0, lora_alpha: 32 }));
    expect(badR.canExport).toBe(false);
    expect(badR.checks.find((c) => c.id === "peft_params")?.status).toBe("error");

    const badAlpha = validateHaloConfig(makeConfig({ method: "lora", lora_r: 16, lora_alpha: 0 }));
    expect(badAlpha.checks.find((c) => c.id === "peft_params")?.status).toBe("error");

    const good = validateHaloConfig(makeConfig({ method: "lora", lora_r: 16, lora_alpha: 32 }));
    expect(good.checks.find((c) => c.id === "peft_params")?.status).toBe("ok");
  });

  it("errors and disables export when model_name_or_path is empty", () => {
    const empty = validateHaloConfig(makeConfig({ model_name_or_path: "   " }));
    expect(empty.checks.find((c) => c.id === "model_path")?.status).toBe("error");
    expect(empty.canExport).toBe(false);
    expect(empty.canCopyYaml).toBe(false);

    const otherError = validateHaloConfig(makeConfig({ method: "lora", lora_r: 0 }));
    expect(otherError.canExport).toBe(false);
    expect(otherError.canCopyYaml).toBe(true);
  });

  it("lists only the offending fields in the training_bounds error detail", () => {
    const res = validateHaloConfig(makeConfig({ learning_rate: "0", save_steps: 0 }));
    const check = res.checks.find((c) => c.id === "training_bounds");
    expect(check?.status).toBe("error");
    expect(check?.detail).toBe("Invalid: learning_rate (must be > 0), save_steps (must be ≥ 1).");
    expect(check?.detail).not.toContain("warmup_steps");
    expect(res.canExport).toBe(false);
  });

  it("errors and blocks export when dataset is empty for any method", () => {
    for (const method of ["sft", "lora", "grpo"] as const) {
      const res = validateHaloConfig(makeConfig({ method, dataset: "   " }));
      const check = res.checks.find((c) => c.id === "dataset_required");
      expect(check?.status).toBe("error");
      expect(check?.label).toBe("Dataset required");
      expect(res.canExport).toBe(false);
    }
  });

  it("requires conversation_field for SFT and LoRA but not GRPO", () => {
    for (const method of ["sft", "lora"] as const) {
      const res = validateHaloConfig(makeConfig({ method, conversation_field: "  " }));
      const check = res.checks.find((c) => c.id === "conversation_field_required");
      expect(check?.status).toBe("error");
      expect(check?.label).toBe("conversation_field required");
      expect(res.canExport).toBe(false);
    }

    const grpo = validateHaloConfig(
      makeConfig({
        method: "grpo",
        architecture: "dense",
        expert_parallel_size: 1,
        conversation_field: "",
      }),
    );
    expect(grpo.checks.find((c) => c.id === "conversation_field_required")).toBe(undefined);
    expect(grpo.canExport).toBe(true);
  });

  it("formats summary line for valid and invalid configs", () => {
    const ready = validateHaloConfig(STARTER_TEMPLATES[1]!.config);
    expect(ready.errorCount).toBe(0);
    expect(ready.warningCount).toBe(0);
    expect(ready.summary).toBe("Valid — ready to launch");

    const glm = validateHaloConfig(STARTER_TEMPLATES[0]!.config);
    expect(glm.errorCount).toBe(0);
    expect(glm.warningCount).toBe(1);
    expect(glm.summary).toBe("0 errors, 1 warning");
  });
});

describe("Halo YAML and launch command generation", () => {
  it("uses starter filenames until the active template is cleared by an edit", () => {
    const glm = STARTER_TEMPLATES[0];
    if (!glm) throw new Error("GLM starter template missing");
    expect(getConfigFilename(glm.config, glm.id)).toBe("glm47-flash-ep8-sft.yaml");
    expect(getLaunchCommand(glm.config, getConfigFilename(glm.config, glm.id))).toBe(
      "halo launch sft glm47-flash-ep8-sft.yaml -n 8",
    );
    expect(getConfigFilename({ ...glm.config, warmup_steps: 33 }, null)).toBe(
      "glm-4-7-flash-sft.yaml",
    );
    for (const template of STARTER_TEMPLATES) {
      const filename = getConfigFilename(template.config, template.id);
      expect(filename).toBe(template.filename);
      expect(getLaunchCommand(template.config, filename)).toContain(` ${template.filename} -n `);
    }
  });

  it("emits exact real Halo YAML keys for GLM-4.7-Flash EP8 SFT starter template", () => {
    const yaml = generateHaloYaml(STARTER_TEMPLATES[0]!.config);
    expect(yaml).toContain("model_name_or_path: zai-org/GLM-4.7-Flash");
    expect(yaml).toContain("moe_balancing: bias_update");
    expect(yaml).toContain("fp32_router: true");
    expect(yaml).toContain(
      "chat_template: jinja-templates/glm/glm-chat.jinja\nforce_chat_template: true",
    );
    expect(yaml).toContain("expert_parallel_size: 8");
    expect(yaml).toContain("attn_implementation: flash_attention_2");
    expect(yaml).toContain("packing: true");
    expect(yaml).toContain("max_length: 30720");
    expect(yaml).toContain("use_peft: false");
    expect(yaml).not.toContain("model_family:");
    expect(yaml).not.toContain("gpu_type:");
  });

  it("emits GRPO fields and grpo/environmental launch command for Qwen3-4B Async GRPO", () => {
    const tpl = STARTER_TEMPLATES[2]!.config;
    const yaml = generateHaloYaml(tpl);
    expect(yaml).toContain("model_name_or_path: Qwen/Qwen3-4B-Instruct-2507");
    expect(yaml).toContain("dataset:\n  - openai/gsm8k@main");
    expect(yaml).toContain("environment_type: react_math");
    expect(yaml).toContain("max_turns: 10");
    expect(yaml).toContain("rollout_backend: vllm");
    expect(yaml).toContain("rollout_temperature: 0.7");
    expect(yaml).toContain("rollout_max_tokens: 8192");
    expect(yaml).toContain("prompt_field: question");
    expect(yaml).toContain("answer_field: answer");
    expect(yaml).toContain("test_size: 0.05");
    expect(yaml).toContain("num_generations: 4");
    expect(yaml).not.toContain("conversation_field:");
    expect(yaml).not.toContain("max_length:");
    expect(yaml).not.toContain("packing:");
    expect(yaml).not.toContain("max_prompt_length:");
    expect(yaml).not.toContain("chat_template:");
    expect(yaml).not.toContain("force_chat_template:");
    expect(getLaunchCommand(tpl)).toBe(
      "halo launch grpo/environmental qwen3-4b-instruct-2507-grpo.yaml -n 4",
    );
  });

  it("emits chat_template and force_chat_template for gpt-oss-20b and omits both when empty", () => {
    const gptOssYaml = generateHaloYaml(STARTER_TEMPLATES[1]!.config);
    expect(gptOssYaml).toContain(
      "chat_template: jinja-templates/gpt-oss/gpt-oss-multiturn.jinja\nforce_chat_template: true",
    );
    expect(gptOssYaml).not.toContain("moe_balancing:");

    const noTemplateYaml = generateHaloYaml(makeConfig({ chat_template: "   " }));
    expect(noTemplateYaml).not.toContain("chat_template:");
    expect(noTemplateYaml).not.toContain("force_chat_template:");
  });

  it("emits max_prompt_length for GRPO only when it is set", () => {
    const withPromptLimit = generateHaloYaml(
      makeConfig({ method: "grpo", max_prompt_length: 4096 }),
    );
    expect(withPromptLimit).toContain("max_prompt_length: 4096");

    const withoutPromptLimit = generateHaloYaml(makeConfig({ method: "grpo" }));
    expect(withoutPromptLimit).not.toContain("max_prompt_length:");
  });

  it("emits sft launch command with GPU count for SFT and LoRA", () => {
    expect(getLaunchCommand(STARTER_TEMPLATES[1]!.config)).toBe(
      "halo launch sft gpt-oss-20b-sft.yaml -n 8",
    );
    const loraYaml = generateHaloYaml(
      makeConfig({ method: "lora", lora_r: 16, lora_alpha: 32, lora_dropout: 0.05 }),
    );
    expect(loraYaml).toContain("use_peft: true");
    expect(loraYaml).toContain("lora_r: 16");
    expect(loraYaml).toContain("lora_alpha: 32");
    expect(loraYaml).toContain("lora_dropout: 0.05");
  });
});

describe("expert tensor parallelism", () => {
  it("defaults to 1 and fills that default when loading an older saved config", () => {
    expect(DEFAULT_CONFIG.expert_tensor_parallel_size).toBe(1);
    localStorage.setItem(
      SAVED_CONFIG_STORAGE_KEY,
      JSON.stringify({ model_name_or_path: "Qwen/Qwen3-4B-Instruct-2507" }),
    );
    expect(loadConfigFromStorage()?.expert_tensor_parallel_size).toBe(1);
    localStorage.removeItem(SAVED_CONFIG_STORAGE_KEY);
  });

  it("emits expert_tensor_parallel_size in YAML only when greater than 1", () => {
    expect(generateHaloYaml(makeConfig())).not.toContain("expert_tensor_parallel_size:");
    expect(generateHaloYaml(makeConfig({ expert_tensor_parallel_size: 2 }))).toContain(
      "expert_tensor_parallel_size: 2",
    );
  });
});

describe("attn_implementation values", () => {
  it("offers only the flash-attention values Halo accepts", () => {
    expect([...ATTN_IMPLEMENTATIONS]).toEqual([
      "flash_attention_2",
      "flash_attention_3",
      "flash_attention_4",
    ]);
    expect(ATTN_IMPLEMENTATIONS).not.toContain("flash_attention_4_hybrid");
  });

  it("maps the removed flash_attention_4_hybrid onto flash_attention_4", () => {
    expect(normalizeAttnImplementation("flash_attention_4_hybrid")).toBe("flash_attention_4");
    expect(normalizeAttnImplementation("flash_attention_3")).toBe("flash_attention_3");
    expect(normalizeAttnImplementation("flash_attention_4")).toBe("flash_attention_4");
    expect(normalizeAttnImplementation(undefined)).toBe(DEFAULT_CONFIG.attn_implementation);
    expect(normalizeAttnImplementation("sdpa")).toBe(DEFAULT_CONFIG.attn_implementation);
  });

  it("repairs a saved config that still holds flash_attention_4_hybrid on load", () => {
    localStorage.setItem(
      SAVED_CONFIG_STORAGE_KEY,
      JSON.stringify({ ...DEFAULT_CONFIG, attn_implementation: "flash_attention_4_hybrid" }),
    );
    const loaded = loadConfigFromStorage();
    expect(loaded?.attn_implementation).toBe("flash_attention_4");
    localStorage.removeItem(SAVED_CONFIG_STORAGE_KEY);
  });

  it("writes flash_attention_4 into the YAML when selected", () => {
    expect(generateHaloYaml(makeConfig({ attn_implementation: "flash_attention_4" }))).toContain(
      "attn_implementation: flash_attention_4",
    );
    expect(generateHaloYaml(makeConfig({ attn_implementation: "flash_attention_3" }))).toContain(
      "attn_implementation: flash_attention_3",
    );
  });

  it("defaults Blackwell GPUs (B200/B300) to flash_attention_4 and H100 to flash_attention_2", () => {
    expect(getDefaultAttnForGpuType("B200")).toBe("flash_attention_4");
    expect(getDefaultAttnForGpuType("B300")).toBe("flash_attention_4");
    expect(getDefaultAttnForGpuType("H100")).toBe("flash_attention_2");
  });
});

describe("moe_balancing values", () => {
  it("offers all five Halo moe_balancing modes in order", () => {
    expect([...MOE_BALANCING_OPTIONS]).toEqual([
      "auto",
      "bias_update",
      "bias_update_transient",
      "aux_loss",
      "none",
    ]);
    expect(normalizeMoeBalancing(undefined)).toBe("auto");
    expect(normalizeMoeBalancing("bias_update_transient")).toBe("bias_update_transient");
    expect(normalizeMoeBalancing("aux_loss")).toBe("aux_loss");
  });

  it("omits moe_balancing in YAML when auto and emits it for explicit modes", () => {
    expect(
      generateHaloYaml(makeConfig({ architecture: "moe", moe_balancing: "auto" })),
    ).not.toContain("moe_balancing:");

    for (const mode of ["bias_update", "bias_update_transient", "aux_loss", "none"] as const) {
      expect(
        generateHaloYaml(makeConfig({ architecture: "moe", moe_balancing: mode })),
      ).toContain(`moe_balancing: ${mode}`);
    }
  });

  it("uses auto on gpt-oss-20b template and keeps bias_update on GLM-4.7-Flash", () => {
    const glm = STARTER_TEMPLATES[0]!.config;
    expect(glm.moe_balancing).toBe("bias_update");
    expect(generateHaloYaml(glm)).toContain("moe_balancing: bias_update");

    const gptOss = STARTER_TEMPLATES[1]!.config;
    expect(gptOss.moe_balancing).toBe("auto");
    expect(generateHaloYaml(gptOss)).not.toContain("moe_balancing:");
  });
});
