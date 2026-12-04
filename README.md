# Halo Training Blueprint

# Halo Config Forge — Lovable build prompt

Paste this whole prompt into Lovable as the first message for a new project.

---

Build a web app called **Halo Config Forge** — a visual builder that generates valid Halo post-training YAML configs. Halo is White Circle's open-source post-training framework for Hugging Face models (SFT, preference tuning, distillation, async multi-turn RL). Halo is driven entirely by a single YAML config, then launched with e.g. `halo launch sft config.yaml -n 8`.

## Who it's for
AI engineers who want to post-train a model with Halo but don't want to hand-write the YAML and guess the parallelism layout. The app must be genuinely useful, not a demo shell: every control must change the generated YAML, and the YAML must be valid Halo YAML.

## Layout (single-page app, dark developer-tool aesthetic)
- Top bar: "Halo Config Forge" + subtitle "Visual builder for valid Halo SFT / GRPO configs" + buttons: Load template, Save, Export YAML, Copy launch command.
- Left column (controls, 3 steps):
  1. **Model** — dropdown of model families from Halo's `examples/sft`: gptoss, gemma4, glm4, glm5_next, qwen3, qwen3_5, qwen3_next, qwen4_exp, mistral4, nemotron_h, inkling, inkling2, deepseek_v4, cohere2_moe, bailing, laguna, lfm2, step3p7, zaya. Text field for `model_name_or_path` (e.g. `zai-org/GLM-4.7-Flash`). Toggle: dense vs MoE. If MoE, show `moe_balancing` (bias_update / none) and `expert_parallel_size`.
  2. **Method** — radio: SFT / LoRA adapter / Async GRPO. Dataset picker: `HuggingFaceH4/ultrachat_200k@train_sft`, `whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces`, plus a custom dataset text field. Fields: `conversation_field` (default `messages`), `test_size` (default 0.01), `max_length` (default 30720 for long-context, 4096 / 8192 / 32768 options), `packing` on/off, `num_train_epochs` (default 1.0). If LoRA: `use_peft: true`, `lora_r` (16), `lora_alpha` (32), `lora_dropout` (0.05). If GRPO: `environment_type` dropdown (react_math, react_search, native_math, native_coding, native_combined, swe, codeforces, mcp, qa_search, code_contests, exam_qa), `max_turns` (default 10), `rollout_backend` (vllm / sglang), `rollout_temperature` (default 0.7), `rollout_max_tokens` (default 8192).
  3. **Hardware & parallelism** — GPU count selector: 1 / 4 / 8 / 16. GPU type: H100 / B200 / B300. Sliders/number inputs for `expert_parallel_size`, `context_parallel_size`, `tensor_parallel_size`, `pipeline_parallel_size` (default 1 each except EP). Show a small diagram: GPUs as boxes, with experts / context chunks / tensor slices distributed across them, updating live. Training fields: `per_device_train_batch_size` (default 2), `gradient_accumulation_steps` (default 8), `learning_rate` (default 5e-06), `lr_scheduler_type` (cosine), `warmup_steps` (default 32), `save_steps` (default 1000), `output_dir` (text field), `report_to` (wandb / none), `attn_implementation` (flash_attention_2 / flash_attention_3 / flash_attention_4).
- Right column:
  - **Live YAML preview** in a monospace code block with syntax highlighting, updating on every control change. Buttons: Copy YAML, Download `.yaml`.
  - **Validation panel** — live checks with green / red / amber status, see rules below.
  - **Launch command** — monospace block showing e.g. `halo launch sft glm47-sft.yaml -n 8` (or `halo launch grpo/environmental <file> -n 4` for GRPO), with a Copy button. Note under it: "Run inside the Halo Docker container — see whitecircle/halo README."

## Validation rules (must be implemented, not faked)
- `expert_parallel_size` must be ≤ GPU count and must divide the GPU count evenly; warn if it doesn't.
- Parallelism pairings: EP combines with CP or TP; PP combines with EP or ETP; other pairings are rejected — show an error if the user picks an invalid combination.
- If `max_length` > 16384 and `context_parallel_size` = 1, show an amber warning: "Long context — consider context_parallel_size ≥ 2."
- If method is GRPO, require `environment_type` and `rollout_backend` to be set; show an error otherwise.
- If `use_peft` is on, `lora_r` and `lora_alpha` must be > 0.
- If `model_name_or_path` is empty, show an error and disable Export.
- Show a summary line: "Valid — ready to launch" or "N errors, M warnings" with the counts live.

## Starter templates (preload these 3, selectable from the top bar)
1. **GLM-4.7-Flash EP8 SFT** — `model_name_or_path: zai-org/GLM-4.7-Flash`, `moe_balancing: bias_update`, dataset `HuggingFaceH4/ultrachat_200k@train_sft`, `expert_parallel_size: 8`, `fp32_router: true`, `attn_implementation: flash_attention_2`, `packing: true`, `max_length: 30720`, `per_device_train_batch_size: 2`, `gradient_accumulation_steps: 8`, `learning_rate: 5.0e-06`, `lr_scheduler_type: cosine`, `warmup_steps: 32`, `save_steps: 1000`, `output_dir: checkpoints/glm-4.7-flash-ultrachat-ep`, `use_peft: false`, `chat_template: jinja-templates/glm/glm-chat.jinja`.
2. **gpt-oss-20b EP SFT** — `model_name_or_path: openai/gpt-oss-20b`, SFT, dataset UltraChat, `expert_parallel_size: 8`, `packing: true`, `max_length: 8192`, `learning_rate: 5.0e-06`, cosine, `output_dir: checkpoints/gpt-oss-20b-sft`.
3. **Qwen3-4B Async GRPO** — `model_name_or_path: Qwen/Qwen3-4B-Instruct-2507`, `attn_implementation: flash_attention_2`, `environment_type: react_math`, `max_turns: 10`, `rollout_backend: vllm`, `rollout_temperature: 0.7`, `rollout_max_tokens: 8192`.

## Behaviour details
- No backend, no sign-in, no fake data. All state in the browser; Save stores the current config in localStorage; Load restores it.
- Copy buttons must actually copy to clipboard and show "Copied" feedback. Download must download a real `.yaml` file with the generated content.
- The YAML must use real Halo field names exactly as above. Do not invent field names.
- Responsive: controls stack above the YAML preview on mobile.
- Style: dark background, high contrast, monospace for YAML and commands, clean sans-serif for labels. No purple gradients, no generic hero section, no lorem ipsum. This is a tool, not a landing page.

## Footer
Small line: "Built with Lovable for the Halo Competition (White Circle). Halo: github.com/whitecircle/halo — configs are generated locally in your browser."

This project was built with [Lovable](https://lovable.dev).

**Live app**: https://halo-training-blueprint.lovable.app

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/4e52d943-b133-4d5b-afd0-5e09b4207c58).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
