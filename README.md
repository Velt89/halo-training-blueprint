# Halo Config Forge

**Visual builder for valid [Halo](https://github.com/whitecircle/halo) SFT / LoRA / Async GRPO configs.**

[![Live app](https://img.shields.io/badge/live-halo--training--blueprint.lovable.app-blue)](https://halo-training-blueprint.lovable.app/)

Halo post-training runs are driven by a single YAML config — model, dataset, parallelism layout, hyperparameters — then launched with `halo launch sft config.yaml -n 8`. Hand-writing that YAML means guessing field names and parallelism combinations that Halo only rejects after you've queued the job. Halo Config Forge turns the config into a form: pick a model, a method, and a GPU layout, and watch a valid Halo YAML, a live validation report, and the exact launch command update as you type.

**Try it:** https://halo-training-blueprint.lovable.app/

<img width="1920" height="959" alt="Halo Config Forge" src="https://github.com/user-attachments/assets/51a4361b-2d46-4293-9bd0-9667b47d3dbc" />

## How it works

1. **Model** — Choose from Halo's 20 SFT model families (gptoss, glm4, qwen3, deepseek_v4, ministral3, …), set `model_name_or_path`, and toggle dense/MoE. MoE models reveal `moe_balancing`, `expert_parallel_size`, and `fp32_router`2. **Method** — SFT, LoRA adapter (`use_peft`), or Async GRPO (environment, rollout backend, turns, temperature). Dataset presets plus a custom field; GRPO gets prompt/answer dataset fields.
3. **Hardware & parallelism** — GPU count (1/4/8/16) and type, sliders for EP / ETP / CP / TP / PP with a live GPU topology diagram showing how experts, context chunks, tensor slices, and pipeline stages land on your GPUs — then training hyperparameters.

On the right: syntax-highlighted YAML that updates on every change, a validation panel, and the launch command. **Copy YAML**, **Download `.yaml`**, or **Copy launch command** — then run it inside the Halo Docker container:

```bash
halo launch sft glm47-flash-ep8-sft.yaml -n 8
halo launch grpo/environmental qwen3-4b-instruct-2507-grpo.yaml -n 4
```

## Validation, not vibes

The builder implements Halo's actual config rules and refuses to export configs Halo would reject:

- **Parallelism allowlist** — EP, ETP, TP, CP, PP alone, plus EP+TP, EP+CP, EP+ETP, PP+EP, PP+ETP. Anything else is an error, mirroring Halo's `SUPPORTED_AXIS_SETS`.
- **Layout composition** — every axis must divide the GPU count; axes must fit inside a pipeline stage; EP must be a multiple of TP when both are active; expert parallelism on a dense model is an error.
- **Long-context guidance** — `max_length > 16384` with `context_parallel_size = 1` raises an amber warning to consider CP ≥ 2.
- **Method requirements** — GRPO requires an environment and rollout backend; LoRA requires `lora_r` and `lora_alpha` > 0; an empty `model_name_or_path` or dataset blocks export.
- **Live summary** — "Valid — ready to launch", or "N errors, M warnings", updated on every keystroke. Export stays disabled while errors exist.

Generated YAML uses real Halo field names only, emits parallelism fields only when active, and matches the shape of Halo's own `examples/` configs — including details like list-form `dataset:`, `force_chat_template` paired with `chat_template`, and per-method field sets (GRPO configs never carry SFT-only keys, which Halo's parser rejects).

## Starter templates

| Template | What it shows |
|---|---|
| **GLM-4.7-Flash EP8 SFT** | MoE expert parallelism on 8 GPUs, 30k context, bias-update balancing, `fp32_router` — mirrors Halo's `glm-4.7-flash-ultrachat-ep.yaml` example |
| **gpt-oss-20b EP SFT** | EP8 SFT with the multiturn chat template and per-model auto balancing from Halo's gpt-oss example |
| **Qwen3-4B Async GRPO** | Multi-turn RL with `react_math`, vLLM rollouts, 10 turns, prompt/answer dataset fields |

Save your own config to browser localStorage and restore it later — no account, no backend; configs are generated locally in your browser.

## Tech stack

- **React + TypeScript** (TanStack Start / Vite), Tailwind CSS, shadcn/ui components
- Pure-function config engine (`halo-config`, `halo-validation`, `halo-yaml`) with a Vitest suite covering every validation rule and YAML emission case
- Built with [Lovable](https://lovable.dev)

## About

Built for the **White Circle Halo Competition** (Dec 1–10, 2026), Lovable track. Halo is White Circle's open-source post-training framework for Hugging Face models — SFT, preference tuning, distillation, and async multi-turn RL. This tool is a front-end for its config surface; all training happens in Halo itself.

- Halo: https://github.com/whitecircle/halo
- Live app: https://halo-training-blueprint.lovable.app/
- Author: [@velt](https://github.com/Velt89) (velt.ai)

## Development

```bash
npm install
npm run dev     # local dev server
npm test        # vitest suite (validation + YAML rules)
npm run build   # production build
```
