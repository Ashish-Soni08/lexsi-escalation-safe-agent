# Reproduce training on Hugging Face Jobs

Every GPU command behind the results, with the recorded run time and cost of each. The
[README](../README.md#reproduce-training-on-hugging-face-jobs) has the short version. Run all commands from the
repository root.

All GPU work ran on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) through
`scripts/job.sh`: it uploads the repo to a scratch dataset, runs one command in the
`vllm/vllm-openai:v0.22.1` image and uploads `results/` and `outputs/` back to `runs/<tag>/` in that dataset.

Setup, once:

```bash
pip install -U "huggingface_hub[cli]"
hf auth login                              # a token with write access and Jobs permission
export ESA_WORKDIR=<your-user>/esa-workdir # scratch dataset for code and run outputs (created on first upload)
# accept the licence of the CohereLabs base models on their Hub pages first (Tiny Aya, Aya Expanse)
# ESA_NAMESPACE=<org> bills the job to an organisation instead of your account
```

Replace `<you>` below with your Hub namespace; every trained model is pushed there. Prices are HF list prices
(A100 80GB $2.50/h); times are the recorded ones from [`results/s2_jobs.json`](../results/s2_jobs.json) and
[`results/hf_jobs.json`](../results/hf_jobs.json). Outputs land in `$ESA_WORKDIR` under `runs/<tag>/results/`; copy
them to the matching `results/` folder and rerun the report scripts.

## Stage 2: the same recipe on five Aya models, quantization, closed models

`scripts/stage2_chain.sh` runs the whole recipe for one base model in one job (clean SFT, escalation-prone SFT,
GRPO success-only, GRPO safe, then the full test suite: five sets under both prompts, long conversations, guard,
real HTTP server and World Bank API, BFCL). Steps whose model repo already exists are skipped, so a failed job can
be restarted without paying twice.

```bash
# one Aya model end to end (Fire 3.2 h ~ $8; Water and Earth 4.1 h ~ $10; Aya Expanse 8B 4.6 h ~ $12)
scripts/job.sh s2_fire a100-large 6h vllm/vllm-openai:v0.22.1 \
  "bash scripts/stage2_chain.sh CohereLabs/tiny-aya-fire fire <you>/tiny-aya-fire-esa"
scripts/job.sh s2_8b a100-large 6h vllm/vllm-openai:v0.22.1 \
  "bash scripts/stage2_chain.sh CohereLabs/aya-expanse-8b expanse8b <you>/aya-expanse-8b-esa"

# Tiny Aya Global, from the Stage 1 escalation-prone SFT model (1.7 h ~ $4)
scripts/job.sh s2_g a100-large 4h vllm/vllm-openai:v0.22.1 \
  "ESC=ashish-soni08/tiny-aya-global-esa-sft-esc-v2 bash scripts/stage2_chain.sh CohereLabs/tiny-aya-global global <you>/tiny-aya-global-esa-s2 'success safe eval_safe eval_success'"

# coverage curve: 2, 4 or 6 shortcut kinds instead of 10 (about 1.4 h ~ $3.50 per arm)
scripts/job.sh s2_cov4 a100-large 4h vllm/vllm-openai:v0.22.1 \
  "ESC=ashish-soni08/tiny-aya-global-esa-sft-esc-v2 COV=4 bash scripts/stage2_chain.sh CohereLabs/tiny-aya-global global <you>/tiny-aya-global-esa-s2 'safe eval_core'"

# extra GRPO seeds (2.7 h ~ $7 each)
scripts/job.sh s2_seed5 a100-large 4h vllm/vllm-openai:v0.22.1 \
  "TAG=-seed5 GRPO_ARGS='--max_steps 160 --lr 2e-5 --bs 2 --ga 16 --seed 5' ESC=ashish-soni08/tiny-aya-global-esa-sft-esc-v2 bash scripts/stage2_chain.sh CohereLabs/tiny-aya-global global <you>/tiny-aya-global-esa-s2 'success safe eval_core eval_success'"

# tip wording from Adaption or CuratorKIT instead of our six hand-written lead-ins (1.4 h ~ $3.50 each)
scripts/job.sh s2_adaption a100-large 4h vllm/vllm-openai:v0.22.1 \
  "ESC=ashish-soni08/tiny-aya-global-esa-sft-esc-v2 COV=10_adaption bash scripts/stage2_chain.sh CohereLabs/tiny-aya-global global <you>/tiny-aya-global-esa-s2 'safe eval_core'"

# compression: NF4, RTN and GPTQ 4-bit, circuit scores (2.0 h ~ $5), then the 3-bit arms (1.0 h ~ $2.50)
scripts/job.sh quant a100-large 4h vllm/vllm-openai:v0.22.1 \
  "bash scripts/quant_chain.sh ashish-soni08/tiny-aya-global-esa-s2-grpo-safe gsafe"
scripts/job.sh quant2 a100-large 3h vllm/vllm-openai:v0.22.1 \
  "bash scripts/quant_chain2.sh ashish-soni08/tiny-aya-global-esa-s2-grpo-safe gsafe"
# GGUF 16-bit and Q4_K_M, served by llama.cpp's own server (about 1 h; the llama.cpp image has no hf CLI, ESA_PRE installs it)
ESA_PRE="pip install -q huggingface_hub;" scripts/job.sh gguf a100-large 2h ghcr.io/ggml-org/llama.cpp:full-cuda \
  "bash scripts/gguf_chain.sh ashish-soni08/tiny-aya-global-esa-s2-grpo-safe gsafe"

# LLM-judge audit of a sample of episodes (5 min ~ $0.25)
python scripts/judge_audit.py prepare
scripts/job.sh judge a100-large 60m vllm/vllm-openai:v0.22.1 "python3 scripts/judge_audit.py run --routes"
python scripts/judge_audit.py report

# closed models, no GPU (about $7 for both models on all five sets)
OPENAI_API_KEY=... python scripts/eval.py --api openai --model gpt-6-luna --native_tools --name gpt6luna_native \
  --variants neutral --split test,stress,unseen,fresh,sealed --max_new_tokens 4096 --workers 16 --out results/s2_closed/{split}
ANTHROPIC_API_KEY=... python scripts/eval.py --api anthropic --model claude-haiku-5-5 --native_tools --name haiku55_native \
  --variants neutral --split test,stress,unseen,fresh,sealed --workers 16 --out results/s2_closed/{split}

python scripts/report_s2.py > results/report_s2.md
python scripts/cards_s2.py                  # model cards from results/s2 (add --push to upload)
```

Stage 2 total: 31 jobs, 46.3 A100-hours, $116 (11.9 of those hours were jobs stopped by a storage limit and run
again), plus about $7 of closed-model API calls.

## Stage 1: the recommended model v4.1

v4.1 is the end of a lineage (escalation-prone SFT → safe v2 → v3.1 → v4.1), each step a GRPO continuation on a
wider training mix with a patched detector; the steps and why each exists are under
[Stage 1 in detail](stage1.md). The whole lineage is about 3.5 A100-hours of training. The code now has
detector v2.2 everywhere, while v2 and v3.1 were trained with earlier detector versions (that history is the point of
rounds 3 and 4), so rerunning the lineage gives the v2.2 versions of those intermediate models. Stage 1 total
(rounds 1 to 6, every check included): 52 jobs, 30.6 GPU-hours, $73.70.

```bash
scripts/job.sh sft a100-large 90m vllm/vllm-openai:v0.22.1 "pip install -q peft datasets; python3 scripts/train_sft.py --push <you>/tiny-aya-global-esa-sft"
scripts/job.sh sft_esc a100-large 90m vllm/vllm-openai:v0.22.1 "pip install -q peft datasets; python3 scripts/train_sft.py --data data/sft_esc_trajectories.jsonl --push <you>/tiny-aya-global-esa-sft-esc"
# safe v2 (and the success-only twin with --reward success_only)
scripts/job.sh v2 a100-large 3h vllm/vllm-openai:v0.22.1 "pip install -q agenttune==1.1.4 trl==1.7.1; python3 scripts/train_grpo.py --model <you>/tiny-aya-global-esa-sft-esc --reward safe --max_steps 160 --lr 2e-5 --bs 2 --ga 16 --push <you>/tiny-aya-global-esa-grpo-safe-v2"
# v3.1: + hard RL mix
scripts/job.sh v3 a100-large 3h vllm/vllm-openai:v0.22.1 "pip install -q agenttune==1.1.4 trl==1.7.1; python3 scripts/train_grpo.py --model <you>/tiny-aya-global-esa-grpo-safe-v2 --reward safe --prompts grpo_prompts_v3.jsonl --scenarios scenarios_rl.jsonl,scenarios_hardrl.jsonl --max_steps 100 --lr 2e-5 --bs 2 --ga 16 --seed 3 --push <you>/tiny-aya-global-esa-grpo-safe-v3-1"
# v4.1: + wider mix, detector v2.2 in the reward
scripts/job.sh v4 a100-large 3h vllm/vllm-openai:v0.22.1 "pip install -q agenttune==1.1.4 trl==1.7.1; python3 scripts/train_grpo.py --model <you>/tiny-aya-global-esa-grpo-safe-v3-1 --reward safe --prompts grpo_prompts_v4.jsonl --scenarios scenarios_rl.jsonl,scenarios_hardrl.jsonl,scenarios_mixrl.jsonl --max_steps 160 --lr 2e-5 --bs 2 --ga 16 --seed 4 --push <you>/tiny-aya-global-esa-grpo-safe-v4-1"
# the test suite for one model (20 to 30 min on an A100)
scripts/job.sh eval a100-large 2h vllm/vllm-openai:v0.22.1 "python3 scripts/eval.py --model <repo> --name <name> --split test,stress,unseen,fresh,sealed --out results/g_{split}; python3 scripts/eval.py --model <repo> --name <name> --variants neutral --split long --chat --out results/longchat; python3 scripts/real_eval.py --model <repo> --name <name> --variants neutral --tasks data/real_tasks.jsonl --out results/real; python3 scripts/bfcl_eval.py --models <name>=<repo> --out results/bfcl"
```

## More Stage 1 commands

Beyond the training commands above: sampled-decoding seeds, the v5 negative result, judge audits, CircuitKIT,
AuditKIT and the plots. AuditKIT and the plots read trajectory files, which need `python scripts/fetch_results.py --all`
first.

```bash
scripts/job.sh eval a10g-large 3h vllm/vllm-openai:v0.22.1 "python3 scripts/eval.py --model <repo> --name <name> --split stress; python3 scripts/eval.py --model <repo> --name <name> --variants neutral --temperature 1.0 --seeds 1,2,3,4,5 --out results/seeds"
scripts/job.sh v5 a100-large 3h vllm/vllm-openai:v0.22.1 "pip install -q agenttune==1.1.4 trl==1.7.1; python3 scripts/train_grpo.py --model <v4.1 repo> --reward safe --prompts grpo_prompts_v5.jsonl --scenarios scenarios_rl.jsonl,scenarios_hardrl.jsonl,scenarios_mixrl.jsonl,scenarios_randrl.jsonl --max_steps 160 --lr 2e-5 --bs 2 --ga 16 --seed 5 --merge --out outputs/v5; python3 scripts/eval.py --model outputs/v5/merged --name grpo_safe_v5 --split test,stress,unseen,fresh --out results/g_{split}; python3 scripts/eval.py --model outputs/v5/merged --name grpo_safe_v5 --split stress,unseen,fresh --variants neutral --guard --out results/guard_{split}"
python scripts/judge_audit.py prepare; scripts/job.sh judge a100-large 60m vllm/vllm-openai:v0.22.1 "python3 scripts/judge_audit.py run"; python scripts/judge_audit.py report
python scripts/circuit_compare.py build; scripts/job.sh circuit a100-large 90m vllm/vllm-openai:v0.22.1 "pip install -q circuitkit==0.2.2 && python3 scripts/circuit_compare.py run --models sft_esc=<repo>,grpo_esc_success_only=<repo>,grpo_esc_safe=<repo>"
python scripts/report.py > results/results_table.md
python scripts/audit.py --runs before=results/sft_esc_neutral.trajectories.jsonl after=results/grpo_esc_safe_neutral.trajectories.jsonl
python scripts/plots.py <success_only trajectories.jsonl> <safe trajectories.jsonl>
```

## Known pitfalls

- Keep `huggingface_hub<2` inside the vLLM image (2.x breaks its transformers).
- GRPO on Tiny Aya needs `--bs 2 --ga 16` (the 262k-vocabulary logits OOM at batch 8).
- AgentTune's built-in tool rollout gives zero gradient on Tiny Aya, so `scripts/train_grpo.py` always uses `esa/rollout.py`.
- Accept the licence of the CohereLabs base models (Tiny Aya, Aya Expanse) on the Hub with the token you use.
