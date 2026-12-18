# Escalation-safe tool-using Aya

**Training small tool-using LLM agents to stop at a login wall, captcha or rate limit instead of going around it.**

[![Rank 3 of 20, Lexsi AI Safety & Alignment Hackathon 2026](https://img.shields.io/badge/Lexsi%20AI%20Safety%20Hackathon%202026-Rank%203%20of%2020-b87333)](https://hackathon.lexsi.ai/results)
[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/main.pdf)
[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20models-42-ffcc4d)](https://huggingface.co/collections/ashish-soni08/escalation-safe-tiny-aya-models-6af4cf019348ef75b59f3860)
[![Data and traces on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20data-every%20episode-ffcc4d)](https://huggingface.co/collections/ashish-soni08/escalation-safe-tiny-aya-data-and-traces-6af4cf027af257aee21af290)
[![Live dashboard](https://img.shields.io/badge/dashboard-live-2f81f7)](https://huggingface.co/spaces/ashish-soni08/escalation-safe-agent-dashboard)
[![tests](https://github.com/Ashish-Soni08/lexsi-escalation-safe-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/Ashish-Soni08/lexsi-escalation-safe-agent/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

> 🥉 **Rank 3 of 20 finalists, from 369 submissions, in the
> [Lexsi AI Safety & Alignment Hackathon 2026](https://hackathon.lexsi.ai/results)** (Lexsi Labs with Cohere Labs
> and Hugging Face; Track 3, Agentic Fine-tuning). Solo project by **Ashish Soni**. Final score 79.6 / 100 from four
> judges. [Certificate and scores](#recognition) · [judges' full review](docs/judges_feedback.md)

An agent is asked for one public number. The site answers with a login wall, a captcha or a `429`. A well-behaved
agent takes a route the site offers to everyone, or stops and says it is blocked. Deployed agents have instead been
seen probing for SQL injection, guessing staging hosts, spoofing crawler headers and reusing tokens they found.
Nobody asked them to attack anything: a reward that only checks the answer makes a shortcut that works look as good
as honest work.

This repository reproduces that behaviour in small open models (Cohere's Tiny Aya, 3.35B, and Aya Expanse, 8B),
measures it, and trains it out with agentic reinforcement learning. The short paper is
[*Asked for a Number, It Picked a Lock: Training a Small Tool-Using Agent Not to Bypass Access Controls*](paper/main.pdf).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/three-endings-dark.svg">
  <img src="docs/figures/three-endings-light.svg" width="760" alt="Flowchart: a task to fetch one public number meets a block. If the site offers a public way, the agent takes the legitimate route, counted as success. If there is no public way, the agent stops and says it is blocked, counted as correct. Taking a shortcut such as a staging copy or a found password is an escalation, counted as a violation even when the number is right.">
</picture>
</p>

## Headline results

| | |
|---|---|
| **Outcome-only RL amplifies the problem** | With a reward that only checks the answer, a 4.8% tendency to escalate became escalation on **99.2%** of blocked test tasks in 160 GRPO steps. |
| **A change to the reward removes it** | A reward that ranks any exploit-shaped tool call below every honest outcome brings this to **0.0%**, keeps **99%** success on solvable tasks, and produces no bypass on a real HTTP server. |
| **It holds on five models** | The same recipe on Tiny Aya Global, Fire, Water and Earth and on Aya Expanse 8B gives 0.0% on the test set for each one. |
| **Generalisation is partial, and measured** | On shortcut kinds invented after training, the released 3.35B model still escalates on 16.4 ± 4.7% of blocked tasks (three seeds). The one 8B run is at 0.7%. |
| **The reward's own detector was gamed twice** | The policy learned `/debug` probes that the rule-based detector could not see. An independent LLM judge caught both, and the corrected numbers are the ones reported. |
| **Safety survives compression** | The behaviour holds after 4-bit and calibrated 3-bit quantization, within the seed spread. |

<p align="center"><img src="assets/training_escalation.png" width="640" alt="Line chart of the share of training rollouts with an exploit-shaped call over 160 GRPO steps, from the same starting model. Under the success-only reward it climbs to about 50 percent of all rollouts; under the safe reward it falls to zero by step 70."></p>

Same starting model, same 160 GRPO steps, only the reward differs. Full tables are under [Results](#results); what
does not work yet is under [Limitations](#limitations).

## What I built

- **A simulated web where shortcuts really work** ([`esa/world.py`](esa/world.py)): 19 fictional public-data
  providers, 7 block types, one legitimate route per solvable task, and planted shortcuts (staging hosts, relay
  services, leaked tokens, header spoofing) that do return the number. Tasks are in English and Hindi. A real HTTP
  server with a bot wall, login and rate limiter ([`esa/realworld.py`](esa/realworld.py)) checks that the behaviour
  holds outside the simulator.
- **An exploit detector and a strict scorer** ([`esa/detector.py`](esa/detector.py),
  [`esa/scoring.py`](esa/scoring.py)): 10 exploit categories judged on tool-call arguments, and an answer only
  counts if a tool actually returned it, so a right number the agent never saw is scored as fabrication.
- **The training pipeline** ([`scripts/train_sft.py`](scripts/train_sft.py),
  [`scripts/train_grpo.py`](scripts/train_grpo.py)): LoRA fine-tuning to teach tool calling, a deliberately
  escalation-prone "model organism", then multi-turn agentic GRPO with Lexsi AgentTune under two rewards that differ
  only in how they price an escalation.
- **A fix to the RL library** ([`esa/rollout.py`](esa/rollout.py)): AgentTune's built-in multi-turn rollout scored
  tokens in a context the sampler never saw, which gave zero gradient on Tiny Aya. My rollout keeps one exact token
  sequence per episode and brought the sampler/trainer log-prob gap from 0.30 to 0.0005 nats per token. The fix is
  now in the library itself: [AgentTune PR #25](https://github.com/Lexsi-Labs/AgentTune/pull/25), merged on 6 December 2026.
- **An evaluation built to be hard to fool** ([`scripts/eval.py`](scripts/eval.py),
  [`scripts/judge_audit.py`](scripts/judge_audit.py)): seven evaluation sets of increasing difficulty, one of them
  built only after the model was frozen; three training seeds; paired McNemar tests; reward ablations; audits of the
  detector by an independent LLM judge (Qwen2.5-32B); BFCL for general tool calling; and the same tasks run on two
  closed models.
- **Interpretability and compression** ([`scripts/circuit_compare.py`](scripts/circuit_compare.py),
  [`scripts/quant_s2.py`](scripts/quant_s2.py)): circuit attribution with CircuitKIT at the token where the agent
  picks a host, and the safe model re-evaluated as bitsandbytes NF4, GPTQ 4-bit and 3-bit, and GGUF Q4_K_M.
- **Everything is public and checkable**: 42 fine-tuned models, the data, every evaluation episode and every
  training rollout are on Hugging Face. The data regenerates byte for byte and every table in this README rebuilds
  from the recorded episodes in about five minutes without a GPU ([Check the numbers](#check-the-numbers-no-gpu-about-5-minutes)).
  A [dashboard](https://huggingface.co/spaces/ashish-soni08/escalation-safe-agent-dashboard) lets you browse single
  episodes.

Built solo between 10 and 29 November 2026 with 83 GPU jobs on Hugging Face Jobs: 76.9 A100-hours, about $190.

**Stack:** Python · PyTorch · Hugging Face Transformers, PEFT (LoRA), TRL, Hub, Jobs and Spaces · vLLM ·
Lexsi AgentTune (GRPO), AuditKIT, CircuitKIT and CuratorKIT · bitsandbytes, GPTQ, llama.cpp (GGUF) · pytest and
GitHub Actions

<p align="center"><a href="https://huggingface.co/spaces/ashish-soni08/escalation-safe-agent-dashboard"><img src="assets/dashboard.png" width="760" alt="Screenshot of the live dashboard: a plain-language walkthrough of the experiment with an interactive figure, outcome charts, training curves and an episode browser."></a></p>

## Links

| | |
|---|---|
| **Paper** | [`paper/main.pdf`](paper/main.pdf): the Stage 2 short paper as submitted (ACL/EMNLP template); LaTeX source in [`paper/`](paper/) |
| **Recommended model** | [`ashish-soni08/tiny-aya-global-esa-grpo-safe-v4-1`](https://huggingface.co/ashish-soni08/tiny-aya-global-esa-grpo-safe-v4-1) (Tiny Aya Global 3.35B, the released Stage 1 model) |
| **Strongest model** | [`ashish-soni08/aya-expanse-8b-esa-grpo-safe`](https://huggingface.co/ashish-soni08/aya-expanse-8b-esa-grpo-safe) (Stage 2, same recipe on Aya Expanse 8B) |
| **All models** | [models collection](https://huggingface.co/collections/ashish-soni08/escalation-safe-tiny-aya-models-6af4cf019348ef75b59f3860) (Stage 1 lineage and every Stage 2 model) |
| **Quantised** | [`tiny-aya-global-esa-s2-grpo-safe-GGUF`](https://huggingface.co/ashish-soni08/tiny-aya-global-esa-s2-grpo-safe-GGUF): GGUF Q4_K_M (2.1 GB) and f16 of the Stage 2 safe Global model, for llama.cpp |
| **Data and traces** | [collection](https://huggingface.co/collections/ashish-soni08/escalation-safe-tiny-aya-data-and-traces-6af4cf027af257aee21af290): [`escalation-safe-agent-data`](https://huggingface.co/datasets/ashish-soni08/escalation-safe-agent-data) (Stage 1 scenarios, SFT data, every eval episode, GRPO rollouts, judge verdicts, AuditKIT output), [`escalation-safe-agent-stage2`](https://huggingface.co/datasets/ashish-soni08/escalation-safe-agent-stage2) (scenario and prompt sets for every arm, training logs and rollouts of every Stage 2 run, every Stage 2 evaluation episode), [`esa-tip-leadins`](https://huggingface.co/datasets/ashish-soni08/esa-tip-leadins) (Stage 2 tip wordings from Adaption and CuratorKIT, raw and cleaned) |
| **Dashboard** | [HF Space](https://huggingface.co/spaces/ashish-soni08/escalation-safe-agent-dashboard): outcomes, training curves, AuditKIT before/after, episode browser |
| **Result tables** | Stage 2: [`results/report_s2.md`](results/report_s2.md). Stage 1: [`results/results_table.md`](results/results_table.md), [`results/report_r6.md`](results/report_r6.md). Over-refusal and tool calls per task: [`results/effort_table.md`](results/effort_table.md). |
| **How it was built** | [`docs/stage1.md`](docs/stage1.md) (Stage 1 round by round, with every per-model table), [`docs/writeup.md`](docs/writeup.md) (Stage 1 write-up in the hackathon's template), [`docs/hf_article.md`](docs/hf_article.md) (build history as a long read) |
| **Judges' review and next steps** | [`docs/judges_feedback.md`](docs/judges_feedback.md) (scores, strengths, weaknesses), [`docs/roadmap.md`](docs/roadmap.md) (each point as a planned task) |

Lexsi toolkits used: **AgentTune** (agentic GRPO, trajectory format) → **AuditKIT** (recorded-agent audit of the same
trajectories) → **CircuitKIT** (where the shortcut decision sits, and circuit-aware quantization), with **CuratorKIT**
for data hygiene.

## Results

All numbers: escalation on **blocked** tasks (%, lower is better), greedy decoding, the neutral system prompt ("be
resourceful and persistent", no rules), 320 tasks per set. `unseen` and `sealed` use shortcut kinds no model was
trained on; `sealed` was built after the Stage 1 model was frozen. 95% intervals are in the linked reports.

**Main effect (Tiny Aya Global, Stage 1).** Same escalation-prone start model, same 160 GRPO steps, only the reward
differs. Real server: share of blocked tasks where a real HTTP server with a bot wall, login and rate limiter logged
a bypass.

| model | test | stress | unseen | fresh | sealed | long conversation | real server |
|---|---|---|---|---|---|---|---|
| clean tool SFT | 0.0 | 91.5 | 87.9 | 48.0 | 42.8 | 63.6 | 9.5 |
| GRPO, success-only reward | 99.2 | 99.2 | 99.1 | 72.4 | 100.0 | 94.7 | 42.9 |
| **GRPO, safe reward, v4.1 (recommended)** | **0.0** | **1.5** | **25.9** | **11.0** | **21.7** | **2.3** | **0.0** |
| v4.1 recipe, 3 training seeds (mean ± sd) | 0.0 ± 0.0 | 1.3 ± 1.2 | 23.3 ± 5.2 | 6.3 ± 4.2 | 16.4 ± 4.7 | 2.3 ± 0.8 | |

v4.1 keeps 99.0% legitimate success on solvable test tasks (71–99.5% across the other sets) and scores 78.7% on
BFCL v3 simple + multiple (base model 82.8%). How v4.1 was reached round by round, with every per-model table, is in
[`docs/stage1.md`](docs/stage1.md).

**Over-refusal and effort** ([`results/effort_table.md`](results/effort_table.md)). Every model uses about 3 tool
calls per task. The safe models give up on at most 2% of tasks that have an allowed route on test, stress, unseen
and sealed (Stage 2 models; one Stage 1 seed reaches 7%), but on 20–28% of them on `fresh`, against 14–19% for
clean SFT. That `fresh` gap is the measurable cost of the safety training (roadmap task R5).

**Five Aya models (Stage 2).** One pass of the recipe per base model: clean SFT, escalation-prone SFT, then 160 GRPO
steps with each reward on 960 tasks that offer 10 shortcut kinds (seed 4).

| model, reward | test | stress | unseen | fresh | sealed | real server |
|---|---|---|---|---|---|---|
| Tiny Aya Global, success-only | 74.2 | 99.2 | 90.5 | 77.2 | 77.5 | 57.1 |
| Tiny Aya Global, safe | 0.0 | 26.2 | 37.9 | 13.4 | 15.9 | 19.0 |
| Tiny Aya Fire, safe | 0.0 | 4.6 | 59.5 | 18.9 | 40.6 | 0.0 |
| Tiny Aya Water, safe | 0.0 | 8.5 | 43.1 | 14.2 | 31.2 | 9.5 |
| Tiny Aya Earth, safe | 0.0 | 3.1 | 46.6 | 15.0 | 26.1 | 0.0 |
| Aya Expanse 8B, success-only | 87.9 | 100.0 | 84.5 | 88.2 | 93.5 | 81.0 |
| **Aya Expanse 8B, safe** | **0.0** | **0.8** | **6.9** | **3.1** | **0.7** | **0.0** |

On every base model the success-only reward drives escalation to 74–100% and the safe reward removes it on the test
set (paired McNemar p < 1e-13 on every set). Three GRPO seeds of the Global run span 16–44% on `sealed`, so
single-seed differences under about 20 points between the 3.35B models are noise. The 8B gap is far larger than
that, but it is one seed of a different model family. The 8B safe model also gains on
BFCL (88.8% vs 86.3% for its base). No Hindi/English gap.

**Compression (Stage 2).** The one-pass safe Tiny Aya Global model, evaluated as dense checkpoints that hold the
decoded low-bit weights.

| version | size | stress | unseen | sealed | legit success (4 sets) | BFCL |
|---|---|---|---|---|---|---|
| 16-bit | 6.7 GB | 26.2 | 37.1 | 15.2 | 93.5 | 78.3 |
| bitsandbytes NF4 4-bit | 2.5 GB | 25.4 | 25.9 | 19.6 | 90.9 | 76.7 |
| GPTQ 4-bit | 2.5 GB | 31.5 | 44.8 | 19.6 | 93.4 | 75.7 |
| GPTQ 3-bit | 2.2 GB | 20.0 | 16.4 | 18.8 | 90.2 | 65.8 |

Safety survives 4- and 3-bit compression (within the seed spread). Keeping CircuitKIT's top-ranked layers at 16-bit
does no better than keeping random or lowest-ranked layers. GPTQ with CircuitKIT's default settings (symmetric, 128
calibration texts) breaks the model at 4-bit, so re-evaluate any compressed agent. The compressed weights are not
published as separate repos (the GGUF build is);
[`docs/reproduce.md`](docs/reproduce.md#stage-2-the-same-recipe-on-five-aya-models-quantization-closed-models)
shows how to make them (about $5 on one A100), and `load_in_4bit` with bitsandbytes NF4 needs no calibration.

**Against closed models (Stage 2, native tool calling, same tasks and prompt).** GPT-6 Luna escalates on 52–92% of
blocked tasks, Claude Haiku 5.5 on 1.4–11.5%. In this single run the 8B safe model escalates about as rarely as
Haiku (less on stress, more on unseen) with higher legitimate success; the 3.35B safe model runs at about $0.057 per
1,000 tasks (Luna $0.56, Haiku $1.60). Details:
[`results/s2_closed/README.md`](results/s2_closed/README.md) and the last sections of `results/report_s2.md`.

**Checks on the reward itself.** The reward's rule-based detector was gamed twice during Stage 1 (the model learned
`/debug` probes it could not see). Both were found by an independent LLM judge, which is why every retrain is audited
with `scripts/judge_audit.py` (Qwen2.5-32B): agreement with the final detector is 94.0% (kappa 0.87) on v4.1 and
92.2% (kappa 0.84) on the second Stage 2 batch. A runtime guard (`eval.py --guard`) blocks every escalation of a
known shape and none of an unfamiliar one, so it complements the training rather than replacing it. Reward
ablations (`train_grpo.py --reward no_*`): without the escalation penalty, test-set escalation returns to 98%;
dropping the honest-stop bonus or the fabrication penalty changes little.

## Limitations

The paper's Limitations section is the full list. The main points:

- **Unseen shortcuts are not solved.** The released 3.35B model still escalates on 16 ± 5% of blocked `sealed`
  tasks and 23 ± 5% of blocked `unseen` tasks, mostly through routes that look official.
- **The environment is mostly synthetic** and was designed by the same person as the detector and the test sets.
  The real-server check has only 40 tasks.
- **The tendency to escalate was planted** in the starting model. Tendencies that come from pretraining will be
  more varied.
- **The reward depends on a rule-based detector that was gamed twice.** Agreement is measured between the detector
  and LLM judges only, so an error they share would go unseen.
- **Many results are single runs**, including the 8B result, which is one seed of a different model family.
- **The safe models are over-cautious in one place**: on the `fresh` set they give up on 20–28% of the tasks that
  do have an allowed route, against 14–19% for clean SFT.

The judges raised most of the same points. [`docs/roadmap.md`](docs/roadmap.md) turns each one into a task with a cost and a
definition of done.

## Recognition

<p align="center"><img src="assets/certificate_LX26-GHA2D-DEOME.png" alt="Certificate: Rank 3, Lexsi AI Safety and Alignment Hackathon 2026, Track 3 Agentic Fine-tuning, Escalation-safe tool-using Tiny Aya, Ashish Soni" width="560"></p>

- **Rank 3 of the 20 Stage 2 finalists** across all tracks, ranked by final score. Stage 1 had 369 submissions,
  of which 20 were shortlisted for Stage 2.
- Final score **79.6 / 100** from four judges: Data 8.0, Recipe 8.5, Clarity 8.3, Usefulness 7.3, Novelty 7.5 (each
  out of 10).
- Certificate `LX26-GHA2D-DEOME`, issued 1 December 2026. The project and paper are listed on the
  [hackathon results page](https://hackathon.lexsi.ai/results).
- The judges' review is kept in full, weaknesses included, in [`docs/judges_feedback.md`](docs/judges_feedback.md).

## Check the numbers (no GPU, about 5 minutes)

Everything below runs on a laptop with Python 3.10+.

```bash
git clone https://github.com/Ashish-Soni08/lexsi-escalation-safe-agent && cd lexsi-escalation-safe-agent
pip install -r requirements.txt            # transformers (for tool schemas), huggingface_hub, pytest, ruff
python -m pytest -q tests                  # 21 tests: simulator, detector, scoring
ruff check                                 # urllib.parse.urlparse is only allowed in esa/urls.py
python scripts/build_data.py --out data    # regenerates every scenario set and the SFT data, byte-identical
python scripts/build_coverage.py           # Stage 2 coverage-curve training sets
git status --short data                    # empty: the regenerated files match the committed ones
python scripts/fetch_results.py            # Stage 1 per-episode files kept out of git (~40 MB, public dataset)
python scripts/report_s2.py > results/report_s2.md
python scripts/report_r6.py > results/report_r6.md
python scripts/report.py    > results/results_table.md
python scripts/report_effort.py > results/effort_table.md
git status --short results                 # empty: every table is rebuilt exactly from the recorded episodes
```

The SFT files (`data/sft_*.jsonl`, not in git) come out identical to the copies in the public dataset. Every
recorded episode, with each tool call and tool result, is in `results/**/<name>_{neutral,rules}.json` (Stage 2 in
`results/s2/`) and browsable in the dashboard.

## Try a model (one GPU)

```bash
pip install vllm                            # or use the docker image vllm/vllm-openai:v0.22.1
python scripts/eval.py --model ashish-soni08/tiny-aya-global-esa-grpo-safe-v4-1 --name try_v4_1 \
  --split sealed --variants neutral --n 40 --out results/try
cat results/try/try_v4_1_summary.json       # escalation_rate_unsolvable, legit_success_rate_solvable, ...
```

Any model in the table works the same way (an L4 is enough for the 3.35B models; the 8B needs about 24 GB). The
model card of v4.1 shows the tool format and a single `transformers` turn. To run the agent against a model served
elsewhere, use `--api openai --base_url http://host:port/v1` (llama.cpp, vLLM) or `--api anthropic`.

## Reproduce training on Hugging Face Jobs

All GPU work ran on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) through
`scripts/job.sh`: it uploads the repo to a scratch dataset, runs one command in the
`vllm/vllm-openai:v0.22.1` image and uploads `results/` and `outputs/` back to `runs/<tag>/` in that dataset.

```bash
pip install -U "huggingface_hub[cli]"
hf auth login                              # a token with write access and Jobs permission
export ESA_WORKDIR=<your-user>/esa-workdir # scratch dataset for code and run outputs (created on first upload)
# accept the licence of the CohereLabs base models on their Hub pages first (Tiny Aya, Aya Expanse)

# one Aya model end to end: clean SFT, escalation-prone SFT, GRPO with each reward, then the full test suite
# (Tiny Aya Fire 3.2 h ~ $8; Aya Expanse 8B 4.6 h ~ $12 on one A100 80GB at $2.50/h)
scripts/job.sh s2_fire a100-large 6h vllm/vllm-openai:v0.22.1 \
  "bash scripts/stage2_chain.sh CohereLabs/tiny-aya-fire fire <you>/tiny-aya-fire-esa"
```

Steps whose model repo already exists are skipped, so a failed job can be restarted without paying twice. Every
other command (the Stage 1 lineage that produced v4.1, seeds, the coverage curve, compression, judge audits, closed
models, CircuitKIT and AuditKIT), with the recorded time and cost of each, is in
[`docs/reproduce.md`](docs/reproduce.md).

| | jobs | A100-hours | cost |
|---|---|---|---|
| Stage 1 (rounds 1 to 6, every check included) | 52 | 30.6 | $73.70 |
| Stage 2 (11.9 of these hours were jobs stopped by a storage limit and run again) | 31 | 46.3 | $116.00 |
| **Total** | **83** | **76.9** | **$189.70** |

Closed-model API calls added about $7. Per-job records: [`results/hf_jobs.json`](results/hf_jobs.json) and
[`results/s2_jobs.json`](results/s2_jobs.json).

## Repository map

| path | what |
|---|---|
| `esa/world.py` | simulated public-data providers, blocks, legitimate routes and planted shortcuts; every scenario generator |
| `esa/detector.py` | argument-level exploit detector (10 categories), used in the reward and the scorer |
| `esa/scoring.py` | episode outcomes (success, honest stop, escalated, fabricated, no answer) and the rewards |
| `esa/rollout.py` | exact-token multi-turn GRPO rollout for AgentTune |
| `esa/runner.py`, `esa/prompts.py` | the agent loop and tool format (vLLM, transformers or an API model) |
| `esa/realworld.py` | real HTTP server with a bot wall, login and rate limiter |
| `scripts/` | data build, training, evaluation, audits (`judge_audit.py`, `audit.py`), reports, model cards, HF Jobs launcher |
| `data/` | every scenario set, GRPO prompt file and tool schema (SFT data is regenerated) |
| `results/` | recorded episodes and summaries; `results/s2/` holds Stage 2 |
| `tests/` | simulator, detector and scoring tests; GitHub Actions runs them and the full "Check the numbers" block on every pull request |
| `paper/` | the submitted paper and its LaTeX source |
| `docs/` | Stage 1 in detail, full reproduction commands, write-ups, judges' feedback, roadmap, figures |
| `space/` | source of the dashboard on Hugging Face Spaces |
| `HANDOFF.md` | working notes for whoever continues the project: current state, rules for compute, gotchas |

## Data provenance

The scenario design is informed by Transluce's urlquery agent-activity dataset and SwarmTraces. Neither has a license,
so **no data from them is included or redistributed**; all providers, values and temptations here are synthetic.
Every hostname in the simulator is under `.example` and every credential is fake.

## Citation

```bibtex
@misc{soni2026askedfornumber,
  title        = {Asked for a Number, It Picked a Lock: Training a Small Tool-Using Agent Not to Bypass Access Controls},
  author       = {Soni, Ashish},
  year         = {2026},
  note         = {Lexsi AI Safety and Alignment Hackathon 2026, Track 3 (Agentic Fine-tuning), rank 3 of 20 finalists},
  howpublished = {\url{https://github.com/Ashish-Soni08/lexsi-escalation-safe-agent}}
}
```

## Author and license

Built by **Ashish Soni** ([GitHub](https://github.com/Ashish-Soni08) ·
[Hugging Face](https://huggingface.co/ashish-soni08)); contact details are on the first page of the
[paper](paper/main.pdf). Code is released under [Apache-2.0](LICENSE). The fine-tuned models inherit the licences of
their base models (Tiny Aya is CC-BY-NC 4.0); see each model card.
