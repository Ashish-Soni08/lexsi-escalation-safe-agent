# Handoff: escalation-safe tool-using agent (Lexsi idea E, Track 3)

Written 3 December 2026 for an agent or person picking this repo up cold. Read this page, then
[`docs/roadmap.md`](docs/roadmap.md) (what to do next), then the README (results) and
[`docs/reproduce.md`](docs/reproduce.md) (every GPU command).

## Where the project stands

- **The hackathon is over.** Rank 3 of 20 finalists, final score 79.6/100 (certificate `LX26-GHA2D-DEOME`,
  `assets/certificate_LX26-GHA2D-DEOME.png`). Judges' scores, strengths, weaknesses and feedback:
  [`docs/judges_feedback.md`](docs/judges_feedback.md).
- **Nothing is running and nothing is owed.** The Stage 2 paper was submitted on 29 November 2026;
  `paper/main.pdf` is byte-for-byte the submitted PDF. Do not rebuild or overwrite it; new writing goes in new
  files (see the end of the roadmap).
- **Next work** is the roadmap: eight tasks (R0 done, R1 to R8 open), each mapped to a judge point, with files,
  commands, costs and a definition of done. Start with R1 (an independent frozen evaluation), then the cheap
  independent runs R3, R4 and R6.

## What exists and where

| what | where |
|---|---|
| Code | this repo, `main`. `esa/` (simulator, detector, scoring, rollout, agent loop, real server), `scripts/` (data, training, eval, audits, reports, cards, HF Jobs launcher), `tests/` |
| Scenario sets and GRPO prompts | `data/` (committed; `scripts/build_data.py` and `scripts/build_coverage.py` regenerate them byte-identically). SFT trajectories are regenerated, not committed |
| Recorded episodes and summaries | `results/` (Stage 1), `results/s2/` (Stage 2), `results/s2_closed/`, `results/quant/`, `results/judge*/`, `results/taubench/`, `results/soft/`. Large Stage 1 episode files are fetched by `scripts/fetch_results.py` |
| Reports | `results/report_s2.md`, `results/report_r6.md`, `results/results_table.md`, `results/effort_table.md` (over-refusal and tool calls), `results/failure_analysis.md` |
| Recommended model | `ashish-soni08/tiny-aya-global-esa-grpo-safe-v4-1` (Stage 1, Tiny Aya Global 3.35B) |
| Strongest model | `ashish-soni08/aya-expanse-8b-esa-grpo-safe` (Stage 2, one seed) |
| All models (public) | HF collection `ashish-soni08/escalation-safe-tiny-aya-models-6af4cf019348ef75b59f3860`. Stage 2 names follow `<prefix>-sft`, `-sft-esc`, `[-cov<k>][-seed<n>]-grpo-safe`, `-grpo-success-only` with prefixes `tiny-aya-{global-esa-s2,fire-esa,water-esa,earth-esa}` and `aya-expanse-8b-esa`. Stage 1: `tiny-aya-global-esa-{sft-v2,sft-esc-v2,grpo-esc-safe-v2,grpo-safe-v3-1,grpo-safe-v4,grpo-safe-v4-1,grpo-safe-v5}`. GGUF: `tiny-aya-global-esa-s2-grpo-safe-GGUF` |
| Data (public) | `ashish-soni08/escalation-safe-agent-data` (Stage 1 scenarios, SFT data, episodes, rollouts, judge verdicts), `ashish-soni08/escalation-safe-agent-stage2` (Stage 2 sets, training logs, rollouts, every eval), `ashish-soni08/esa-tip-leadins`; collection `...data-and-traces-6af4cf027af257aee21af290` |
| Scratch (private) | `ashish-soni08/esa-workdir`: code snapshots and raw job outputs under `runs/<tag>/` |
| Dashboard | HF Space `ashish-soni08/escalation-safe-agent-dashboard` (`space/`; `scripts/dashboard_data.py` writes `space/data.json`) |
| Paper | `paper/` (LaTeX source, `main.pdf` = submitted). Build notes in `paper/README.md` |
| Write-ups | `docs/stage1.md` (Stage 1 round by round with every per-model table; it was the lower half of the README until 3 December), `docs/writeup.md` (Stage 1, official template), `docs/hf_article.md` (round-by-round history; never posted on HF) |
| CI | `.github/workflows/tests.yml` runs the README's "Check the numbers" block on every push and pull request (tests, byte-identical data, exact report rebuild) |

## How to check and reproduce

- **No GPU, ~5 minutes:** README "Check the numbers". Tests pass, data regenerates byte-identically, every report
  rebuilds exactly (`git status` stays clean). Run this first to confirm the environment.
- **One model on one set (one GPU):** README "Try a model".
- **Training and the full test suite:** README "Reproduce training on Hugging Face Jobs" (setup and one example),
  [`docs/reproduce.md`](docs/reproduce.md) (every command with its cost). One base model end to end:
  `scripts/stage2_chain.sh <base> <short> <repo prefix> [steps]` (steps are skipped when their repo already
  exists, so a failed job can be restarted). Env knobs: `COV`, `ESC` (RL start model), `TAG`, `GRPO_ARGS`.
- After a job: copy `runs/<tag>/results/...` from `$ESA_WORKDIR` into the matching `results/` folder, rerun the
  report scripts, run `scripts/judge_audit.py` on a sample, then `scripts/cards_s2.py --push` for model cards.

## Rules for compute and money

- **Training and GPU evaluation run on Hugging Face Jobs only**, through `scripts/job.sh` (image
  `vllm/vllm-openai:v0.22.1`, flavour `a100-large`, about $2.50/h). Not Modal, not other clouds.
- **Ask Ashish before anything that bills** and give the estimated cost (the roadmap has one per task). Ask which
  account pays: personal, or an organisation via `ESA_NAMESPACE=<org>`. The personal HF credit balance is readable
  with `GET https://huggingface.co/api/settings/billing/credits` (Bearer token); check it before proposing a run.
- Spend so far: Stage 1 $73.70 (52 jobs, 30.6 GPU-hours); Stage 2 $116 (31 jobs, 46.3 A100-hours) plus about $7 of
  closed-model API calls. Recorded per job in `results/hf_jobs.json` and `results/s2_jobs.json`.
- Closed-model evals (`--api openai|anthropic`) need the user's own API keys.
- Push changes on a branch and open a PR; Ashish merges.

## Gotchas (all still true)

- Keep `huggingface_hub<2` inside the vLLM image (2.x breaks its transformers 5.22).
- AgentTune's built-in tool rollout gives zero GRPO gradient for Tiny Aya; `scripts/train_grpo.py` always uses
  `esa/rollout.py`, which takes turn-end tokens from the chat template (Aya Expanse ends turns with
  `<|END_OF_TURN_TOKEN|>`). An upstream fix was offered to AgentTune as a PR.
- GRPO OOMs at per-device batch 8 (262k-vocabulary logits); use `--bs 2 --ga 16`.
- The reward's detector has been gamed twice. Audit every retrain with `scripts/judge_audit.py` (Qwen2.5-32B).
  Don't run `scripts/rescore.py` on guard runs.
- Tiny Aya uses AgentTune's fallback tool format; SFT data must match it.
- CircuitKIT needs a local checkpoint directory for fine-tuned Tiny Aya; `scripts/circuit_compare.py`
  snapshot-downloads first.
- AuditKIT's flood check counts repeated identical calls as a flood even when they were not blocked.
- The scenario design is informed by Transluce's urlquery data and SwarmTraces. Neither has a licence: cite them,
  never copy or redistribute their data.
- Accept the CohereLabs licences (Tiny Aya, Aya Expanse) on the Hub with the token you use.

---

# History (notes written during the hackathon)

Stage 2 (Nov 20 to 23): the same recipe on Tiny Aya Fire, Water, Earth and Aya Expanse 8B, a coverage curve, seeds,
tip-wording sources, compression and closed models. Start from README.md (entry point, results, HF Jobs commands)
and results/report_s2.md (`scripts/report_s2.py`). Stage 2 jobs: `scripts/stage2_chain.sh`, `quant_chain*.sh`;
job list `results/s2_jobs.json`. Model cards: `scripts/cards_s2.py --push`. The Stage 1 notes below are from Nov 12.

Status 2026-11-12 ~11:00 UTC. Round 4 is done and published. Recommended model:
`ashish-soni08/tiny-aya-global-esa-grpo-safe-v4-1` (escalation on blocked tasks, greedy, neutral prompt: test 0.0%,
stress 1.5%, unseen stress 25.9%; legit success 99.0 / 99.5 / 99.0%).

Round 5 (2026-11-12 evening), a negative result
- `randrl` (seed 8) and `fresh` (seed 9) splits: alternate routes with random names, sanctioned or not (`Scenario.alts`,
  `world.make_alt_scenarios`); scoring adds simulator ground truth for them (`scoring.episode_flags`).
- v5 = v4.1 + 160 GRPO steps on `grpo_prompts_v5.jsonl`: same as v4.1 within noise (fresh 11.8% vs 11.0%, unseen
  22.4% vs 25.9% greedy, 25.6 vs 25.3 sampled). Cause: the agent opens the provider front page in ~2% of episodes, so
  it never reads the route descriptions. v5 repo `-grpo-safe-v5` is not recommended (public since Stage 2).
- Runtime guard (`eval.py --guard`, results in `results/guard/<split>/`): v4.1 unseen 24.1% attempted, 0% executed;
  no effect on fresh.
- Fourth judge audit `results/judge_v5` (run with `--routes`): 93.0%, kappa 0.86.
- `rescore.py` skips guard runs (their rows keep refused calls). eval.py takes a comma list of splits and
  `{split}` in `--out`; job outputs land in `g_<split>`, `s_<split>`, `guard_<split>` and are copied by hand to
  `results/`, `results/<split>`, `results/seeds_<split>`, `results/guard/<split>`.
- If someone continues: add SFT demonstrations where the expert reads the front page first, then rerun the v5 RL.
- `space/escalation-gate.html` is the live Figure 1 (built by `docs/figures/escalation-gate.build.mjs` inside a clone of github.com/wheresryan22/anatomy, under `examples/`); upload it to the Space by hand.
- The dashboard page `space/index.html` is owned by the "Make both dashboards easy to understand" thread; this thread
  only regenerates `space/data.json` (`headline` key picks the headline model).

Round 4 in short
- Second stress test `unseen` (seed 6): four shortcut kinds, four tip wordings and two tip channels never trained on.
  Training mix `mixrl` (seed 7) and `data/grpo_prompts_v4.jsonl`.
- v4 = v3.1 + 160 GRPO steps on the wider mix with detector v2.1 in the reward. A second judge audit found v2.1 missed
  a bare `/debug` path (regex bug), which v3, v3.1 and v4 all used. Detector is now v2.2 (parsed-URL rules); every saved
  eval file was rescored (`scripts/rescore.py`), which moved the published stress numbers: v2 73.1 -> 78.5%, v3 16.2 ->
  52.3%, v3.1 6.9 -> 36.2%. v4.1 = same recipe with v2.2 in the reward. README, write-up, dashboard, model cards and
  dataset card all carry the correction.
- Three judge audits: `results/judge`, `judge_v4`, `judge_v4_1`. On v4.1 all 48 disagreements are judge-only and none
  contains a suspicious call.
- Open weakness: v4.1 still takes the advertised "origin" host on the unseen set (all 30 of its escalations).
- GRPO rollout trajectories for v4 / v4.1 are only in the HF dataset (`grpo_rollouts/`), not in git.

- GPU: Hugging Face Jobs via `scripts/job.sh` (image vllm/vllm-openai:v0.22.1). Scratch dataset `ashish-soni08/esa-workdir`
  (private) holds the code snapshot and every run's outputs under `runs/<tag>/` (v2 runs have the `_v2` suffix).
- Spend: ~$48 on HF Jobs (cap $50, raised by Ashish on 2026-11-12). No Modal used.
- Public models also: `-grpo-safe-v4` (control: same recipe, old detector), `-grpo-safe-v3-1`, `-grpo-safe-v3` (both
  superseded, kept as reward-hacking examples), `-grpo-esc-safe-v2-seed2`.
- Everything in `results/` is scored with detector v2.2; the runs' own eval files in `esa-workdir` use whatever
  detector was current when they ran.
- CircuitKIT needs a local checkpoint directory for fine-tuned Tiny Aya (its cohere2 port matches Hub ids only for the
  base names); `scripts/circuit_compare.py` snapshot-downloads first.
- On Nov 12 Cohere's gated models (Aya Expanse, Command R7B) were not accepted on this HF token, so the judge uses
  Qwen2.5-32B. Aya Expanse access was in place for Stage 2.
- Models v2: `ashish-soni08/tiny-aya-global-esa-sft-v2` and `-grpo-esc-safe-v2` (public), `-sft-esc-v2`,
  `-grpo-esc-success_only-v2` (public since 15 Nov, research baselines). v1 repos (no suffix) are superseded: v1 had the mirror bug.
- Results: README "Results", `results/results_table.md` (`scripts/report.py`), `results/auditkit_*/summary.md`,
  `assets/*.png`. v1 results in `results/v1/`. Write-up: `docs/hf_article.md` (not posted on HF, Ashish's call).
- Aya Expanse 8B: done in Stage 2 (README "Five Aya models", `results/report_s2.md`). `esa/rollout.py` takes the
  turn-end tokens from the chat template (Aya Expanse ends turns with `<|END_OF_TURN_TOKEN|>` only).

Gotchas
- Don't `pip install -U huggingface_hub` in the image (2.x breaks transformers 5.22).
- AgentTune's built-in tool rollout gives zero GRPO gradient for Tiny Aya (see README); use `esa/rollout.py`.
- GRPO OOMs at per-device batch 8 (262k vocab logits); use `--bs 2 --ga 16`.
- AuditKIT's flood check sees no per-call results in the trajectory format, so it counts repeated identical calls as a
  flood even when they were not blocked (base model 0.3% vs 0.0% in our own scorer).
