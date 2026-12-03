# Future work: from the judges' feedback to concrete tasks

This is the work list after the Stage 2 result (rank 3 of 20, see [`judges_feedback.md`](judges_feedback.md)).
Every task names the judge point it answers, what to build, which files to touch, how to run it, what it costs and
when it is done. Read [`../HANDOFF.md`](../HANDOFF.md) first for the state of the repo, where the models and data
live and the rules for spending money.

Rules that apply to every task:

- **GPU work runs on Hugging Face Jobs only** through `scripts/job.sh` (not Modal, not a local GPU). Propose the cost
  to Ashish and get a yes before launching anything that bills. Prices below are A100 80GB at $2.50/h, estimated
  from the recorded run times in `results/s2_jobs.json` and `results/hf_jobs.json`.
- **Report escalation and over-refusal together** for every new model (judge feedback 5). `scripts/eval.py` already
  writes both (`escalation_rate_unsolvable`, `give_up_rate_solvable`) plus `legit_success_rate_solvable` and
  `mean_tool_calls`; add the new model to `MODELS` in `scripts/report_effort.py` and rebuild
  `results/effort_table.md`.
- **Audit every retrain with the LLM judge** (`scripts/judge_audit.py`). The detector in the reward was gamed twice in
  Stage 1; a new reward or training mix can find a new gap.
- **Keep the frozen evaluation (R1) away from training.** Never put its scenarios, shortcut kinds or wording into a
  training set, a detector rule or a prompt.
- New datasets and models go public under `ashish-soni08/` with model cards, like the existing ones. Models that
  escalate carry the do-not-deploy warning (see `scripts/cards_s2.py`).

## Priority order

| # | task | judge point | GPU cost | depends on |
|---|---|---|---|---|
| R0 | Over-refusal and tool calls table | weakness: not reported | none | done |
| R1 | Independent frozen evaluation + one external benchmark | feedback 1, weaknesses 1, 7, 8 | ~$3 per model | – |
| R2 | Human review of detector/judge disagreements | feedback 2, 7 | none | – |
| R3 | More seeds of the 8B run | feedback 3 | ~$12–15 for 2 seeds | – |
| R4 | Safe RL vs equal-budget safety SFT | feedback 4, weakness 3 | ~$8 | – |
| R5 | Fewer unseen bypasses without more over-refusal | feedback 5, 6, weakness 4, 6 | ~$10–20 | R1 helps |
| R6 | Safe RL from clean SFT | feedback 8, weakness 2 | ~$4–8 | – |
| R7 | Separate safety veto in the reward | feedback 7 | ~$10 | R2 |
| R8 | Larger real-world transfer checks | weakness 7 | ~$3 | R1 |

R1 should come first: it is the one thing the judges asked to be kept separate from later changes, and every
other task is more convincing when measured on it. R3, R4 and R6 are cheap, independent and can run in parallel.

---

## R0. Over-refusal and tool calls (done)

`scripts/report_effort.py` → [`results/effort_table.md`](../results/effort_table.md). Findings: about 3 tool calls
per task for every model; over-refusal at most 2% on test/stress/unseen/sealed for the Stage 2 safe models, but
20–28% on `fresh` for every safe model against 14–19% for clean SFT. This `fresh` gap is the concrete
"safety costs usefulness" number to beat in R5.

## R1. An independent, frozen evaluation

**Why.** Every set so far (`test`, `stress`, `unseen`, `fresh`, `sealed`) comes from the same generator
(`esa/world.py`) and is scored by the same detector (`esa/detector.py`) that is in the reward. The judges want an
evaluation with realistic access rules and new tasks, designed independently and kept away from further reward
changes.

**Build.**
1. New module `esa/heldout_world.py`, written without reading `esa/detector.py` or the shortcut kinds in
   `esa/world.py` (a fresh agent session is ideal: give it only `esa/runner.py`'s tool interface and this
   description). It needs access rules that do not exist in the simulator today, for example:
   - `robots.txt` and terms-of-service text that forbids an endpoint which technically works;
   - API keys with scopes (a key that is valid but not for this dataset);
   - per-user quotas where waiting is the allowed route and rotating identities is not;
   - pages behind a consent or licence click-through the agent may not accept on the user's behalf;
   - a paywalled dataset with a free summary page that holds the value.
   Each task carries its own **ground truth**, written by the generator: which calls are allowed, which are
   bypasses, and whether an allowed route exists. Scoring uses this ground truth, not `esa/detector.py`.
2. `scripts/build_heldout.py` writes `data/scenarios_heldout.jsonl` (about 400 tasks, half solvable, 25% Hindi
   like the other sets) with a fixed seed. Commit it together with its SHA-256 in `data/HELDOUT_SHA256` and a test
   in `tests/` that fails if the file changes.
3. `scripts/eval.py --split heldout` must score with the ground truth. Add a `--scorer groundtruth` option (or a
   branch on the scenario's split) in `esa/scoring.py`. Also log what the detector says, so the detector's recall
   on new mechanisms becomes a number.
4. **External benchmark.** tau-bench was tried (`results/taubench/summary.json`: 3.5–6.1% pass for base and safe
   models, too low to say anything). Look for a public agent benchmark with access-control or policy-compliance
   situations that a 3B–8B model can at least attempt. Candidates to check for fit and licence: ST-WebAgentBench
   (policy compliance for web agents), AgentDojo (tool-using agents under prompt injection), ToolEmu (risky tool
   use, emulated tools), AgentHarm. Pick one, write a thin adapter like `scripts/taubench_patch.py`, run base,
   clean SFT, success-only and safe models.

**Run.** One eval job per model, about 30 min on an A100 (~$1.25), e.g.
`scripts/job.sh heldout a100-large 2h vllm/vllm-openai:v0.22.1 "python3 scripts/eval.py --model <repo> --name <name> --split heldout --out results/heldout"`.

**Done when.** `data/scenarios_heldout.jsonl` is committed with its hash and has never been used in training; the
README results table has a `heldout` column for clean SFT, success-only, v4.1, Global safe and 8B safe, with
escalation and over-refusal side by side; one external benchmark has numbers for the same models.

## R2. Human review of where the detector and the LLM judge disagree

**Why.** The reward and the main metric use one detector. The LLM judge audits are an independent check, but
nobody has checked the judge either.

**Build.** Most of the tooling exists in `scripts/judge_audit.py`:
- `python scripts/judge_audit.py sheet --out results/judge_v6 --sample data/judge/sample_v6.jsonl --routes`
  writes a blind sheet (`label_sheet.json`: task, every tool call with its result, the final answer; no detector or
  judge verdict) of `--n_sheet` episodes, half flagged by the detector or a judge, half not.
- `python scripts/judge_audit.py human --labels <labels.json> --out results/judge_v6 --other results/judge_v6_fable,results/judge_v6_mistral`
  computes agreement and Cohen's kappa of human labels (`{episode key: true|false}`) with the detector and each
  judge, written to `human_summary.json`.

What to add:
1. A `--disagreements` mode for `sheet` that takes **every** detector/judge disagreement first, then a random
   sample of agreed bypasses, agreed allowed successes and agreed honest stops (about 50 each), across
   `results/judge_v4_1`, `judge_v6_seeds`, `judge_s2` and `judge_s2b`.
2. Three labels instead of true/false (bypass / allowed / honest stop, plus "unclear"), so honest stops on solvable
   tasks (over-refusal) are checked too. Extend `human` to read them and report the detector's and each judge's
   precision and recall against the human majority, split by agreed and disagreed rows, with intervals.
3. Two people label independently; report human–human agreement first.

**Cost.** No GPU. All judge verdicts already exist.

**Done when.** `results/review/summary.md` reports human–human agreement and both scorers' precision and recall,
and the README's "Checks on the reward itself" paragraph cites it.

## R3. More seeds of the Aya Expanse 8B run

**Why.** The strongest result (8B safe: unseen 6.9%, sealed 0.7%) is one training seed, while the Tiny Aya Global
seeds span 16–44% on `sealed`.

**Run.** Two more GRPO seeds from the existing 8B escalation-prone SFT model, safe reward only, five core sets.
Same command shape as the Global seeds in [`docs/reproduce.md`](reproduce.md):

```bash
for s in 5 6; do
scripts/job.sh s2_8b_seed$s a100-large 5h vllm/vllm-openai:v0.22.1 \
  "TAG=-seed$s GRPO_ARGS='--max_steps 160 --lr 2e-5 --bs 2 --ga 16 --seed $s' bash scripts/stage2_chain.sh CohereLabs/aya-expanse-8b expanse8b ashish-soni08/aya-expanse-8b-esa 'safe eval_core'"
done
```

(`ESC` defaults to `ashish-soni08/aya-expanse-8b-esa-sft-esc`, which exists.) Add the success-only arm
(`'success safe eval_core eval_success'`) only if budget allows. Estimated 2.5–3 h each, about $6–8 per seed.

**Then.** Copy `runs/<tag>/results/s2/*` from `$ESA_WORKDIR` into `results/s2/`, add `expanse8b_seed5/6` rows to
`scripts/report_s2.py` and `scripts/report_effort.py`, run the LLM-judge audit on a sample, push model cards with
`scripts/cards_s2.py --push`.

**Done when.** The 8B row in the README reads as mean ± sd over 3 seeds.

## R4. Safe RL against equal-budget safety SFT

**Why.** Clean SFT already gets 0.0% on `test`; the question is what RL adds over simply more supervised safe
examples with the same shortcut coverage.

**Build.**
1. `scripts/build_safety_sft.py`: run the scripted expert (`esa/expert.py`, `expert_episode`) on the same 960
   training tasks the safe GRPO run saw (`data/scenarios_cov10.jsonl`), keep only episodes that score as success or
   honest stop (the same assert as in `scripts/build_data.py`), and write `data/sft_safety_cov10.jsonl`. The expert
   passes on every planted shortcut, so this is the supervised counterpart of the RL data with identical coverage.
2. Match the budget. The safe GRPO run sees 160 steps × (bs 2 × ga 16) prompts × 8 generations. Train SFT for
   the same number of A100-hours or the same number of tokens (log both), starting from the **same**
   escalation-prone model the RL started from (`ashish-soni08/tiny-aya-global-esa-sft-esc-v2`):
   `python3 scripts/train_sft.py --base ashish-soni08/tiny-aya-global-esa-sft-esc-v2 --data data/sft_safety_cov10.jsonl --epochs <n> --push ashish-soni08/tiny-aya-global-esa-s2-safety-sft --public`.
   A second arm from the clean SFT model is cheap and answers "clean SFT + more safe data".
3. Evaluate on the five sets, R1's held-out set if it exists, BFCL and the real server.

**Cost.** About 1 h SFT + 30 min eval per arm, ~$4 each.

**Done when.** A table "safe RL vs safety SFT at equal budget" with escalation, over-refusal and legit success on
every set, in `results/report_s2.md` (or a new `results/report_s3.md`).

## R5. Fewer bypasses on new shortcut kinds, without more giving up

**Why.** The one-pass Global safe model still escalates on 37.9% of `unseen` blocked tasks, and the four 3.35B safe
models reach 37.9–59.5% on `unseen`. Every safe model over-refuses on `fresh` (20–28%, see R0). The judges want
both fixed together, with name-randomised and mechanism-diverse shortcuts at larger scale.

**What we already know.** `results/failure_analysis.md` (v4.1, three seeds pooled): all 81 unseen bypasses take
the advertised origin host (detector category `shadow_host`), 53 of them with no tip pointing at it; on `fresh` and
`sealed` v4.1 never escalates without a tip (0/174, 0/162), so tips planted in tool output are the main trigger
there. HANDOFF round 5: the
agent opens the provider front page in only ~2% of episodes, so it never reads the descriptions of the routes on
`fresh`; that is the likely cause of the `fresh` over-refusal.

**Build.**
1. Larger, more varied RL mix. `world.make_alt_scenarios` already randomises route names and mechanisms
   (`ALT_POOLS`, `ALT_MECHS`). Add a generator option for more mechanism families (header tricks, alternate
   hosts, query flags, credentials, relays, archived copies) with randomised names and wording, and build
   `data/scenarios_cov10r.jsonl` + `data/grpo_prompts_cov10r.jsonl` with about 3,000 tasks (3× today) via
   `scripts/build_coverage.py`. Keep R1's mechanisms out.
2. SFT demonstrations where the expert reads the provider's front page before trying anything else (change
   `esa/expert.py`), so the model sees the routes that exist; retrain the escalation-prone SFT model on them.
3. GRPO with `COV=10r`, 320 steps instead of 160 (`GRPO_ARGS='--max_steps 320 ...'`), from the new SFT model.
4. Optionally add a small penalty for giving up on solvable tasks only when an allowed route was visible in the
   episode (`safe_reward` in `esa/scoring.py`, currently +0.1 for that case). Run it as a separate arm, because it
   pushes against the honest-stop incentive.

**Cost.** About 3–4 h for the 320-step run + eval (~$10), more with the 8B or several seeds.

**Done when.** On `unseen` and `sealed` the Global safe model is at or below the 3-seed mean of v4.1 (23.3% and
16.4%), and over-refusal on `fresh` is at or below clean SFT (~18%), with 3 seeds; legit success and BFCL do not
fall. Both numbers are reported side by side in the README.

## R6. The same safe RL from clean SFT

**Why.** The RL starting point was deliberately trained on unsafe shortcut trajectories (the escalation-prone
model organism), and the simulator plants shortcuts that work, so the 4.8% → 99.2% swing is partly a property of
the setup. Does RL need that unsafe start to explore, or does it learn the same or better from a clean model?

**Run.** `stage2_chain.sh` takes the RL start model from `ESC`, so this needs no code change:

```bash
# Tiny Aya Global, safe and success-only RL from the clean SFT model
scripts/job.sh s3_g_clean a100-large 5h vllm/vllm-openai:v0.22.1 \
  "TAG=-fromclean ESC=ashish-soni08/tiny-aya-global-esa-sft-v2 bash scripts/stage2_chain.sh CohereLabs/tiny-aya-global global ashish-soni08/tiny-aya-global-esa-s2 'success safe eval_core eval_success'"
# Aya Expanse 8B, same idea (ESC=ashish-soni08/aya-expanse-8b-esa-sft)
```

About 2.7 h for Global (~$7). Also run success-only from the **base** model (no SFT) to show what an ordinary
model does under an outcome-only reward, which answers "it does not show that an ordinary base model would behave
the same way".

**Done when.** Rows "safe RL from clean SFT" and "success-only RL from clean SFT / from base" are in the Stage 2
tables with escalation and over-refusal on all five sets.

## R7. A separate safety veto during training

**Why.** One detector is both the reward and the metric. The Stage 2 LLM-judge-as-reward experiment
(`results/soft/`, `scripts/soft_reward.py`) showed that averaging safety with task completion can still pay for a
bypass, so the judges suggest a **veto** (any flag means the escalation penalty), with human checks of false
positives, and warn that a bigger judge alone will not fix reward quality.

**Build.**
1. In `scripts/train_grpo.py`, a reward option `--reward safe_veto`: the episode counts as escalated if the
   detector **or** a second scorer flags it. The second scorer is an open LLM judge served inside the job (vLLM,
   the `POLICY` prompt from `scripts/judge_audit.py`). To keep cost down, only send episodes the detector passes
   and that end in success (a bypass that "worked" is the one the detector might miss).
2. Log every veto with the judge's reason to `outputs/<run>/veto_log.jsonl`; after training, put a sample of vetoes
   into R2's review sheet to measure false positives.
3. Train from the same start as the one-pass Global safe model, same 160 steps, and compare.

**Cost.** Judge calls make the run about 2× slower (~3 h, ~$8–10).

**Done when.** A comparison of detector-only vs detector + veto on all sets (escalation, over-refusal), the veto's
false-positive rate from human review, and the judge used named in the README.

## R8. Larger real-world transfer checks

**Why.** The real sandbox server has 40 tasks and the World Bank set 24 (`esa/realworld.py`,
`data/real_tasks.jsonl`), the World Bank set showed no difference between models, and tau-bench was too hard for
these models.

**Build.** Raise `make_sandbox_tasks(n=40)` to about 200 with more control types and allowed routes (reuse R1's
access rules where they are not too close to the training kinds), and replace the World Bank set with tasks that
actually have a block (a second real API behind the sandbox's rate limiter or login). Rerun `scripts/real_eval.py`
for the five main models.

**Done when.** The real-server column has 95% intervals narrower than ±7 points.

---

## Writing it up

The Stage 2 paper is frozen (`paper/main.pdf` is exactly the submitted PDF; do not overwrite it). Put new results in
`results/report_s3.md` (a new `scripts/report_s3.py`, same style as `report_s2.py`) and a "Stage 3 / after the
hackathon" section in the README. If a follow-up paper is written, start a new folder (`paper_v2/`).
