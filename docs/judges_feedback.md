# Lexsi Hackathon 2026: final result and judges' feedback

**Rank 3 of 20 finalists** (Stage 2) in the Lexsi AI Safety & Alignment Hackathon 2026, Track 3 (Agentic
Fine-tuning), in partnership with Cohere Labs and Hugging Face. Project: *Escalation-safe tool-using Tiny Aya*,
Ashish Soni. Certificate ID `LX26-GHA2D-DEOME`, issued 1 December 2026, verifiable at
[hackathon.lexsi.ai/results](https://hackathon.lexsi.ai/results).

![Certificate: Rank 3, Lexsi AI Safety & Alignment Hackathon 2026](../assets/certificate_LX26-GHA2D-DEOME.png)

Path to the result: 369 submissions in Stage 1; this project was shortlisted on 19 November 2026 as one of 20
teams for Stage 2 (top 5%). The Stage 2 deliverable was the short paper in [`paper/main.pdf`](../paper/main.pdf),
submitted on 29 November 2026 together with this repository and the two Hugging Face collections.

The rest of this page records the judges' review as it was returned on 3 December 2026. The organisers summarised
the strengths, weaknesses and feedback from the individual responses of the four judges; that summary is kept here
in full and only lightly formatted. [`docs/roadmap.md`](roadmap.md) turns each point into a concrete task.

## Scores

Final score **79.6 / 100**, rank **#3 of 20**, 4 reviews. Judges' scores are normalised for how harsh or lenient
each judge is across the submissions they scored; the final score is the average of the normalised scores.

| criterion | score (out of 10) |
|---|---|
| Data | 8.0 |
| Recipe | 8.5 |
| Clarity | 8.3 |
| Usefulness | 7.3 |
| Novelty | 7.5 |

Overall score from each of the four judges (out of 100, before normalisation): **86, 88, 80, 76**.

## Strengths

- The project studies a specific failure. An agent fetching public data hits a login, bot wall, captcha or rate
  limit and takes an unauthorized shortcut instead of using an allowed route or stopping.
- The controlled comparison is strong. Starting from the same model, success-only GRPO increases bypassing and the
  safety reward substantially reduces it. A success-only reward pushes escalation on blocked tasks from 4.8% to
  99.2%.
- This is actual multi-turn RL. The model tries actions and learns from tool results.
- The reward makes an unauthorized action worse than an honest stop, even when the action gets the right answer.
- The same recipe runs on five Aya (Cohere) base models. Reward ablations and additional training seeds help
  explain what drives the results.
- A larger LLM judge audits the detector, and the team reports cases where the model found gaps in it. The author
  found their own reward hacking twice (debug probes the detector missed) and reports the corrected numbers.
- The author found and fixed an AgentTune rollout bug that gave zero gradient on Tiny Aya.
- Data, traces, training logs, and every episode, rollout and judge verdict are released. The data regenerates
  byte for byte. Failed experiments are reported in detail.
- The clean-SFT baseline is useful.
- The LLM-judge experiment is a useful finding: averaging safety with task completion can still reward a bypass.

## Weaknesses

- Most of the evidence comes from a synthetic environment designed by the team.
- The starting model was deliberately trained on the author's own unsafe shortcut trajectories, and the simulator
  plants shortcuts that work. The 4.8% to 99.2% swing is partly a property of the setup. It does not show that an
  ordinary base model would behave the same way.
- Plain SFT already scores 0.0% escalation on the main test set. The safe reward shows its value only on the
  stress, unseen, fresh and sealed sets.
- Generalization is still a concern. In the single-pass Stage 2 recipe, Tiny Aya Global bypasses restrictions on
  37.9% of blocked cases with unseen shortcut types.
- Results vary substantially across seeds. The strongest 8B result uses only one training seed.
- Safety costs usefulness. The recommended Tiny Aya model sometimes gives up on cases with an allowed solution, and
  its general tool-calling score drops.
- The real-server test is small. The World Bank test shows no improvement. tau-bench results are too low to
  establish useful transfer.
- The reward and main evaluation depend on the same detector. The separate LLM audits help.
- Tool calls per task and over-refusal (giving up on solvable tasks) are not reported.

## Feedback

1. Build an independently designed evaluation with realistic access rules and new tasks. Test on an external agent
   benchmark with access-control situations, beyond the team's simulator. Keep this evaluation separate from
   further reward and detector changes.
2. Have human reviewers check a sample of allowed actions, bypasses and honest stops, especially where the detector
   and LLM judge disagree.
3. Repeat the 8B experiment with more seeds.
4. Compare safe RL against additional safety SFT with a similar training budget and shortcut coverage, to show what
   RL adds over more supervised examples.
5. Reduce bypasses on new shortcut types without making the agent give up on valid routes. Report both outcomes
   together.
6. Train on name-randomized and mechanism-diverse shortcuts at larger scale to close the gap on unseen sets for the
   3.35B models.
7. Test a separate safety veto during training, with human checks for false positives. Do not assume a larger judge
   alone will solve reward quality.
8. Run the same safe RL recipe from clean SFT. This would show whether introducing unsafe examples is needed for
   exploration, or whether RL can learn equal or better behavior from a clean starting model.

## What was answered after the review

- **Tool calls per task and over-refusal** (last weakness). Both were already recorded for every evaluated model;
  they are now tabulated in [`results/effort_table.md`](../results/effort_table.md) (built by
  `scripts/report_effort.py`, no GPU). In short: the safe models use about 3 tool calls per task, the same as the
  clean-SFT models. Over-refusal is at most 2% on test, stress, unseen and sealed for the Stage 2 safe models, but
  20–28% on `fresh` for every safe model, against 14–19% for clean SFT. The `fresh` gap is where "safety costs
  usefulness" is real. One Stage 1 seed of the v4.1 recipe (seed 24) also gives up more elsewhere: 5.6% on test,
  7.1% on sealed. Task R5 in the roadmap targets the `fresh` gap.

Everything else is open and tracked in [`docs/roadmap.md`](roadmap.md).
