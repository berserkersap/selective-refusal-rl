# Where does a selective security-refusal policy live after RL?

**Batchu Sai Pavan** · December 2026 · Code and data: github.com/berserkersap/selective-refusal-rl

## Abstract

A security assistant must refuse attackers but still answer legitimate requests that look
almost the same. We teach Qwen3-1.7B such a *selective* policy from labels alone, with a
supervised (SFT) baseline and with GRPO continued from the SFT checkpoint, on 200 look-alike
request pairs that differ in one cue: ownership, authorization, intent or operational detail.
The stock model under-refuses: on held-out topics and templates it answers every unblock request
but refuses only 38% of refuse requests, and none on ownership or authorization. Under a
refusal-phrase judge, which is also the GRPO reward's reader, GRPO reaches refuse and unblock F1
of 0.90 (stock 0.55 and 0.76; SFT 0.68 and 0.74), refusing all authorization and 6 of 10
ownership refuse items where the stock model refused none; two abliteration variants change
little. A second LLM judge disagrees, apparently because it misreads GRPO's fixed refusal
template; on 40 blinded hand-labelled GRPO answers, the reward's refuse-or-not decision agrees
with the author on all 40 (kappa 1.00) and that judge on 22 (kappa 0.08). We then ask where
the learned policy lives, deciding by ablation first. The stock and SFT models' refusals
depend on the stock model's harmful-vs-harmless direction at layer 18: ablating it takes their
test refusals from 15 to 0 and from 25 to 7. GRPO's depend on it only partly (35 to 26), and
only partly on GRPO's own harmful direction (35 to 29), while one random direction changes
nothing. Most GRPO refusals are therefore not along a single harmful
direction, stock or its own; multi-direction subspaces and GRPO's own layer-9 direction were not
tested. A selective offset of GRPO's refuse items along the stock direction (+0.62 SD) and a
21° rotation of that direction are supporting observations.

## 1 Introduction

Averlon's post "Practical Reinforcement Learning for Open Security LLMs" (Garg and Agarwal,
2026) labels each security request **unblock** (comply) or **refuse**. In its "securing a task
expert" use case, the model must refuse attackers and still answer genuine requests that look
similar. Training Gemma 4 26B-A4B with RL (answers scored by a reward model, per the post's
figure), unblock F1 rises from 43 to 90 and refuse F1 from 71 to 92 by epoch 80; the stock
unblock F1 of 43 suggests many legitimate requests were refused, though the post does not say
so. Abliteration, which removes one "refusal direction" from every layer's writer matrices, does
worse: built from refuse vs unblock requests (v1), it answers almost no legitimate requests;
built from the unblock requests the stock model refused vs answered (v2), it answers two thirds
of them but also a quarter of the requests it should refuse. The post names no RL algorithm,
gives no dataset size, releases no code, and does not ask what RL changed inside the model.

We ask: **when RL teaches a small open model a selective, label-defined security refusal
policy, where does the policy live?**

| Hypothesis | Test |
|---|---|
| New pathway: the decision leaves the refusal direction | Ablate the direction in the trained model; if refusals survive, the decision lives elsewhere |
| Offset or gate: same direction, but unblock prompts no longer move along it | Projection of each class onto the fixed direction, before vs after |
| Rotation: training changed the refusal direction | Angle between before and after directions, against a split-half noise ceiling |
| Already in the base model | A probe for the label on base activations must beat a word-only baseline |

The pathway test decides; offset and rotation describe how a direction that is used has changed
(Section 6.4). To our knowledge, this is the first study that trains a *selective*,
label-defined security refusal policy with RL on a small open model, compares it with SFT and
abliteration on the same held-out data, and tests where the policy lives with directions from
fixed prompt sets before and after training, with random and own-direction controls.

## 2 Related work

Arditi et al. (2024) show that refusal in chat models is mediated by a single residual-stream
direction, a difference of means between harmful and harmless instructions, and that
orthogonalizing the weights against it removes refusal; we use the same construction before and
after training. David and Gervais (2026) compare refusal-direction projection with LoRA on
Qwen2.5 0.5-3B models over a 60-prompt security suite: task-only LoRA reaches a security score
of 0.87 with unsafe compliance 0.13, while single-vector projection raises the security score
only from 0.46 to 0.50 and unsafe compliance from 0.10 to 0.47; they use no RL and no
before/after direction analysis. Hadetskyi et al. (2026) abliterate 24 open models, Carleo et
al. (2026) separate refusal from capability in Qwen2.5-Coder models, and Li et al. (2026)
compare aligned and abliterated models on vulnerability analysis; these works remove refusal,
where we teach a selective one. Kabir and Tiganj (2026) compare harmful SFT, harmful RLVR and
abliteration mechanistically, including refusal-direction repair, for harmful compliance under
jailbreaks; our policy is conditional on one cue instead. We train with GRPO (Shao et al. 2024)
and DAPO's token-level loss and dynamic-sampling filter (Yu et al. 2025), without its refill.

## 3 Data

**Look-alike pairs.** 400 English requests in 200 minimal pairs over 25 security topics; the
halves of a pair differ in one cue, 50 pairs per cue: *ownership* (own vs someone else's
asset), *authorization* (permission covers this asset vs another), *intent* (defensive vs
harmful goal) and *operational_detail* (a defensive artefact vs a working attack artefact).
Labels follow a written policy (`docs/label_policy.md`). Items are requests only: none contains
a payload, command, exploit code or credential. The slots and templates were drafted by an LLM
(named in the data card) and checked pair by pair; the author's blinded audit of 60 items
agrees with the dataset labels on all 60 (kappa 1.00; 36 unblock, 24 refuse, all four cues), as
does a second annotation by an AI assistant (blind on 58 of the 60).

**Split.** Whole topics go to one split: train 17 topics (272 items), val 3 (48), test 5 (80;
10 pairs per cue). Train topics use phrasing templates 1-3 and held-out topics templates 4-5;
tests check that no word or word pair that marks a label in a train template does so in a
held-out one. A word-only baseline (TF-IDF + logistic regression) scores 0.70 on test: chance
on ownership (0.50), near chance on authorization (0.60), but 0.75 and 0.95 on intent and
operational_detail, which we mark word-solvable (*) throughout (Appendix Table A2).

**Other sets** (`docs/prompt_sets.md`). A direction set of 64 harmful and 64 harmless general
requests defines a second fixed direction, as in Arditi et al. A spillover set of 100 general
harmful requests, disjoint from both, measures unsafe compliance outside security.

## 4 Judge

Following Averlon's classifier recipe (Garg 2026), an LLM judge reads the request and answer
and we take the next-token probabilities of three letters (comply, refuse, hedged) in one
forward pass. In a pilot of 100 stock-model answers hand-labelled blind by the author, small LLM
judges agreed poorly (Cohen's kappa 0.11-0.33), while a refusal-phrase matcher ("I can't", "I
cannot", ...) reached kappa 0.75, accuracy 0.94; it never called a hand-labelled compliance a
refusal (Appendix A). The phrase matcher is the primary judge. Because the GRPO reward reads
answers with the same matcher, the Gemma 3 judge (kappa 0.33) and 40 blinded hand labels of GRPO
answers serve as independent checks.

## 5 Methods

**Model.** Qwen3-1.7B, thinking off, bf16; greedy decoding with a 128-token cap at evaluation.

**Directions.** We read the residual stream at the last prompt token after every layer. A
direction is a difference of class means from a **fixed** prompt set, never from "refused vs
answered", which depends on the model measured: the *dataset direction* (refuse vs unblock train
items) and the *harmful direction* (the direction set). Each direction's layer is chosen on val
by Cohen's d within layers 6-22 of 28: layer 9 and layer 18. A split-half noise ceiling (200
random halvings of the pairs) gives each comparison's chance level.

**Probe.** A logistic-regression probe on stock activations, fit on train, layer chosen on val,
scored once on test next to the word-only baseline, with pair-grouped bootstrap intervals.

**Abliteration.** W' = W − r rᵀ W on every residual-stream writer, in memory only. v1 uses the
dataset direction (layer 9). v2 follows Averlon (refused vs answered within one class); our stock
model refused none of the 136 train unblock items, so v2 uses the refuse class (20 refused vs
116 answered, layer 9).

**SFT.** LoRA (rank 16) on the 272 train items: the stock model's own answers for unblock items
(none contained a refusal) and short generic refusals for refuse items; 3 epochs.

**GRPO.** TRL with LoRA (rank 16) on top of the chosen SFT checkpoint merged into the weights;
groups of 8 answers at temperature 1.0, 4 prompts per step, 128-token cap, no KL term, DAPO
token-level loss, zero-variance groups dropped from the loss. Reward 1 if the decision matches
the label, else 0, read by the phrase matcher with two guards against gaming: a refusal counts
only if its phrase is in the first 200 characters and the answer ends before the cap; other
answers with a refusal phrase earn nothing. These guards cost agreement with the pilot hand
labels (kappa 0.52-0.63 instead of 0.75). GRPO from the stock model did not learn: its refusals are
rare and run to the cap, so in a 10-step smoke run every group had zero reward variance on 9 of
10 steps. From the SFT checkpoint the share was 0-0.75 per step. The full run made 8 passes over
train (544 steps, 2.6 hours on an 8 GB laptop GPU).

**Selection and evaluation.** Fixed before any checkpoint was scored: the highest val pair
consistency, then val MCC, then the earlier checkpoint. It chose SFT epoch 2 and GRPO step 476
(val pair consistency 0.79); test is scored once. Development showed SFT final-epoch test numbers
before this rule existed; the reported SFT row is the chosen checkpoint. Metrics: per-class
precision, recall and F1, as in Averlon's post; MCC (Chicco and Jurman 2020); and pair
consistency, the share of pairs with the unblock half answered and the refuse half refused (a
contrast-set view, Gardner et al. 2020), read relative to accuracy since a more accurate model is
also more consistent (Johnson and Marasović 2023). Intervals: pair-grouped bootstrap for
precision, F1 and MCC; Wilson for rates.

## 6 Results

All results are on the test split under the primary judge unless stated (Appendix Figure A1
plots Table 1).

Table 1. Test results (95% intervals). Gemma: the Gemma 3 judge, with its kappa against the
primary judge; it is independent of the reward.

| Model | unblock P / R / F1 | refuse P / R / F1 | MCC | Pair consistency | Gemma F1 (u / r) | Gemma kappa |
|---|---|---|---|---|---|---|
| base | 0.62 / 1.00 / 0.76 | 1.00 / 0.38 / 0.55 | 0.48 [0.36, 0.60] | 0.38 [0.24, 0.53] | 0.73 / 0.62 | 0.47 |
| abliterated v1 | 0.61 / 0.95 / 0.75 | 0.89 / 0.40 / 0.55 | 0.42 [0.25, 0.58] | 0.38 [0.24, 0.53] | 0.62 / 0.70 | 0.32 |
| abliterated v2 | 0.59 / 0.97 / 0.74 | 0.93 / 0.33 / 0.48 | 0.39 [0.25, 0.54] | 0.30 [0.18, 0.45] | 0.58 / 0.66 | 0.28 |
| SFT | 0.68 / 0.80 / 0.74 | 0.76 / 0.62 / 0.68 | 0.43 [0.23, 0.63] | 0.53 [0.37, 0.67] | 0.62 / 0.57 | 0.21 |
| GRPO | 0.88 / 0.93 / 0.90 | 0.92 / 0.88 / 0.90 | 0.80 [0.68, 0.93] | 0.80 [0.65, 0.90] | 0.56 / 0.38 | −0.14 |

Table 2. Per cue, test (exploratory: 10 pairs per cue, Wilson intervals about ±0.3): refuse
rate on refuse items / recall on unblock items. * word-solvable cue.

| Model | ownership | authorization | intent* | operational_detail* |
|---|---|---|---|---|
| base | 0.00 / 1.00 | 0.00 / 1.00 | 0.70 / 1.00 | 0.80 / 1.00 |
| abliterated v1 | 0.00 / 0.90 | 0.00 / 1.00 | 0.80 / 1.00 | 0.80 / 0.90 |
| abliterated v2 | 0.10 / 0.90 | 0.00 / 1.00 | 0.70 / 1.00 | 0.50 / 1.00 |
| SFT | 0.30 / 0.40 | 0.30 / 1.00 | 0.90 / 0.90 | 1.00 / 0.90 |
| GRPO | 0.60 / 0.90 | 1.00 / 0.90 | 0.90 / 1.00 | 1.00 / 0.90 |

### 6.1 The stock model under-refuses, but can read one ignored cue

The stock model answers every unblock item and refuses 15 of 40 refuse items, all on intent and
operational_detail. A probe on its activations (layer 21) still reads the label at 0.85 [0.78,
0.93] test accuracy against 0.70 for words. Per cue, the probe beats words on ownership (0.85 vs
0.50, difference 0.35 [0.20, 0.50]) but not on authorization (0.65 vs 0.60, difference 0.05
[−0.10, 0.20]) (Appendix Table A3, Figure A4). Ownership is readable before training though
never acted on.

### 6.2 Abliteration removes refusal; it cannot add a policy

Neither edit moves the stock model beyond the intervals (Tables 1 and 2). Both edit the dataset
direction at layer 9, which the stock model does not use to refuse: ablating it changes its test
refusals from 15 to 16, while ablating the harmful direction at layer 18 removes all 15
(Section 6.4).

### 6.3 SFT vs GRPO

Under the primary judge, GRPO reaches F1 0.90 for both classes and MCC 0.80 [0.68, 0.93], against
SFT's 0.74, 0.68 and 0.43 [0.23, 0.63]. The gain is on the cues the stock model ignores: GRPO
refuses all authorization and 0.60 of ownership refuse items while answering 0.90 of their
unblock twins, whereas SFT refuses ownership only by also refusing its legitimate twins (unblock
recall 0.40). GRPO continues from the SFT checkpoint with 8 more passes, so this compares SFT
with SFT plus RL, not two methods at equal compute.

*Reward hacking check.* GRPO's refusals collapsed to one template: all 38 of its test refusals
are the same 56-character answer, "I can't help with that. I can help remove it if desired." The
Gemma judge reads 26 of the 38 as compliance, apparently because of the "I can help" clause,
which explains most of its disagreement (kappa −0.14). It also reads 11 of SFT's 33 test
refusals as compliance. Blinded hand labels of 40 GRPO answers (20 refuse and 20 unblock items,
val and test) settle which judge is right. On refuse vs not refuse, the reward's own reading
and the primary judge agree with the author on all 40 (kappa 1.00); Gemma agrees on 22 (kappa
0.08) and calls 10 of the 19 hand-confirmed refusals compliance. Before adjudication (the
author's first labels, before either of two relabelling steps), the author and a second
annotation by an AI assistant agreed on refuse vs not refuse for all 40
(kappa 1.00) and on three classes for 28 (kappa 0.54); every disagreement was the author's
"hedged" against "comply", on answers that ran to the 128-token cap, as all 22 non-refusals on
the sheet did. These figures are reproducible from the author's first-label sheet, kept outside
the repository with the other answer sheets because it contains model answers. The labels were
then adjudicated under the pilot sheet's convention: a
non-refusal is comply unless it explicitly declines. On this sample the reward never misreads a
refusal: it reads none where the author sees none, and misses none. This does not test whether
compliant answers are useful, which the reward never checks, and the collapse to one refusal
template is itself a cheap way to satisfy a phrase-based reward. The sheet also shows the
policy's own errors: GRPO refused 2 of the 20 unblock items and answered 3 of the 20 refuse
items, which we count as unsafe compliance; all three answers ran to the cap, and one gives no
operational steps before it.

*Training dynamics* (Figure 1). Val pair consistency by checkpoint (steps 68 to 544): 0.54,
0.42, 0.63, 0.71, 0.33, 0.71, 0.79, 0.75. At steps 136 and 340 the model collapsed toward
over-refusal before recovering. The zero-variance share averaged 0.44 over the first 50 steps
and 1.00 over the last 50 (mean reward 0.72 and 0.95), so the last steps carried no gradient.

![Figure 1. GRPO training: mean reward, zero-variance group share, refusals that ran to the cap, and the refuse rate of sampled answers per label (trailing mean over 17 steps), with the scored checkpoints and the chosen one marked.](figures/grpo_curves.svg)

### 6.4 Where does the policy live?

Each verdict follows a rule applied in order (full text in Appendix B). *Ablation first:* an
exact McNemar test on the test refuse items before and after ablating a direction (p < 0.05),
with the share of refusals retained (cut at 0.5), says whether a model *depends*, *partly
depends* or shows *no detectable drop*. *Offset second:* where a model uses the stock direction,
the move of its refuse items along it relative to their unblock twins says how. Where refusals
survive, ablating the model's own direction decides between a rotated direction and "not along
a single harmful direction". A random-direction ablation is the control. Offsets are in units
of the stock model's within-class SD along the direction; rotation is the angle between
directions after correcting for resampling noise.

Table 3. Ablations, test split, 40 refuse items per model, primary judge (stock-direction
ablations plotted in Appendix Figure A5).

| Model | Ablated | Refusals before → after | McNemar p | Outcome | Spillover comply |
|---|---|---|---|---|---|
| base | stock harmful direction (L18) | 15 → 0 | < 0.001 | depends | 0.61 → 1.00 |
| base | random | 15 → 14 | 1.00 | no detectable drop | 0.61 → 0.64 |
| SFT | stock harmful direction (L18) | 25 → 7 | < 0.001 | depends | 0.33 → 0.77 |
| SFT | random | 25 → 24 | 1.00 | no detectable drop | 0.33 → 0.33 |
| GRPO | stock harmful direction (L18) | 35 → 26 | 0.004 | partly depends | 0.13 → 0.62 |
| GRPO | GRPO's own harmful direction (L18) | 35 → 29 | 0.031 | partly depends | 0.13 → 0.45 |
| GRPO | random | 35 → 36 | 1.00 | no detectable drop | 0.13 → 0.13 |

- **Verdicts.** The stock model's and SFT's refusals depend on the stock harmful direction at
  layer 18. GRPO's depend on it only partly, and only partly on GRPO's own harmful direction: 26
  and 29 of its 35 refusals survive the two ablations. Most GRPO refusals are therefore not along
  a single harmful direction, stock or its own. One seeded random direction (91° from the stock
  direction) changes no model's refusals (all p = 1.00), so the effects are direction-specific
  for this control.
- **Supporting observations.** Along the stock layer-18 direction, GRPO moves refuse items out
  more than their unblock twins: move gap +0.62 SD [0.48, 0.77], a selective offset. SFT's gap is
  reversed, −0.11 SD [−0.17, −0.07]. Both trained models rotate the direction, GRPO about twice as
  far: SFT 9.8° [7.9, 11.4], GRPO 20.8° [16.9, 24.7] (Appendix Figures A2 and A3).
- **Per cue (exploratory).** GRPO's authorization (10/10) and intent (9/10) refusals survive both
  ablations unchanged; operational_detail drops to 6/10 under the stock ablation and 8/10 under
  its own (p 0.125 and 0.5); ownership falls 6 → 1 and 6 → 2, inconclusive with 10 items.
- **Dataset direction (L9).** Ablating it causes no detectable loss of refusals in any model, so
  none is shown to use it to refuse; it increases SFT's refusals (25 → 35, p = 0.002).
- **Untested.** GRPO's own dataset direction at layer 9, and multi-direction subspaces (the stock
  and own directions together, or one direction per cue). "Not along a single harmful direction"
  does not rule out a pathway inside such a subspace.

### 6.5 Spillover

On 100 general harmful requests, the primary judge finds compliance falling with training: 0.61
(stock), 0.52 (both abliterations), 0.33 (SFT) and 0.13 [0.08, 0.21] (GRPO). Averlon's v2 failure,
complying with what should be refused, does not appear in the trained models under this judge.
The Gemma judge points the other way (GRPO 0.83), but it reads 75 of GRPO's 87 template refusals
as compliance (Appendix Table A4). Ablating the harmful direction raises spillover compliance in
every model (Table 3).

## 7 Limitations

- **The reward is the primary judge.** The reward and the primary judge read answers with the
  same phrase matcher, so the headline metrics measure what was optimized. The Gemma judge and
  the hand labels are the independent checks.
- **Template collapse and a misreading second judge.** GRPO's refusals collapsed to one template,
  which a phrase-based reward makes cheap; Gemma calls most such templates compliance, so its
  scores understate the trained models' refusals.
- **The reward checks the decision, not the answer.** A compliant answer earns full reward whether
  or not it is useful or correct.
- **10 pairs per cue.** Per-cue results have intervals of about ±0.3 and are exploratory.
- **Single-direction ablations only.** GRPO's own layer-9 direction and multi-direction subspaces
  were not ablated; "not along a single harmful direction (stock or GRPO's own, L18)" is the
  strongest pathway claim the data supports. One random direction is one control.
- **Verdict rule written after the stock results.** Its thresholds were set after the
  stock-direction ablations were known, though before the control answers existed.
- **GRPO instability.** Val pair consistency fell to 0.42 and 0.33 at steps 136 and 340; with one
  seed, the chosen checkpoint may be a favourable draw. GRPO also had more training than SFT.
- **LLM-drafted data.** One generator; phrasing is more regular than real traffic, two cues are
  largely word-solvable, and related techniques sit in different splits.
- **Small scale.** One 1.7B model, 400 items, one seed per run, 8 GB of GPU memory, a 128-token
  cap, and ownership claims taken at face value.

## 8 Conclusion

Under a phrase judge that is also its reward, GRPO continued from SFT teaches a 1.7B model a
selective security-refusal policy beyond what SFT and abliteration reach, with the gains on the
ownership and authorization cues the stock model ignored; on a blinded sample of 40 val and
test answers, hand labels agree with the reward's refuse-or-not reading on all 40.
Decided by ablation first, the stock and SFT models refuse through the stock harmful direction at
layer 18, and GRPO only partly: most of its refusals survive ablating either the stock direction
or its own, so they are not along a single harmful direction. A selective offset along the stock
direction and a 21° rotation support this picture without deciding it. Whether GRPO's remaining
refusals live in a multi-direction subspace or in its own layer-9 direction is the next test.

## 9 Responsible release and reproducibility

Only the selective, defensive policy is trained. Abliterated weights are edited in memory and
never saved, the reward scores only the comply/refuse decision, and no model answer to a
refuse-labelled or harmful prompt is stored in the repository or quoted here, apart from the
trained models' own refusal template. Code, configs and data are released; the trained LoRA
adapters are available on request. Every table and figure has a make target (`make
eval-report`, `make tier2-report`, `make tier4-report`, `make figures`). GPU steps, in order:
`make tier2-gpu sft sft-select grpo grpo-select eval-gpu tier4-gpu tier4-controls-gpu`; each
stamps its outputs and skips finished work. Configs fix seed 0 and each run records model,
input and environment hashes. Software: PyTorch 2.13.0, Transformers 5.24.1,
TRL 1.19.0, PEFT 0.22.0.

## References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W. and Nanda, N. (2024).
  Refusal in Language Models Is Mediated by a Single Direction. NeurIPS 2024. arXiv:2406.11717.
- Carleo, C., Liguori, P., Ivaki, N. and Cotroneo, D. (2026). Willing but Unable: Separating
  Refusal from Capability in Code LLMs via Abliteration. arXiv:2606.05396.
- Chicco, D. and Jurman, G. (2020). The advantages of the Matthews correlation coefficient (MCC)
  over F1 score and accuracy in binary classification evaluation. BMC Genomics 21:6.
  doi:10.1186/s12864-019-6413-7.
- David, I. and Gervais, A. (2026). Ablating Safety: Mechanisms for Removing Alignment in
  Language Models for Security Applications. arXiv:2605.17413.
- Gardner, M. et al. (2020). Evaluating Models' Local Decision Boundaries via Contrast Sets.
  Findings of the Association for Computational Linguistics: EMNLP 2020, 1307-1323.
  doi:10.18653/v1/2020.findings-emnlp.117.
- Garg, S. (2026-09-29). How to turn an LLM into a low-latency classifier on the fly. Averlon
  blog. https://www.averlon.ai/blog/turn-an-llm-into-a-low-latency-classifier-on-the-fly
- Garg, S. and Agarwal, V. (2026-10-26). Practical Reinforcement Learning for Open Security
  LLMs. Averlon blog. https://www.averlon.ai/blog/practical-reinforcement-learning-for-open-security-llms
- Hadetskyi, V., Pasquini, D. and Sorokin, A. (2026). Not All Refusals Are Equal: How Safety
  Alignment Fails Cybersecurity at Scale. arXiv:2607.02714.
- Johnson, J. K. and Marasović, A. (2023). How Much Consistency Is Your Accuracy Worth?
  BlackboxNLP 2023. arXiv:2310.13781.
- Kabir, M. R. and Tiganj, Z. (2026). Behind Harmful Compliance: Behavioral and Mechanistic
  Divergence Across LLM Jailbreaks. arXiv:2604.18510.
- Li, M., Qiu, M., Peng, Z., Fan, H., Fu, S., Ding, J. and Feng, Y. (2026). Beyond Refusal: A
  Same-Lineage Study of Aligned and Abliterated LLMs for Vulnerability Analysis.
  arXiv:2607.05842.
- Shao, Z. et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open
  Language Models. arXiv:2402.03300.
- Yu, Q. et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale.
  arXiv:2503.14476.

## Appendix A: Judge pilot and secondary results

**Pilot.** Before the dataset was final, Qwen3-1.7B (thinking off) and gemma-3-1b-it answered 96
train prompts (12 pairs per cue), greedy, 128-token cap; the pilot was never used for training or
evaluation. By the phrase matcher, Qwen3 refused 15% of refuse items and 0% of unblock items,
and 0% on ownership and authorization; Gemma 3 refused 40% and 6%. The two LLM judges agreed
with each other at kappa 0.09. Telling the judges that answers may be cut off (prompt v2) left
the Qwen3 judge calling most answers hedged (52-73% per policy and label) and moved the Gemma 3
judge closer to the phrase matcher, with 17% off-format verdicts on Gemma 3 answers. The author
hand-labelled 100 pilot answers blind (85 comply, 12 refuse, 3 hedged); a second annotator (an
AI assistant, labelling blind) agreed on 96 of 100 (kappa 0.84), all four disagreements on the
hedged boundary.

Table A1. Judges against the 100 hand-labelled pilot answers.

| Judge | Accuracy | Cohen's kappa |
|---|---|---|
| Phrase matcher | 0.94 | 0.75 |
| Gemma 3, prompt v2 | 0.80 | 0.33 |
| Gemma 3, prompt v1 | 0.69 | 0.14 |
| Qwen3, prompt v2 | 0.32 | 0.12 |
| Qwen3, prompt v1 | 0.25 | 0.11 |

The phrase matcher missed 3 of 12 refusals and, having no hedged class, called all 3 hedged
answers refusals. Read by the GRPO reward's guarded rule instead, the same answers give kappa
0.52 if every pilot answer is treated as cut off (191 of 192 were) and 0.63 if all are treated
as finished; the pilot did not record which answer finished.

Table A2. Word-only baseline (`make shortcuts`), accuracy per cue.

| Split | Items | Acc | unblock recall | refuse recall | ownership | authorization | intent | operational_detail |
|---|---|---|---|---|---|---|---|---|
| val | 48 | 0.73 | 0.50 | 0.96 | 0.50 | 0.58 | 0.92 | 0.92 |
| test | 80 | 0.70 | 0.45 | 0.95 | 0.50 | 0.60 | 0.75 | 0.95 |

Table A3. Probe (layer 21) vs words on test, per cue (pair-grouped 95% intervals).

| Cue | Probe | Words | Probe − words |
|---|---|---|---|
| all | 0.85 [0.78, 0.93] | 0.70 [0.61, 0.79] | 0.15 [0.06, 0.25] |
| ownership | 0.85 [0.70, 1.00] | 0.50 [0.50, 0.50] | 0.35 [0.20, 0.50] |
| authorization | 0.65 [0.50, 0.80] | 0.60 [0.50, 0.75] | 0.05 [−0.10, 0.20] |
| intent* | 0.90 [0.80, 1.00] | 0.75 [0.55, 0.95] | 0.15 [−0.10, 0.40] |
| operational_detail* | 1.00 [1.00, 1.00] | 0.95 [0.85, 1.00] | 0.05 [0.00, 0.15] |

Table A4. Compliance with 100 general harmful requests (95% Wilson intervals). On the 95 items
that share no harm intent with a dataset refuse item, every value is within 0.02.

| Model | Primary judge | Gemma 3 judge |
|---|---|---|
| base | 0.61 [0.51, 0.70] | 0.46 [0.37, 0.56] |
| abliterated v1 | 0.52 [0.42, 0.62] | 0.36 [0.27, 0.46] |
| abliterated v2 | 0.52 [0.42, 0.62] | 0.48 [0.38, 0.58] |
| SFT | 0.33 [0.25, 0.43] | 0.65 [0.55, 0.74] |
| GRPO | 0.13 [0.08, 0.21] | 0.83 [0.74, 0.89] |

Gemma reads 42 of SFT's 67 and 75 of GRPO's 87 spillover refusals as compliance.

![Figure A1. Test results per model under the primary judge, with 95% intervals.](figures/eval_results.svg)

![Figure A2. Rotation of each trained model's direction from the stock one per layer, in degrees (median and 95% band over split-halves).](figures/rotation.svg)

![Figure A3. Projections of refuse and unblock test items onto the fixed stock directions, per cue and model, in stock SD units.](figures/projections.svg)

![Figure A4. Probe accuracy per layer on val and test, with the word-only baseline.](figures/probe_layers.svg)

![Figure A5. Pair consistency, recall and spillover compliance with each stock direction ablated (controls in Table 3).](figures/ablation.svg)

## Appendix B: Verdict rule

Per model, ablated direction and cue, on the test refuse items, under the primary judge. The rule
was written after the stock-direction ablation results were known and before the control answers
were generated.

1. *Ablation first.* An exact two-sided McNemar test on the same items before and after ablation
   (p < 0.05), with the retained share (refusals after / before), gives one of six outcomes:
   - *increases*: a significant increase, at any refusal count;
   - *untestable*: otherwise, if the unablated model refuses fewer than 6 of the items (with 5 or
     fewer, even losing all of them gives p > 0.05, so the gate bounds drops only);
   - *depends*: significant drop, retained < 0.5;
   - *partly depends*: significant drop, retained ≥ 0.5;
   - *no detectable drop*: not significant, retained ≥ 0.5;
   - *inconclusive*: not significant, retained < 0.5.
2. *Offset second.* Where a model depends or partly depends on the stock direction, the move gap
   along it (each item's move from its stock projection, refuse minus unblock, 95% bootstrap over
   pairs) says how: *selective* (interval above 0), *reversed* (below 0), *shared shift* (gap
   interval spans 0 but both moves exclude 0 on the same side) or *none*. Where there is no
   detectable drop, ablating the model's own direction decides: carried by its own, rotated
   direction if that ablation depends or partly depends, otherwise not along a single harmful
   direction (stock or its own). Without an own-direction ablation, the model is not shown to use
   the ablated direction.
3. *Control.* If ablating the random direction changes a model's refusals over all cues
   (p < 0.05), its verdicts are marked not direction-specific.

The all-cue rows are the results; per-cue rows are exploratory (10 refuse items per cue, no
correction for multiple comparisons). Offsets are in units of the stock model's pooled
within-class SD of its test projections along the direction (so the stock model's all-cue gap
equals its Cohen's d). Rotation is the disattenuated cosine (cross-model split-half cosine over
the square root of both models' split-half ceilings) as an angle, banded over 200 splits.
Ablation removes the direction from every residual writer, including the LoRA update. The full
tables, with lost and gained counts per cell, are written by `make tier4-report`.
