# ERC extension: results on the literature's features

Does a dialogue graph help emotion recognition in conversation, once it is
read against the same controls as the EXIST graphs? Run with
`src/erc_train.py --features lit`, read with `src/erc_report.py`.

## Protocol

- **Data.** The pre-extracted features used by MMGCN, M3Net and GraphSmile
  (M3Net's files): text RoBERTa, fine-tuned on the training labels (COSMIC),
  layer 1; audio openSMILE; visual DenseNet. IEMOCAP has 6 classes; MELD has 7.
  The split is the files' own (dialogues train / valid / test): IEMOCAP
  108 / 12 / 31, MELD 1038 / 114 / 280. Only that split is leak-free, because the
  text encoder was fine-tuned on the training labels.
- **Graphs** (`src/erc_graphs.py`). There is one graph per dialogue, with a node
  per utterance and modality. W2 connects the modalities of an utterance and a
  ±10 context window typed by speaker and direction. W2nospk types the window
  by direction only. C3 connects every pair (an unbounded window). C2 has
  W2's edge counts between random pairs. C1 has no edges. C0 is a
  per-utterance MLP. C5 is a BiGRU over the dialogue, which gives context
  without a graph.
- **Settings** frozen before the test (2026-11-29). These are EXIST's network and
  settings unchanged: hidden 256, 2 layers, window 10, 5 seeds, and early stopping
  on valid weighted F1. Nothing was tuned on valid.
- **Reading.** We report the seed ensemble (mean probability over 5 seeds), a
  paired bootstrap over dialogues (1000 draws, 95 % interval), and a noise floor
  of C1 against C1 with seeds 5–9 (C1_rep). A difference counts if its interval
  excludes 0 and it is larger than the floor.

## Test (one pass after the freeze)

Weighted F1 of the seed ensembles:

| | C0 | C1 | C1_rep | C2 | C3 | W2 | W2nospk | C5 |
|---|---|---|---|---|---|---|---|---|
| IEMOCAP (1623 utt.) | 0.612 | 0.612 | 0.608 | 0.644 | 0.659 | 0.666 | 0.667 | **0.678** |
| MELD (2610 utt.) | 0.655 | 0.654 | 0.654 | 0.648 | 0.653 | 0.654 | **0.664** | 0.662 |

Differences in weighted F1 (paired bootstrap; * = interval excludes 0):

| | IEMOCAP | MELD |
|---|---|---|
| W2 − C1_rep (graph vs no context) | +0.057 * [+0.028, +0.081] | +0.000 [−0.009, +0.010] |
| C5 − C1_rep (sequence vs no context) | +0.070 * [+0.045, +0.090] | +0.008 * [+0.000, +0.016] |
| C2 − C1_rep (random edges) | +0.036 * [+0.015, +0.054] | −0.006 [−0.016, +0.004] |
| W2 − C2 (structure vs random) | +0.022 * [+0.001, +0.040] | +0.006 [−0.004, +0.016] |
| W2 − C5 (graph vs sequence) | −0.013 [−0.032, +0.007] | −0.008 [−0.017, +0.001] |
| W2 − W2nospk (speaker types) | −0.001 [−0.019, +0.017] | −0.010 * [−0.018, −0.002] |
| noise floor C1 − C1_rep | +0.003 [−0.014, +0.016] | −0.000 [−0.006, +0.007] |

Cross-entropy against the IEMOCAP evaluators' soft labels, minus C1_rep (lower
means closer to the evaluators' distribution):

| C3 | W2 | W2nospk | C2 | C0 | C5 |
|---|---|---|---|---|---|
| −0.277 * | −0.081 * | −0.024 | +0.022 | −0.073 * | +0.109 * |

## Findings

1. **Context helps on IEMOCAP (+6 to +7 points) and barely helps on MELD (about +1).**
2. **No graph beats the BiGRU (C5)** on either dataset.
3. **On IEMOCAP, random edges inside the dialogue give about 60 % of the graph's
   gain** (+0.036 of +0.057). The dialogue's shared mood does most of the work.
   The edge structure adds about 2 points over random edges, which is
   significant but close to 0.
4. **Speaker-typed relations add nothing.** They make no difference on IEMOCAP
   and do about 1 point worse on MELD. The validation split had suggested the
   opposite on both.
5. **On the evaluators' soft labels the graphs are best and the BiGRU is worst.**
   C3 has the lowest cross-entropy, while C5 is above even the no-context
   models. Equal accuracy hides a difference in how well the models match
   human disagreement.
6. **Validation is not test.** On MELD valid, W2 was +0.026 over C1 (significant).
   On test the difference is +0.000. The valid split chose each approach's
   epoch, so its scores are optimistic, and by a different amount for each
   approach. With 12 validation dialogues, IEMOCAP valid is too small to read.

## Against the literature (test weighted F1, same features and split)

| | IEMOCAP | MELD |
|---|---|---|
| MMGCN | 66.8 | 64.6 |
| MM-DFN | 68.8 | 65.2 |
| M3Net | 71.1 | 65.8 |
| GraphSmile | 72.8 | 66.7 |
| ours W2 | 66.6 | 65.4 |
| ours C5 (BiGRU) | 67.8 | 66.2 |
| ours C0 (MLP, no context) | 61.2 | 65.5 |

On MELD, an MLP with no context reaches the level of the published graph
models. Most of that score comes from the fine-tuned text features. The
published numbers are as reported in the GraphSmile paper; they were read
through a summary and still need checking against the papers. Some of these
papers choose the epoch on test.

## Where context helps: test subsets

These tables come from `src/erc_analysis.py`, a descriptive analysis of the
frozen test predictions. A shift means the label differs from the same
speaker's previous utterance. Values are weighted F1 differences (dialogue
bootstrap); IEMOCAP is above MELD in each row.

| subset (share of IEMOCAP / MELD) | W2 − C1_rep | C5 − C1_rep | W2 − C2 | W2 − C5 |
|---|---|---|---|---|
| no shift (71 % / 33 %) | +0.076 * / +0.012 | +0.087 * / +0.009 | +0.035 * / +0.008 | −0.011 / +0.003 |
| shift (25 % / 38 %) | +0.002 / −0.001 | +0.026 / +0.016 * | −0.015 / +0.010 | −0.024 / −0.017 * |
| IEMOCAP improvised (16 dialogues) | +0.076 * | +0.089 * | +0.029 * | −0.013 |
| IEMOCAP scripted (15 dialogues) | +0.024 | +0.031 * | +0.011 | −0.007 |

7. **Context helps where the speaker's emotion persists, and only there.** On
   IEMOCAP's emotion shifts (a quarter of the test), no approach beats the model
   without context. On utterances without a shift, the edge structure also beats
   random edges (+0.035). The models learn that emotion persists; they do not
   learn to detect when it changes. Accuracy on shifts is about 0.53–0.56,
   against 0.64–0.73 without a shift.
8. **Improvised dialogues carry most of the IEMOCAP gain** (+8 to +9 points).
   On scripted dialogues it is about +3 points.
9. **On MELD's shifts the BiGRU helps a little and the graph does not**
   (W2 − C5 −0.017 *). On MELD, W2nospk is above W2 in most subsets (+0.010 to
   +0.015 *), so speaker-typed relations hurt there.
10. **This analysis runs about 150 comparisons per dataset.** Single stars near 0
    are expected by chance: the noise-floor row C1 − C1_rep itself has one
    (MELD, no shift with the previous utterance, −0.008 *). Only the patterns
    above, which repeat across subsets, are read.

## Stage 1 (variants on valid): how it will be read

Written on 2026-11-30, before any stage-1 result. The runs are
`cluster/erc_stage1.slurm`, read with `src/erc_report.py`.

| Question | Comparison | Reading |
|---|---|---|
| Do audio and visual add anything for a single utterance? | C1 (t a v) − C1_mt; C1_mta − C1_mt | ≈ 0 means the information is in the text |
| Does the graph use the other modalities? | (W2 − C1) under t a v, against (W2_mt − C1_mt) | larger with more modalities means the cross-modal edges carry information |
| How much context is needed? | W2_w1, _w2, _w5, W2 (10), _w20, C3 (all), each − C1, and against C2 | peak at a small window: local context; flat and ≈ C2: any edge in the dialogue does it |
| Soft labels | X_soft − X for C1, C5, C3 and W2, in CE_soft and in wF1 | equal for every X: a training effect; larger for the graphs: an interaction with the graph |
| Do the graph and the sequence complement each other? | C5+W2 − C5+C2 and C5+W2 − C5+C0 | the graph adds only if C5+W2 beats C5+C2 |

Reading rules (as in v1):

- A difference counts only if its interval excludes 0 and it is larger than
  the C1 − C1_rep floor.
- IEMOCAP valid has 12 dialogues, so a difference there below about 0.02 is
  read as noise. MELD valid (114 dialogues) carries the decisions.
- Stage 1 has about 30 variants, so a star or two near 0 is expected by
  chance. Only patterns that repeat (across windows, across approaches or
  across datasets) are read.

How the v2 configuration is chosen:

- A variant replaces v1's setting only if it beats v1 beyond the floor on
  MELD valid and is not worse on IEMOCAP valid.
- Otherwise v1's setting stays.
- The chosen v2 runs once on test, and v1 remains the main result.

## Stage 1: results (valid, 2026-12-01)

Weighted F1 of the seed ensembles (IEMOCAP / MELD):

| | C1 | C5 | W2 |
|---|---|---|---|
| text only (_mt) | 0.546 / 0.629 | 0.614 / 0.652 | 0.643 / 0.662 |
| text + audio (_mta) | 0.588 / 0.642 | 0.677 / 0.652 | 0.689 / 0.660 |
| text + audio + visual (v1) | 0.596 / 0.631 | 0.671 / 0.645 | 0.679 / 0.657 |

| W2 window | 1 | 2 | 5 | 10 (v1) | 20 | all (C3) | C2 (random) |
|---|---|---|---|---|---|---|---|
| IEMOCAP | 0.648 | 0.667 | 0.669 | 0.679 | 0.683 | 0.675 | 0.647 |
| MELD | 0.645 | 0.650 | 0.657 | 0.657 | 0.652 | 0.653 | 0.643 |

IEMOCAP, hard → soft labels (wF1; CE against the soft labels):
C1 0.596 → 0.637 (1.73 → 1.14), C5 0.671 → 0.716 (1.43 → 0.92),
C3 0.675 → 0.700 (1.24 → 0.92), W2 0.679 → 0.700 (1.26 → 0.94).

11. **Audio adds 4–6 points on IEMOCAP; visual adds nothing**, on either
    dataset. MELD is a text dataset for these features.
12. **The graph's gain over C1 does not grow with the modalities** (IEMOCAP
    W2 − C1: +0.097 text only, +0.101 text + audio, +0.083 all three). The
    cross-modal edges carry no information that the head does not already
    get by concatenation.
13. **IEMOCAP needs a long window** (rising up to 10–20); a window of 1 is no
    better than random edges. MELD is flat from 5 on.
14. **Soft labels help every approach**, the BiGRU most (+0.045) and the graphs
    least (+0.021 to +0.025). It is a training effect, not a graph effect.
    MELD has no soft labels, so the v2 rule does not cover it: v1 stays.
15. **Combining the BiGRU and a graph adds nothing**: on IEMOCAP valid C5+W2
    is 0.676, C5+C2 0.669, against W2 0.679 alone.

## Stage 2: can the graph learn emotion shifts? (valid, 2026-12-01)

`cluster/erc_stage2.slurm`: `_aux` = an auxiliary head predicting whether the
speaker's emotion changed (the idea of GraphSmile's sentiment dynamics);
`_diff` = an EdgeConv message of [x_i, x_j − x_i] next to GATv2 (a "what
differs from me" signal, the idea of the high-frequency filters of M3Net /
GS-MCC). The controls get the same options.

| wF1 (IEMOCAP / MELD) | plain | _aux | _diff | _diffaux |
|---|---|---|---|---|
| W2 | 0.679 / 0.657 | 0.679 / 0.651 | 0.667 / 0.652 | 0.668 / 0.653 |
| C2 | 0.647 / 0.643 | 0.649 / 0.652 | 0.657 / 0.646 | 0.641 / 0.647 |
| C5 | 0.671 / 0.645 | 0.677 / 0.647 | | |
| C1 | 0.596 / 0.631 | 0.599 / 0.635 | | |

On the shift subset (the speaker's label changed; `src/erc_analysis.py`):
W2_aux − W2 = −0.033 * on IEMOCAP and −0.010 on MELD; W2_diff − W2 = −0.039 *
on IEMOCAP and −0.019 * on MELD.

16. **Neither mechanism helps, and on the shifts both make the graph worse.**
    Overall they are within the noise; on the utterances they were built for,
    W2 loses 2–4 points. With these features the graph models the mood of the
    dialogue; an explicit shift signal does not teach it to detect changes.
    This is the gap that the recent literature (M3Net, GS-MCC, GraphSmile)
    targets, and in this network it is not closed by their two simplest ideas.

## Data check: the official IEMOCAP release (2026-12-01)

The official release (md5 as published) gives a table identical to the
Kaggle copy's in every field (10039 utterances: text, times, labels, soft
labels, VAD). The Kaggle copy lacked most videos (28 of 151 dialogue avi
files). The literature's files label 53 utterances `hap` that the release
marks `xxx` (no majority), hence 7433 against our 7380.

## Stage 3: WavLM audio in place of openSMILE (IEMOCAP valid, 2026-12-01)

`--lit_audio wavlm --wavlm_layer 17`: the literature's text and visual, our
WavLM-large layer 17 (mean over time; the layer was chosen by the probe on
sessions 1-4, without session 5 = the test). Runs in
`runs/erc/iemocap_litwavlm17_iemocap`.

| wF1 | C0 | C1 | C1_rep | C2 | C3 | W2 | W2nospk | C5 |
|---|---|---|---|---|---|---|---|---|
| openSMILE (v1) | 0.609 | 0.596 | 0.606 | 0.647 | 0.675 | 0.679 | 0.659 | 0.671 |
| WavLM L17 | 0.629 | 0.636 | 0.635 | 0.655 | **0.693** | **0.692** | 0.678 | 0.664 |

With WavLM: W2 − C5 = +0.028 * [+0.007, +0.046]; W2 − C1_rep = +0.057 *;
C3 − C2 = +0.039 *; W2 − C2 = +0.037 [−0.004, +0.100]; C5 − C1_rep = +0.029
(not significant).

17. **A stronger audio lifts the models without context by about 4 points and
    the graphs by 1–2, while the BiGRU does not gain.** For the first time a
    graph is above the BiGRU beyond the noise (+0.028 *). On the shift subset
    W2 is +0.046 over C5, but on 150 utterances the interval includes 0.
18. This is IEMOCAP valid: 12 dialogues, where differences below about 0.02
    are read as noise. The differences above are larger, but only the test
    (31 dialogues), run once after a freeze, can confirm them.

**Frozen on 2026-12-01, before its test.** The stage-3 configuration is v1's
network and settings with `--lit_audio wavlm --wavlm_layer 17`, for all eight
folders (C0, C5, C1, C1_rep, C2, C3, W2, W2nospk), 5 seeds, run once on the
files' test split. It is read with v1's rules. The questions, in order:
W2 − C5 (does the graph beat the sequence?), W2 − C2 and C3 − C2 (structure
against random edges), and W2 − C1_rep against the floor C1 − C1_rep. It is
reported next to v1, which stays the main result.

### Stage 3 on test (one pass, 2026-12-01)

| test wF1 (IEMOCAP) | C0 | C1 | C1_rep | C2 | C3 | W2 | W2nospk | C5 |
|---|---|---|---|---|---|---|---|---|
| openSMILE (v1) | 0.612 | 0.612 | 0.608 | 0.644 | 0.659 | 0.666 | 0.667 | 0.678 |
| WavLM L17 | 0.621 | 0.620 | 0.618 | 0.669 | 0.675 | **0.693** | 0.681 | **0.694** |

The pre-registered questions (floor C1 − C1_rep = +0.003 [−0.007, +0.012]):

| | v1 (openSMILE) | WavLM |
|---|---|---|
| W2 − C5 | −0.013 [−0.032, +0.007] | −0.000 [−0.022, +0.025] |
| W2 − C2 | +0.022 * | +0.024 * [+0.003, +0.045] |
| C3 − C2 | | +0.005 [−0.025, +0.032] |
| W2 − C1_rep | +0.057 * | +0.076 * [+0.051, +0.105] |

Not pre-registered (the stage-1 combination, read as exploration): C5+W2 =
0.701, the best of all; C5+W2 − C5+C2 = +0.008 [−0.007, +0.023], C5+W2 − C5
= +0.007 [−0.004, +0.020].

19. **With WavLM every approach gains 1–3 points and the graph gains most
    (+2.7)**, but on test it only draws level with the BiGRU (0.693 against
    0.694). The +0.028 of valid did not survive: valid's 12 dialogues
    misled again (finding 6).
20. **The edge structure beats random edges again (+0.024 *)**, as in v1
    (+0.022 *): the one graph effect that has now held on two feature sets.
21. **Averaging the graph with the BiGRU gives 70.1**, but within the noise of
    the BiGRU alone (+0.007) and of the BiGRU with a random-edge graph
    (+0.008): the two do not complement each other measurably.

## M3Net under our protocol (test, 2026-12-01)

`src/erc_m3net.py` runs the authors' code (github.com/feiyuchen7/M3NET,
unchanged; three shims for PyG 2.8: `torch_scatter.scatter_add`, `topk`, and
HypergraphConv's `size` under `target_to_source`) with their README's
settings, on the same features and test split as v1 (openSMILE audio).
Reading the code changed the picture of the model: **M3Net runs a 2-layer
BiGRU over the dialogue on the text before its graph**, and its graph is
complete within the dialogue (no window, no random-edge control possible).
So its context comes from two places, and the variants take them apart:
`nogru` runs the same GRU on every utterance alone, `noctx` gives the graph
every utterance as its own dialogue, `none` does both. `paper` is their
protocol (train on train + valid, epoch with the best test score); the
others choose the epoch on valid. 5 seeds each.

| test wF1 | IEMOCAP: seed mean ± sd | IEMOCAP: ensemble | MELD: ensemble |
|---|---|---|---|
| reported in the paper (one run) | 71.1 | | 65.8 |
| `paper` protocol | 68.3 ± 0.9 (best seed 69.7) | 70.2 | 66.2 |
| ours (epoch on valid) | 68.0 ± 1.1 | **69.8** | 65.5 |
| `nogru` (graph context only) | 66.2 ± 1.0 | 68.0 | 65.6 |
| `noctx` (BiGRU context only) | 66.1 ± 0.3 | 66.8 | 65.8 |
| `none` (no context) | 59.1 ± 0.5 | 61.5 | 64.7 |
| our W2 / C5 / C1_rep (v1) | | 66.6 / 67.8 / 60.8 | 65.4 / 66.2 / 65.4 |

IEMOCAP differences (dialogue bootstrap): M3Net − M3Net_none +0.082 *;
M3Net − C5 +0.019 [−0.012, +0.054]; M3Net − W2 +0.032 [−0.006, +0.074];
M3Net − C1_rep +0.089 *; M3Net_nogru − M3Net_none +0.064 *, M3Net_noctx −
M3Net_none +0.052 *; M3Net − M3Net_nogru +0.018 [−0.009, +0.042]. On MELD
every variant is within 1.5 points, M3Net − C1_rep +0.002.

22. **The published 71.1 is not reached even with the paper's own protocol**:
    in our environment no seed exceeds 69.7, and the mean is 68.3. Choosing
    the epoch on test adds about 1.2 points per seed (max over epochs 69.2
    against 68.0 at the valid-chosen epoch); training on the 12 valid
    dialogues adds nothing (its max over epochs is 68.3). The rest of the gap is the reported
    run itself (one seed) or the software versions.
23. **Without context M3Net is our C1** (61.5 against 61.2): the two
    networks start from the same floor, so the comparison above it is fair.
24. **M3Net's graph context alone (+6.4) is larger than ours (W2 − C1 +5.4)
    and its BiGRU context alone (+5.2) about equals our C5's (+6.7).** Both
    together give +8.2: the two overlap, they are far from additive.
25. **M3Net is the best model on IEMOCAP under an honest protocol (69.8),
    but not significantly better than our BiGRU (+1.9) or W2 (+3.2).** It is
    a better-trained network (lr 1e-4, class weights, BatchNorm, 80 epochs,
    a 512-wide hypergraph) with our weaker settings frozen from EXIST.
26. **On MELD context does nothing for M3Net either**: its full model equals
    its no-context model's level within noise, as for every model of ours.

## Stage 4: M3Net with WavLM, our network with M3Net's recipe (test, 2026-12-01)

`cluster/erc_stage4.slurm`. IEMOCAP, ensembles of 5 seeds, test wF1.

| | none | BiGRU only | graph only | full | `paper` protocol |
|---|---|---|---|---|---|
| M3Net, openSMILE | 61.5 | 66.8 | 68.0 | 69.8 | 70.2 |
| M3Net, WavLM | 60.1 | 68.1 | 69.2 | **70.3** | 71.0 |

With WavLM, per seed: ours 67.7 ± 0.9, `paper` 69.6 ± 0.6 (best seed 70.1).
M3Net − our C5 +0.009 [−0.032, +0.057], M3Net − W2 +0.010
[−0.029, +0.048]; M3Net − C1_rep +0.085 *.

Our network with M3Net's recipe (`_m3train`: lr 1e-4, batch 16, 80 epochs,
no early stopping, 1 / frequency class weights, weight decay 3e-5),
openSMILE: C1 60.2, C2 65.7, C5 68.0, W2 67.0 (v1: 61.2, 64.4, 67.8, 66.6).
W2_m3train − C2_m3train +0.013 [−0.011, +0.034]; M3Net − C5_m3train +0.017
[−0.016, +0.055].

27. **With WavLM the honest gap between M3Net and our models is one point**
    (70.3 against 69.3 / 69.4), well inside the noise. With openSMILE it was
    two to three. Its published protocol adds 0.7 on the ensemble and about
    2 points per seed.
28. **M3Net's decomposition holds with WavLM**: graph only +9.1, BiGRU only
    +8.0, both +10.2. The two kinds of context still overlap almost fully.
29. **M3Net's training recipe does not explain its lead**: on our network it
    moves every approach by less than 1.5 points and does not change their
    order. What remains (2–3 points with openSMILE) is architecture or
    width, and it is not significant on 31 dialogues.

## Our IEMOCAP track: text fine-tuned out of fold (2026-12-01)

`src/erc_text_finetune.py` on the official release: roberta-large on the
utterance alone, each session encoded by a model that did not see it.
Classifier wF1 on the held session (out of fold): 0.516 / 0.558 / 0.536 /
0.508 (sessions 1-4), against 0.43 for the frozen RoBERTa probe. Session 5
(the test) was encoded, not scored.

## Our IEMOCAP track: plan (written 2026-12-01, before any of its runs)

Our own features on the official release, instead of the literature's
files: text = roberta-large fine-tuned out of fold by session
(`feat_robertaft.h5`, above), audio = WavLM-large layer 17; no visual yet. v1's
network and settings, 5 seeds, `cluster/erc_ours.slurm`.

- **Development:** leave one session out on sessions 1-4 (4 folds, about
  120 training dialogues each, every dialogue of sessions 1-4 evaluated once
  out of fold). Ten times more dialogues than the literature's valid split,
  so this is where choices are made. In these folds the training sessions'
  text encoders saw the held-out session (an indirect leak, the same for
  every approach); the test run has none.
- **Runs on dev:** C0, C5, C1, C1_rep, C2, C3, W2, W2nospk; C1, C5, C3, W2
  with soft labels; C1, C5, W2 on text only (diagnostic: what audio adds).
- **One choice, made on dev by this rule:** soft labels are adopted for every
  approach if X_soft − X exceeds the dev floor |C1 − C1_rep| in weighted F1
  for at least three of C1, C5, C3 and W2; otherwise hard labels stay.
  Nothing else is chosen: window, network and settings stay v1's.
- **Test:** session 5 (the literature's test dialogues), the eight
  approaches with the chosen labels, run once. Read with v1's rules; the
  questions in order: W2 − C5, W2 − C2 and C3 − C2, W2 − C1_rep against the
  floor; then the shift subsets with `src/erc_analysis.py`.

## Our IEMOCAP track: results (2026-12-01)

**Dev** (leave one session out on sessions 1-4; floor |C1 − C1_rep| = 0.011),
weighted F1: C0 58.4, C1 58.9, C1_rep 57.8, C2 61.8, C3 63.7, W2 64.4,
W2nospk 62.1, C5 63.3; soft: C1 58.8, C5 64.0, C3 64.8, W2 65.1. Text only:
C1 51.1, C5 58.5, W2 58.2 (audio adds about 6–8 points).

**The rule on soft labels:** X_soft − X = −0.001 (C1), +0.007 (C5), +0.010
(C3), +0.006 (W2), none above the floor 0.011, so **hard labels stay**. (Soft
labels lower the cross-entropy against the evaluators by about 0.2 for
every approach, as before.)

Dev differences: W2 − C5 +0.011 [−0.003, +0.025]; W2 − C2 +0.027 *;
W2 − W2nospk +0.024 *; C3 − C2 +0.020 *.

**Test** (session 5, one pass; floor C1 − C1_rep −0.003 [−0.019, +0.011]):

| test wF1 | C0 | C1 | C1_rep | C2 | C3 | W2 | W2nospk | C5 |
|---|---|---|---|---|---|---|---|---|
| our features | 62.1 | 60.6 | 60.9 | 65.8 | 69.7 | **71.1** | 68.6 | 66.5 |
| literature, v1 | 61.2 | 61.2 | 60.8 | 64.4 | 65.9 | 66.6 | 66.7 | 67.8 |

| | test | dev |
|---|---|---|
| W2 − C5 | **+0.046** * [+0.020, +0.073] | +0.011 [−0.003, +0.025] |
| W2 − C2 | **+0.052** * [+0.018, +0.088] | +0.027 * |
| C3 − C2 | +0.038 * [+0.009, +0.067] | +0.020 * |
| W2 − C1_rep | +0.102 * [+0.078, +0.123] | +0.066 * |

Shift subsets (test): no shift W2 − C5 +0.056 *, W2 − C2 +0.065 *, W2 −
C1_rep +0.124 *; shift W2 − C1_rep +0.033 [−0.001, +0.061], W2 − C5 +0.015.

30. **(Withdrawn, see finding 40.)** On our own leak-free features the graph beats the BiGRU (+4.6 \*) and
    random edges (+5.2 \*) on test**, the first time either holds. W2 reaches
    71.1, the number M3Net reports with its test-chosen epoch, here without
    visual features, with one pass on test and epochs chosen on held-out
    dialogues.
31. **The graph's gain still comes where the emotion persists** (+12.4 over
    no context, +5.6 over the BiGRU); on shifts it is +3.3, not significant.
32. **The two feature tracks disagree on graph against sequence**: with the
    literature's text (fine-tuned on the training labels, so near-perfect on
    training utterances) the BiGRU equals the graph; with out-of-fold text
    the graph is ahead. A plausible reading, not yet tested: when the node's
    own text is honest about its uncertainty, the model must lean on
    context, and the graph's long window and typed edges use it better.
33. **Dev predicted the sign but not the size**: every test difference above
    is larger than on dev, where the training sessions' encoders had seen the
    held-out session. Speaker-typed edges help on both (+2.4 \* dev, +2.5
    test), unlike on the literature's features.

## The stages repeated on our features (dev only, 2026-12-01)

`cluster/erc_ours_stages.slurm`: the literature-feature stages on our
features (fine-tuned text, WavLM layer 17), leave one session out on sessions
1-4, descriptive (nothing run on test). Differences against W2 (64.4):

| variant | wF1 | − W2 |
|---|---|---|
| window 1 / 2 / 5 / 20 | 61.1 / 63.0 / 64.1 / 64.2 | −0.034 * / −0.015 * / −0.003 / −0.003 |
| W2nospk (direction only) | 62.1 | −0.024 * |
| W2_aux / W2_diff / W2_diffaux | 63.6 / 63.6 / 63.4 | −0.009 * / −0.008 / −0.010 * |
| W2_m3train (M3Net's recipe) | 64.4 | −0.000 |
| W2_soft | 65.1 | +0.006 |

C5_m3train 61.6 (C5 63.3), C1_m3train 59.2 (C1 58.9), C2_m3train 62.2 (C2
61.8). On the shift subset (27 % of dev): W2_aux − W2 +0.001, W2_diff − W2
−0.002, C5_aux − C5 −0.007, W2 − C5 −0.014 (none significant).

34. **The window behaves as on the literature's features**: one or two turns
    lose 1.5–3.4 points; from 5 on it is flat.
35. **Speaker-typed relations help on our features (+2.4 \*)**, where on the
    literature's they did not (0 on IEMOCAP, −1.0 \* on MELD).
36. **The shift mechanisms fail again**: −0.8 to −1.0 overall and 0 on the
    shifts. That negative result does not depend on the features.
37. **M3Net's recipe changes nothing for the graph** and costs the BiGRU 1.7
    points.

## WavLM fine-tuned out of fold: first run (2026-12-01)

`src/erc_audio_finetune.py`, 4 epochs, lr 3e-5, 6 s crops: classifier wF1 on
the held session 0.401 / 0.394 / 0.358 / 0.447 (sessions 1-4), below the
frozen layer-17 probe (0.495), and the last epoch was the best in all five
runs: the model was still learning. A second run, 15 epochs at lr 5e-5
(`outputs/erc/ft_wavlm15`), is decided before its result; the epoch is
still chosen on the training sessions' inner dialogues.

## WavLM fine-tuned out of fold: second run, and the rule for it

15 epochs, lr 5e-5: classifier wF1 on the held session 0.545 / 0.573 /
0.542 / 0.527 (sessions 1-4; frozen layer-17 probe 0.495).

**Rule, written before the runs with it** (2026-12-01): the eight approaches
are run on dev with `--audio wavlmft` (hard labels, as chosen above). The
fine-tuned audio replaces layer 17 for a second test pass only if C1 with
it beats C1 with layer 17 on dev by more than the dev floor (0.011), i.e. if
it is a stronger feature for one utterance on its own. Either way the first
test pass (layer 17) stays reported; the second is read with the same
questions.

**Dev with the fine-tuned WavLM** (`runs/erc/iemocap_ours_robertaft_wavlmft_six`):
C0 58.3, C1 58.1, C1_rep 58.1, C2 62.9, C3 63.3, W2 64.6, W2nospk 63.5, C5
64.3. W2 − C5 +0.003 [−0.007, +0.013]; W2 − C2 +0.017 *; C5 − C2 +0.013 *.

**By the rule: C1 with it − C1 with layer 17 = −0.008**, not above the floor,
so **the fine-tuned audio does not replace layer 17 and no second test pass
is run.** On its own the fine-tuned audio is the stronger classifier
(0.547 against 0.495), but next to the fine-tuned text it adds less: both
were trained on the same labels, so they carry much of the same
information, while the frozen layer keeps prosody that the text lacks (a
reading, not tested).

## Faces and the hybrid: rules (written 2026-12-01, before any of these runs)

Two more questions on our features (fine-tuned text, WavLM layer 17, hard
labels), `cluster/erc_ours_v.slurm`, dev first.

- **Faces** (`src/erc_iemocap_faces.py`): the speaker's and the listener's
  face, YuNet + a ViT trained on facial expressions, averaged over the
  utterance's frames; which half of the video shows which actor is decided
  per dialogue from mouth movement. The eight approaches run on dev with
  `--visual face`. **Rule:** the faces go to a test pass if C1 with them
  beats C1 without them by more than the dev floor (0.011), or W2 with them
  beats W2 without them by more than it.
- **Hybrid** (`--pre_gru`): one BiGRU over the dialogue before the graph
  layers, as M3Net does; C1 / C2 / C3 / W2 with it on dev (the folder
  names end in `_gru`). **Rule:** C1_gru, C2_gru, C3_gru and W2_gru go to a
  test pass if W2_gru beats both C5 and C1_gru by more than the dev floor.
- Anything that does not pass its rule is reported from dev only.

### Faces and the hybrid: results (2026-12-01)

**The face layout, checked.** The release's README: in a dialogue id the
letter after the session (Ses01**F**_impro01) is the actor wearing the MoCap
markers, and an utterance's last letter (…_**M**000) is its speaker, which is
what `erc_iemocap_parse.py` takes. Which half of the video shows whom is not
documented; the mouth rule put the marker-wearing actor on the left in 149
of 149 dialogues where it could be measured. Two dialogues (Ses05F_script02_1
and _2) have no face in the right half at all; there the naming rule decides.
YuNet found a face in 99 % of the sampled frames of both halves.

**Faces, dev** (`runs/erc/iemocap_ours_robertaft_wavlm17_face_six`): C0 60.2,
C1 58.6, C1_rep 58.4, C2 62.3, C3 63.3, W2 64.5, W2nospk 63.4, C5 63.8.
**By the rule: C1 with faces − C1 = −0.003, W2 with faces − W2 = +0.000; the
faces do not go to test.** The speaker's and the listener's face add nothing
to text and audio, as the literature's visual features did not (finding 11).

**Hybrid, test** (it passed its rule on dev: W2_gru − C5 +0.012 \*, W2_gru −
C1_gru +0.018 \*): C1_gru 66.1, C2_gru 67.5, C3_gru 70.0, W2_gru 67.9, against
W2 71.1 and C5 66.5. W2_gru − C1_gru +0.018 [−0.005, +0.040]; W2_gru − W2
−0.032 \*; C3_gru − C5 +0.035 \*.

38. **A BiGRU in front of the graph does not help on test**: the hybrid is
    3.2 points below the plain graph, and its lead over its own no-edge
    control (+1.8) is no longer significant. Dev chose it, test did not
    confirm it: a fourth case of a dev or valid gain that test does not keep.
39. **The plain graph W2 (71.1) stays the best model of our track.**

## M3Net on our features: plan (written 2026-12-01, before its runs)

M3Net's own code with our track's features (`src/erc_m3net.py --features
ours`, `cluster/erc_m3net_ours.slurm`): fine-tuned text (as all four of its
"RoBERTa layers"), WavLM layer 17, and the faces (`_face`) or zeros
(`_noface`, text and audio only, like our W2); full model and no context
(`_none`); README settings, 5 seeds, the epoch chosen on 10 % of the
dialogues of sessions 1-4, session 5 run once. Nothing is chosen, so it has
no dev stage. Read against our W2 (71.1) and C5 (66.5) on the same test:
M3Net_noface − W2, M3Net_noface − C5, M3Net_noface − M3Net_none_noface.

## The leak control and the seed replica: plan (written 2026-12-01, before their runs)

Finding 32 is a reading: the graph beats the BiGRU on our out-of-fold text
and not on the literature's in-sample text. Two checks, test only (nothing
is chosen), `cluster/erc_leak.slurm`:

- **Leak control.** The same roberta-large fine-tuning (the session-5 model,
  trained on sessions 1-4) encodes every utterance, so the training
  utterances are encoded by a model that saw their labels, as in the
  literature's files (`--text robertains`). C1, C1_rep, C2, C3, C5, W2 and
  W2nospk with WavLM layer 17 on test. **The reading holds if W2 − C5 falls
  from +0.046 to within the noise** (interval including 0); if the graph
  keeps its lead, the reading is wrong and finding 32 needs another
  explanation.
- **Seed replica.** W2 and C5 with the out-of-fold text and seeds 5-9 on
  test (`W2_rep`, `C5_rep`): is W2 − C5 = +0.046 a property of the models or
  of seeds 0-4? It holds if W2_rep − C5_rep is also above 0 beyond the
  floor.

## Seed replica, leak control and M3Net on our features: results (2026-12-01)

**Seed replica** (out-of-fold text, test). By its rule it **fails**: W2 with
seeds 5-9 is 68.3, C5 with seeds 5-9 is 69.6, W2_rep − C5_rep −0.013
[−0.037, +0.011]. The two seed sets of one model differ by more than any
floor we had: W2 0-4 − W2 5-9 +0.028 \*, C5 0-4 − C5 5-9 −0.031 \*, against
C1 − C1_rep 0.003. The dialogue bootstrap does not see this: it resamples
dialogues, not trainings (the same lesson as EXIST's seed replica).

Pooling the ten seeds (ensembles of seeds 0-9): W2 71.1, C5 67.8, C1 60.9;
W2 − C5 +0.032 [+0.006, +0.061], W2 − C2 +0.052 \*, W2 − C1 +0.102 \*,
C5 − C1 +0.069 \*. With a seed-set spread of about 3 points per five seeds,
W2 − C5 = +3.2 on ten seeds is about 1.5 times its seed noise: **a lead
that leans the graph's way, not an established one.**

**Leak control** (the same fine-tuned RoBERTa, in-sample for sessions 1-4,
as in the literature's files), test, 5 seeds: C1 60.2, C1_rep 60.5, C2 63.1,
C3 64.5, C5 64.7, W2 65.4, W2nospk 64.7. W2 − C5 +0.007 [−0.006, +0.020];
W2 − C2 +0.023 \*; W2 − C1 +0.052 \*; C5 − C1 +0.045 \*.

| test wF1 | C1 | C5 | W2 | W2 − C1 | C5 − C1 |
|---|---|---|---|---|---|
| out-of-fold text (10 seeds) | 60.9 | 67.8 | 71.1 | +10.2 \* | +6.9 \* |
| in-sample text (the leak) | 60.2 | 64.7 | 65.4 | +5.2 \* | +4.5 \* |
| literature's files (v1) | 61.2 | 67.8 | 66.6 | +5.4 \* | +6.6 \* |

**M3Net on our features** (5 seeds, test): with zeros for visual 69.2,
with faces 68.1, without context 62.1. M3Net_noface − W2 (10 seeds) −0.018
[−0.052, +0.019]; − C5 (10 seeds) +0.014 [−0.012, +0.039]; faces − zeros
−0.011.

40. **Finding 30 is withdrawn**: "the graph beats the BiGRU on our features"
    was seeds 0-4. On ten seeds the graph leads by 3.2 points, within about
    1.5 seed-noise units: suggestive, not shown.
41. **The seed floor must be measured per approach.** C1 − C1_rep (0.3
    points) understated the spread of the context models tenfold; every
    graph-against-sequence comparison in this file rests on five seeds and
    is read with that in mind. Differences of 5 points or more (context
    against none, structure against random on our features) stand.
42. **(Weakened, see finding 48.)** **The leak halves the measured value of context.** With text that saw
    the training labels, the gain of the graph over no context is +5.2 and
    of the BiGRU +4.5; with out-of-fold text +10.2 and +6.9. The no-context
    model barely moves (60.2 against 60.9), so the loss is in how much the
    context models learn to use context: on training utterances the leaked
    text is nearly right on its own. The literature's files give the leaked
    numbers (+5.4). This difference (about 5 points) is larger than the seed
    noise.
43. **On our features M3Net does not beat our simple graph** (69.2 against
    71.1, n.s.); its faces cost it a point, as they cost ours nothing.

## Tuning and per-approach seed floors: rules (written 2026-12-01, before the runs)

Until now every ERC network used EXIST's settings unchanged. Two steps:

- **Seed replicas** (`cluster/erc_reps.slurm`), test, seeds 5-9, nothing
  chosen: on our track C2, C3, W2nospk (W2, C5, C1 already have them); on the
  literature's features W2, C5, C2, C3. Each approach then has two five-seed
  sets; |set 0-4 − set 5-9| is its seed floor.
- **Tuning** (`cluster/erc_tune.slurm`, `src/erc_tune_select.py`), our track
  only (fine-tuned text, WavLM layer 17, hard labels). Grid: hidden {128, 256,
  512}, layers {1, 2, 3}, dropout {0.1, 0.3, 0.5}, feature dropout {0, 0.2,
  0.4}, lr {3e-4, 1e-3, 3e-3}, batch {4, 8, 16}, weight decay {0.01, 0.1}.
  Ten trials, the same for every approach: t0 = the settings used so far, t1-t9
  drawn once (numpy seed 2026). Each of C1, C2, C3, C5 and W2 runs every trial
  on dev (leave one session out on sessions 1-4) with seeds 0-2. **Each
  approach takes its trial with the highest dev weighted F1 of the 3-seed
  ensemble** (ties: the lower trial). The five tuned approaches then run once
  on test with seeds 0-9 (`<A>_tuned`).
- **Reading on test:** W2 − C5, W2 − C2, W2 − C1 of the 10-seed ensembles.
  A difference counts if its dialogue-bootstrap interval excludes 0 **and** it
  is larger than the larger seed floor of the two approaches, measured as
  |seeds 0-4 − seeds 5-9| within the tuned runs.

## Tuning and seed floors: results (2026-12-01)

**Choice on dev** (3-seed ensembles, weighted F1; t0 = the settings used so
far): C1 t3 0.588 (t0 0.584), C2 t5 0.620 (0.611), C3 t8 0.647 (0.629), C5 t3
0.639 (0.626), W2 t3 0.649 (0.628). t3 = hidden 512, 1 layer, dropout 0.5,
feature dropout 0.2, lr 3e-4, batch 4, weight decay 0.01; t5 = hidden 128, 2
layers, dropout 0.3, feature dropout 0.4, lr 1e-3, batch 8; t8 = hidden 256,
3 layers, dropout 0.3, feature dropout 0, lr 3e-4, batch 8, weight decay 0.1.

**Test, 10 seeds, per-approach floors** (`src/erc_seedfloor.py`; floor =
|seeds 0-4 − seeds 5-9|; "counts" = interval excludes 0 and above both floors):

| our track | C1 | C2 | C3 | C5 | W2 |
|---|---|---|---|---|---|
| tuned: wF1 (floor) | 62.5 (0.1) | 66.0 (0.5) | 68.4 (1.8) | 68.9 (0.1) | **69.2** (0.1) |
| v1 settings: wF1 (floor) | 60.9 (0.3) | 65.6 (0.5) | 69.6 (1.2) | 67.8 (3.1) | 71.1 (2.8) |

| difference | tuned | v1 settings | literature's files (10 seeds) |
|---|---|---|---|
| W2 − C5 | +0.003 [−0.012, +0.016] | +0.032, counts (floor 0.031) | **−0.022, counts** (floor 0.017) |
| W2 − C2 | **+0.032, counts** | +0.054, counts | +0.019 [−0.002, +0.041] |
| W2 − C1 | +0.067, counts | +0.102, counts | +0.052, counts |
| C5 − C1 | +0.064, counts | +0.069, counts | +0.074, counts |
| C3 − C2 | +0.024 [−0.006, +0.058] | +0.040, counts | +0.018, counts |

Literature's files, 10 seeds: C1 61.5, C2 64.7, C3 66.5, C5 68.9, W2 66.6.

44. **Tuning stabilises the context models**: their seed floors fall from 2.8–3.1
    points to 0.1. The settings carried over from EXIST were the noisy part.
45. **With stable settings the graph equals the BiGRU** (+0.3 on ten seeds); on the
    literature's files the BiGRU is ahead (−2.2, counts). Across every reading the
    graph never beats the sequence model reliably; the +3.2 with v1 settings rests on
    a floor of 3.1.
46. **The structure beats random edges on our track** (+3.2 tuned, +5.4 with v1
    settings, both counting); on the literature's files it is +1.9, short of
    significance (C3 − C2 +1.8 counts). Context against no context counts
    everywhere (+5 to +10).
47. Tuned on dev, the best of our track is W2 69.2 / C5 68.9; with v1 settings W2
    reached 71.1, but on a floor of 2.8. Both are above the literature's files with
    the same networks (W2 66.6, C5 68.9).

**Leak control with the tuned settings** (decided now, before its runs): C1, C2,
C3, C5 and W2 with their tuned trials and the in-sample text, seeds 0-9
(`MODE=leak`). Compared with the tuned out-of-fold runs approach by approach;
finding 42 stands if the context models lose clearly more than the floors and
C1 does not.

**Leak control with the tuned settings: results.** In-sample text, tuned trials,
10 seeds: C1 60.5, C2 63.6, C3 66.1, C5 65.9, W2 66.0 (floors 0.0–0.9). The leak's
cost, out-of-fold − in-sample, dialogue bootstrap: C1 +0.020 [−0.006, +0.043],
C2 +0.023, C5 +0.031 [−0.004, +0.062], W2 +0.032 [+0.001, +0.060] \*; its extra
cost for the context models over C1: C5 +0.010 [−0.014, +0.037], W2 +0.012
[−0.015, +0.038]. With in-sample text W2 − C5 +0.001, W2 − C2 +0.024 (counts).

48. **Finding 42 is withdrawn in its strong form.** With stable settings the leak
    lowers every model by 2–3 points, the no-context model included, and the
    context models lose only about one point more, not significantly. What
    stands: text features fitted to the training labels cost 2–3 points on
    test, and they do not change the ranking (graph = BiGRU, structure >
    random edges, context > none on both).

## Next

- Stage 3 on test: done (above). M3Net: done (above).
- Our IEMOCAP track (plan above); then faces from the videos.

## C0x: the part-1 (EXIST) model on IEMOCAP: plan (written 2026-12-01, before its runs)

Until now this file's C0 is a per-utterance MLP. Part 1's own model, the
cross-attention fusion behind the EXIST paper (vlm_quad), had not been run on
IEMOCAP. C0x is that model with IEMOCAP's streams (`src/erc_c0x.py`,
`src/erc_c0x_inputs.py`, `cluster/erc_c0x*.slurm`):

- **Streams.** Transcript through XLM-R-large (part 1's transcript stream);
  video through VideoMAE-base, one clip of 16 frames over the utterance, the
  speaker's half of the frame (part 1's video stream); audio as WavLM-large
  layer-17 tokens (at most 64, about 5 per second), the one added stream.
  Part 1's VLM-description and physiology streams do not exist here.
- **Recipe.** Part 1's quad run for task 3.1, unchanged (fusion 512, 1 layer,
  8 heads, layer-wise lr decay, 2 frozen epochs, text layers 0-17 and video
  layers 0-5 frozen afterwards, EMA, soft-label loss with smoothing, Dirichlet
  perturbation and class weights, early stopping on the validation loss and
  the epoch with the lowest validation loss). Soft labels: the annotators'
  votes over the six classes. Its blocks are imported from the part-1 code.
- **Runs.** Three variants, nothing chosen between them: t a v, t a, and t v
  (part 1's streams that exist here). Each trains on sessions 1-4 (10 % of
  the dialogues for validation, drawn with the seed) and predicts session 5
  once, seeds 0-4.
- **Reading.** C0x sees one utterance, so it is read against the no-context
  models on the same test utterances: C1 tuned (62.5) and the MLP C0; then
  against the context models (C5 68.9, W2 69.2), which it is not expected to
  reach. Questions: does part 1's fusion beat our per-utterance network on the
  same inputs, and what does the video stream add (t a v − t a)?

## C0x: results (test, session 5, 2026-12-02)

Weighted F1 of the 5-seed ensembles, on the 1,622 labelled utterances of
session 5 (`src/erc_seedfloor.py`; C0x has no second seed set, so no floor of
its own; C1 tuned has 0.05). About 8 / 20 minutes per run without / with video.

| test wF1 | C0x t a v | C0x t a | C0x t v | C1 tuned | C0 (MLP) | C5 tuned | W2 tuned |
|---|---|---|---|---|---|---|---|
| | 61.1 | **62.9** | 50.5 | 62.5 | 62.1 | 68.9 | 69.2 |

C0x t a − C1 tuned +0.004 [−0.028, +0.040]; C0x t a v − C1 tuned −0.014
[−0.054, +0.031]; C0x t v − C1 tuned −0.120 \* [−0.164, −0.072]; C0x t a v −
C0x t a (the video) −0.018 [−0.040, +0.004]; C0x t a − C0 (MLP) +0.008
[−0.025, +0.043]; C5 tuned − C0x t a v +0.078 \*, W2 tuned − C0x t a v +0.081 \*.

49. **Part 1's model, moved to IEMOCAP, equals our per-utterance network**
    (62.9 against 62.5 with text and audio). Its cross-attention fusion and
    end-to-end text fine-tuning buy nothing over a fine-tuned text vector and
    WavLM concatenated; both stay 6-7 points below the context models.
50. **With part 1's own streams (text and video) it reaches 50.5**: without
    audio, IEMOCAP's utterance is mostly undecidable from words and faces.
    The video stream costs 1.8 points next to audio (n.s.), as the faces and
    DenseNet did (findings 11 and the faces rule).

**The context step (decided now, before its runs).** C0x sees one utterance.
Does context add to it as it adds to our features? The C0x t a vector (the
pooled fused vector, 1024) becomes the node feature: sessions 1-4 encoded out
of fold (`--held k`, seed 0), session 5 by the test run of seed 0
(`--merge_emb`, `outputs/erc/feat_c0xta.h5`). t a, not t a v: the visual
stream is out of our track by the dev rule of the faces, before this test.
C1, C2, C5 and W2 run on it with their trials chosen on dev for our track,
seeds 0-9, test once (`cluster/erc_c0x_ctx.slurm`). Read as before: W2 − C1,
W2 − C2, W2 − C5 with the per-approach floors, and each against its
counterpart on our features.

**The context step: results (test, 10 seeds, 2026-12-02).** Node feature =
the C0x t a vector (out of fold by session; held-session wF1 of C0x itself
0.606 / 0.568 / 0.586 / 0.593 for sessions 1-4):

| test wF1 | C1 | C2 | C5 | W2 | C0x t a alone |
|---|---|---|---|---|---|
| on C0x vectors (floor) | 61.9 (0.1) | 66.1 (0.2) | **70.4** (0.2) | 69.5 (1.0) | 62.9 |
| on our features, tuned | 62.5 | 66.0 | 68.9 | 69.2 | |

W2 − C1 +0.076 [+0.052, +0.097] counts; W2 − C2 +0.034 [+0.020, +0.049]
counts; W2 − C5 −0.010 [−0.022, +0.004]; C5 − C1 +0.085 counts.

51. **Context adds the same on top of part 1's model** as on our features:
    +7.6 for the graph, +8.5 for the BiGRU, and the structure beats random
    edges (+3.4). The BiGRU on C0x vectors (70.4) is the best single number of
    our IEMOCAP track, at M3Net's honest level (69.8 on the literature's files).
52. **The graph still does not beat the BiGRU** (−1.0, inside W2's floor of
    1.0): with a third input (after the literature's files and our features)
    the ranking is the same.

## EXIST's graphs on the dialogues: plan (written 2026-12-02, before their runs)

The user's rule from now on: every ERC run uses only features built from the raw
releases (our track); the literature's files are not used for new runs. MELD's
raw release is being downloaded for its own track.

EXIST's remaining approaches, moved to the dialogue (`src/erc_graphs.py`,
`src/erc_neighbors.py`, `src/erc_c4.py`, `cluster/erc_exist_graphs.slurm`):

| EXIST | in the dialogue |
|---|---|
| W1 modalities as nodes | only `same` (t_i <-> a_i), no context: a graph between one utterance's modalities |
| W4 learned edges | `same` + each node's top-10 most similar nodes of the dialogue under a learned cosine (softmax, temperature 0.1), trained with the task |
| W5 hypergraph | `same` + hyperedge nodes: one per speaker (all their turns) and one per block of 5 turns; member -> hyperedge mean, hyperedge -> member messages |
| B1 / B1N kNN links | W2 + 5 nearest labelled training utterances of other dialogues per turn, with / without their labels |
| B4 themes | W2 + the turn's theme node: k-means (16) over the training utterances, with the cluster's label distribution |
| C4 kNN vote | no network: similarity-weighted soft labels of the k nearest training utterances, k and the prior weight chosen on dev |

W6 has no natural dialogue counterpart and is left out unless decided otherwise.
B3 (learned neighbour choice) follows if B1 is promising.

**Settings.** W2's tuned trial t3 for every approach (no tuning of their own at
this stage); k = 5 and 16 themes as EXIST's tuning chose. Dev (leave one session
out on sessions 1-4) and test (session 5, once), seeds 0-4; W2 and C1 also run on
dev with seeds 0-4 as references. Each run logs its parameters, training seconds,
peak GPU memory and inference time per dialogue.

**Reading.** On test, against C1, C2, W2 and C5 (the tuned runs) on the same
utterances, dialogue bootstrap. W1 answers "does a graph between modalities help"
(against C1); W4, W5 "does a learned or higher-order structure beat W2"; B1 / B1N
/ B4 "do links to other dialogues add to W2"; B1 − B1N "do the neighbours' labels
matter".

**Rule for "promising" (decided now).** An approach is promising if on dev its
5-seed ensemble beats W2 (seeds 0-4, same trial) with a dialogue-bootstrap
interval excluding 0 (W1: beats C1). Promising approaches get the 10-trial tuning
on dev and 10 seeds on test; the others are reported with 5 seeds.

## EXIST's graphs on the dialogues: results (2026-12-02)

Our IEMOCAP track, W2's tuned trial t3, seeds 0-4 (`_x5`). Weighted F1 of the
5-seed ensembles; differences with the dialogue bootstrap.

| | W1 | W4 | W5 | B1 | B1N | B4 | W2 (t3) | C1 (t3) |
|---|---|---|---|---|---|---|---|---|
| dev (sessions 1-4, out of fold) | 58.0 | 63.3 | 63.0 | 64.2 | 64.3 | 63.8 | 64.0 | 59.4 |
| test (session 5) | 62.0 | 67.6 | 68.3 | 69.0 | 69.4 | 69.7 | 68.9 | 62.7 |

Dev, against the rule's references: W1 − C1 −0.014 \*; W4 − W2 −0.007
[−0.018, +0.003]; W5 − W2 −0.010 [−0.020, +0.000]; B1 − W2 +0.001; B1N − W2
+0.003; B4 − W2 −0.002; B1 − B1N −0.002. **No approach is promising by the rule**,
so none gets its own tuning; they stay at 5 seeds.

Test, against the tuned 10-seed runs: W1 − C1 −0.005; W4 − W2 −0.016
[−0.032, +0.001]; W5 − W2 −0.009; B1 − W2 −0.002; B1N − W2 +0.002; B4 − W2
+0.005 [−0.009, +0.018]; W4 − C5 −0.013, W5 − C5 −0.006, B1 − C5 +0.001 (all
intervals include 0).

53. **None of EXIST's other designs beats the plain dialogue window (W2)**, on dev
    or on test: learned edges (W4) and the hypergraph (W5) are a point below,
    links to other dialogues (B1, B1N, B4) are level with it, and the neighbours'
    labels add nothing (B1 − B1N ≈ 0), as in EXIST. A graph between one
    utterance's modalities (W1) is below the network without edges, as W1 was
    in EXIST.

## What the models cost and what W2 looks at (2026-12-02, `src/erc_explain.py`)

Cost per training run (one seed, sessions 1-4, H200; `outputs/erc/explain/cost.csv`):
C1 2.4 s, C2 7.6 s, C3 10.2 s, C5 9.6 s, W2 9.8 s, W1 4.0 s, W4 10.0 s, W5 9.2 s,
B1 13.1 s, B1N 10.3 s, B4 12.6 s; parameters 1.0-9.5 M; peak GPU memory 0.16-0.6
GB (C3 1.7 GB); inference 0.15-0.84 ms per dialogue. The features dominate the
cost: the out-of-fold text fine-tuning and WavLM take hours, a C0x run 8-20
minutes, a graph run seconds.

Where W2 changes C1's prediction (test, ensembles of the tuned runs): utterances of
at most 3 words 56.6 -> 66.9 % accuracy (51 fixed, 17 broken), 4-10 words 61.4 ->
69.9, more than 10 words 67.4 -> 71.1; no emotion shift 64.8 -> 73.9 (141 fixed,
37 broken), shift 57.1 -> 58.1 (30 fixed, 26 broken). The confusion matrices
(`confusion_*.csv`) show the gain in exc / neu / fru; hap stays mistaken for exc.

W2's edges removed at inference (weights unchanged): self_past −2.8, self_fut
−2.3, other_fut −2.1, other_past −1.5, the future (self_fut, other_fut) −3.2, the
other speaker −2.3, `same` (text <-> audio) −0.3, all context −10.9 (68.9 -> 58.0).

W2's GATv2 attention is close to uniform: about 0.2 for every neighbour of a
relation (about five per relation), with no decay over the distance, and the
attention-weighted share of neighbours with the target's label equals their plain
share (lift −0.003 to +0.004). The same speaker's neighbours share the label in
70 % of cases, the other speaker's in 45 %.

54. **The graph's gain comes from averaging the dialogue by relation type, not from
    choosing neighbours**: attention does not single out the neighbours that share
    the emotion, and each relation type carries part of the gain (1.5-2.8 points),
    the future as much as the past. That is what a BiGRU's state also holds.
55. **Context fixes short utterances most** (+10 points on "Yeah."-like turns) and
    the turns where the emotion persists; on shifts W2 fixes as many as it breaks.
56. **A graph costs seconds per run**: the comparison with the BiGRU is not about
    compute (9.8 s against 9.6 s), and the features, not the graph, set the bill.

## Search with the loss as a setting: rules (written 2026-12-02, before its runs)

The leading ERC models differ more in their losses than in their graphs (MultiEMO:
CE + a sample-weighted focal contrastive term; M3Net: class-weighted CE; others:
focal, contrastive, distillation), and the approaches here had different tuning
budgets (C1 ... W2: 10 trials; EXIST's others: none). So every approach gets the
same search (`src/erc_search.py`, `cluster/erc_search.slurm`), on both tracks:

- 16 trials: trial 0 = W2's tuned trial t3 with plain CE and the approach's
  defaults; trials 1-15 drawn once (numpy seed 2026, the same for every approach)
  from the shared grid and the loss: ce, ce_w (class weights 1 / frequency, mean 1),
  focal (gamma 2), ce_swfc (0.6 CE + 0.4 MultiEMO's SWFC on the utterance vector,
  its tau 0.8, alpha 0.8, gamma 2); the approach's own settings drawn with seed 2027
  (W2 window 5 / 10 / 20; W4 k 5 / 10 / 20 and temperature 0.05 / 0.1 / 0.5; W5
  block 3 / 5 / 10; B1, B1N k 3 / 5 / 10 / 20; B4 themes 8 / 16 / 32).
- Dev: IEMOCAP leave one session out on sessions 1-4; MELD the release's dev split
  (epoch on 10 % of the training dialogues). 3 seeds per trial; the best 3-seed
  ensemble weighted F1 is chosen (ties: the lower trial).
- Test once: the chosen trial with seeds 0-9 (`<A>_stuned`), read with the
  per-approach seed floors: W2 against C1, C2, C3, C5; each EXIST design against
  W2 and C5. The earlier tuned results (`_tuned`) stay reported.

## Search with the loss as a setting: results (2026-12-02)

Jobs 196672 (IEMOCAP) and 196673 (MELD), 11 approaches each, no failures. MELD:
WavLM layer 16 (chosen on dev, `src/erc_meld_layer.py`). Chosen trial (dev
weighted F1 of the 3-seed ensemble, loss), then test with 10 seeds and the
per-approach seed floor:

| | IEMOCAP: trial, loss | dev | test (floor) | MELD: trial, loss | dev | test (floor) |
|---|---|---|---|---|---|---|
| C1 | 0, ce | 58.8 | 62.5 (0.1) | 4, ce_swfc | 63.3 | 64.5 (0.0) |
| C2 | 9, ce_swfc | 62.9 | 65.5 (1.3) | 4, ce_swfc | 64.0 | 64.9 (0.3) |
| C3 | 11, focal | 64.4 | 68.0 (0.1) | 4, ce_swfc | 65.8 | 64.6 (0.6) |
| C5 | 9, ce_swfc | 63.9 | 68.9 (0.1) | 3, ce_swfc | 66.2 | 65.0 (0.1) |
| W2 | 3, ce_swfc (window 5) | 65.6 | 69.5 (0.9) | 4, ce_swfc (window 10) | 65.6 | 64.9 (0.6) |
| W1 | 6, ce | 59.2 | 62.3 (0.1) | 12, ce | 63.5 | 64.5 (0.3) |
| W4 | 3, ce_swfc (k 5, tau 0.05) | 63.8 | 67.0 (0.6) | 4, ce_swfc (k 10, tau 0.1) | 65.8 | 64.6 (0.4) |
| W5 | 6, ce (block 3) | 63.7 | 68.1 (0.6) | 4, ce_swfc (block 5) | 64.6 | 65.1 (0.2) |
| B1 | 11, focal (k 10) | 64.9 | **70.2** (0.5) | 4, ce_swfc (k 5) | 66.6 | 64.6 (0.5) |
| B1N | 11, focal (k 10) | 65.1 | 69.4 (0.7) | 2, ce (k 3) | 66.2 | 64.2 (0.4) |
| B4 | 9, ce_swfc (32 themes) | 64.5 | 68.3 (0.8) | 4, ce_swfc (16 themes) | 66.6 | **65.2** (0.4) |

Differences on test (dialogue bootstrap, all seeds; "counts" = interval excludes 0
and above both floors):

| difference | IEMOCAP | MELD |
|---|---|---|
| W2 − C1 | **+0.070, counts** | +0.004 [−0.006, +0.014] |
| W2 − C2 | **+0.040, counts** | +0.001 |
| W2 − C3 | +0.015 [−0.021, +0.047] | +0.003 |
| W2 − C5 | +0.006 [−0.015, +0.029] | −0.000 |
| W1 − C1 | −0.002 | −0.000 |
| W4 − W2 | **−0.025, counts** | −0.004 |
| W5 − W2 | −0.014 [−0.037, +0.008] | +0.001 |
| B1 − W2 | +0.008 [−0.014, +0.031] | −0.003 |
| B1N − W2 | −0.001 | −0.008 [−0.018, +0.001] |
| B4 − W2 | −0.012 | +0.003 |
| B1 − C5 | +0.014 [−0.010, +0.042] | −0.003 |
| B4 − C5 | −0.006 | +0.003 |

57. **The same search for everyone changes no conclusion on IEMOCAP.** W2 69.5 is
    level with the BiGRU 68.9 (+0.6, interval includes 0), clearly above no edges
    (+7.0) and random edges (+4.0). Of EXIST's designs only the learned edges (W4)
    differ reliably, and they are worse (−2.5). B1 (neighbours from other
    dialogues with their labels) is the best number, 70.2, but +0.8 over W2 is
    inside the noise.
58. **On MELD context adds nothing**: every approach lies between 64.2 and 65.2,
    no edges included (64.5), and no difference counts. A likely reason: MELD's dialogues are short
    and its emotions follow the words more than the turn before; with a text
    encoder fine-tuned per utterance the context has little left to add (MultiEMO
    reports text alone 61.2, the full model 66.7; we are at 64.5 without context).
59. **The loss matters, but not one loss for all.** The CE + SWFC combination
    (MultiEMO's) is chosen for 5 of 11 approaches on IEMOCAP and 9 of 11 on MELD,
    focal for 3 and plain CE for 3 on IEMOCAP, class weights never. The choice comes with other
    settings (trials 3, 4, 9 share the grid draws), so the search does not isolate
    the loss; it does show the comparisons hold whichever loss each model picks.
60. Our best numbers with raw data only: IEMOCAP 70.2 (B1) / 69.5 (W2), MELD 65.2
    (B4) / 65.0 (C5). MultiEMO reports 72.8 / 66.7 on its own protocol (not the
    same splits for model choice); on MELD we are 1.5 points below it.

## MoCap as a modality, and a contextual text encoder for MELD: plan (written 2026-12-10, before any of their runs)

**MoCap (IEMOCAP only; MELD has none).** The release's per-utterance files
(`sentences/MOCAP_rotated`, `MOCAP_head`, `MOCAP_hand`), checked on 300 random
utterances: 120 frames per second, frame count = duration x 120 (±0.6 %), the
three files of an utterance equally long; NaN: face 0.7 % of values, head 0, hands
7 % (up to 64 % in one utterance). 90 utterances have no MoCap, all in session 5
(53 labelled). Only one actor of a dialogue wears the markers (the letter after the
session in the dialogue id); that actor speaks in 50.7 % of the utterances, so for
the other half the MoCap is **the listener**. Every MoCap vector therefore carries
two flags: `wearer_speaks` and `has_mocap`.

Preprocessing (`src/erc_mocap.py`), decided now:
- channels: face 55 markers x 3 (head motion already removed by the release),
  head 6 (pitch, roll, yaw, translation), hands 6 markers x 3 = 189;
- NaN: linear interpolation over time per channel; a channel NaN in the whole
  utterance becomes 0 after normalisation; the hands' valid share is a third flag;
- 120 -> 30 frames per second (mean of 4 frames);
- per-actor normalisation: z-score of every channel with the mean and std of all
  frames of that actor (each actor's MoCap lies in one session; no labels are
  read), so the model sees the face's movement, not the actor's face shape;
  clipped to ±5.

Two utterance vectors:
- **stat** (no training, no labels): per channel mean, std, 10th and 90th
  percentile, mean |velocity|, std of velocity (189 x 6 = 1134) + the 3 flags;
  columns standardised with sessions 1-4. Group versions for the reading:
  statface, stathead, stathand.
- **tcn** (trained, out of fold by session as the text: held k = 1-4 fits the
  other sessions of 1-4, held 5 fits 1-4): 1x1 conv 189 -> 192, four residual
  dilated conv blocks (kernel 5, dilation 1 / 2 / 4 / 8, GELU, dropout 0.2),
  masked mean + std pooling, 128-d embedding (+ the flags before the head);
  random 10 s crops, noise, time and channel masking; AdamW lr 1e-3, 40 epochs,
  label smoothing 0.1; epoch on weighted F1 of 10 % of the training dialogues.
  Utterances without MoCap are not trained on and get zeros.

Runs (the network adds a third node type "m"; every approach keeps the trial its
search chose, `<A>_search.json`, unchanged):
1. Probes, dev (leave one session out on 1-4, logistic regression): stat of face,
   head, hands, all; next to our text and audio vectors; overall and split by
   wearer speaks / listens. Reported, nothing chosen.
2. Choice of the MoCap vector: W2 with t a m, stat against tcn, dev, 3 seeds; the
   higher weighted F1 is used below (ties: stat).
3. Test, 10 seeds: C1, C5, W2, B1 with t a m against the same with t a
   (`_stuned`). **MoCap helps** if W2 (t a m) − W2 (t a) counts (interval excludes
   0 and above both floors); the same read for C1, C5, B1.
4. Per modality, test, 10 seeds, C1 and W2: t, a, m, t m, a m (t a and t a m
   from 3). Reported.
5. Reading: W2 with t a + statface / stathead / stathand, test, 10 seeds; and the
   gain of m split by wearer speaks / listens (dialogue bootstrap on each subset).

**Contextual text encoder, MELD.** As EmoBERTa: roberta-large reads the
utterance with its speaker's name, its past and its future utterances
(`<s> past </s></s> Speaker: utterance </s></s> future </s>`, 512 tokens at most,
the nearest utterances first, alternating past and future, whole utterances only;
the target is cut to 128 tokens). The vector is the mean of the last layer over
the target's tokens. Everything else as the per-utterance encoder: out of fold
over the 5 training folds, dev and test encoded by the model fitted on all
training folds, lr 1e-5, batch 16, 4 epochs, epoch on 10 % of the training
dialogues (`feat_robertactx.h5`).
- Reported: the encoder's own weighted F1 out of fold and on dev, against the
  per-utterance encoder.
- Test, 10 seeds, the searched trials unchanged: C1, C5, W2, B4 with robertactx.
  Read: C1ctx − C1 (context inside the encoder), W2ctx − W2, and W2ctx − C1ctx,
  C5ctx − C1ctx (does a graph or a BiGRU add anything on top). Counting rule as
  always.

## MoCap as a modality, and a contextual text encoder for MELD: results (2026-12-10)

Jobs 204554-204557 (MoCap), 204558 (contextual text), 204604 (MoCap choice),
204610 (MELD runs; 204605 failed at the start: `--text robertactx` was not yet
accepted by erc_train.py, fixed in 95c3038), 204620 (MoCap test). No failures
otherwise.

**MoCap vectors.** 10 039 utterances, 9 949 with MoCap (session 5: 2 080 of 2 170),
mean 4.4 s (132 frames at 30 per second). Probes, dev (logistic regression, leave
one session out on 1-4, 5 758 labelled utterances; weighted F1):

| features | all | wearer speaks | wearer listens |
|---|---|---|---|
| MoCap face (993) | 32.3 | 32.0 | 32.6 |
| MoCap head (39) | 28.6 | 28.5 | 26.4 |
| MoCap hands (111) | 26.5 | 25.8 | 25.6 |
| MoCap all, stat (1137) | 32.8 | 33.0 | 32.4 |
| MoCap TCN, out of fold (its own head, per held session) | 32.6-39.5 | 32.4-43.4 | 31.7-36.7 |
| audio WavLM layer 17 | 52.8 | 54.0 | 51.6 |
| text robertaft | 41.9 | 42.3 | 41.8 |

The text probe is low because each session's text vectors come from a different
fine-tuned model (out of fold), so a linear probe trained on three of them does not
transfer to the fourth; the networks below are the reference for text, not this
probe. The MoCap vectors are not fitted per session (stat) or are fitted on the
same sessions as the probe's training part (TCN) and do not have this problem.

**Choice (dev, W2 with t a m, 3 seeds):** tcn 63.0, stat 62.9 -> tcn. (W2 with t a
had 65.6 on dev with the same trial.)

**Test, 10 seeds, the searched trials unchanged** (floors in brackets):

| | t a (`_stuned`) | t a m (tcn) | difference |
|---|---|---|---|
| C1 | 62.5 (0.1) | 63.7 (0.1) | +0.012 [−0.016, +0.043] |
| C5 | 68.9 (0.1) | **69.9** (0.7) | +0.010 [−0.007, +0.027] |
| W2 | 69.5 (0.9) | 69.6 (1.1) | +0.001 [−0.016, +0.018] |
| B1 | 70.2 (0.5) | 69.5 (0.0) | −0.007 [−0.029, +0.014] |

W2 (t a m) − C1 (t a m) +0.059, counts; W2 (t a m) − C5 (t a m) −0.003.

Per modality, test, 10 seeds:

| | t | a | m | t m | a m | t a | t a m |
|---|---|---|---|---|---|---|---|
| C1 | 55.0 | 56.2 | 37.3 | 58.8 | 60.3 | 62.5 | 63.7 |
| W2 | 63.1 | 64.4 | 44.0 | 65.3 | 65.2 | 69.5 | 69.6 |

Adding m to one modality: C1 t m − t +0.038 **counts**, C1 a m − a +0.041 **counts**;
W2 t m − t +0.022 [−0.001, +0.043] (floor 0.028), W2 a m − a +0.008.

Body parts (W2, t a + one MoCap group, stat, test): face +0.002, head −0.011
[−0.030, +0.009], hands **−0.015, counts** (floor 0.009). By who wears the
markers (W2 t a m − W2 t a, dialogue bootstrap per subset): wearer speaks (841)
+0.013 [−0.014, +0.037], wearer listens (781) −0.012 [−0.038, +0.014]; C1: +0.013
and +0.008, both intervals include 0.

61. **MoCap carries emotion, but nothing that text and audio together lack.** Alone
    it is weak (37-44 on test, the face the strongest part), next to one other
    modality it adds about 4 points (counts for C1), and next to text and audio it
    adds 0-1 points, never reliably, for any model. The best single number is now
    C5 with t a m, 69.9, within the noise of B1 70.2 and W2 69.5.
62. **The listener's face is as informative as the speaker's** in the probes (32.6
    against 32.0): in IEMOCAP's scenes both actors carry the scene's emotion. In
    the network the MoCap tends to help when the wearer speaks and to hurt when
    the wearer listens (+1.3 / −1.2), but neither is significant.
63. **The hands hurt** (−1.5, counts) and the head does not help: of the body, only
    the face carries anything the network can use on top of text and audio.
64. The graph's lead over no edges stays with the third modality (W2 − C1 +5.9,
    counts), and the graph still equals the BiGRU (−0.3).

**Contextual text, MELD.** The encoder itself (weighted F1 of its head): out of
fold over the training folds 63.8-66.6 per fold against 62.8-66.6 per utterance;
dev 63.9 against 62.1 (+1.9; EmoBERTa reported +2.1 on test). Inputs: 195 tokens
on average, at most 510.

| test, 10 seeds | per-utterance text | contextual text | difference | dev (3 seeds) |
|---|---|---|---|---|
| C1 | 64.5 (0.0) | 65.3 (0.7) | +0.008 [−0.009, +0.024] | 63.3 -> 65.8 |
| C5 | 65.0 (0.1) | 64.6 (0.3) | −0.003 [−0.021, +0.011] | 66.2 -> 66.0 |
| W2 | 64.9 (0.6) | 64.9 (0.2) | −0.000 [−0.017, +0.017] | 65.6 -> 66.6 |
| B4 | 65.2 (0.4) | 65.3 (0.1) | +0.001 [−0.015, +0.016] | 66.6 -> 66.8 |

With the contextual text: W2 − C1 −0.004, C5 − C1 −0.007, B4 − C1 −0.001 (none
counts).

65. **On MELD context does not help on test wherever it is put.** Inside the text
    encoder it helps on dev (+1.9 for the encoder, +2.5 for C1) and keeps +0.8
    on test, not significant; a graph or a BiGRU adds nothing on top of it. Every
    model of both text versions lies at 64.5-65.3 on test.

## C4 on both datasets, C0x on MELD and the contextual text on IEMOCAP: plan (written 2026-12-10, before their runs)

**Seeds from now on: 5 (seeds 0-4), the user's decision.** Five seeds have no floor
of their own (|seeds 0-4 − seeds 5-9|), so each approach keeps the floor its
10-seed run measured on the same dataset (`_stuned`, `erc_seedfloor.py --floor`);
an approach without a 10-seed run (C0x, C4) is read by its interval only.
"Counts" as before: the interval excludes 0 and the difference exceeds the larger
floor.

- **C4** (EXIST's kNN vote, no network; `src/erc_c4.py`, deterministic): t a
  vectors (robertaft + WavLM), k in {5, 10, 20, 50} and the prior weight m in
  {0, 1, 5} chosen on dev (IEMOCAP leave one session out on 1-4; MELD the dev
  split, the training split as the pool), the test predicted once. Read: C4 −
  C1 and C4 − W2 on each dataset.
- **C0x on MELD** (`src/erc_c0x_inputs.py --dataset meld`, `src/erc_c0x.py
  --dataset meld`): the part-1 recipe unchanged; video = 16 frames spread over
  each utterance's own clip, the whole frame, short side 224 and centre crop
  (MELD's clips show one camera, not a split screen; a missing clip gets black
  frames); audio = WavLM layer 16 tokens; seven classes, one-hot targets. Variants
  t a v and t a, seeds 0-4, trained on the training split, test predicted once
  (dev predicted alongside). Read: C0x t a − C1, C0x t a v − C0x t a (the video).
  Then the context step, as on IEMOCAP: the C0x t a vector (training folds out of
  fold, `--held 1-5`, seed 0; dev and test from the test run of seed 0) as the
  node feature of C1, C2, C5 and W2 with their searched trials, 5 seeds: W2 − C1,
  W2 − C2, W2 − C5, and each against its counterpart on our features.
- **Contextual text on IEMOCAP** (`erc_text_finetune.py --context both`, out of
  fold by session as robertaft; speakers named Female / Male, as the release's ids
  name the session): C1, C5, W2, B1 with robertactx, their searched trials
  unchanged, 5 seeds on test (3 on dev). Read: C1ctx − C1 (context inside the
  encoder), W2ctx − W2, C5ctx − C5, and W2ctx − C1ctx, C5ctx − C1ctx (does a
  graph or a BiGRU add anything on top).

## C4 on both datasets, C0x on MELD and the contextual text on IEMOCAP: results (2026-12-10)

Jobs 204949 (C4), 204950 (contextual text, IEMOCAP), 204951 (MELD C0x inputs;
black frames for 2 clips: train_dia125_utt3, dev_dia110_utt7), 204952 / 204953
(C0x on MELD), 205023 / 205036 (networks on the new features). No failures.
Five seeds, floors from the 10-seed runs (the plan above).

**C4** (dev chose k 10, m 1 on IEMOCAP; k 20, m 0 on MELD): test IEMOCAP 55.8, MELD
63.4. C4 − C1: IEMOCAP −0.067 **counts**, MELD −0.011 [−0.023, +0.001]; C4 − W2:
IEMOCAP −0.137 **counts**, MELD −0.015 **counts**.

**Contextual text, IEMOCAP.** The encoder itself, out of fold (held-session
weighted F1, sessions 1-4): 62.4 / 69.9 / 67.0 / 61.5 against 51.6 / 55.8 / 53.6 /
50.8 per utterance (+11 to +14; EmoBERTa +12.5); 502 tokens per input on average
(IEMOCAP's dialogues fill the 512).

| test | per-utterance text (10 seeds) | contextual text (5 seeds) | difference |
|---|---|---|---|
| C1 | 62.5 | **73.9** | +0.114 [+0.064, +0.175] **counts** |
| C5 | 68.9 | 73.0 | +0.042 [−0.005, +0.096] |
| W2 | 69.5 | **74.2** | +0.047 [+0.011, +0.085] **counts** |
| B1 | 70.2 | **74.9** | +0.046 [+0.005, +0.093] **counts** |

With the contextual text: W2 − C1 +0.003 [−0.020, +0.023], C5 − C1 −0.009, B1 − C1
+0.010 [−0.005, +0.024], W2 − C5 +0.011, B1 − W2 +0.007 (none counts). Dev (3
seeds): C1 65.7, C5 65.5, W2 66.2, B1 65.7.

**C0x on MELD** (test, 5 seeds; dev 57-59 per seed): t a 60.6, t a v 60.2. C0x t a −
C1 −0.040 **counts**; the video −0.003 [−0.011, +0.005]. Held training folds
(seed 0, t a): 57.4 / 57.4 / 61.0 / 60.4 / 57.1. On the C0x t a vectors (5 seeds):
C1 60.6, C2 60.4, C5 61.1, W2 60.7; W2 − C1 +0.002, W2 − C2 +0.004, W2 − C5 −0.003,
C5 − C1 +0.005 (none counts); each 3.9-4.5 points below its counterpart on our
features (all count).

66. **Context inside the text encoder is the largest gain of the study on
    IEMOCAP**: +11.4 for the network without edges, which reaches 73.9, and every
    model lands at 73-75 (best B1 74.9, above MultiEMO's reported 72.8, on our
    stricter protocol). It is the dialogue context that matters, not where it is
    modelled: once the text encoder has read the neighbours, a graph or a BiGRU
    adds nothing reliable (W2 − C1 +0.3, B1 − C1 +1.0).
67. **On MELD the same encoder keeps +0.8 on test (n.s.)**, so the two datasets
    differ in how much the dialogue decides, as EmoBERTa found (+12.5 against +2.1).
68. **C4, the kNN vote without a network, is the weakest approach** (IEMOCAP 55.8,
    MELD 63.4): similar utterances of other dialogues are a poor substitute for
    the utterance's own dialogue, as B1 − W2 ≈ 0 already showed.
69. **EXIST's model on MELD is below our per-utterance network** (60.6 against
    64.5, counts), unlike IEMOCAP (62.9 against 62.5): its multilingual XLM-R and
    one-hot targets with the part-1 recipe do not match a fine-tuned RoBERTa on
    MELD's short English lines. The video costs nothing and gives nothing (−0.3),
    and context on top of its vectors adds nothing on MELD (+0.2), as on our
    features.

## W3 on the dialogues: plan (written 2026-12-14, before any of its runs)

**What W3 was on EXIST.** W2 with its two content relations (field–frame
`grounds`, field–speech `paraphrases`, chosen there by SigLIP 2 / BGE-M3
similarity) chosen instead by Qwen3-VL-30B-A3B-Instruct; the structural relations
stayed. The final prompt (v4) shows the 4 moments' middle frames, their speech and
the 4 description fields; for each field it writes a short evidence first, then
scores every moment 0 / 1 / 2; an edge = a 2. No budget: v2 / v3 allowed at most 2
moments per list and produced a position bias (moment 1 chosen far more often),
because most videos show one scene in all four frames. With no budget, 91 % of
(video, field) pairs link all 4 frames.

**In the dialogue.** W2's context edges (every turn within ±window, typed by
speaker and direction) are a rule, as W2's content edges were on EXIST; W3 lets
the same model choose them. Per target turn the model reads up to the 10
previous turns and the target (speakers as letters A, B, C … in order of first
appearance; no names, no labels, no audio or video) and, evidence first, scores
each earlier turn: 2 = the target specifically responds to, answers, continues
or refers to it; 1 = only the same general topic; 0 = no link. It is told not to
judge feelings, only links between what is said. Same model, greedy decoding,
JSON-constrained output, up to 2 retries (temperature 0.3), no budget (EXIST's
lesson). Every utterance of every split gets its call (the edges use no label,
as on EXIST, train and test alike). `src/erc_w3_edges.py`,
`cluster/erc_w3_edges.slurm`, outputs `outputs/erc/w3/<dataset>_edges.jsonl`
(stay on Perun).

- **Why text only.** On EXIST the edges linked text to frames and speech, so the
  model had to see them. Between turns the link is in what is said; our faces,
  DenseNet and video vectors added nothing on either dataset, and one frame per
  turn would mean 11 images per call. A variant with frames is not part of this
  plan.
- **Graph.** `same` (t_i <-> a_i) as W2; for every linked pair (j earlier, i
  target) the edge j -> i (`self_past` / `other_past` for i) and i -> j
  (`self_fut` / `other_fut` for j), in both modalities, as W2 types them. W3
  replaces W2's window; nothing of it is kept. The approach's own setting is the
  cap: links with i − j <= 5 or <= 10 (W2's chosen windows: 5 on IEMOCAP, 10 on
  MELD).
- **W3rnd (control).** Per target turn the same number of earlier turns as W3
  linked under the same cap, drawn at random from the same candidates (seeded by
  the dialogue), typed the same way: does the model's choice matter, or only how
  sparse the graph is?
- **Smoke first (no labels, no scores).** 300 target turns (150 IEMOCAP sessions
  1-4, 150 MELD train), aggregates only: parse failures, share of 0 / 1 / 2,
  targets with every candidate a 2 and with none, mean links per target, share of
  2 by distance 1-10 and by same / other speaker. The prompt may change only on
  these numbers, before the full run, and each change is written here.
- **Training and test.** The same search as every approach (16 trials, the loss
  among the settings, 3 seeds per trial on dev; `erc_search.py`), own setting the
  cap {5, 10} drawn with seed 2027, trial 0 = cap 10. Test once with the chosen
  trial, seeds 0-4 (the user's rule), on both datasets (text robertaft + WavLM,
  the search's features).
- **Reading.** Pairs on seeds 0-4 of both sides (the others' `_stuned` runs have
  seeds 0-9; only 0-4 are used, so the ensembles are the same size): W3 − W2
  (does the model's choice beat the window), W3 − W3rnd (beat a random choice of
  the same size), W3 − C1, W3 − C5. W3 and W3rnd have no floor of their own; a
  difference counts when its dialogue-bootstrap interval excludes 0 and it exceeds
  the larger floor of the other side and W2 (IEMOCAP 0.9, MELD 0.6 points).
  Edge density against W2's (links per turn) is reported with the edge statistics
  and the cost (GPU hours of the edge build).

### W3 on the dialogues: smoke (2026-12-14, job 209446, prompt v1)

150 training turns per dataset, aggregates only. Every answer parsed on the first
try (no retries); evidence ~10 words.

| | IEMOCAP | MELD |
|---|---|---|
| share of scores 0 / 1 / 2 | 0.85 / 0.02 / 0.13 | 0.77 / 0.03 / 0.20 |
| links per target (candidates) | 1.25 (9.4) | 1.15 (5.9) |
| links within 5 turns | 1.05 | 1.08 |
| every candidate a 2 / none (targets with 2+ candidates) | 2 % / 20 % | 5 % / 16 % |
| share of 2 at distance 1, 2, 3, 4, 5 | 0.69, 0.15, 0.09, 0.08, 0.05 | 0.66, 0.21, 0.15, 0.11, 0.07 |
| share of 2, same / other speaker | 0.09 / 0.17 | 0.16 / 0.22 |

Unlike EXIST (91 % of fields linked to all 4 frames) the links are selective:
about one earlier turn per target, mostly the turn just before, and a fifth of the
turns link to nothing (a new topic or a backchannel). No sign of a forced or
positional pattern beyond the plain fact that replies follow what was just said.
**The prompt is kept (v1); the full run starts.** About 0.5 s per turn in the
smoke's small batches.

## B3 on the dialogues, and what the graphs look like: plan (written 2026-12-14, before any of their runs)

**B3, learned links to other dialogues** (EXIST's B3 moved to the dialogue, as B1
was). B1's graph (W2 plus links to labelled training utterances of other
dialogues, never the turn's own dialogue), but the links are chosen by the model:
each turn's 50 nearest pool utterances (cosine of the L2-normalised t and a
vectors, EXIST's pool size) are candidates; a scorer, a weighted cosine with 4
weight vectors over the same vector (init 1 = the plain cosine), keeps each turn's
`keep_k` best and its score is a second edge attribute next to 1 − cosine, so the
task gradient reaches the scorer. Neighbour nodes carry the vector and the one-hot
label, as B1's. `keep_k` in {5, 10, 20} (EXIST's grid), trial 0 = 10. The same
16-trial search, test once with seeds 0-4. Read (seeds 0-4 of both sides): B3 − B1
(does the learned choice beat the kNN), B3 − W2, B3 − C1; floors as for W3 (the
larger of the other side's and W2's).

**What the graphs look like (descriptive, chooses nothing).** For the test models
(`_stuned`, seeds 0-4, saved weights) `erc_train.py --views` records the edges
each model uses, as table rows: W2, W3, W3rnd (the built context edges), W5 (the
speaker and block hyperedges), B1 (the kNN neighbours), W4 (per layer and
modality each turn's learned top-k and their softmax weights), B3 (every
candidate's cosine, learned score and whether it was kept, and the scorer's
weights). `src/erc_graph_views.py` turns them into aggregates (these leave the
cluster):

- context edges (W2, W3, W3rnd, W4): distance in turns, same / other speaker,
  direction, and the share of linked pairs whose gold emotions agree against the
  same share over all pairs within the window (does the structure connect turns
  of the same emotion more than chance?); W4 also the weight entropy, its overlap
  with W2's window and with W3's links;
- hyperedges (W5): sizes and label purity (share of the hyperedge's majority
  emotion) against the same hyperedges with shuffled labels;
- neighbours (B1, B3): share of kept neighbours with the turn's own emotion, B3
  against B1's plain kNN at the same k; the cosine rank of what B3 keeps; the
  correlation of the learned score with the cosine; the scorer's weight on the
  text part against the audio part of the vector.

Per-dialogue drawings (turns on a time axis coloured by gold emotion, arcs for the
context edges, bands for hyperedges, the kept neighbours' labels under each turn)
are made too, but they show one dialogue's labels, so they stay on the cluster.

## Naming the themes and the links: plan (written 2026-12-14, before its runs)

The user's request: the drawings are hard to read; say in words what the
hyperedges and the chosen links share. Descriptive, chooses nothing
(`src/concept_labels.py`, `cluster/concept_labels.slurm`). The same Qwen3-VL-30B-A3B,
text only, greedy, JSON-constrained:

- **Themes (B4).** EXIST: k-means (16, B4's most chosen size, seed 0) of the BGE-M3
  TARGET vectors of the 2508 training videos (one clustering of all of them, not
  the per-fold ones the model used). IEMOCAP / MELD: B4's own k-means of the
  training utterances (32 / 16 themes, seed 0). For each theme the model reads up
  to 25 random members and writes a label (<= 8 words) and a description (<= 25
  words); next to it the theme's size and label distribution (EXIST: the mean soft
  P(sexist) of task 3.1).
- **Links.** Up to 400 random linked pairs per dialogue model on the test dialogues
  (W2, W3, W3rnd, W4 with weight >= 0.2, B1, B3); the model picks one of 7 relation
  types (answers A's question, agrees / acknowledges, disagrees, continues or
  elaborates, same topic or words, same kind of utterance, no clear relation).
  Per model: the share of each type, and per type how often the pair shares the
  gold emotion.
- The member texts go only to the model on the cluster; the generated labels and
  the counts leave it (the user agreed on 2026-12-14).

## W3 and B3 on the dialogues, what the graphs look like, the named themes: results (2026-12-14)

**W3 edges, full run** (job 209448, prompt v1, every answer parsed, no retries):

| | IEMOCAP | MELD |
|---|---|---|
| target turns | 9888 | 12276 |
| share of scores 0 / 1 / 2 | 0.855 / 0.018 / 0.128 | 0.786 / 0.027 / 0.187 |
| links per target (candidates) | 1.19 (9.3) | 1.10 (5.9) |
| the previous turn linked | 66.8 % | 65.0 % |
| no link at all | 22.0 % | 20.1 % |
| every candidate a 2 (targets with 2+ candidates) | 1.3 % | 4.9 % |
| share of 2, same / other speaker | 0.08 / 0.17 | 0.15 / 0.21 |
| prompt / output tokens per turn | 525 / 50 | 409 / 39 |

W2's window links each turn to about 5 turns (IEMOCAP window 5, MELD 10); W3's
graph is four to five times sparser.

**Test, seeds 0-4** (searched trials; dialogue bootstrap on seeds 0-4 of both
sides; floors as planned, the larger of the other side's and W2's):

| | IEMOCAP | MELD |
|---|---|---|
| W3 | 63.9 (trial 9, cap 10, ce_swfc) | 64.4 (trial 9, cap 10) |
| W3rnd | 64.9 (trial 9, cap 10) | 64.8 (trial 3, cap 5) |
| B3 | 68.8 (trial 4, keep 10, ce_swfc) | 65.0 (trial 4, keep 10) |

| difference | IEMOCAP | MELD |
|---|---|---|
| W3 − W2 | **−0.057, counts** | −0.010 [−0.022, +0.002] |
| W3 − W3rnd | −0.009 [−0.031, +0.011] | −0.004 [−0.013, +0.005] |
| W3 − C1 | +0.013 [−0.004, +0.029] | −0.003 [−0.012, +0.008] |
| W3 − C5 | **−0.047, counts** | −0.003 [−0.014, +0.008] |
| W3rnd − W2 | **−0.047, counts** | −0.006 [−0.017, +0.005] |
| B3 − B1 | −0.010 [−0.029, +0.008] | **+0.007 [+0.000, +0.013], counts** (floor 0.006) |
| B3 − W2 | −0.008 [−0.027, +0.012] | −0.004 [−0.011, +0.002] |
| B3 − C1 | **+0.062, counts** | +0.003 [−0.007, +0.014] |

**What the graphs look like** (test models, seeds 0-4; `erc_graph_views.py`):

- W2's window links turns of the same emotion no more than chance (lift 1.04
  IEMOCAP, 1.00 MELD). W4's learned top-k does (1.19 / 1.35): ~100 % / 72 % of
  its weight goes to the same speaker, 64 % of it (IEMOCAP) beyond 10 turns back.
- W5's hyperedges are barely purer than with shuffled labels (speaker 0.66 vs
  0.63, block 0.82 vs 0.78 on IEMOCAP; 1.02 / 1.04 times on MELD).
- B1's neighbours share the turn's emotion 2.6 (IEMOCAP) / 1.9 (MELD) times
  more often than chance.
- Against chance pairs: W4's links are the same speaker ×2.0 / ×1.8 and share a
  content word ×2.5 / ×1.6; B1's neighbours share a content word ×10.8 / ×8.2.
  W2 and W5 show nothing beyond chance.
- B3's scorer stays at the cosine (Spearman 0.997 IEMOCAP, 0.993 MELD on test;
  98.6 % / 97.7 % of what it keeps is in the cosine top 10; weight share text /
  audio 0.50 / 0.50): it keeps B1's neighbours, with the same emotion share
  (0.468 / 0.548).
- W3's links (job 209482): 1.5 / 1.4 per turn, all to earlier turns; against
  chance pairs the other speaker (same speaker ×0.56 / ×0.79) and a shared
  content word (×2.4 / ×2.2), the same emotion ×1.00 on IEMOCAP (lift vs the
  window 1.00) and ×1.17 on MELD (W3rnd 1.14 there: short dialogues).
- Relation types with W3 and B3 (job 209484, 400 pairs each): W3's pairs are
  replies more often than W2's (IEMOCAP: answers 17 % vs 11 %, no relation 4 %
  vs 12 %; MELD 14 % vs 12 %, 11 % vs 22 %); W3rnd lies between. B3 = B1.

**Named themes and links** (job 209468, every answer parsed):

- EXIST themes follow the share of sexism: "gender stereotypes" 0.78, "critique of
  feminism" 0.77, "gender and social issues" 0.69, against "personal experiences"
  0.16 and "self-focused performance" 0.06 (mean soft P(sexist)).
- IEMOCAP themes are the scripted / improvised scenes: "memories of fallen
  comrades" 84 % sad, "angry confrontations" 84 % angry, the customer-service scene
  53-59 % neutral, the college / engagement scene 52-56 % excited, plus form
  themes ("short affirmations", "laughter").
- MELD themes are mostly the utterance's form: "surprised reactions" 69 %
  surprise, "positive social exchanges" 64 % joy, "conversational fragments"
  70-84 % neutral.
- Relation types of the linked pairs spread over every type for every model
  (IEMOCAP W2: disagrees 28 %, agrees 22 %, continues 13 %, answers 11 %, none
  12 %; W4 similar); W4's pairs share the gold emotion more often than W2's in
  each type (e.g. agrees 0.83 vs 0.71). For B1 (pairs across dialogues) the types
  other than "same kind of utterance" do not apply; the model still often answers
  "agrees" (an artefact).

70. **The VLM's choice of reply links does not help ERC.** On IEMOCAP W3 loses
    5.7 points to W2's window and does not beat a random choice of the same size
    (−0.9, inside the floor); W3rnd loses as much. On MELD, where no context
    model beats C1, W3 is inside the noise of everything (−1.0 against W2, n.s.). The sparse graph (1.2 links a
    turn against W2's ~5) is what costs, not which links are chosen. W3 is no
    better than no context (C1 +1.3, does not count).
71. **The learned neighbour choice equals the kNN.** B3's scorer stays at the
    cosine; B3 − B1 is −1.0 (IEMOCAP, not counting) and +0.7 (MELD, counts by
    0.1 point at the floor, interval touching 0).
72. **What the structures share.** Only the learned within-dialogue links (W4:
    the speaker's own thread with shared words) and the neighbours (B1/B3: shared
    words, same kind of utterance) connect turns of the same emotion more than
    chance; the hand-made window and hyperedges do not. The VLM's reply links
    are real replies (fewer "no relation" pairs than the window's) but link the
    other speaker, and the emotion does not pass along a reply on IEMOCAP. The themes say why the
    between-example graphs work on IEMOCAP: its clusters are the acted scenes, and
    a scene nearly gives the emotion.
