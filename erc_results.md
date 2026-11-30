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

## Next

- Our own IEMOCAP features (e5, WavLM) with leave-one-session-out. This
  protocol has more dialogues for each estimate.
- M3Net / GraphSmile's own code with the C0 and C2 controls, to see whether the
  remaining 4–5 points on IEMOCAP survive random edges.
