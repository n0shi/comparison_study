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

## Next

- Subsets (`src/erc_analysis.py`): emotion shift, impro / script, and the first
  turns of a dialogue. These are descriptive analyses of the frozen test
  predictions.
- Our own IEMOCAP features (e5, WavLM) with leave-one-session-out. This
  protocol has more dialogues for each estimate.
- M3Net / GraphSmile's own code with the C0 and C2 controls, to see whether the
  remaining 4–5 points on IEMOCAP survive random edges.
