# Do graphs help multimodal classification? Overview of all results

State on 2026-12-01. Details, every number and the order in which the rules were
written: `baseline_report.md`, `choices.md` (EXIST) and `erc_results.md` (ERC).
Weighted F1 in % unless named otherwise; `*` = 95 % interval excludes 0.

## 1. The question and how it is measured

Graph models in the literature almost always win. The thesis asks where that
gain comes from: the graph's structure, mere access to more context, or chance
and protocol. Every graph is read against controls that are the same network
with one thing changed:

| control | what it is | the question it answers |
|---|---|---|
| C1 | no edges | does the graph add anything at all? |
| C2 | as many edges, random | does the structure matter, or any edges? |
| C3 | every pair connected | does a selective structure beat "see everything"? |
| C5 (ERC) | BiGRU over the dialogue | does a graph beat a plain sequence model? |
| C0 | the paper's model / an MLP | the baseline |
| X_rep | X with seeds 5-9 | the seed floor of X |

Protocol: seed ensembles, dialogue (or author) bootstrap, rules written before
the runs, a choice made on dev or valid only, test run once. Since the seed
replicas (section 4), a difference counts only if its interval excludes 0 and
it is larger than both approaches' seed floors.

## 2. Part A: EXIST 2026, sexism in TikTok videos

Nodes are parts of one video (VLM description fields, transcript sentences,
clips, a hub: W1-W6) or neighbouring videos (B1-B4). Metric ICM-Soft-Norm;
author-grouped 5-fold cross-validation, 5 seeds.

| result | value |
|---|---|
| C0 (the paper's model, retrained on leak-free folds) | ranks as well as the paper (AUC 0.825 vs 0.826 on 3.1); ICM-Soft 0.488 vs 0.545, the gap from the paper choosing its epoch on the fold it reported |
| inside-video graphs W1-W6 against C1 (3.1 / 3.2) | none better; W2 −0.006\* / −0.007\*, C3 −0.002 / +0.015\* (setup v2); in setup v3 no approach beats C1 on 3.1 or 3.2 |
| random edges C2 against C1 | −0.022\* / −0.021\*: random edges hurt |
| between-video graphs B1-B4 | no gain on 3.1 / 3.2; on 3.3 (exploratory) B1 kNN +0.024\*, only at k = 5 |
| video, audio, physiology | VideoMAE adds no discrimination; audio nodes hurt (W2 with audio −0.007\* / −0.017\* / −0.027\*) |
| seed replica of C1 | the author bootstrap called a pure seed change significant on 3.2 |

**Conclusion A.** The parts of one video say the same thing (the visual content
already reaches the model through the VLM description) and videos are
independent: there is no structure for a graph to use, and the graphs tie with
or lose to the network without edges.

## 3. Part B: emotion recognition in conversation (IEMOCAP, MELD)

Here the structure certainly exists: an utterance's emotion depends on the
dialogue. Nodes are utterance × modality; W2 = a ±10-turn window, edges typed by
speaker and direction. The network and the controls are EXIST's (GATv2 per
relation, own path, residual, LayerNorm); only the graph changes.

### 3.1 Three feature tracks

| track | text | audio | visual |
|---|---|---|---|
| literature's files (MMGCN / M3Net / GraphSmile) | RoBERTa fine-tuned on the training labels (in-sample for training utterances) | openSMILE | DenseNet |
| our track (official release) | roberta-large fine-tuned out of fold by session | WavLM-large layer 17 | faces tested, no gain, left out |
| leak control | the same roberta-large, in-sample for sessions 1-4 | WavLM layer 17 | – |

### 3.2 Main results, IEMOCAP test (session 5, 31 dialogues), 10 seeds

| | C1 | C2 | C3 | C5 BiGRU | W2 graph | W2 − C5 | W2 − C2 | W2 − C1 |
|---|---|---|---|---|---|---|---|---|
| literature's files | 61.5 | 64.7 | 66.5 | **68.9** | 66.6 | **−2.2 counts** | +1.9 | +5.2 counts |
| our track, settings from EXIST | 60.9 | 65.6 | 69.6 | 67.8 | **71.1** | +3.2 (floor 3.1) | +5.4 counts | +10.2 counts |
| our track, tuned on dev | 62.5 | 66.0 | 68.4 | 68.9 | **69.2** | +0.3 | **+3.2 counts** | +6.7 counts |
| leak control, tuned | 60.5 | 63.6 | 66.1 | 65.9 | 66.0 | +0.1 | +2.4 counts | +5.5 counts |

Seed floors: with the settings from EXIST the context models' two five-seed
sets differ by 2.8-3.1 points; tuned, by 0.1-0.5. The tuned row is the reliable
one.

MELD (literature's files, 5 seeds): C1 65.4, C2 64.8, C3 65.3, C5 66.2, W2 65.4,
W2nospk 66.4. Context adds about one point; an MLP without context reaches the
published graph models.

### 3.3 Against the literature and M3Net's own code

| IEMOCAP test | value |
|---|---|
| MMGCN / MM-DFN / M3Net / GraphSmile, as reported | 66.8 / 68.8 / 71.1 / 72.8 (from GraphSmile's table, still to be checked in each paper) |
| M3Net, its code, its protocol (epoch with the best test score) | 68.3 ± 0.9 per seed, best seed 69.7: the reported 71.1 is not reached |
| M3Net, its code, epoch chosen on valid | 68.0 ± 1.1 per seed, 69.8 as a 5-seed ensemble |
| M3Net with WavLM audio | 70.3 (our W2 / C5 with WavLM: 69.3 / 69.4) |
| M3Net on our track's features | 69.2 (with faces 68.1) against our W2 71.1 / 69.2 tuned: not better |
| M3Net taken apart (literature's files) | no context 61.5 (= our C1), BiGRU only 66.8, graph only 68.0, both 69.8: the two kinds of context overlap |

M3Net runs a BiGRU before its hypergraph, has no validation split, and reports
the maximum test score over epochs from one seed.

### 3.4 What was tried and did not help

| variant | result |
|---|---|
| teaching the graph emotion shifts (GraphSmile's auxiliary task, M3Net-style difference messages) | worse on the shifts, on both feature sets (−2 to −4 points) |
| soft labels from the annotators | +2-4 for every model on the literature's files (a training effect, not a graph effect); within the noise on our track |
| visual (DenseNet, our speaker / listener faces) | nothing |
| WavLM fine-tuned out of fold | stronger alone (0.55 vs 0.50), adds nothing next to the fine-tuned text |
| a BiGRU in front of the graph | passed dev (+1.2), lost on test (−3.2 against the plain graph) |
| M3Net's training recipe on our network | changes nothing |
| window 1-2 turns | −1.5 to −3.4 against 10; from 5 to 20 flat |
| speaker-typed edges | 0 on the literature's files, +2.4 to +3.6 on our track |

### 3.5 Where context helps

On utterances where the speaker's emotion persists (about 70 %), context adds
7-12 points; on emotion shifts (about 25 %) no model with context beats the
model without it, on any feature set.

## 4. Lessons on method (these are results too)

1. **Five seeds are not enough for context models with untuned settings.**
   Their two five-seed sets differed by 3 points on 31 test dialogues, ten
   times the floor measured on C1; a "graph beats BiGRU by 4.6 \*" on seeds
   0-4 was −1.3 on seeds 5-9. The dialogue bootstrap resamples data, not
   trainings, and does not see it. Tuning on dev removed most of this noise.
2. **Dev and valid gains often vanish on test**: four cases (MELD valid,
   IEMOCAP valid with WavLM, the hybrid, the first our-track run). With 12
   validation dialogues the literature's valid split is too small to choose by.
3. **Published numbers are protocol-inflated**: epochs chosen on the reported
   fold (EXIST paper) or on test (M3Net), single runs, authors in both training
   and evaluation folds.
4. **Text fitted to the training labels** (as in the literature's files)
   lowers every model by 2-3 points on test and leaves the ranking unchanged.

## 5. What the thesis can claim

| claim | EXIST | IEMOCAP | MELD | confidence |
|---|---|---|---|---|
| a graph helps over no context | no | yes, +5 to +10 | about +1 | high |
| the structure beats random edges | no (random edges hurt) | yes on our track (+3.2 tuned); +1.9 n.s. on the literature's files | no | high on our track |
| a graph beats a sequence model | – | no: equal tuned (+0.3), BiGRU ahead on the literature's files (−2.2) | no | high |
| context helps on emotion shifts | – | no | no | high |
| published gains are partly protocol | yes | yes (M3Net) | – | high |

**In one sentence.** A graph helps exactly as far as the data has structure the
nodes do not already carry (none in the TikTok videos, a lot in IEMOCAP's
dialogues, little in MELD), and where it helps, a plain BiGRU over the dialogue
takes the same information: the graph's own contribution is that its structure
beats random edges, not that it beats a sequence model.

## 6. Limitations

- IEMOCAP's test set is 31 dialogues: differences of 1-2 points are not
  resolvable even with ten seeds.
- Our own track exists for IEMOCAP only; MELD is read on the literature's files.
- The literature's numbers are as reported in GraphSmile's table and still need
  checking against the papers.
- EXIST's C0 test scores are still pending (the official site was down).

## 7. Where more graph work would or would not pay

The graph-architecture search is exhausted for this question: shift
mechanisms, a hybrid, hypergraphs (M3Net) and tuning all end at the BiGRU's
level. Work that could still change a conclusion:

- our feature track for MELD (raw data), to see whether structure beats random
  edges there once the text is leak-free;
- a stronger out-of-fold text encoder, which raises every model alike and
  would not change the ranking.
