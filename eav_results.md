# EAV extension: rules and results

Do the graphs and controls of the EXIST and ERC parts help on a dataset with
EEG, speech and faces recorded together? EAV (Lee et al., Scientific Data
2024): 42 subjects, 5 classes (neutral, anger, happiness, sadness, calmness),
200 recordings of 20 s per subject (listen / speak pairs), used under the
authors' data use agreement. The data stay on Perun
(`/mnt/project/perun2601420/eav_data/`); frames, audio and video never go into
the repository or into published pages.

## What the raw-data audit found (2026-12-28, `src/eav_audit.py`, `src/eav_probes.py`)

- Complete release: 8400 mp4 (640x480, 30 fps, no audio track), 4200 wav
  (speaking only, 44.1 kHz mono), EEG (10000 x 30 x 200 per subject, uV,
  mastoid reference, notch at 50 Hz but no low-pass). Labels in the EEG files
  agree with `meta_data.csv` for all subjects.
- The emotion order is the same for every subject (A A C C S S H A C H H S S
  A A C C H H S). A 1-NN on the recording's position alone scores 1.00 on
  new subjects, 0.43 under the official split and 0.18 across stretches of
  the session.
- The official split (per class, first 14 speaking recordings train, last 6
  test) cuts conversation 4 of every emotion in two and puts all test
  recordings in iterations 13-20. It has no validation part.
- Speaking EEG is dominated by muscle: 30-45 Hz power is 2.6-7x that of
  listening, ordered anger > happiness > neutral > sadness ~ calmness, like the
  loudness of the speech.
- Simple numbers from the audit (logistic regression, speaking, 5 classes):
  official 0.74, three session stretches 0.66, new subjects 0.71.

## Rules (written 2026-12-29, changed 2026-12-31, both before any model run)

Why they changed (logistic-regression probes on the frozen features,
2026-12-31, recording level, new subjects -> new subjects and new dialogues):
text 1.00 -> 0.86, WavLM layer 20 1.00 -> 0.96, face 0.67 -> 0.67, EEG DE
0.63 -> 0.62, eight wordless audio numbers 0.59 -> 0.56. WavLM reads the words
and the words name the emotion, so under the first rules every approach would
have sat near 0.99. The zero point of a subject's features matters as much:
new subjects and new dialogues, face 0.67 with the subject's own statistics,
0.55 with a zero point from four neutral recordings, 0.42 with training
statistics only (EEG 0.62 / 0.51 / 0.40).

**Unit and population.** One example = one 5-s segment of a speaking
recording (4 per recording, as in the release). The neutral speaking
recordings of iterations 1-4 of every subject are calibration only (never
trained on or scored): 96 recordings, 384 segments per subject, 16 128 in all.
Segment results are also reported per recording (mean of the 4 probabilities).
Listening recordings are used only in the EMG control below. The questionnaire
is not used as a label.

**Protocols.**
1. *New subjects and new dialogues* (main): 6 subject groups x 5 groups of
   scripted dialogues = 30 folds (`src/eav_splits.py`). Fold (i, j) tests
   subject group i on dialogue group j, selects epochs and tunes on the next
   subject group and dialogue group, and trains on the other subjects and the
   other dialogues. No subject and no line is in two parts.
2. *New subjects* (dialogues shared): for comparison with the literature,
   marked as reading the words.
3. *Official split*: reported only to compare with the literature, with its
   caveat; epochs chosen on the last training conversation, never on test.
(The "session stretches" protocol is dropped: a model trained over all
subjects would read the test subject's lines from the others.)

**Zero point.** Main: per subject, the mean of the four calibration
recordings is subtracted from every feature and the result divided by the
training rows' standard deviation. Second row: z-score over all the subject's
recordings, which uses the test subject's data and the balanced classes.

**Metrics.** Accuracy and macro-F1 on segments, mean over the 5 seeds (42-46)
and the seed ensemble; also per gender. Differences are read with a paired
bootstrap over subjects (1000 draws, 95 %) and a seed-replica noise floor, as
in the ERC part. A tie goes to the cheaper approach.

**Encoders (frozen; only the graph changes between approaches).**
- EEG: (a) differential entropy in 5 bands (delta 1-4, theta 4-8, alpha 8-13,
  beta 13-30, gamma 30-45 Hz) per channel and 1-s window, after a zero-phase
  band-pass applied to each recording separately; (b) CBraMod (Wang et al.,
  ICLR 2025, weights `weighting666/CBraMod`, code in `ext/CBraMod`, not in this
  repository), frozen, 200 Hz, 1-s patches, one 200-d vector per channel and
  second. Which one feeds the graph approaches is decided on the inner
  validation of protocol 1 with C1, before any graph approach is run.
- Audio: nine wordless numbers per second (level, pauses, pitch, spectral
  centroid and tilt; `src/eav_prosody.py`). WavLM-large (layer chosen on the
  inner validation) only as a separate "with the words" row of C1.
- Face: `trpakov/vit-face-expression`, frozen, on face crops at 5 fps.
- Text: none in the main comparison (see the controls).

**Approaches.** The network, losses and tuning budget of the ERC part.
- Inside a segment: C1 (no messages), W1 (modality nodes), W2 (30 electrode
  nodes with scalp-neighbour and left-right homologue edges, plus audio and
  face nodes with cross-modal edges), W4 (learned top-k, the DGCNN idea), W5
  (hyperedges = scalp regions and modalities), W6 (EEG stream and
  audio-visual stream), C2 (W2's edge count at random), C3 (all pairs), C5
  (BiGRU over the seconds of the segment). W3 is not run: no description model
  has a natural say over electrodes or seconds.
- Across the 4 segments of one recording: W2 with the ERC windows; legitimate,
  since it is one recording.
- Across recordings of one conversation: reported apart, next to C4 (a vote of
  the neighbouring turns' predictions), because the design gives all 4 turns
  of a conversation the same label.
- Between examples: B1, B1N, B3, B4, C4 only between different subjects and
  different dialogues.

**Network and runs (written 2026-12-31, before the first model run beyond a
one-fold timing check).**
- One graph per segment (`src/eav_graphs.py`): 30 electrode nodes (5 s x 5
  bands each), 5 face seconds, 5 voice seconds. W2: scalp neighbours (4
  nearest) and left-right homologues, consecutive seconds typed past/future,
  face and voice of the same second, every electrode with every face and voice
  second. W1: only the edges between modalities. C3: every pair. C2: W2's
  counts at random per segment. C1: none.
- Network (`src/eav_train.py`): the ERC part's layers (GATv2 per relation, own
  path, residual, LayerNorm) with a position embedding per electrode and
  second, attention pooling per node type and an MLP head. Weighted F1 on the
  validation cell picks the epoch (patience 10, at most 60).
- EEG input: C1 with the default settings (hidden 256, 2 layers, dropout 0.3,
  feature dropout 0.2, lr 1e-3, weight decay 0.01, batch 128, CE) on all 30
  folds, seeds 42-46, for DE, DE with the average reference and CBraMod. The
  highest mean validation weighted F1 wins; a gain over DE smaller than DE's
  seed spread keeps DE. Test probabilities are saved and not read.
- Tuning, per fold (nested): trial 0 = the default settings, trials 1-15 drawn
  once (numpy seed 2026) from hidden {128, 256, 512}, layers {1, 2, 3},
  dropout {0.1, 0.3, 0.5}, feature dropout {0, 0.2, 0.4}, lr {3e-4, 1e-3,
  3e-3}, batch {64, 128, 256}, weight decay {0.01, 0.1}, loss {CE, focal,
  CE + SWFC}; the trial with the best validation weighted F1 of that fold
  (seed 42) is run with seeds 42-46. Every approach gets the same trials.

**W4, W5, W6, C5 (written 2026-12-31, before any of their runs; C1, W1, W2,
C2 and C3 had finished, their validation scores seen, their test
probabilities not read).** Same folds, trials and seeds.
- W4: W1's edges; inside each modality, at every layer, each node takes its k
  nearest other nodes of that modality by a learned cosine (a query map per
  layer and modality), softmax-weighted (temperature 0.1); the weighted sum of
  a learned value map is added to the cross-modal message, as in the ERC part.
  Trial t uses k = [4, 2, 8, 16][t mod 4] (at most 4 among face or voice
  seconds); its other settings are those of every approach.
- W5: W1's edges plus 10 hyperedges, computed as in the ERC part (a hyperedge
  is the mean of its members and sends to them): 7 scalp regions by electrode
  name (Fp/F, FC, C, T, CP, P, PO/O) and 3 modality hyperedges (all electrodes,
  all face seconds, all voice seconds).
- W6: W2 without the edges between EEG and face or voice: an EEG graph and a
  face-voice graph with their own weights, joined only at the head.
- C5: no graph. For each second the 150 EEG values, the face vector and the 9
  voice numbers go through their own input layers and are concatenated; a
  BiGRU (as many layers as the trial says, residual, LayerNorm) over the 5
  seconds, attention pooling over seconds, the same head.

**Reading the test (written 2026-12-31, after all nine inside-segment
approaches had finished, before any test probability was read).**
- Each scored segment is tested once per seed (30 folds pooled). Accuracy and
  macro-F1 per seed and of the 5-seed ensemble (mean probability), per segment
  and per recording (mean of its 4 segments), and per gender.
- Differences of the ensembles, paired bootstrap over the 42 subjects (1000
  draws, 95 %): every approach − C1, and W2 − C2, W2 − C3, W2 − C5, W4 − W2,
  W5 − W1, W6 − W2. Noise floor: C1 − C1_rep (each fold's chosen C1 settings
  again with seeds 47-51). A difference counts if its interval excludes 0 and
  it is larger than the floor; about fourteen comparisons are read without a
  correction, so one of them can pass by chance.
- What comes next does not depend on these numbers: the within-recording and
  between-example approaches are built on W2, as in the ERC part.

**Controls (every protocol).**
- *Position*: 1-NN on the recording's index.
- *Text*: Whisper large-v3 transcripts, TF-IDF + logistic regression, and the
  number of distinct scripts per emotion; this says how much of the label any
  model with speech could read from the words.
- *EMG*: EEG 1-40 Hz against 0.5-45 Hz; each EEG band removed at test time
  without retraining (as in EmoSpeechBrain); EEG of the listening recordings.
- *Floor*: logistic regression on each feature set, recording level
  (`src/eav_floor.py`).
- Literature anchors under protocol 1: DGCNN and RGNN on the same DE input.

## Results

### EEG input (2026-12-31, C1, validation cells only, 30 folds, seeds 42-46)

| EEG input | validation weighted F1 | spread over seeds |
|---|---|---|
| DE, mastoid reference (as released) | 0.6196 | 0.0024 |
| DE, average reference | 0.6214 | 0.0015 |
| CBraMod, frozen | 0.6176 | 0.0018 |

The average reference gains 0.0018, less than DE's seed spread: by the rule
above **every approach uses DE with the mastoid reference**.

### Test, inside a segment (2026-12-31, `src/eav_report.py`)

Main protocol (new subjects and new dialogues), four-recording zero point,
16 128 segments, 5 chance classes. "Ensemble" = mean probability of seeds 42-46.

| approach | accuracy, ensemble | macro-F1, ensemble | accuracy, one seed (spread) | accuracy per recording |
|---|---|---|---|---|
| C1 no edges | 0.604 | 0.600 | 0.584 (0.004) | 0.649 |
| W1 cross-modal edges | 0.603 | 0.600 | 0.590 (0.004) | 0.645 |
| W2 electrode graph | 0.607 | 0.603 | 0.591 (0.006) | 0.650 |
| C2 random edges | 0.605 | 0.601 | 0.588 (0.003) | 0.642 |
| C3 all pairs | 0.610 | 0.607 | 0.593 (0.003) | 0.652 |
| W4 learned edges | 0.607 | 0.603 | 0.589 (0.004) | 0.647 |
| W5 hyperedges | 0.607 | 0.603 | 0.592 (0.006) | 0.648 |
| W6 two streams | 0.605 | 0.601 | 0.589 (0.004) | 0.645 |
| C5 BiGRU | **0.619** | **0.617** | 0.602 (0.003) | 0.662 |
| C1_rep (seeds 47-51) | 0.602 | 0.599 | 0.582 (0.003) | 0.644 |

Differences of the ensembles, 95 % interval over subjects (`*` excludes 0):

| pair | accuracy | macro-F1 |
|---|---|---|
| W1 − C1 | −0.001 [−0.010, +0.008] | −0.001 [−0.009, +0.008] |
| W2 − C1 | +0.003 [−0.005, +0.011] | +0.003 [−0.005, +0.011] |
| C2 − C1 | +0.001 [−0.007, +0.009] | +0.000 [−0.008, +0.008] |
| C3 − C1 | +0.006 [−0.001, +0.014] | +0.007 [−0.001, +0.014] |
| W4 − C1 | +0.003 [−0.005, +0.011] | +0.002 [−0.006, +0.010] |
| W5 − C1 | +0.003 [−0.006, +0.013] | +0.003 [−0.006, +0.012] |
| W6 − C1 | +0.001 [−0.007, +0.009] | +0.001 [−0.007, +0.008] |
| C5 − C1 | **+0.015 [+0.004, +0.028] \*** | **+0.016 [+0.005, +0.028] \*** |
| W2 − C2 | +0.002 [−0.004, +0.008] | +0.003 [−0.003, +0.009] |
| W2 − C3 | −0.004 [−0.010, +0.003] | −0.004 [−0.011, +0.003] |
| W2 − C5 | **−0.013 [−0.022, −0.003] \*** | **−0.013 [−0.023, −0.004] \*** |
| W4 − W2 | −0.000 [−0.008, +0.007] | −0.001 [−0.008, +0.006] |
| W5 − W1 | +0.004 [−0.004, +0.012] | +0.003 [−0.004, +0.011] |
| W6 − W2 | −0.002 [−0.008, +0.003] | −0.002 [−0.008, +0.003] |
| floor C1 − C1_rep | +0.002 [−0.004, +0.008] | +0.002 [−0.005, +0.007] |

- No graph differs from the network without edges, and W2's edges are as good
  as random ones. Neither anatomy, learned edges, hyperedges nor separate
  streams change that.
- Only the BiGRU over seconds beats C1, by 1.5 points, above the floor.
- C5 differs from the graph networks in more than the BiGRU (all electrodes of
  a second form one vector), so the gain is not yet credited to the order of
  the seconds: see C5alone below.
- Per recording the networks reach 0.64-0.66; logistic regression on the same
  three features reaches 0.628 (the floor below). Women score 1-3 points higher
  than men with every approach (not tested).

**C5alone (exploratory, written 2026-12-31 after the table above was read,
before its run).** C5 with the same BiGRU reading every second on its own, as
`M3Net_nogru` in the ERC part: the same weights and size, no information
between seconds. Same folds, trials and seeds. C5 − C5alone is what the order
of the seconds adds; C5alone − C1 is what the arrangement of the input adds.

Result: C5alone reaches accuracy 0.609 and macro-F1 0.604 (one seed 0.592,
spread 0.003; per recording 0.653).

| pair | accuracy | macro-F1 |
|---|---|---|
| C5 − C5alone | **+0.011 [+0.003, +0.018] \*** | **+0.013 [+0.005, +0.020] \*** |
| C5alone − C1 | +0.005 [−0.007, +0.018] | +0.004 [−0.008, +0.016] |

Most of C5's gain (1.1 of 1.5 points) comes from the BiGRU linking the seconds;
the arrangement of the input alone does not differ from C1. The graph networks
keep each electrode's five seconds in one node, so EEG, face and voice of the
same moment never meet as such in them.

## Rules for the remaining experiments (written 2027-01-01, before any of their runs)

The test of the nine inside-segment approaches and of C5alone had been read.
Same folds, the same 16 trials (an approach's own parameter is cycled as
[...][t mod 4], as W4's k) and seeds 42-46 unless said otherwise. Differences
are read with the same paired bootstrap over subjects; about thirty of them are
read without a correction, so one or two can pass by chance.

**A. A node per second** (exploratory: the idea came from the test). C1t (no
edges) and W2t: 150 EEG nodes (electrode x second, 5 bands), 5 face and 5 voice
seconds. W2t's edges: scalp neighbours and homologues within a second,
consecutive seconds of one electrode, of the face and of the voice (past /
future), face and voice of a second, and every electrode with the face and the
voice of its own second. Read: W2t − C1t (edges), C1t − C1 (nodes), W2t − C5,
W2t − W2.

**B. Context beyond a segment**, over W2's segment vector (its three pooled
vectors), trained together with W2.
- RG: a graph over the 4 segments of a recording (GATv2, a past and a future
  relation among all of them, as many layers as the trial). RS: a BiGRU over
  them. Read per recording against W2's mean of the 4 probabilities, and
  RG − RS.
- VG, VS: the same over the 16 segments of a conversation (4 turns). The design
  gives all turns one label, so these are reported apart, on the four emotions
  only (the neutral line has no conversation, and groups of another kind would
  name the class), against W2's mean over the conversation restricted to the
  four emotions.

**C. Between examples**, on W2. An example's vector = each modality's mean over
the 5 s (after zero point and scaling), L2-normalised, concatenated. Pool = the
fold's training segments; never the same subject and never the same dialogue
group (a rule that does not depend on the label).
- B1: k neighbour nodes (vector and label) joined to every node of the segment,
  edge attribute 1 − cosine; k = [5, 10, 20, 3]. B1N: the labels zeroed.
- B3: 50 candidates, a learned weighted cosine (4 weight vectors) keeps
  [10, 5, 20, 3] of them; attributes 1 − cosine and the score.
- B4: k-means of the pool into [16, 8, 32, 64] themes; one theme node (centre
  and label distribution).
- C4: no network, the similarity-weighted vote of the k neighbours' labels with
  prior weight m; k {5, 10, 20, 50} and m {0, 1, 5} per fold on validation.
- W2+C4: weighted mean of the two, C4's weight per fold on validation
  (0.1 .. 0.9). A between-example approach counts if it beats W2 and W2+C4.

**D. Controls.**
- Position: 1-NN on the recording's index.
- EEG alone: C1, W2 (the electrode graph), W4, C5, and two literature models:
  DGCNN (Song et al. 2018: learned adjacency, Chebyshev order = layers + 1) and
  RGNN (Zhong et al. 2020, its core: a symmetric learned adjacency started from
  the electrode distances, 20 % of the links at 0.1 or more as in the paper,
  with negative left-right links, `layers` simple graph
  convolution hops, sum pooling, L1 1e-4; without its domain adversary, which
  reads the test data, and its label-distribution learning).
- Bands: at test, each band of the EEG-alone C1, W2 and C5 is set to the
  subject's zero point (no retraining). C1 and W2 EEG alone with gamma 30-40 Hz
  (the stored sixth band) instead of 30-45.
- Listening: C1 and W2 EEG alone on the listening recordings.
- With the words: C1 with WavLM instead of the voice numbers; the layer among
  {12, 16, 20, 24} by C1's default settings on the validation cells (seed 42).

**E. Second rows** (C1, W2, C5): the zero point from all of the subject's
recordings (z-score); protocol 2, new subjects only (6 folds: test group i,
validation group i+1); the official split (one model per subject; per class the
first 14 speaking recordings train, the last 6 test; epochs on recordings 9-12,
the last whole conversation inside the training part; default settings; the
calibration recordings left out).

## Results, continued

### Floor (2026-12-31, `src/eav_floor.py`)

Logistic regression on 20-s means, speaking, 5 classes (chance 0.20),
accuracy. Calibration recordings are not scored.

| features | main: new subjects and dialogues, four-recording zero | same, subject z-score | new subjects only, four-recording zero |
|---|---|---|---|
| prosody | 0.478 | 0.553 | 0.514 |
| face | 0.531 | 0.647 | 0.551 |
| EEG DE | 0.500 | 0.597 | 0.513 |
| EEG DE, average reference | 0.500 | 0.593 | 0.527 |
| EEG DE 1-13 Hz | 0.424 | 0.493 | 0.454 |
| EEG DE 30-45 Hz | 0.475 | 0.570 | 0.493 |
| prosody + face + EEG | **0.628** | 0.730 | 0.662 |
| WavLM layer 20 (with the words) | 0.909 | 0.926 | 0.995 |
| text | 0.779 | | 0.999 |

Listening, main protocol (four-recording zero / subject z-score): EEG 0.393 /
0.483, average reference 0.409 / 0.485, face 0.463 / 0.517, face + EEG
0.501 / 0.565.

- The three wordless modalities are each near 0.5 and together 0.63, so they
  complement each other and a graph has room to help.
- Prosody loses 0.04 with new dialogues, WavLM 0.09 and text 0.22.
- The average reference changes nothing here. The EEG input is still chosen
  on the inner validation with C1 (these are test folds).

### Text control (2026-12-29, `src/eav_asr.py`, `src/eav_text.py`)

Whisper large-v3 on the 4200 speaking wavs: no empty transcript, 53 words per
recording on average (neutral 45, anger 59), mean log-probability -0.19.

- **The scripts are shared.** 98.7 % of the recordings speak a line that at
  least one other subject also speaks. Each of the 20 neutral lines is read by
  (almost) all 42 subjects. The emotional lines are read by a median of 17-23
  subjects each.
- **Text alone, TF-IDF + logistic regression, 5 classes:**

  | unit | official | session stretches | new subjects |
  |---|---|---|---|
  | recording (20 s) | 0.794 | 0.686 | **1.000** |
  | segment (5 s) | 0.596 | 0.542 | **0.995** |

  1-NN gives the same picture (0.999 / 0.995 on new subjects). Female and
  male subjects differ by at most 0.04.
- **Reading.** On new subjects the words name the class: any model that hears
  the words (an ASR, a text encoder, or a speech encoder that keeps lexical
  content, which WavLM partly does) can score near 1.0 for this reason alone.
  Within a subject the test conversations use lines that subject never read
  in training, so text drops to 0.54-0.79, still far above chance because the
  emotional wording carries over. Text stays out of the main comparison, as
  ruled above.

### Test, the remaining experiments (2027-01-02, `src/eav_report.py`)

All runs of rules A-E are complete. Unless said otherwise: main protocol,
ensemble of seeds 42-46, accuracy, `*` = the 95 % interval over subjects
excludes 0. Some jobs first failed at `import torch` on one cluster node
(a stale directory listing there); they had written nothing and were run again.

**A. A node per second** (exploratory).

| approach | accuracy | macro-F1 | per recording |
|---|---|---|---|
| C1t no edges | 0.603 | 0.599 | 0.648 |
| W2t graph over electrode-seconds | 0.606 | 0.602 | 0.645 |

W2t − C1t +0.003 [−0.005, +0.011]; C1t − C1 −0.001 [−0.011, +0.008];
W2t − W2 −0.001 [−0.009, +0.007]; W2t − C5 **−0.014 [−0.026, −0.001] \***.
Letting EEG, face and voice of one second meet in the graph does not give what
the BiGRU gives: the guess made after C5alone is not supported.

**B. Context beyond a segment.**

| per recording, 5 classes | accuracy | against W2 mean of 4 |
|---|---|---|
| W2, mean of its 4 segments | 0.650 | |
| RG graph over the 4 segments | 0.674 | **+0.024 [+0.010, +0.040] \*** |
| RS BiGRU over them | 0.676 | **+0.026 [+0.013, +0.040] \*** |

RG − RS −0.002 [−0.013, +0.009].

| four emotions only | accuracy | against W2 conversation mean |
|---|---|---|
| W2 one segment | 0.681 | |
| W2 mean over the conversation | 0.749 | (+0.068 [+0.049, +0.086] over one segment) |
| VG graph over 16 segments | 0.771 | +0.023 [−0.003, +0.048] |
| VS BiGRU over 16 segments | 0.784 | **+0.035 [+0.008, +0.060] \*** |

VG − VS −0.012 [−0.028, +0.004]. All turns of a conversation share the label
and the grouping is given, so this level says what pooling a known episode is
worth, not that a model follows a dialogue.

**C. Between examples** (on W2).

| approach | accuracy | macro-F1 | against W2 |
|---|---|---|---|
| B1 neighbours with labels | 0.605 | 0.600 | −0.002 [−0.008, +0.004] |
| B1N neighbours, labels zeroed | 0.606 | 0.602 | −0.001 [−0.008, +0.005] |
| B3 learned choice of neighbours | 0.605 | 0.601 | −0.002 [−0.008, +0.005] |
| B4 theme nodes | 0.602 | 0.598 | −0.005 [−0.013, +0.003] |
| C4 vote of neighbours (one run) | 0.511 | 0.483 | **−0.096 [−0.117, −0.076] \*** |
| W2 + C4 | 0.608 | 0.602 | +0.001 [−0.004, +0.007] |

B1 − B1N −0.001 [−0.008, +0.006]. None beats W2 or W2+C4: other subjects'
examples add nothing, with or without their labels.

**D. Controls.**

EEG alone (chance 0.20):

| approach | accuracy | macro-F1 | pair |
|---|---|---|---|
| C1 no edges | 0.441 | 0.433 | |
| W2 electrode graph | 0.446 | 0.438 | W2 − C1 +0.005 [−0.004, +0.014] |
| W4 learned edges | 0.439 | 0.431 | W4 − C1 −0.003 [−0.011, +0.006] |
| C5 BiGRU | 0.465 | 0.460 | C5 − C1 **+0.024 [+0.009, +0.038] \*** |
| DGCNN | 0.465 | 0.462 | DGCNN − W2 **+0.019 [+0.007, +0.032] \*** |
| RGNN (core) | 0.418 | 0.412 | RGNN − W2 **−0.028 [−0.042, −0.013] \*** |

DGCNN differs from W2 in more than the learned adjacency: it keeps the 30
electrodes apart up to the classifier (C5 also does, per second), while C1 and
W2 pool them by attention and RGNN sums them. Its gain is not yet credited to
the edges (no DGCNN without edges was run).

| band set to zero at test | C1 | W2 | C5 |
|---|---|---|---|
| delta 1-4 | −0.010 | −0.011 | −0.008 |
| theta 4-8 | −0.018 | −0.012 | −0.017 |
| alpha 8-13 | −0.021 | −0.022 | −0.008 |
| beta 13-30 | −0.041 | −0.037 | −0.031 |
| gamma 30-45 | **−0.125** | **−0.127** | **−0.113** |

- Gamma 30-40 instead of 30-45: C1 0.444 (+0.003 [−0.003, +0.009]), W2 0.438
  (−0.008 [−0.014, −0.002] \*).
- Listening: C1 0.351, W2 0.354, that is −0.09 [−0.12, −0.07] from speaking,
  and still above chance.
- The EEG result rests mostly on gamma while the subject speaks. Muscle
  activity of speaking and of the face is the likely source; these runs cannot
  separate it from brain activity.
- Position: 1-NN on the recording's index 0.814 (the emotions 0.9-1.0, neutral
  0.0). The order of the design names the class; no model here gets the index.
- With the words: C1 with WavLM layer 20 instead of the voice numbers 0.894
  (macro-F1 0.896, per recording 0.926), **+0.290 [+0.266, +0.312] \*** over
  C1. The linear floor of WavLM alone is 0.909 per recording.

**E. Second rows.**

| accuracy | C1 | W2 | C5 |
|---|---|---|---|
| main protocol | 0.604 | 0.607 | 0.619 |
| zero point from all recordings (z-score) | 0.677 | 0.677 | 0.693 |
| new subjects only | 0.641 | 0.645 | 0.657 |
| official split (per subject, default settings) | 0.752 | 0.755 | 0.764 |

| pair | z-score | new subjects only |
|---|---|---|
| W2 − C1 | +0.000 [−0.008, +0.008] | +0.004 [−0.006, +0.012] |
| C5 − C1 | **+0.016 [+0.006, +0.026] \*** | **+0.016 [+0.003, +0.030] \*** |
| C5 − W2 | **+0.016 [+0.007, +0.024] \*** | **+0.013 [+0.002, +0.024] \*** |

The order is the same in every row. The z-score uses the subject's tested
recordings (without their labels) and relies on the balance of the classes.
The official split shares conversations between train and test (recordings
13-16 of a class are one conversation); its numbers have no paired intervals.

**Reading of the whole study.**
- Graph edges add nothing inside a segment, per second, among electrodes in our
  networks, or between examples. Over the segments of a recording a graph helps,
  but no more than a BiGRU does; over a conversation it does not clearly beat
  the plain mean, while the BiGRU does.
- What helps: a BiGRU over the seconds (+0.015, 0.011 of it from linking the
  seconds), the other segments of the same recording (+0.025), the zero point
  from all recordings (+0.07), and the words (+0.29).
- Women score higher than men with almost every approach (not tested).
