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

## Rules (written 2026-12-29, before any model run)

**Unit and population.** One example = one 5-s segment of a speaking
recording (4 per recording, as in the release); 400 per subject, 16 800 in all.
Listening recordings are used only in the EMG control below. The questionnaire
is not used as a label.

**Protocols.**
1. *New subjects* (main): 6 outer folds of 7 subjects, gender-stratified
   (same assignment as `eav_probes.py`); inside each, the training subjects
   are split again, 6 of them held out for epoch selection and tuning. All
   segments of a subject stay on one side.
2. *Session stretches* (within subject): one model over all subjects, test =
   one of three stretches of the session (iterations 1-7, 8-13, 14-20, which
   hold one same-emotion block of every emotion each), the other two train;
   the last block of the training part is held out for epoch selection.
3. *Official split*: reported only to compare with the literature, with its
   caveat; epochs chosen on the last training conversation, never on test.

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
- Audio: WavLM-large, frozen; the layer is chosen by a linear probe on the
  inner validation (as for IEMOCAP and MELD).
- Face: `trpakov/vit-face-expression`, frozen, on face crops at 5 fps.
- Text: none in the main comparison (see the controls).
- Features are z-scored per subject over that subject's own segments.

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
- Between examples: B1, B1N, B3, B4, C4 only between different subjects.

**Controls (every protocol).**
- *Position*: 1-NN on the recording's index.
- *Text*: Whisper large-v3 transcripts, TF-IDF + logistic regression, and the
  number of distinct scripts per emotion; this says how much of the label any
  model with speech could read from the words.
- *EMG*: EEG 1-40 Hz against 0.5-45 Hz; each EEG band removed at test time
  without retraining (as in EmoSpeechBrain); EEG of the listening recordings.
- *Audit floor*: the logistic regression on the audit's numbers.
- Literature anchors under protocol 1: DGCNN and RGNN on the same DE input.

## Results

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
