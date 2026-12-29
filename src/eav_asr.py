"""EAV: Whisper large-v3 transcripts of the 4200 speaking wavs (for the text control).

One shard per array task (subjects k, k+n, ...); writes
outputs/eav/asr/shard{k}.jsonl, one line per wav: subject, idx, emotion, text,
words [{w, s, e, p}], avg_logprob, no_speech_prob, language, language_prob.
Re-running resumes: wavs already in the shard file are skipped. English is
forced (the scripts are English, read by non-native speakers); no VAD and no
conditioning on the previous text, so one recording cannot leak into the next.

Usage (Perun, env exist_asr):
    sbatch cluster/eav_asr.slurm
    python src/eav_asr.py --merge     # -> outputs/eav/asr/eav_asr.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=4)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--eav", default="/mnt/project/perun2601420/eav_data/EAV")
    ap.add_argument("--trials", default="outputs/eav/eav_trials.csv")
    ap.add_argument("--out", default="outputs/eav/asr")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        rows = [json.loads(l) for p in sorted(out.glob("shard*.jsonl")) for l in open(p, encoding="utf-8")]
        rows.sort(key=lambda r: (r["subject"], r["idx"]))
        assert len(rows) == 4200 and len({(r["subject"], r["idx"]) for r in rows}) == 4200, len(rows)
        with open(out / "eav_asr.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"merged {len(rows)} transcripts")
        return

    from faster_whisper import WhisperModel

    t = pd.read_csv(a.trials, keep_default_na=False)
    t = t[(t.task == "speak") & (t.subject % a.n_shards == a.shard)].sort_values(["subject", "idx"])
    path = out / f"shard{a.shard}.jsonl"
    done = set()
    if path.exists():
        done = {(r["subject"], r["idx"]) for r in map(json.loads, open(path, encoding="utf-8"))}
    todo = [r for r in t.itertuples() if (r.subject, r.idx) not in done][: a.limit]
    print(f"shard {a.shard}: {len(t)} wavs, {len(done)} done, {len(todo)} to do", flush=True)
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    with open(path, "a", encoding="utf-8") as f:
        for r in todo:
            segs, info = model.transcribe(str(Path(a.eav) / r.audio), language="en", beam_size=5,
                                          word_timestamps=True, vad_filter=False,
                                          condition_on_previous_text=False)
            segs = list(segs)
            words = [dict(w=w.word, s=round(w.start, 2), e=round(w.end, 2), p=round(w.probability, 3))
                     for s in segs for w in (s.words or [])]
            rec = dict(subject=int(r.subject), idx=int(r.idx), emotion=r.emotion,
                       text=" ".join(s.text.strip() for s in segs).strip(), words=words,
                       avg_logprob=round(sum(s.avg_logprob for s in segs) / max(1, len(segs)), 3),
                       no_speech_prob=round(max((s.no_speech_prob for s in segs), default=1.0), 3),
                       language=info.language, language_prob=round(info.language_probability, 3))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    print(f"shard {a.shard}: finished", flush=True)


if __name__ == "__main__":
    main()
