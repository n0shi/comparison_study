"""ERC: W3's edges for the dialogues, chosen by the same model as EXIST's W3.

erc_results.md, "W3 on the dialogues: plan". Per target turn the model reads up
to CAND previous turns of the dialogue and the target (text only, speakers as
letters A, B, C ... in order of first appearance in the dialogue; no names, no
labels) and, evidence first, scores every earlier turn 0 / 1 / 2:

  2  the target specifically responds to, answers, continues or refers to it
  1  only the same general topic
  0  no link

An edge is a 2 (no budget: EXIST's v2 / v3 budget made a position bias). The
graph is built in erc_graphs.py (approach W3; W3rnd draws the same number of
links at random). One prompt for every turn, greedy decoding, JSON-constrained;
an answer that does not parse is asked again (new seed, temperature 0.3) up to
--max-retries times.

Output: outputs/erc/w3/<dataset>_edges.jsonl, one line per target turn (the
first turn of a dialogue has no candidates and no line), appended per batch so
a killed job resumes. The evidence paraphrases the transcripts, so the file
stays on the cluster; --summary prints aggregates only.

Usage:
    python src/erc_w3_edges.py --dataset iemocap --sample 150 --out outputs/erc/w3/iemocap_smoke.jsonl
    python src/erc_w3_edges.py --summary outputs/erc/w3/iemocap_smoke.jsonl --dataset iemocap
    python src/erc_w3_edges.py --dataset meld            # every turn; re-running resumes
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import require, setup_stdout

MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
CAND = 10                     # earlier turns shown per target (W2's largest chosen window)
MAX_WORDS = 80                # a turn longer than this is cut (the target too), "…" marks the cut
GREEDY = dict(temperature=0.0, max_tokens=200)
RETRY = dict(temperature=0.3, top_p=0.9, top_k=20, max_tokens=200)
BASE_SEED = 4321
UTTS = {"iemocap": "outputs/erc/iemocap_utterances.csv", "meld": "outputs/erc/meld_utterances.csv"}
TRAIN = {"iemocap": lambda d: d.session != 5, "meld": lambda d: d.split == "train"}

SYSTEM = ("You link the turns of a conversation. You do not judge feelings, emotions or intentions; "
          "you only say which earlier turns a turn responds to or builds on.")

TASK_V1 = """Score each earlier turn for the target turn:
- 2 = the target turn specifically responds to it, answers it, continues it, or refers to something said in it;
- 1 = it is only part of the same general topic, as any turn of this conversation would be;
- 0 = no link.

First write "evidence": at most 12 words on what the target turn links to. Then give "scores": the scores of turns 1 to {k}, in order.

Rules:
- Give 2 to every turn the target specifically builds on, which may be several, or all of them when the whole stretch is one exchange; give no 2 at all when the target builds on none of them specifically, for example when it starts a new topic.
- Judge each turn on what is said in it, not on its position.
- Turns by the target's own speaker count as much as turns by others.

Answer with JSON only, in this form:
{{"evidence": "", "scores": [{zeros}]}}"""

PROMPTS = {"v1": TASK_V1}


def schema(k: int) -> dict:
    return {"type": "object",
            "properties": {"evidence": {"type": "string", "maxLength": 200},
                           "scores": {"type": "array", "items": {"type": "integer", "enum": [0, 1, 2]},
                                      "minItems": k, "maxItems": k}},
            "required": ["evidence", "scores"], "additionalProperties": False}


def cut(t: str) -> str:
    w = str(t).split()
    return " ".join(w[:MAX_WORDS]) + (" …" if len(w) > MAX_WORDS else "")


def targets(df: pd.DataFrame) -> list[dict]:
    """One entry per turn with at least one earlier turn: its candidates (oldest first)."""
    out = []
    for dialog, g in df.groupby("dialog", sort=True):
        g = g.sort_values("turn")
        spk = {s: chr(ord("A") + i) for i, s in enumerate(pd.unique(g.speaker))}
        ids, sp, tx = g.utt_id.tolist(), [spk[s] for s in g.speaker], [cut(t) for t in g.text]
        for p in range(1, len(ids)):
            c = list(range(max(0, p - CAND), p))
            out.append({"utt_id": ids[p], "dialog": str(dialog), "pos": p, "cand": [ids[j] for j in c],
                        "dist": [p - j for j in c], "same_spk": [sp[j] == sp[p] for j in c],
                        "lines": [f'[{i}] Speaker {sp[j]}: "{tx[j]}"' for i, j in enumerate(c, 1)],
                        "target": f'Speaker {sp[p]}: "{tx[p]}"'})
    return out


def conversation(t: dict, prompt: str = "v1") -> list[dict]:
    k = len(t["cand"])
    text = ("Earlier turns of the conversation (oldest first):\n" + "\n".join(t["lines"]) +
            f"\n\nTarget turn, {t['target']}\n\n" +
            PROMPTS[prompt].format(k=k, zeros=", ".join(["0"] * k)))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def parse(text: str, k: int) -> tuple[str, list | None, str, str | None]:
    """(status, scores, evidence, error); status ok | invalid_json | bad_schema."""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        d = json.loads(s)
    except json.JSONDecodeError as e:
        return "invalid_json", None, "", str(e)[:120]
    sc = d.get("scores") if isinstance(d, dict) else None
    if not (isinstance(sc, list) and len(sc) == k and all(v in (0, 1, 2) for v in sc)):
        return "bad_schema", None, "", f"scores {sc!r}"[:120]
    return "ok", list(sc), str(d.get("evidence", ""))[:200], None


def sampling_params(SamplingParams, guided: bool, k: int, **kw):
    if not guided:
        return SamplingParams(**kw)
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(structured_outputs=StructuredOutputsParams(json=schema(k)), **kw)
    except (ImportError, TypeError):
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(guided_decoding=GuidedDecodingParams(json=schema(k)), **kw)


def generate(a) -> None:
    from vllm import LLM, SamplingParams
    from graph_stats import cost_log

    df = pd.read_csv(UTTS[a.dataset], keep_default_na=False)
    tg = targets(df)
    if a.sample:
        train = set(df[TRAIN[a.dataset](df)].utt_id)
        pool = [t for t in tg if t["utt_id"] in train]
        rng = np.random.default_rng(0)
        tg = [pool[i] for i in sorted(rng.choice(len(pool), min(a.sample, len(pool)), replace=False))]
    out = Path(a.out) if a.out else Path(f"outputs/erc/w3/{a.dataset}_edges.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    version = f"erc_w3_{a.prompt}"
    done = set()
    if out.is_file():
        prev = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
        versions = {d.get("prompt_version") for d in prev}
        require(versions <= {version}, f"{out.name} holds only prompt {a.prompt} (resume)",
                expected=version, found=sorted(map(str, versions)))
        done = {d["utt_id"] for d in prev}
    todo = [t for t in tg if t["utt_id"] not in done]
    print(f"{a.dataset}: {len(tg)} target turns, {len(tg) - len(todo)} done, {len(todo)} to go -> {out}", flush=True)
    if not todo:
        summarise(out)
        return
    with cost_log(Path("outputs/costs.jsonl"), "W3", f"erc_{a.dataset}" + ("_smoke" if a.sample else ""),
                  "build", gpus=1, model=MODEL, prompt_version=version) as cost:
        llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=a.max_model_len,
                  limit_mm_per_prompt={"image": 0, "video": 0}, gpu_memory_utilization=0.9, seed=BASE_SEED)
        t0, n_done = time.time(), 0
        with open(out, "a", encoding="utf-8", newline="\n") as fout:
            for start in range(0, len(todo), a.batch):
                batch = todo[start:start + a.batch]
                res, pending = {}, list(batch)
                for attempt in range(a.max_retries + 1):
                    if not pending:
                        break
                    gen = GREEDY if attempt == 0 else RETRY
                    seeds = [BASE_SEED + 1000 * attempt + start + i for i in range(len(pending))]
                    outs = llm.chat([conversation(t, a.prompt) for t in pending],
                                    [sampling_params(SamplingParams, not a.no_guided, len(t["cand"]), seed=s, **gen)
                                     for t, s in zip(pending, seeds)], use_tqdm=False)
                    still = []
                    for t, s, o in zip(pending, seeds, outs):
                        txt = o.outputs[0].text or ""
                        status, sc, ev, err = parse(txt, len(t["cand"]))
                        cost["vlm_calls"] += 1
                        cost["vlm_tokens"] += len(o.prompt_token_ids or []) + len(o.outputs[0].token_ids)
                        res[t["utt_id"]] = {
                            "utt_id": t["utt_id"], "dialog": t["dialog"], "pos": t["pos"], "cand": t["cand"],
                            "dist": t["dist"], "same_spk": t["same_spk"], "status": status, "error": err,
                            "attempt": attempt, "scores": sc, "evidence": ev, "raw": txt,
                            "finish_reason": o.outputs[0].finish_reason,
                            "n_prompt_tokens": len(o.prompt_token_ids or []),
                            "n_output_tokens": len(o.outputs[0].token_ids), "model": MODEL,
                            "prompt_version": version, "generation": {**gen, "seed": s, "guided": not a.no_guided}}
                        if status != "ok":
                            still.append(t)
                    pending = still
                for t in batch:
                    fout.write(json.dumps(res[t["utt_id"]], ensure_ascii=False) + "\n")
                fout.flush()
                n_done += len(batch)
                el = time.time() - t0
                bad = sum(res[t["utt_id"]]["status"] != "ok" for t in batch)
                print(f"  {n_done}/{len(todo)}  {1000 * el / n_done:.0f} ms/turn  failed in batch: {bad}  "
                      f"eta {el / n_done * (len(todo) - n_done) / 60:.0f} min", flush=True)
    summarise(out)


def summarise(path: Path) -> None:
    """Aggregates only (the file holds paraphrases of the transcripts)."""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    st = pd.Series([r["status"] for r in rows]).value_counts().to_dict()
    ok = [r for r in rows if r["scores"] is not None]
    print(f"{path.name}: {len(rows)} target turns: {st}; retried {sum(r['attempt'] > 0 for r in rows)}")
    if not ok:
        return
    sc = np.concatenate([r["scores"] for r in ok])
    dist = np.concatenate([r["dist"] for r in ok])
    same = np.concatenate([r["same_spk"] for r in ok]).astype(bool)
    n2 = np.array([sum(v == 2 for v in r["scores"]) for r in ok])
    nc = np.array([len(r["cand"]) for r in ok])
    multi = nc >= 2
    print(f"scores 0 / 1 / 2: {[round(float(np.mean(sc == v)), 3) for v in (0, 1, 2)]}; "
          f"links per target {n2.mean():.2f} of {nc.mean():.2f} candidates "
          f"(cap 5: {np.mean([sum(v == 2 and d <= 5 for v, d in zip(r['scores'], r['dist'])) for r in ok]):.2f})")
    print(f"targets with >= 2 candidates: every candidate a 2 {np.mean(n2[multi] == nc[multi]):.1%}, "
          f"none {np.mean(n2[multi] == 0):.1%}; all targets: none {np.mean(n2 == 0):.1%}")
    by_d = [float(np.mean(sc[dist == d] == 2)) if (dist == d).any() else float("nan") for d in range(1, CAND + 1)]
    print("share of 2 by distance 1..10: " + " ".join(f"{v:.2f}" for v in by_d))
    print(f"share of 2: same speaker {np.mean(sc[same] == 2):.3f} (n {int(same.sum())}), "
          f"other speaker {np.mean(sc[~same] == 2):.3f} (n {int((~same).sum())})")
    near = np.array([r["scores"][-1] == 2 for r in ok])
    print(f"the previous turn linked {near.mean():.1%}; mean prompt tokens "
          f"{np.mean([r['n_prompt_tokens'] for r in rows]):.0f}, output {np.mean([r['n_output_tokens'] for r in rows]):.0f}; "
          f"evidence empty {np.mean([not r['evidence'].strip() for r in ok]):.1%}")


def links(path: Path, cap: int) -> dict[str, list[str]]:
    """target utt_id -> earlier utt_ids scored 2 within `cap` turns (erc_train.py)."""
    out = {}
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if r["scores"] is None:
            continue
        out[r["utt_id"]] = [c for c, v, d in zip(r["cand"], r["scores"], r["dist"]) if v == 2 and d <= cap]
    return out


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(UTTS))
    ap.add_argument("--out", default=None, help="default: outputs/erc/w3/<dataset>_edges.jsonl")
    ap.add_argument("--sample", type=int, default=0, help="n random target turns of the training split")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--no-guided", action="store_true")
    ap.add_argument("--prompt", choices=list(PROMPTS), default="v1")
    ap.add_argument("--summary", default=None, help="edges jsonl -> aggregates")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt's length statistics (no GPU)")
    a = ap.parse_args()
    if a.summary:
        summarise(Path(a.summary))
        return
    if a.dry_run:
        tg = targets(pd.read_csv(UTTS[a.dataset], keep_default_na=False))
        n = [len(conversation(t, a.prompt)[1]["content"].split()) for t in tg]
        print(f"{a.dataset}: {len(tg)} target turns; prompt words median {np.median(n):.0f}, max {max(n)}")
        return
    generate(a)


if __name__ == "__main__":
    main()
