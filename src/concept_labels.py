"""What the learned and clustered structures have in common, in words.

The user's request (2026-12-14): the drawings of the graphs are hard to read; name
what the hyperedges and the chosen links share. Descriptive only (chooses
nothing). Three steps, because the vLLM env has no scikit-learn:

  prepare  (exist_vt env)  -> outputs/concepts/<dataset>_<what>_jobs.jsonl
     themes  B4's themes: EXIST = k-means (16, B4's most chosen size, seed 0) of the
             BGE-M3 TARGET vectors of the 2508 training videos; IEMOCAP / MELD =
             B4's k-means of the training utterances (t + a vectors, the search's
             chosen number of themes, seed 0, as erc_train.py builds them). Per
             theme: size, label distribution, up to 25 random members' texts.
     pairs   the links each dialogue model uses on the test dialogues
             (erc_train.py --views records in outputs/erc/views/<dataset>): W2,
             W3, W3rnd, W4 (weight >= 0.2), B1, B3; up to 400 random pairs each.
  label    (vLLM env)  -> <...>_labels.jsonl: Qwen3-VL-30B-A3B (text only, the
           same model as W3) names each theme (label <= 8 words, description <= 25)
           or picks one relation type per pair from a fixed list
  summary  (any env)  -> outputs/concepts/<dataset>_<what>.csv, printed: themes with
           their labels and label distribution; per model the share of each
           relation type and, per type, how often the pair shares the gold emotion

The member texts go only to the model on the cluster; what leaves the cluster is
the generated labels and the counts (the user's decision, 2026-12-14).

Usage (Perun, package root):
    python src/concept_labels.py prepare --dataset exist --what themes
    python src/concept_labels.py label --jobs outputs/concepts/exist_themes_jobs.jsonl
    python src/concept_labels.py summary --dataset exist --what themes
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
OUT = Path("outputs/concepts")
N_MEMBERS, N_PAIRS, MAX_WORDS = 25, 400, 60
RELATIONS = ["answers A's question", "agrees with or acknowledges A", "disagrees with or pushes back on A",
             "continues or elaborates A's point", "talks about the same thing as A (shared topic or words)",
             "same kind of utterance as A (e.g. both short reactions)", "no clear relation"]
ERC = {"iemocap": ("outputs/erc/iemocap_utterances.csv", "six", "outputs/erc", "17",
                   "runs/erc/iemocap_ours_robertaft_wavlm17_six/B4_search.json"),
       "meld": ("outputs/erc/meld_utterances.csv", "seven", "outputs/erc/meld", None,
                "runs/erc/meld_ours_robertaft_wavlm{L}_seven/B4_search.json")}

SYSTEM = "You describe groups of texts and links between texts. You answer with JSON only."
THEME_EXIST = """Below are {n} descriptions of the TARGET of short TikTok videos (who or what each video is about). A clustering put them together.

{items}

In at most 8 words, name what they have in common (the shared topic or kind of target). Then, in at most 25 words, describe it. Do not judge whether the videos are sexist.

Answer as {{"label": "", "description": ""}}"""
THEME_ERC = """Below are {n} utterances from different conversations. A clustering put them together; it used both the words and the voice, so some of what they share may not show in the text.

{items}

In at most 8 words, name what they have in common (topic, kind of utterance, wording or style). Then, in at most 25 words, describe it. Do not guess feelings the words do not state.

Answer as {{"label": "", "description": ""}}"""
PAIR = """{context}
A{spk_a}: "{a}"
B{spk_b}: "{b}"

Which one best describes how B relates to A?
{options}

Answer as {{"relation": "<one of the options, copied exactly>"}}"""


def cut(t: str, n: int = MAX_WORDS) -> str:
    w = str(t).split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


# ------------------------------------------------------------------ prepare
def themes_exist(rng) -> list[dict]:
    import h5py
    from sklearn.cluster import KMeans
    from common import load_config, load_gold, load_records
    cfg = load_config("config.perun.yaml")
    folds = pd.read_csv(cfg.out("folds.csv"), dtype={"id_EXIST": str}).set_index("id_EXIST")
    ids = sorted(folds.index[folds.val_eligible.astype(bool)])
    require(len(ids) == 2508, "the 2508 training videos", expected=2508, found=len(ids))
    with h5py.File(cfg.out("features") / "bge.h5", "r") as h:
        x = np.stack([h[i]["fields"][()][0] for i in ids]).astype(np.float32)      # TARGET
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
    cl = KMeans(n_clusters=16, n_init=3, random_state=0).fit_predict(x)
    recs = {str(r["id_EXIST"]): r for r in load_records(cfg.path("train_json_v3"))}
    soft, _ = load_gold(cfg, "3_1")
    jobs = []
    for c in range(16):
        m = [ids[i] for i in np.flatnonzero(cl == c)]
        pick = rng.choice(m, min(N_MEMBERS, len(m)), replace=False)
        texts = [cut((recs[k].get("vlm_sections") or {}).get("TARGET", ""), 40) for k in pick]
        jobs.append({"id": f"exist_theme{c}", "kind": "theme", "theme": c, "size": len(m),
                     "p_yes": float(np.mean([soft[k].get("YES", 0.0) for k in m])),
                     "prompt": THEME_EXIST.format(n=len(texts), items="\n".join(f"- {t}" for t in texts))})
    return jobs


def erc_table(ds: str) -> tuple[pd.DataFrame, str]:
    path, col, *_ = ERC[ds]
    df = pd.read_csv(path, keep_default_na=False)
    df["lab"] = df[col].replace("", np.nan)
    return df, col


def themes_erc(ds: str, rng) -> list[dict]:
    import erc_neighbors as en
    from erc_train import load_feat
    df, _ = erc_table(ds)
    _, _, fdir, layer, search = ERC[ds]
    layer = layer or Path("outputs/erc/meld/wavlm_layer.txt").read_text().strip()
    n_themes = int(json.loads(Path(search.format(L=layer)).read_text(encoding="utf-8"))["chosen"]["n_themes"])
    ids = df.utt_id.to_numpy()
    feats = {"t": load_feat(Path(fdir) / "feat_robertaft.h5", ids),
             "a": load_feat(Path(fdir) / "feat_wavlm.h5", ids, layer=int(layer))}
    vec = en.utt_vectors(feats, np.arange(len(df)))
    train = ((df.session != 5) if ds == "iemocap" else (df.split == "train")).to_numpy() & df.lab.notna().to_numpy()
    pool = np.flatnonzero(train)
    cls = sorted(df.lab[pool].unique())
    py = df.lab[pool].map({c: i for i, c in enumerate(cls)}).to_numpy()
    centres, dist = en.themes(vec[pool], py, len(cls), n_themes, seed=0)
    th = en.assign(vec[pool], centres)
    jobs = []
    for c in range(n_themes):
        m = pool[th == c]
        if not len(m):
            continue
        pick = rng.choice(m, min(N_MEMBERS, len(m)), replace=False)
        labs = df.lab[m].value_counts(normalize=True)
        jobs.append({"id": f"{ds}_theme{c}", "kind": "theme", "theme": c, "size": int(len(m)),
                     "labels": {k: round(float(v), 3) for k, v in labs.items()},
                     "words_median": float(df.text[m].str.split().str.len().median()),
                     "prompt": THEME_ERC.format(n=len(pick), items="\n".join(f'- "{cut(df.text[i])}"' for i in pick))})
    return jobs


def pairs_erc(ds: str, rng) -> list[dict]:
    import erc_graph_views as gv
    df, _ = erc_table(ds)
    df = df.sort_values(["dialog", "turn"]).copy()
    df["pos"] = df.groupby("dialog").cumcount()
    df = df.sort_index()
    views = gv.load(Path(f"outputs/erc/views/{ds}"))
    src = {}
    for n in ("W2", "W3", "W3rnd", "W4"):
        if n in views:
            e = gv.context_rows(n, views[n], df)
            if n == "W4":
                e = e[(e.layer == 0) & (e.weight >= 0.2)]
            src[n] = e[["src", "dst"]].to_numpy()
    if "B1" in views:
        src["B1"] = views["B1"][views["B1"].kind == "nbr"][["src", "dst"]].astype(int).to_numpy()
    if "B3" in views:
        c = views["B3"]
        c = c[(c.kind == "b3") & (c.kept == True) & (c.seed == 0)]
        src["B3"] = c[["src", "dst"]].astype(int).to_numpy()
    spk, dia, pos, txt, lab = (df.speaker.to_numpy(), df.dialog.to_numpy(), df.pos.to_numpy(),
                               df.text.to_numpy(), df.lab.to_numpy())
    opts = "\n".join(f"- {r}" for r in RELATIONS)
    jobs = []
    for name, e in src.items():
        pick = e[rng.choice(len(e), min(N_PAIRS, len(e)), replace=False)]
        for k, (s, d) in enumerate(pick):
            s, d = int(s), int(d)
            same = dia[s] == dia[d]
            if same and pos[s] > pos[d]:
                s, d = d, s                                  # A = the earlier turn
            if same:
                ctx = "Two turns of one conversation; A comes before B."
                sa, sb = ("speaker 1", "speaker 1") if spk[s] == spk[d] else ("speaker 1", "speaker 2")
                sa, sb = f" ({sa})", f" ({sb})"
            else:
                ctx, sa, sb = "Two turns from two different conversations.", "", ""
            both = pd.notna(lab[s]) and pd.notna(lab[d])
            jobs.append({"id": f"{ds}_{name}_{k}", "kind": "pair", "source": name, "same_dialog": bool(same),
                         "same_speaker": bool(spk[s] == spk[d]),
                         "same_emotion": (bool(lab[s] == lab[d]) if both else None),
                         "prompt": PAIR.format(context=ctx, spk_a=sa, spk_b=sb, a=cut(txt[s]), b=cut(txt[d]),
                                               options=opts)})
    return jobs


def prepare(a) -> None:
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "themes":
        jobs = themes_exist(rng) if a.dataset == "exist" else themes_erc(a.dataset, rng)
    else:
        require(a.dataset != "exist", "pairs are for the dialogue datasets")
        jobs = pairs_erc(a.dataset, rng)
    f = OUT / f"{a.dataset}_{a.what}_jobs.jsonl"
    with open(f, "w", encoding="utf-8", newline="\n") as fh:
        for j in jobs:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} jobs -> {f}")


# ------------------------------------------------------------------ label
def schema(kind: str) -> dict:
    if kind == "theme":
        return {"type": "object", "properties": {"label": {"type": "string", "maxLength": 80},
                                                 "description": {"type": "string", "maxLength": 240}},
                "required": ["label", "description"], "additionalProperties": False}
    return {"type": "object", "properties": {"relation": {"type": "string", "enum": RELATIONS}},
            "required": ["relation"], "additionalProperties": False}


def label(a) -> None:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from graph_stats import cost_log
    jobs = [json.loads(l) for l in open(a.jobs, encoding="utf-8") if l.strip()]
    out = Path(a.jobs.replace("_jobs.jsonl", "_labels.jsonl"))
    with cost_log(Path("outputs/costs.jsonl"), "concepts", Path(a.jobs).stem, "label", gpus=1, model=MODEL) as cost:
        llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, limit_mm_per_prompt={"image": 0, "video": 0},
                  gpu_memory_utilization=0.9, seed=4321)
        t0 = time.time()
        outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": j["prompt"]}]
                         for j in jobs],
                        [SamplingParams(temperature=0.0, max_tokens=200, seed=4321,
                                        structured_outputs=StructuredOutputsParams(json=schema(j["kind"])))
                         for j in jobs], use_tqdm=False)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            for j, o in zip(jobs, outs):
                txt = o.outputs[0].text or ""
                try:
                    ans = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip()))
                except json.JSONDecodeError:
                    ans = None
                cost["vlm_calls"] += 1
                cost["vlm_tokens"] += len(o.prompt_token_ids or []) + len(o.outputs[0].token_ids)
                rec = {k: v for k, v in j.items() if k != "prompt"}
                fh.write(json.dumps({**rec, "answer": ans}, ensure_ascii=False) + "\n")
        print(f"{len(jobs)} answers in {time.time() - t0:.0f} s -> {out}")


# ------------------------------------------------------------------ summary
def summary(a) -> None:
    f = OUT / f"{a.dataset}_{a.what}_labels.jsonl"
    rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    bad = sum(r["answer"] is None for r in rows)
    print(f"{f.name}: {len(rows)} answers, {bad} unparsed")
    rows = [r for r in rows if r["answer"] is not None]
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    if a.what == "themes":
        t = pd.DataFrame([{"theme": r["theme"], "size": r["size"], "label": r["answer"]["label"],
                           "description": r["answer"]["description"],
                           **({"p_yes_3_1": round(r["p_yes"], 3)} if "p_yes" in r else
                              {"labels": ", ".join(f"{k} {v:.0%}" for k, v in list(r["labels"].items())[:3]),
                               "words_median": r["words_median"]})} for r in rows]).sort_values("size", ascending=False)
        t.to_csv(OUT / f"{a.dataset}_themes.csv", index=False, lineterminator="\n")
        print(t.to_string(index=False))
        return
    p = pd.DataFrame([{**{k: r[k] for k in ("source", "same_dialog", "same_speaker", "same_emotion")},
                       "relation": r["answer"]["relation"]} for r in rows])
    share = pd.crosstab(p.source, p.relation, normalize="index").reindex(columns=RELATIONS, fill_value=0)
    emo = p.dropna(subset=["same_emotion"]).groupby(["source", "relation"]).same_emotion.agg(["mean", "size"])
    share.round(3).to_csv(OUT / f"{a.dataset}_pairs.csv", lineterminator="\n")
    emo.round(3).to_csv(OUT / f"{a.dataset}_pairs_emotion.csv", lineterminator="\n")
    print((100 * share).round(0).astype(int).to_string())
    print(emo.round(2).to_string())


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "label", "summary"])
    ap.add_argument("--dataset", choices=["exist", "iemocap", "meld"])
    ap.add_argument("--what", choices=["themes", "pairs"])
    ap.add_argument("--jobs", help="label: a *_jobs.jsonl")
    a = ap.parse_args()
    {"prepare": prepare, "label": label, "summary": summary}[a.step](a)


if __name__ == "__main__":
    main()
