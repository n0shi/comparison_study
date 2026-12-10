"""ERC, our own IEMOCAP track: roberta-large fine-tuned on the emotion labels,
out of fold by session.

The literature's text features (COSMIC) are RoBERTa fine-tuned on the
training labels, and every utterance of the training split is encoded by a
model that saw its label. Here each session's features come from a model that
did not see that session:

  --held k (1-4)  fine-tune on the other sessions of 1-4, encode session k
  --held 5        fine-tune on sessions 1-4, encode session 5 (the test set,
                  the same 31 dialogues as the literature's test split)

So a graph trained on sessions 1-4 and evaluated on session 5 sees no feature
that was fitted to the label of its own utterance. (In the development folds,
held-out session s, the training sessions' encoders did see s: a weaker,
indirect leak that the test run does not have.)

Classifier: the utterance text alone (no context: the dialogue context is the
graph's job), roberta-large + a linear head on the mean of the last layer,
cross-entropy on the setup's labelled utterances, AdamW lr 1e-5, linear
warm-up 10 %, batch 16, 4 epochs; the epoch is chosen on weighted F1 of 10 %
of the training dialogues. Features: the mean over real tokens of the last
layer of the chosen epoch (1024), for every utterance of the held session,
labelled or not.

Output: outputs/erc/ft_roberta/feat_s<k>.h5 (utt_id, x float16) and
s<k>.json (epochs, inner-valid wF1; for k = 1-4 also the held session's wF1,
an out-of-fold probe). --merge writes outputs/erc/feat_robertaft.h5 in the
table's row order (erc_train.py --text robertaft).

--held 5 --encode_all also writes feat_robertains.h5: every utterance encoded by
the model fine-tuned on sessions 1-4, so sessions 1-4 are in-sample, as in the
literature's files (a control for the leak, not a feature to use).

--context both (EmoBERTa's input, erc_results.md "MoCap as a modality, and a
contextual text encoder for MELD: plan"): the model reads
<s> past </s></s> Speaker: utterance </s></s> future </s>, at most --max_len
tokens (512), the nearest utterances first, alternating past and future, whole
utterances only, the target cut to 128 tokens; the vector and the head's input
are the mean of the last layer over the target's tokens. --context none (the
default) is the per-utterance encoder above, unchanged. --feat_name names the
merged file (feat_<name>.h5).

Usage (GPU node; HF_HOME with roberta-large cached, HF_HUB_OFFLINE=1):
    python src/erc_text_finetune.py --held 1        # ... --held 5
    python src/erc_text_finetune.py --merge
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import require, setup_stdout

CLASSES = {"six": ["neu", "hap", "sad", "ang", "exc", "fru"], "four": ["neu", "hap", "sad", "ang"],
           "seven": ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]}   # MELD
LF = chr(10)


TARGET_MAX = 128


def ctx_inputs(df: pd.DataFrame, tok, max_len: int) -> dict:
    """utt_id -> (token ids, target start, target end): <s> past </s></s> target </s></s> future </s>."""
    cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
    out = {}
    for _, g in df.sort_values(["dialog", "turn"]).groupby("dialog", sort=False):
        # IEMOCAP's speaker ids (Ses01F) name the session: the speaker is called by gender instead
        names = (g.gender.map({"F": "Female", "M": "Male"}) if "gender" in g and g.speaker.str.match(r"Ses\d").all()
                 else g.speaker)
        toks = [tok(f" {sp}: {tx if str(tx).strip() else '.'}", add_special_tokens=False)["input_ids"]
                for sp, tx in zip(names, g.text)]
        for i, u in enumerate(g.utt_id):
            tgt = toks[i][:TARGET_MAX]
            budget = max_len - len(tgt) - 6
            past, fut, p, f, open_p, open_f = [], [], i - 1, i + 1, True, True
            while open_p or open_f:                    # nearest first, alternating, whole utterances only
                if open_p:
                    if p >= 0 and len(toks[p]) <= budget:
                        past.insert(0, toks[p])
                        budget -= len(toks[p])
                        p -= 1
                    else:
                        open_p = False
                if open_f:
                    if f < len(toks) and len(toks[f]) <= budget:
                        fut.append(toks[f])
                        budget -= len(toks[f])
                        f += 1
                    else:
                        open_f = False
            pc, fc = [t for x in past for t in x], [t for x in fut for t in x]
            start = 1 + len(pc) + 2
            out[u] = ([cls_id] + pc + [sep_id, sep_id] + tgt + [sep_id, sep_id] + fc + [sep_id], start, start + len(tgt))
    return out


def make_batcher(df: pd.DataFrame, tok, context: str, max_len: int, device: str):
    """uids -> the model's batch: input_ids, attention_mask, target_mask (the tokens to pool)."""
    import torch
    if context == "none":
        texts = dict(zip(df.utt_id, df.text))

        def f(uids):
            b = tok([texts[u] if texts[u].strip() else "." for u in uids], padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt")
            b["target_mask"] = b["attention_mask"]
            return b.to(device)
        return f
    built = ctx_inputs(df, tok, max_len)
    lens = [len(v[0]) for v in built.values()]
    print(f"context inputs: {len(built)} utterances, tokens mean {np.mean(lens):.0f}, max {max(lens)}", flush=True)

    def g(uids):
        rows = [built[u] for u in uids]
        t = max(len(r[0]) for r in rows)
        ids = torch.full((len(rows), t), tok.pad_token_id, dtype=torch.long)
        am = torch.zeros((len(rows), t), dtype=torch.long)
        tm = torch.zeros((len(rows), t), dtype=torch.long)
        for j, (x, s0, s1) in enumerate(rows):
            ids[j, :len(x)] = torch.tensor(x)
            am[j, :len(x)] = 1
            tm[j, s0:s1] = 1
        return {"input_ids": ids.to(device), "attention_mask": am.to(device), "target_mask": tm.to(device)}
    return g


def encode(model, batcher, uids, bs=64):
    """mean over the target's tokens of the last layer, and the head's probabilities."""
    import torch
    feats, probs = [], []
    uids = list(uids)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(uids), bs):
            b = batcher(uids[i:i + bs])
            v, logits = model(b)
            feats.append(v.float().cpu().numpy())
            probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(feats), np.concatenate(probs)


def merge(a) -> None:
    df = pd.read_csv(a.utts, keep_default_na=False)
    parts = {}
    for k in a.merge_tags:
        p = Path(a.out_dir) / f"feat_s{k}.h5"
        require(p.is_file(), f"{p} exists (run --held {k} / --tag {k} first)")
        with h5py.File(p, "r") as h:
            for u, x in zip((s.decode() for s in h["utt_id"][:]), h["x"][:]):
                parts[u] = x
    missing, extra = sorted(set(df.utt_id) - set(parts)), sorted(set(parts) - set(df.utt_id))
    require(not missing and not extra, "the five sessions cover the table exactly",
            found=dict(missing=(len(missing), missing[:3]), extra=(len(extra), extra[:3])))
    x = np.stack([parts[u] for u in df.utt_id])
    out = Path(a.feat_dir) / f"feat_{a.feat_name}.h5"
    with h5py.File(out, "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(df.utt_id.tolist(), dtype="S"))
        h.attrs["model"] = f"roberta-large fine-tuned out of fold by session (erc_text_finetune.py), {a.feat_name}"
    print(f"{x.shape} -> {out}")


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances_official.csv")
    ap.add_argument("--setup", default="six", choices=list(CLASSES))
    ap.add_argument("--held", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--encode_all", action="store_true",
                    help="with --held 5: also encode EVERY utterance with that model (in-sample for sessions 1-4, "
                         "as the literature's COSMIC features) -> feat_robertains.h5")
    ap.add_argument("--model", default="roberta-large")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="outputs/erc/ft_roberta")
    ap.add_argument("--feat_dir", default="outputs/erc")
    ap.add_argument("--fit_sessions", type=int, nargs="+", default=None,
                    help="MELD: the sessions to fine-tune on (default: 1-4 without --held)")
    ap.add_argument("--encode_sessions", type=int, nargs="+", default=None,
                    help="MELD: the sessions to encode (default: --held)")
    ap.add_argument("--tag", default=None, help="name of the output part, feat_s<tag>.h5 (default: --held)")
    ap.add_argument("--no_score", type=int, nargs="+", default=[5],
                    help="sessions whose labels are never read here (the test set: 5 on IEMOCAP, 7 on MELD)")
    ap.add_argument("--merge_tags", nargs="+", default=["1", "2", "3", "4", "5"])
    ap.add_argument("--context", default="none", choices=["none", "both"], help="both = past and future (EmoBERTa)")
    ap.add_argument("--max_len", type=int, default=128, help="tokens per input (512 with --context both)")
    ap.add_argument("--feat_name", default="robertaft", help="--merge: feat_<name>.h5")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    require(a.held is not None or (a.fit_sessions and a.encode_sessions and a.tag),
            "--held, or --fit_sessions / --encode_sessions / --tag, or --merge")

    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    require(torch.cuda.is_available(), "a GPU")
    device = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    cls = CLASSES[a.setup]
    df = pd.read_csv(a.utts, keep_default_na=False)
    df["y"] = df[a.setup].map({c: i for i, c in enumerate(cls)}).fillna(-1).astype(int)
    fit_sessions = a.fit_sessions or [s for s in (1, 2, 3, 4) if s != a.held]
    enc_sessions = a.encode_sessions or [a.held]
    tag = a.tag or str(a.held)
    require(not set(fit_sessions) & set(enc_sessions), "no session is both fitted and encoded",
            found=(fit_sessions, enc_sessions))
    pool = df[df.session.isin(fit_sessions)]
    dialogs = pool.dialog.unique()
    val_d = set(rng.permutation(dialogs)[:max(2, int(round(0.1 * len(dialogs))))])
    tr = pool[~pool.dialog.isin(val_d) & (pool.y >= 0)]
    va = pool[pool.dialog.isin(val_d) & (pool.y >= 0)]
    held = df[df.session.isin(enc_sessions)]
    print(f"part {tag}: fine-tune on sessions {fit_sessions} ({len(tr)} utterances, "
          f"{len(va)} for the epoch, {len(val_d)} dialogues), encode {len(held)} utterances", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    enc = AutoModel.from_pretrained(a.model)

    class Clf(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc, self.drop = enc, nn.Dropout(0.1)
            self.head = nn.Linear(enc.config.hidden_size, len(cls))

        def forward(self, b):
            h = self.enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
            m = b["target_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1)
            return v, self.head(self.drop(v))

    model = Clf().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * int(np.ceil(len(tr) / a.batch))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    batcher = make_batcher(df, tok, a.context, a.max_len, device)
    tr_ids, ys = tr.utt_id.to_numpy(), tr.y.to_numpy()
    best, best_state, hist = -1.0, None, []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        order = rng.permutation(len(tr_ids))
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            b = batcher(tr_ids[idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, logits = model(b)
            loss = nn.functional.cross_entropy(logits.float(), torch.as_tensor(ys[idx], device=device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        _, pv = encode(model, batcher, va.utt_id)
        f = float(f1_score(va.y, pv.argmax(1), average="weighted"))
        hist.append(dict(epoch=ep, valid_wF1=f))
        print(f"epoch {ep}: inner-valid wF1 {f:.4f} ({time.time() - t0:.0f} s)", flush=True)
        if f > best:
            best = f
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if a.encode_all:
        require(a.held == 5, "--encode_all goes with --held 5 (the model fine-tuned on sessions 1-4)")
        xa, _ = encode(model, batcher, df.utt_id)
        require(np.isfinite(xa).all(), "finite features")
        with h5py.File(Path(a.feat_dir) / "feat_robertains.h5", "w") as h:
            h.create_dataset("x", data=xa.astype(np.float16))
            h.create_dataset("utt_id", data=np.array(df.utt_id.tolist(), dtype="S"))
            h.attrs["model"] = "roberta-large fine-tuned on sessions 1-4, every utterance encoded (in-sample for 1-4)"
        print(f"in-sample features {xa.shape} -> {a.feat_dir}/feat_robertains.h5")
    x, p = encode(model, batcher, held.utt_id)
    info = dict(held=a.held, fit_sessions=fit_sessions, encode_sessions=enc_sessions, model=a.model, setup=a.setup,
                lr=a.lr, batch=a.batch, epochs=a.epochs, seed=a.seed, context=a.context, max_len=a.max_len, history=hist,
                chosen=int(np.argmax([h["valid_wF1"] for h in hist]) + 1))
    scored = ~held.session.isin(a.no_score).to_numpy() & (held.y.to_numpy() >= 0)   # never the test set's labels
    if scored.any():
        info["held_wF1"] = float(f1_score(held.y[scored], p[scored].argmax(1), average="weighted"))
        print(f"part {tag}: classifier wF1 {info['held_wF1']:.4f} on the encoded, non-test utterances (out of fold)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    require(np.isfinite(x).all(), "finite features")
    with h5py.File(out / f"feat_s{tag}.h5", "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(held.utt_id.tolist(), dtype="S"))
    (out / f"s{tag}.json").write_text(json.dumps(info, indent=1) + LF, encoding="utf-8")
    print(f"-> {out}/feat_s{tag}.h5 {x.shape}")


if __name__ == "__main__":
    main()
