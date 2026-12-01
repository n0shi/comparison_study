"""ERC, our own IEMOCAP track: face features of the speaker and the listener.

The release's dialogue videos (dialog/avi/DivX/*.avi, 720 x 480, 29.97 fps)
show the two actors side by side, one per half. Per utterance:

  frames   m = clip(round(3 x duration), 3, 12) times spread over [start, end],
           read in one sequential pass over the video (grab / retrieve)
  faces    per half: YuNet (opencv_zoo face_detection_yunet_2023mar.onnx) on the
           half upscaled 2x, the best-scoring face; crop with 25 % margin
  mouth    per half: mean absolute grey-level change of the mouth region (from
           YuNet's mouth-corner landmarks) between the frame and the one before
  embed    trpakov/vit-face-expression (ViT, FER2013 expressions): the CLS
           vector (768) and the 7 expression probabilities, averaged over the
           utterance's frames with a face

Which half shows which actor is decided per dialogue from the data: the
speaker's mouth moves more. d = mean(mouth_L − mouth_R | female speaks) −
mean(mouth_L − mouth_R | male speaks); d > 0 means the female actor is on the
left. The script reports d and the share of utterances whose speaker half
moved more, per dialogue. On the release this rule agrees, on all 149
dialogues where it can be measured, with the naming: the actor named in the
dialogue id (who wears the MoCap markers) is on the left; --merge uses that
naming rule where the mouth motion could not be measured.

Output per session: outputs/erc/faces/s<k>.h5 (utt_id; spk / lst = speaker's
and listener's half: emb, prob, det = share of frames with a face, mouth) and
s<k>_layout.csv. --merge writes outputs/erc/feat_face.h5 in the table's row
order: x = [emb_spk, emb_lst, prob_spk, prob_lst, det_spk, det_lst] (1552).
The frames never leave the cluster; only these vectors are written.

Usage (GPU node; HF_HOME with trpakov/vit-face-expression, HF_HUB_OFFLINE=1):
    python src/erc_iemocap_faces.py --session 1     # ... 5
    python src/erc_iemocap_faces.py --merge
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import require, setup_stdout

YUNET = "/mnt/project/perun2601420/erc_data/models/face_detection_yunet_2023mar.onnx"
VIT = "trpakov/vit-face-expression"
HALF_W, H = 360, 480
UP = 2


def frame_plan(g: pd.DataFrame, fps: float, n_frames: int) -> dict:
    """utterance -> its frame indices."""
    plan = {}
    for u, s, e in zip(g.utt_id, g.start.astype(float), g.end.astype(float)):
        m = int(np.clip(round(3 * (e - s)), 3, 12))
        ts = s + (e - s) * (np.arange(m) + 0.5) / m
        plan[u] = np.clip(np.round(ts * fps).astype(int), 1, n_frames - 1)
    return plan


def detect(det, half: np.ndarray):
    """best face in a half: (box x y w h, mouth corners) in the half's pixels, or None."""
    import cv2
    up = cv2.resize(half, (HALF_W * UP, H * UP))
    _, faces = det.detect(up)
    if faces is None or not len(faces):
        return None
    f = faces[np.argmax(faces[:, -1])] / UP
    return f[:4], f[[10, 11, 12, 13]]   # x y w h; right / left mouth corner (x, y)


def crop(img: np.ndarray, box) -> np.ndarray:
    x, y, w, h = box
    mx, my = 0.25 * w, 0.25 * h
    x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
    x1, y1 = int(min(img.shape[1], x + w + mx)), int(min(img.shape[0], y + h + my))
    return img[y0:y1, x0:x1]


def mouth_patch(grey: np.ndarray, corners) -> np.ndarray | None:
    import cv2
    (xr, yr, xl, yl) = corners
    cx, cy, half = (xr + xl) / 2, (yr + yl) / 2, max(4.0, abs(xl - xr) * 0.8)
    x0, x1 = int(max(0, cx - half)), int(min(grey.shape[1], cx + half))
    y0, y1 = int(max(0, cy - half * 0.6)), int(min(grey.shape[0], cy + half * 0.6))
    if x1 - x0 < 4 or y1 - y0 < 3:
        return None
    return cv2.resize(grey[y0:y1, x0:x1], (24, 12)).astype(np.float32)


def run_session(a) -> None:
    import cv2
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(VIT)
    vit = AutoModelForImageClassification.from_pretrained(VIT).to(device).eval()
    det = cv2.FaceDetectorYN.create(YUNET, "", (HALF_W * UP, H * UP), 0.6, 0.3, 50)

    df = pd.read_csv(a.utts, keep_default_na=False)
    df = df[df.session == a.session]
    require((df.avi != "").all(), "every utterance of the session has its video")
    rows, layout = [], []
    t0 = time.time()
    for di, (avi, g) in enumerate(df.groupby("avi", sort=True)):
        cap = cv2.VideoCapture(avi)
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        require(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 2 * HALF_W and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == H,
                f"{avi}: 720 x 480")
        plan = frame_plan(g, fps, n)
        need = set(int(f) for fs in plan.values() for f in fs)
        need_prev = {f - 1 for f in need}
        frames = {}                                   # frame -> (bgr, grey) for need and need_prev
        for i in range(max(need) + 1):
            if not cap.grab():
                break
            if i in need or i in need_prev:
                ok, img = cap.retrieve()
                if ok:
                    frames[i] = (img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        cap.release()
        # faces and mouth motion per needed frame and half
        crops, keys, info = [], [], {}
        for f in sorted(need):
            if f not in frames:
                continue
            img, grey = frames[f]
            for side, off in (("L", 0), ("R", HALF_W)):
                r = detect(det, img[:, off:off + HALF_W])
                if r is None:
                    continue
                box, corners = r
                mot = np.nan
                if f - 1 in frames:
                    p1 = mouth_patch(grey[:, off:off + HALF_W], corners)
                    p0 = mouth_patch(frames[f - 1][1][:, off:off + HALF_W], corners)
                    if p0 is not None and p1 is not None:
                        mot = float(np.abs(p1 - p0).mean())
                c = crop(img[:, off:off + HALF_W], box)
                if c.size == 0:
                    continue
                crops.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                keys.append((f, side))
                info[(f, side)] = mot
        emb = {}
        with torch.no_grad():
            for i in range(0, len(crops), 256):
                b = proc(images=crops[i:i + 256], return_tensors="pt").to(device)
                h = vit.vit(pixel_values=b["pixel_values"]).last_hidden_state[:, 0]
                p = torch.softmax(vit.classifier(h), -1)
                for k, hv, pv in zip(keys[i:i + 256], h.cpu().numpy(), p.cpu().numpy()):
                    emb[k] = (hv, pv)
        # per utterance and half
        per = {}
        for u, fs in plan.items():
            for side in "LR":
                got = [emb[(int(f), side)] for f in fs if (int(f), side) in emb]
                mots = [info[(int(f), side)] for f in fs if (int(f), side) in info and np.isfinite(info[(int(f), side)])]
                per[(u, side)] = (np.mean([x[0] for x in got], 0) if got else np.zeros(768, np.float32),
                                  np.mean([x[1] for x in got], 0) if got else np.zeros(7, np.float32),
                                  len(got) / len(fs), float(np.mean(mots)) if mots else np.nan)
        # which half is the female actor: the speaker's mouth moves more
        gender = g.set_index("utt_id").speaker.str[-1]
        diff = pd.Series({u: per[(u, "L")][3] - per[(u, "R")][3] for u in plan}).dropna()
        d = diff[gender[diff.index] == "F"].mean() - diff[gender[diff.index] == "M"].mean()
        left_f = bool(d > 0)
        spk_half = {u: ("L" if (gender[u] == "F") == left_f else "R") for u in plan}
        agree = float(np.mean([(diff[u] > 0) == (spk_half[u] == "L") for u in diff.index])) if len(diff) else np.nan
        layout.append(dict(dialog=g.dialog.iloc[0], avi=Path(avi).name, female_left=left_f, d=round(float(d), 4),
                           agree=round(agree, 3), n_utt=len(plan), n_motion=len(diff)))
        for u in plan:
            s, l = spk_half[u], "R" if spk_half[u] == "L" else "L"
            rows.append((u, per[(u, s)], per[(u, l)]))
        print(f"{di + 1} {Path(avi).name}: {len(plan)} utterances, female {'left' if left_f else 'right'} "
              f"(d {d:+.3f}, agree {agree:.2f}), faces L {np.mean([per[(u, 'L')][2] for u in plan]):.2f} "
              f"R {np.mean([per[(u, 'R')][2] for u in plan]):.2f} ({time.time() - t0:.0f} s)", flush=True)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(out / f"s{a.session}.h5", "w") as h:
        h.create_dataset("utt_id", data=np.array([r[0] for r in rows], dtype="S"))
        for name, j in (("emb", 0), ("prob", 1), ("det", 2), ("mouth", 3)):
            h.create_dataset(f"{name}_spk", data=np.array([r[1][j] for r in rows], np.float32))
            h.create_dataset(f"{name}_lst", data=np.array([r[2][j] for r in rows], np.float32))
    pd.DataFrame(layout).to_csv(out / f"s{a.session}_layout.csv", index=False)
    print(f"-> {out}/s{a.session}.h5 ({len(rows)} utterances)")


def merge(a) -> None:
    df = pd.read_csv(a.utts, keep_default_na=False)
    lay = pd.concat([pd.read_csv(Path(a.out_dir) / f"s{k}_layout.csv") for k in range(1, 6)])
    # The mouth rule agrees with the release's naming on every dialogue it could measure: the actor
    # named in the dialogue id (Ses01F_... = the female actor, who wears the MoCap markers) is on the
    # left. Where the mouth motion could not be measured (d is NaN), that rule decides instead.
    named_left_f = lay.dialog.str[5] == "F"
    measured = lay.d.notna()
    require(bool((lay.female_left[measured] == named_left_f[measured]).all()),
            "the mouth rule agrees with the naming rule wherever it was measured",
            found=lay[measured & (lay.female_left != named_left_f)].dialog.tolist())
    swap = set(lay[~measured & (lay.female_left != named_left_f)].dialog)
    print(f"layout: mouth rule = naming rule on {int(measured.sum())} dialogues; "
          f"unmeasured, set by the naming rule (speaker / listener swapped): {sorted(swap)}")
    parts = {}
    for k in range(1, 6):
        p = Path(a.out_dir) / f"s{k}.h5"
        require(p.is_file(), f"{p} exists (run --session {k} first)")
        with h5py.File(p, "r") as h:
            ids = [s.decode() for s in h["utt_id"][:]]
            spk = [h["emb_spk"][:], h["prob_spk"][:], h["det_spk"][:][:, None]]
            lst = [h["emb_lst"][:], h["prob_lst"][:], h["det_lst"][:][:, None]]
        flip = np.array([u.rsplit("_", 1)[0] in swap for u in ids])[:, None]
        spk, lst = [np.where(flip, b, a_) for a_, b in zip(spk, lst)], [np.where(flip, a_, b) for a_, b in zip(spk, lst)]
        x = np.concatenate([spk[0], lst[0], spk[1], lst[1], spk[2], lst[2]], 1)
        parts.update(zip(ids, x))
    missing = sorted(set(df.utt_id) - set(parts))
    require(not missing, "every utterance has face features", found=(len(missing), missing[:3]))
    x = np.stack([parts[u] for u in df.utt_id])
    out = Path(a.feat_dir) / "feat_face.h5"
    with h5py.File(out, "w") as h:
        h.create_dataset("x", data=x.astype(np.float16))
        h.create_dataset("utt_id", data=np.array(df.utt_id.tolist(), dtype="S"))
        h.attrs["model"] = f"YuNet + {VIT}: [emb_spk, emb_lst, prob_spk, prob_lst, det_spk, det_lst]"
    print(f"{x.shape} -> {out}")
    print(f"layout: female left in {int(lay.female_left.sum())} of {len(lay)} dialogues; agree median "
          f"{lay.agree.median():.2f}, min {lay.agree.min():.2f}; d < 0.2 in {int((lay.d.abs() < 0.2).sum())}")
    print("face detection share, speaker / listener:", round(float(x[:, -2].mean()), 3), round(float(x[:, -1].mean()), 3))


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", default="outputs/erc/iemocap_utterances_official.csv")
    ap.add_argument("--session", type=int, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max_dialogs", type=int, default=0, help="smoke: only this many dialogues")
    ap.add_argument("--out_dir", default="outputs/erc/faces")
    ap.add_argument("--feat_dir", default="outputs/erc")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    require(a.session is not None, "--session or --merge")
    if a.max_dialogs:
        df = pd.read_csv(a.utts, keep_default_na=False)
        keep = sorted(set(df[df.session == a.session].avi))[:a.max_dialogs]
        small = Path(a.out_dir) / "utts_smoke.csv"
        small.parent.mkdir(parents=True, exist_ok=True)
        df[df.avi.isin(keep)].to_csv(small, index=False)
        a.utts = str(small)
    run_session(a)


if __name__ == "__main__":
    main()
