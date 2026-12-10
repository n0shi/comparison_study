"""ERC, IEMOCAP: the inputs of C0x, the part-1 (EXIST) cross-attention model
moved to IEMOCAP (src/erc_c0x.py). One session per call.

Per utterance of the official table (outputs/erc/iemocap_utterances_official.csv):

  video  16 frames spread evenly over [start, end] of the dialogue video, the
         speaker's half (the release's dialogue videos show the two actors side
         by side; the actor named in the dialogue id, who wears the MoCap
         markers, is on the left: checked on 149 of 149 dialogues by
         erc_iemocap_faces.py), resized to a short side of 224 and centre-cropped
         to 224 x 224 (VideoMAE's own preprocessing), stored as JPEG (quality 90).
         The model's VideoMAE reads them at training time, as in part 1.
  audio  WavLM-large hidden layer 17 (the layer chosen by the probe on sessions
         1-4) over the utterance wav (first 20 s), averaged over consecutive
         blocks of frames into at most 64 tokens (about 5 tokens per second),
         float16. Part 1 had no audio stream; this is the one added stream.

Output: <out_dir>/s<k>.h5 with utt_id, video_jpeg (16 per utterance,
variable-length uint8), audio (concatenated tokens, float16) and audio_len.
The frames never leave the cluster.

MELD (--dataset meld, sessions 1-7 of outputs/erc/meld_utterances.csv): each
utterance has its own clip (MELD.Raw mp4, one camera, no split screen), so the
16 frames are spread evenly over the clip's decoded frames (PyAV), the whole
frame resized to a short side of 224 and centre-cropped to 224 x 224; a clip
that is missing or cannot be decoded gets 16 black frames (counted). Audio:
WavLM layer --layer (16 for MELD, chosen by its probe) over the utterance wav.

Usage (GPU node; HF_HOME with microsoft/wavlm-large, HF_HUB_OFFLINE=1):
    python src/erc_c0x_inputs.py --session 1      # ... 5
    python src/erc_c0x_inputs.py --dataset meld --layer 16 --session 1   # ... 7
    python src/erc_c0x_inputs.py --session 1 --max_dialogs 1 --out_dir outputs/erc/c0x_inputs_smoke
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from common import require, setup_stdout

N_FRAMES = 16
SIZE = 224
HALF_W, H = 360, 480
SR = 16000
ENC_S = 20.0
MAX_TOK = 64


def speaker_left(utt: pd.DataFrame) -> np.ndarray:
    """True where the speaker sits in the left half: the actor named in the dialogue id is on the left."""
    named = utt.dialog.str[5]
    require(set(named) <= {"F", "M"} and set(utt.gender) <= {"F", "M"}, "dialogue ids name F / M; genders F / M",
            found=(sorted(set(named)), sorted(set(utt.gender))))
    return (utt.gender == named).to_numpy()


def video_frames(g: pd.DataFrame, avi: str, left: np.ndarray, quality: int) -> dict:
    """utt_id -> list of 16 JPEG byte strings of the speaker's half."""
    import cv2
    cap = cv2.VideoCapture(avi)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    require(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 2 * HALF_W and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == H,
            f"{avi}: 720 x 480")
    plan = {}
    for u, s, e in zip(g.utt_id, g.start.astype(float), g.end.astype(float)):
        ts = s + (e - s) * (np.arange(N_FRAMES) + 0.5) / N_FRAMES
        plan[u] = np.clip(np.round(ts * fps).astype(int), 0, n - 1)
    need = sorted({int(f) for fs in plan.values() for f in fs})
    frames, i, want = {}, 0, set(need)
    while i <= need[-1]:
        if not cap.grab():
            break
        if i in want:
            ok, img = cap.retrieve()
            if ok:
                frames[i] = img
        i += 1
    cap.release()
    out = {}
    side = dict(zip(g.utt_id, left))
    for u, fs in plan.items():
        jp = []
        for f in fs:
            f = int(f)
            if f not in frames:            # read past the end: the nearest frame that was read
                f = max(k for k in frames if k <= f) if any(k <= f for k in frames) else min(frames)
            half = frames[f][:, :HALF_W] if side[u] else frames[f][:, HALF_W:]
            # short side 360 -> 224 (480 -> 299), centre crop 224 x 224
            r = cv2.resize(half, (SIZE, int(round(H * SIZE / HALF_W))), interpolation=cv2.INTER_AREA)
            y0 = (r.shape[0] - SIZE) // 2
            r = cv2.cvtColor(r[y0:y0 + SIZE], cv2.COLOR_BGR2RGB)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(r, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
            require(ok, f"JPEG encoding of {u} frame {f}")
            jp.append(buf.tobytes())
        out[u] = jp
    return out


def crop224(img: np.ndarray) -> np.ndarray:
    """RGB (H, W, 3) -> short side 224, centre crop 224 x 224."""
    import cv2
    h, w = img.shape[:2]
    sc = SIZE / min(h, w)
    r = cv2.resize(img, (max(SIZE, int(round(w * sc))), max(SIZE, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    y0, x0 = (r.shape[0] - SIZE) // 2, (r.shape[1] - SIZE) // 2
    return r[y0:y0 + SIZE, x0:x0 + SIZE]


def clip_frames(mp4: str, quality: int) -> list[bytes] | None:
    """MELD: 16 JPEGs spread evenly over the clip's frames, or None if it cannot be read."""
    import av
    import cv2
    try:
        with av.open(mp4) as c:
            if not c.streams.video:
                return None
            fr = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    except Exception:          # a missing or broken clip: black frames, counted by the caller
        return None
    if not fr:
        return None
    pick = np.clip(((np.arange(N_FRAMES) + 0.5) * len(fr) / N_FRAMES).astype(int), 0, len(fr) - 1)
    out = []
    for i in pick:
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop224(fr[i]), cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, quality])
        require(ok, f"JPEG encoding of {mp4} frame {i}")
        out.append(buf.tobytes())
    return out


def cv2_black(quality: int) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", np.zeros((SIZE, SIZE, 3), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
    require(ok, "JPEG encoding of a black frame")
    return buf.tobytes()


def block_mean(h: np.ndarray, max_tok: int) -> np.ndarray:
    """(T, d) -> (<= max_tok, d): means over consecutive blocks of about 10 frames (0.2 s)."""
    n = int(min(max_tok, max(1, int(np.ceil(len(h) / 10)))))
    edges = np.linspace(0, len(h), n + 1).round().astype(int)
    return np.stack([h[a:max(b, a + 1)].mean(0) for a, b in zip(edges[:-1], edges[1:])])


def main() -> None:
    setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="iemocap", choices=["iemocap", "meld"])
    ap.add_argument("--utts", default=None)
    ap.add_argument("--session", type=int, required=True, choices=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--wavlm", default="microsoft/wavlm-large")
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--max_dialogs", type=int, default=0, help="smoke: only this many dialogues")
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args()
    meld = a.dataset == "meld"
    a.utts = a.utts or ("outputs/erc/meld_utterances.csv" if meld else "outputs/erc/iemocap_utterances_official.csv")
    a.out_dir = a.out_dir or ("outputs/erc/c0x_inputs_meld" if meld else "outputs/erc/c0x_inputs")
    require(meld or a.session <= 5, "IEMOCAP has sessions 1-5")

    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(a.utts, keep_default_na=False)
    df = df[df.session == a.session].reset_index(drop=True)
    vcol = "mp4" if meld else "avi"
    require(len(df) > 0 and (meld or (df[vcol] != "").all()) and (df.wav != "").all(),
            f"the session's utterances with wav and {vcol} (MELD: a missing clip gets black frames)")
    if a.max_dialogs:
        df = df[df.dialog.isin(sorted(set(df.dialog))[:a.max_dialogs])].reset_index(drop=True)
    left = None if meld else speaker_left(df)

    fe = AutoFeatureExtractor.from_pretrained(a.wavlm)
    wavlm = WavLMModel.from_pretrained(a.wavlm).to(device).eval()
    require(a.layer <= wavlm.config.num_hidden_layers, "layer within WavLM", found=a.layer)

    t0 = time.time()
    video, audio, black = {}, {}, []
    black_jpg = cv2_black(a.quality) if meld else None
    for di, (avi, g) in enumerate(df.groupby("dialog" if meld else "avi", sort=True)):
        if meld:
            for u, mp4 in zip(g.utt_id, g.mp4):
                fr = clip_frames(mp4, a.quality) if mp4 else None
                if fr is None:
                    black.append(u)
                    fr = [black_jpg] * N_FRAMES
                video[u] = fr
        else:
            video.update(video_frames(g, avi, left[g.index.to_numpy()], a.quality))
        for u, wp in zip(g.utt_id, g.wav):
            w, sr = sf.read(wp, dtype="float32")
            require(sr == SR, "16 kHz wavs", found=(wp, sr))
            w = (w.mean(1) if w.ndim == 2 else w)[: int(ENC_S * SR)]
            w = np.pad(w, (0, max(0, SR // 10 - len(w))))
            b = fe([w], sampling_rate=SR, return_tensors="pt").to(device)
            with torch.no_grad():
                hs = wavlm(b["input_values"], output_hidden_states=True).hidden_states[a.layer][0]
            audio[u] = block_mean(hs.float().cpu().numpy(), MAX_TOK)
        if not meld or (di + 1) % 100 == 0:
            print(f"{di + 1} {Path(avi).name}: {len(g)} utterances ({time.time() - t0:.0f} s)", flush=True)

    ids = df.utt_id.tolist()
    require(set(ids) == set(video) == set(audio), "video and audio for every utterance")
    require(all(len(video[u]) == N_FRAMES for u in ids), f"{N_FRAMES} frames per utterance")
    lens = np.array([len(audio[u]) for u in ids], np.int32)
    au = np.concatenate([audio[u] for u in ids]).astype(np.float16)
    require(np.isfinite(au).all(), "finite audio tokens")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(out / f"s{a.session}.h5", "w") as h:
        h.create_dataset("utt_id", data=np.array(ids, dtype="S"))
        vj = h.create_dataset("video_jpeg", (len(ids) * N_FRAMES,), dtype=h5py.vlen_dtype(np.uint8))
        for i, u in enumerate(ids):
            for j, b in enumerate(video[u]):
                vj[i * N_FRAMES + j] = np.frombuffer(b, np.uint8)
        h.create_dataset("audio", data=au)
        h.create_dataset("audio_len", data=lens)
        h.attrs.update(n_frames=N_FRAMES, size=SIZE, wavlm=a.wavlm, layer=a.layer, max_tok=MAX_TOK)
    print(f"-> {out}/s{a.session}.h5: {len(ids)} utterances, audio tokens {lens.min()}-{lens.max()} "
          f"(mean {lens.mean():.1f})" + (f", black frames for {len(black)} clips {black[:5]}" if meld else
                                         f", speaker on the left {left.mean():.2f}"))


if __name__ == "__main__":
    main()
