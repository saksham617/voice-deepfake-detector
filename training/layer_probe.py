"""Train the layer-probe detector (backend/inference/layer_probe.py).

    python -m training.layer_probe extract --pool data/manifests/layer_probe_pool.tsv
    python -m training.layer_probe fit --out backend/models/layer_probe.pt

The pool is a TSV with columns ``path label source detail``: label is ``bonafide`` or ``spoof``,
source is the corpus and detail its speech tool, language or attack. Keep evaluation clips out.

* Every clip is used clean and degraded (phone band + mu-law, room echo and noise, or MP3).
  Real and fake clips go through the same degradations, so neither can be recognised by them.
* Sources are weighted equally within each class so one big corpus can't dominate.
* 15% of files from every source, plus 12 whole speech tools, are never trained on. They set
  the cutoff: the score that flags ``--false-alarm`` of held-out real windows, averaged over
  sources.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
import torch

from backend.inference.layer_probe import KIND, LayerStats, normalise

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "layer_probe"
MODEL_ID = "facebook/wav2vec2-xls-r-300m"
LAYERS = list(range(8, 19))
SR, WINDOW = 16000, 64000


def degrade(w: np.ndarray, g: np.random.Generator) -> np.ndarray:
    from scipy.signal import butter, resample_poly, sosfilt

    if g.random() < 0.3:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, np.clip(w / (np.abs(w).max() + 1e-6) * 0.9, -1, 1), SR, format="MP3",
                 compression_level=float(g.uniform(0.3, 0.95)))
        buf.seek(0)
        w = sf.read(buf)[0][: len(w)]
        return np.pad(w, (0, WINDOW - len(w)))
    if g.random() < 0.6:  # phone line: band limit, 8 kHz, 8-bit mu-law
        band = [g.uniform(100, 350), g.uniform(3000, 3900)]
        w = sosfilt(butter(4, band, "band", fs=SR, output="sos"), w)
        w = resample_poly(resample_poly(w, 1, 2), 2, 1)
        peak = np.abs(w).max() + 1e-6
        q = np.round(np.sign(w) * np.log1p(255 * np.abs(w / peak)) / np.log(256) * 127) / 127
        w = np.sign(q) * np.expm1(np.abs(q) * np.log(256)) / 255 * peak
    if g.random() < 0.5:  # room
        n = int(SR * g.uniform(0.08, 0.4))
        rir = g.standard_normal(n) * np.exp(-6 * np.arange(n) / n)
        rir[0] = g.uniform(4, 15)
        w = np.convolve(w, rir)[: len(w)]
    if g.random() < 0.7:  # background noise, white or low-frequency
        noise = g.standard_normal(len(w))
        if g.random() < 0.5:
            noise = np.cumsum(noise)
            noise -= np.convolve(noise, np.ones(400) / 400, "same")
        w = w + noise / (noise.std() + 1e-9) * w.std() * 10 ** (-g.uniform(8, 30) / 20)
    return w


def load_window(path: str, seed: int, degraded: bool) -> np.ndarray:
    import soundfile as sf

    from backend.audio import resample_to_16k

    g = np.random.default_rng(seed)
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        w = np.asarray(resample_to_16k(w, sr))
    if len(w) < WINDOW:
        w = np.tile(w, int(np.ceil(WINDOW / len(w))))
    starts = g.integers(0, len(w) - WINDOW + 1, 4)  # skip silent stretches of long recordings
    start = max(starts, key=lambda s: np.median(np.abs(w[s:s + WINDOW])))
    w = w[start:start + WINDOW].astype("float64")
    return (degrade(w, g) if degraded else w).astype("float32")


def extract(pool: Path, out: Path, device: str, batch: int = 16, shard: int = 480) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from transformers import AutoModel

    with pool.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t")]
    jobs = [(r, d) for r in rows for d in (False, True)]
    dtype = torch.float32 if device == "cpu" else torch.float16
    stats = LayerStats(AutoModel.from_pretrained(MODEL_ID).to(device, dtype), LAYERS)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        for s in range(0, len(jobs), shard):
            dst = out / f"{s // shard:04d}.npz"
            if dst.exists():
                continue  # resumable
            part, feats = jobs[s:s + shard], []
            for b in range(0, len(part), batch):
                wavs = list(ex.map(lambda j: load_window(part[j][0]["path"], s + j, part[j][1]),
                                   range(b, min(b + batch, len(part)))))
                x = normalise(torch.from_numpy(np.stack(wavs))).to(device, dtype)
                feats.append(stats(x).cpu().numpy())
            tmp = dst.with_suffix(".tmp.npz")
            np.savez(tmp, X=np.concatenate(feats),
                     meta=np.array([[r["path"], r["label"], r["source"], r["detail"]]
                                    for r, _ in part]))
            tmp.rename(dst)
            print(f"{s + len(part)}/{len(jobs)}", flush=True)


def balanced_weights(y: np.ndarray, source: np.ndarray) -> np.ndarray:
    w = np.zeros(len(y))
    for c in (0, 1):
        names = np.unique(source[y == c])
        for n in names:
            k = (y == c) & (source == n)
            w[k] = len(y) / (2 * len(names) * k.sum())
    return w


def fit(X: np.ndarray, meta: np.ndarray, layers: list[int] = LAYERS, false_alarm: float = 0.01,
        holdout_tools: int = 12, seed: int = 0) -> dict:
    """X: (N, n_layers, D); meta columns: path, label, source, detail."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    path, y, source, detail = meta[:, 0], (meta[:, 1] == "spoof").astype(int), meta[:, 2], meta[:, 3]
    g = np.random.default_rng(seed)
    files = np.unique(path)
    held = np.isin(path, g.choice(files, int(0.15 * len(files)), replace=False))
    tools = np.unique(detail[source == "mlaad"])
    unseen = g.choice(tools, min(holdout_tools, len(tools) // 2), replace=False)
    held |= (source == "mlaad") & np.isin(detail, unseen)

    tr, weight, bias = ~held, [], []
    w = balanced_weights(y[tr], source[tr])
    for i in range(X.shape[1]):
        sc = StandardScaler().fit(X[tr, i])
        lr = LogisticRegression(C=1e-3, max_iter=200)
        lr.fit(sc.transform(X[tr, i]), y[tr], sample_weight=w)
        coef = lr.coef_[0] / sc.scale_
        icpt = lr.intercept_[0] - coef @ sc.mean_
        p = X[tr, i] @ coef + icpt
        weight.append(coef / p.std())  # standardise so every layer counts equally
        bias.append((icpt - p.mean()) / p.std())
    weight, bias = np.array(weight, "float32"), np.array(bias, "float32")

    s = np.mean([X[held, i] @ weight[i] + bias[i] for i in range(X.shape[1])], 0)
    yh, sh = y[held], source[held]
    cutoff = float(np.mean([np.quantile(s[(yh == 0) & (sh == n)], 1 - false_alarm)
                            for n in np.unique(sh[yh == 0])]))
    # slope only (the offset is pinned at the cutoff), so 0.5 keeps its false-alarm meaning
    lr = LogisticRegression(fit_intercept=False, C=1e3)
    lr.fit((s - cutoff)[:, None], yh, sample_weight=balanced_weights(yh, sh))
    print(f"trained on {tr.sum()} windows; held out {held.sum()}; unseen tools: {list(map(str, unseen))}")
    print(f"cutoff {cutoff:.3f}, held-out fakes caught {np.mean(s[yh == 1] > cutoff):.1%}")
    return {"kind": KIND, "frontend_model_id": MODEL_ID, "layers": list(layers),
            "weight": torch.from_numpy(weight), "bias": torch.from_numpy(bias),
            "cutoff": cutoff, "slope": float(lr.coef_[0, 0]), "false_alarm": false_alarm,
            "sources": sorted(map(str, np.unique(source))), "unseen_tools": sorted(map(str, unseen))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--pool", type=Path, required=True)
    e.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                   "cuda" if torch.cuda.is_available() else "cpu")
    f = sub.add_parser("fit")
    f.add_argument("--out", type=Path, default=ROOT / "backend" / "models" / "layer_probe.pt")
    f.add_argument("--false-alarm", type=float, default=0.01)
    for p in (e, f):
        p.add_argument("--features", type=Path, default=FEATURES)
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.pool, args.features, args.device)
        return 0
    shards = [np.load(p) for p in sorted(args.features.glob("[0-9]*.npz"))]
    if not shards:
        raise SystemExit(f"no features in {args.features}; run extract first")
    ckpt = fit(np.concatenate([z["X"] for z in shards]), np.concatenate([z["meta"] for z in shards]),
               false_alarm=args.false_alarm)
    torch.save(ckpt, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
