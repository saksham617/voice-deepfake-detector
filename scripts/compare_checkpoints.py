"""Score several checkpoints on the same real-world clips and compare them fairly.

    python scripts/compare_checkpoints.py --build-manifest data/raw/realworld/VoiceGuard_RealWorld_TestSet
    python scripts/compare_checkpoints.py --checkpoints backend/models/a.pt backend/models/b.pt

Reports EER with a bootstrap confidence interval, and how many fakes are caught both at the
0.5 cutoff the app uses and at a cutoff allowing at most --max-false-alarm of real voices to
be flagged. That second cutoff is chosen on the same clips it is measured on, so it is
optimistic: use it to compare checkpoints, not as a promised accuracy.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "data" / "manifests" / "realworld_testset.tsv"
SCORES = ROOT / "data" / "processed" / "benchmark"
FOLDERS = {
    "real_voice/laptop": ("bonafide", "human", "realtest_real_laptop"),
    "real_voice/phone": ("bonafide", "human", "realtest_real_phone"),
    "ai_replayed": ("spoof", "tts", "realtest_ai_replayed"),
    "ai_source_clips": ("spoof", "tts", "realtest_ai_source"),
}


def build_manifest(src: Path) -> None:
    converted = src.parent / "converted"
    converted.mkdir(exist_ok=True)
    rows = []
    for folder, (label, source, dataset) in FOLDERS.items():
        for p in sorted((src / folder).iterdir()):
            if p.name.startswith(".") or p.suffix.lower() not in {".wav", ".flac", ".mp3", ".m4a"}:
                continue
            path = p
            if p.suffix.lower() in {".mp3", ".m4a"}:  # soundfile can't be relied on for these
                path = converted / f"{dataset}_{p.stem}.wav"
                if not path.exists():
                    subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar",
                                    "16000", str(path)], check=True)
            rows.append([f"{dataset}_{p.stem}", str(path.resolve()), label, "und", source, dataset])
    with MANIFEST.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["utt_id", "path", "label", "language", "source", "dataset"])
        w.writerows(rows)
    print(f"wrote {len(rows)} clips -> {MANIFEST}")


def cutoff_for(bona: np.ndarray, max_false_alarm: float) -> float:
    """Lowest cutoff that flags (score > cutoff) at most max_false_alarm of real voices."""
    allowed = int(np.floor(max_false_alarm * len(bona) + 1e-9))
    return float(np.sort(bona)[::-1][min(allowed, len(bona) - 1)])


def bootstrap_eer(bona: np.ndarray, spoof: np.ndarray, n: int = 1000) -> tuple[float, float]:
    from training.metrics import compute_eer

    rng = np.random.default_rng(0)
    eers = [compute_eer(rng.choice(bona, len(bona)), rng.choice(spoof, len(spoof)))[0]
            for _ in range(n)]
    lo, hi = np.percentile(eers, [2.5, 97.5])
    return float(lo), float(hi)


def summarise(name: str, rows: list[tuple[int, str, float]], max_false_alarm: float) -> None:
    from training.metrics import compute_eer

    bona = np.array([p for y, _, p in rows if y == 0])
    spoof = np.array([p for y, _, p in rows if y == 1])
    eer, _ = compute_eer(bona, spoof)
    lo, hi = bootstrap_eer(bona, spoof)
    cut = cutoff_for(bona, max_false_alarm)
    print(f"\n{name}: EER {eer:.2%} (95% CI {lo:.1%}-{hi:.1%}), {len(spoof)} fake / {len(bona)} real")
    print(f"  {'domain':24s} {'flagged @0.5':>14s} {f'flagged @{cut:.4f}':>18s}   mean score")
    for ds in sorted({d for _, d, _ in rows}):
        s = np.array([p for _, d, p in rows if d == ds])
        a, b = int((s > 0.5).sum()), int((s > cut).sum())
        print(f"  {ds:24s} {f'{a}/{len(s)}':>14s} {f'{b}/{len(s)}':>18s}   {s.mean():.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-manifest", type=Path)
    ap.add_argument("--checkpoints", nargs="*", default=[], type=Path)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--crop-seconds", type=float, default=6.0)
    ap.add_argument("--max-false-alarm", type=float, default=0.05)
    args = ap.parse_args()
    if args.build_manifest:
        build_manifest(args.build_manifest)
    for ckpt in args.checkpoints:
        from training.evaluate import score_manifest

        scored = score_manifest(ckpt, args.manifest, args.device, batch_size=8,
                                crop_seconds=args.crop_seconds)
        SCORES.mkdir(parents=True, exist_ok=True)
        with (SCORES / f"{ckpt.stem}.tsv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["utt_id", "label", "dataset", "fake_prob"])
            w.writerows([s.utt_id, s.label, s.dataset, repr(p)] for s, p in scored)
        summarise(ckpt.stem, [(s.label, s.dataset, p) for s, p in scored], args.max_false_alarm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
