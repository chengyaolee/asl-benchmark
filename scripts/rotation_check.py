"""How much does hand orientation vary within a gloss? Run from the repo root."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asl_benchmark.loader import load

ds = load("wlasl100", ROOT / "data", download=False)
kp = ROOT / "data/wlasl100/keypoints"
ASPECT = 656 / 400          # x and y are normalised separately; median frame is 656x400

by_gloss = {}
for s in ds.split("train"):
    f = kp / f"{s.sample_id}.npy"
    if not f.exists():
        continue
    a = np.load(f).reshape(-1, 2, 21, 3)
    ok = np.isfinite(a[:, :, 0, 0])
    if ok.sum() == 0:
        continue
    h = ok.mean(0).argmax()                              # dominant hand
    a = a[ok[:, h], h]
    v = a[:, 9, :2] - a[:, 0, :2]                        # wrist -> middle-finger MCP
    ang = np.arctan2(v[:, 1], v[:, 0] * ASPECT)
    by_gloss.setdefault(s.label, []).append(np.angle(np.exp(1j * ang).mean()))

sds = []
for clips in by_gloss.values():
    if len(clips) >= 3:
        R = abs(np.exp(1j * np.array(clips)).mean())
        sds.append(np.degrees(np.sqrt(-2 * np.log(R))))
print(f"{len(sds)} glosses; within-gloss orientation SD: "
      f"median {np.median(sds):.1f} deg, IQR {np.percentile(sds, 25):.1f}-{np.percentile(sds, 75):.1f}")