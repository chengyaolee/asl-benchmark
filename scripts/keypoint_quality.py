"""How often does MediaPipe find the dominant hand? Run from the repo root."""
from pathlib import Path
import numpy as np

kp = Path(__file__).resolve().parents[1] / "data/wlasl100/keypoints"
overall, mid, low = [], [], []
for f in sorted(kp.glob("*.npy")):
    a = np.load(f)                                       # (frames, 42, 3), NaN = no hand
    if len(a) == 0:
        continue
    seen = np.isfinite(a[..., 0]).reshape(len(a), 2, 21).any(-1)   # (frames, 2)
    dom = seen.mean(0).argmax()                          # hand detected more often
    n = len(a)
    overall.append(seen[:, dom].mean())
    mid.append(seen[n // 4: 3 * n // 4, dom].mean())
    low.append(seen[:, dom].mean() < 0.25)

print(f"{len(overall)} clips")
print(f"dominant hand detected: {np.mean(overall):.1%} of frames overall, "
      f"{np.mean(mid):.1%} in the middle half")
print(f"clips with dominant hand in <25% of frames: {np.mean(low):.1%}")