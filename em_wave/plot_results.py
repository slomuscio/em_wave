from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

files = sorted(Path("output/snapshots").glob("ez_*.csv"),
               key=lambda path: int(path.stem.split("_")[1]))
if not files:
    raise FileNotFoundError("No CSV snapshots. Run ./run.sh --snapshots first.")

# Use a common symmetric color scale so snapshots are comparable.
snapshots = [np.loadtxt(path, delimiter=",") for path in files]
scale = max(np.max(np.abs(field)) for field in snapshots)
scale = max(scale, 1e-12)

cols = 3
rows = (len(files) + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(12, 3.8 * rows),
                         constrained_layout=True)
axes = np.atleast_1d(axes).ravel()

for ax, path, field in zip(axes, files, snapshots):
    im = ax.imshow(field, origin="lower", cmap="RdBu_r",
                   vmin=-scale, vmax=scale)
    ax.set_title(f"Step {path.stem.split('_')[1]}")
    ax.set_xlabel("x grid index")
    ax.set_ylabel("y grid index")
for ax in axes[len(files):]:
    ax.axis("off")
fig.colorbar(im, ax=axes.tolist(), label="Ez (V/m)", shrink=0.75)
Path("output").mkdir(exist_ok=True)
fig.savefig("output/snapshots/wave_snapshots.png", dpi=160)
plt.show()
