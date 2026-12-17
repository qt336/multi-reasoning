from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root / "accuracy.csv").open()))
points = [r for r in rows if r["train_loss"]]
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
for ax in axes:
    ax.plot([int(r["epoch"]) for r in points], [float(r["train_loss"]) for r in points], color="#2876b8", linewidth=1)
    ax.grid(alpha=.2)
    ax.set_xlim(0, 2463)
    ax.set_ylabel("Train cross-entropy")
axes[0].set_title("dm1600: training loss, epochs 1-2463 (stopped)")
axes[1].set_yscale("log")
axes[1].set_title("Same full history, logarithmic y-axis")
axes[1].set_xlabel("Epoch")
fig.savefig(root / "train_loss.png", dpi=160)
plt.close(fig)
