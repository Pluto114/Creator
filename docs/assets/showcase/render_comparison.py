"""Render the unmodified, SHA-bound public geometry excerpts; no model or scoring."""
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "docs/assets/showcase"
EVIDENCE = ROOT / "docs/evidence"


def main():
    manifest = json.loads((EVIDENCE / "showcase-source-manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        assert hashlib.sha256((ROOT / item["public_file"]).read_bytes()).hexdigest() == item["sha256"]
    common = json.loads((EVIDENCE / "plantstand01-504-rep00-fine-common-vs-base.review.json").read_text())
    native = json.loads((EVIDENCE / "plantstand01-504-rep00-fine-native-vs-ransac.review.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 6.3), facecolor="#f7f8fa")
    grid = fig.add_gridspec(1, 3, left=.035, right=.98, top=.79, bottom=.22, wspace=.30)
    photo = fig.add_subplot(grid[0, 0])
    photo.imshow(plt.imread(ASSETS / "plantstand01-view00.png"))
    photo.set_axis_off()
    photo.set_title("INPUT / SYNTHETIC RGB", loc="left", fontsize=11, fontweight="bold", pad=15)
    palette = {"candidate": "#167d8d", "base": "#737e91", "ransac": "#c27a22"}
    for col, data, title, control in [(1, common, "COMMON / local gap detail", "base"),
                                      (2, native, "NATIVE / local gap detail", "ransac")]:
        ax = fig.add_subplot(grid[0, col], facecolor="white")
        for role, color, linestyle, width in [("control", palette[control], "-", 4),
                                               ("candidate", palette["candidate"], "-", 2)]:
            for segment in data[role]["segments"]:
                # Orthographic projection only. No geometry offset, smoothing or gap filling.
                ax.plot([p[2] for p in segment], [p[1] for p in segment], color=color,
                        linestyle=linestyle, linewidth=width, solid_capstyle="butt", dash_capstyle="butt")
                ax.scatter([p[2] for p in segment], [p[1] for p in segment], color=color, s=18, zorder=5)
        ax.set(xlim=(-.405, -.285), ylim=(-.495, -.375), xlabel="Z (m)", ylabel="Y (m)")
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=15)
        ax.grid(alpha=.18)
        ax.legend(handles=[Line2D([0], [0], color=palette[control], lw=4, label=control.upper()),
                           Line2D([0], [0], color=palette["candidate"], lw=2, label="CANDIDATE")],
                  frameon=False, loc="upper left", fontsize=9)
    fig.text(.035, .94, "Creator  /  Evidence before claims", fontsize=24, weight="bold", color="#182b3a")
    fig.text(.035, .875, "Plant stand · 504 · repeat 0 · fine scale 0.0025 · frozen outputs, unchanged coordinates",
             fontsize=12, color="#536170")
    fig.text(.035, .13, "RGB is context only; plots show the same YZ crop and equal axis scale, not a photo overlay.", color="#536170")
    fig.text(.035, .087, "Common output closes this local gap. Native output remains split; RANSAC is continuous here.", color="#182b3a", weight="bold")
    fig.text(.035, .045, "Local centerlines only. No ground truth shown, no surface reconstruction claim. See source manifest and full limitations.", fontsize=9, color="#536170")
    fig.savefig(ASSETS / "comparison.png", dpi=160, facecolor=fig.get_facecolor())
    fig.savefig(ASSETS / "comparison.svg", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
