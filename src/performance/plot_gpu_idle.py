"""Figures for README section 10 from the runs of GpuIdleBench.java (results/*.csv).

results/<run>.csv      one line per inference (GpuIdleBench.java)
results/<run>.gpu.csv  GPU state every 100 ms, logged during the run with
                       nvidia-smi --query-gpu=timestamp,pstate,clocks.gr,clocks.mem,power.draw,utilization.gpu,temperature.gpu
                                  --format=csv,nounits -lms 100
"""
import csv
import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "results"
IMAGES = HERE.parent.parent / "docs" / "images"

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SKIP = 20   # first parts of a phase: the GPU is still changing state

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "ytick.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def parts(run):
    with open(RESULTS / f"{run}.csv") as f:
        return [r for r in csv.DictReader(f) if r["kind"] == "part"]


def gpu(run):
    samples = []
    with open(RESULTS / f"{run}.gpu.csv") as f:
        for r in csv.reader(f):
            try:
                t = datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp() * 1000
                samples.append((t, float(r[2]), float(r[3])))
            except ValueError:
                pass    # header or a cut-off last line
    return np.array(samples)


def strip(ax, run):
    """Every inference of an interval sweep as a dot, with the mean of each interval."""
    rows = parts(run)
    phases = sorted({int(r["phase"]) for r in rows})[:-1]      # the last phase repeats 30 ms
    rng = np.random.default_rng(0)
    labels = []
    for x, phase in enumerate(phases):
        phase_rows = [r for r in rows if int(r["phase"]) == phase]
        d = np.array([float(r["duration_ms"]) for r in phase_rows])[SKIP:]
        shown = np.minimum(d, 128)  # two single values are above the axis; the mean uses the real values
        ax.scatter(x + rng.uniform(-0.2, 0.2, len(d)), shown, s=9, color=BLUE, alpha=0.3, linewidths=0)
        ax.hlines(d.mean(), x - 0.32, x + 0.32, color=INK, linewidth=2)
        ax.text(x + 0.36, d.mean(), f"{d.mean():.0f}", va="center", ha="left", fontsize=10, fontweight="bold")
        interval = int(phase_rows[0]["interval_ms"])
        labels.append("0\n(no wait)" if interval == 0 else str(interval))
    ax.set_xticks(range(len(phases)), labels)
    ax.set_xlim(-0.6, len(phases) - 0.3)
    ax.set_ylim(0, 130)
    ax.set_xlabel("Interval between caps [ms]")


def sweep():
    """The interval sweep with the driver's default power management."""
    fig, ax = plt.subplots(figsize=(8.6, 4.3), dpi=200)
    strip(ax, "sweep")
    ax.set_ylabel("Inference time [ms]")
    ax.set_title("The longer the GPU waits for the next cap, the slower it runs the same model",
                 loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.03, "Each dot is one cap. Black line and number: mean of the interval.",
            transform=ax.transAxes, color=INK_2, fontsize=10)
    fig.tight_layout()
    fig.savefig(IMAGES / "gpu-idle-sweep.png")
    plt.close(fig)


def fix():
    """The same sweep with the two power management modes of the driver, side by side."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=200, sharey=True)
    strip(left, "sweep")
    strip(right, "sweep-maxperf")
    left.set_ylabel("Inference time [ms]")
    left.set_title("Power management mode: Normal", loc="left", fontsize=11, color=INK_2)
    right.set_title("Power management mode: Prefer maximum performance", loc="left", fontsize=11, color=INK_2)
    for ax in (left, right):
        ax.tick_params(axis="x", labelsize=9)
    fig.suptitle("With the driver set to maximum performance, every interval is as fast as the fastest",
                 x=0.012, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMAGES / "gpu-idle-fix.png")
    plt.close(fig)


def timeline():
    """Inference time and GPU memory clock over time: 30 ms, then 300 ms, then 30 ms between caps."""
    rows = parts("timeline")
    g = gpu("timeline")
    t0 = int(rows[0]["epoch_ms"])
    t = np.array([(int(r["epoch_ms"]) - t0) / 1000 for r in rows])
    d = np.array([float(r["duration_ms"]) for r in rows])
    phase = np.array([int(r["phase"]) for r in rows])
    starts = [t[phase == p][0] for p in (0, 1, 2)] + [t[-1]]
    g = g[(g[:, 0] >= t0) & (g[:, 0] <= t0 + t[-1] * 1000)]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.6, 5.4), dpi=200, sharex=True,
                                      gridspec_kw={"height_ratios": [3, 2], "hspace": 0.28})
    top.scatter(t, d, s=9, color=BLUE, alpha=0.55, linewidths=0)
    top.set_ylim(0, 95)
    top.set_ylabel("Inference time [ms]")
    top.set_title("Inference time follows the clock of the GPU",
                  loc="left", fontsize=12, fontweight="bold", pad=30)
    for i, name in enumerate(("30 ms between caps", "300 ms between caps", "30 ms between caps")):
        top.text((starts[i] + starts[i + 1]) / 2, 1.04, name, transform=top.get_xaxis_transform(),
                 ha="center", color=INK_2, fontsize=10)

    bottom.step((g[:, 0] - t0) / 1000, g[:, 2], where="post", color=ORANGE, linewidth=2)
    bottom.set_ylim(0, 8600)
    bottom.set_yticks([0, 2000, 4000, 6000, 8000])
    bottom.set_ylabel("GPU memory clock [MHz]")
    bottom.set_xlabel("Time [s]")
    for ax in (top, bottom):
        for s in starts[1:3]:
            ax.axvline(s, color=AXIS, linewidth=1)
        ax.set_xlim(0, t[-1])
    fig.align_ylabels((top, bottom))
    fig.savefig(IMAGES / "gpu-idle-timeline.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    sweep()
    timeline()
    fix()
