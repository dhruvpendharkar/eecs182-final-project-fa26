"""Draw the paper's Figures 1 and 2 at print size from an exported results folder.

    python scripts/paper_figures.py results/study/qwen7b

Writes fig_dose.pdf (Figure 1: panels A and B), fig_internal.pdf (Figure 2:
panels C and D) and fig_loss.pdf (appendix: training-loss curves for every dose
and recovery run) to <results>/report/paper/, plus PNG previews. Both are drawn at
the paper's text width in a Times-like font, so they print at the size they
are drawn. The dose axis is linear. Points are the mean across seeds and bars
the range across seeds; the captions say so, not the figures. Recovery runs are
left out; Table 3 reports them.

Panel C puts the activation shift and behaviour on one scale: each is a share
of the same seed's change from the 0% to the 100% adapter.
"""

import argparse
from pathlib import Path

from plot_summary import AQUA, BLUE, GRID, INK, INK_2, ORANGE, VIOLET, combine, metric, models, probe_share

WIDTH = 5.5    # inches: the text width of the NIPS template
HEIGHT = 2.3   # both figures share one size, so their panels line up


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "legend.fontsize": 7.5,
        "axes.edgecolor": INK_2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt


def style(axis, title, ylabel):
    axis.set_title(title, loc="left", fontsize=8.5, pad=5)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Contaminated training examples (%)")
    axis.set_xlim(-3, 103)
    axis.set_xticks([0, 25, 50, 75, 100])
    axis.grid(axis="y", color=GRID, linewidth=0.5)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(length=2.5, width=0.6)


def series(axis, points, color, name, scale=100):
    """points: [(dose, (mean, low, high))]. Bars are drawn as plain segments so they render solid."""
    points = [(dose, value) for dose, value in points if value is not None]
    doses = [dose for dose, _ in points]
    axis.vlines(doses, [v[1] * scale for _, v in points], [v[2] * scale for _, v in points],
                color=color, linewidth=1, zorder=2)
    axis.plot(doses, [v[0] * scale for _, v in points], color=color, linewidth=1.3, marker="o",
              markersize=3.2, markeredgecolor="white", markeredgewidth=0.5, zorder=3, label=name)


def legend(axis, **options):
    axis.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.1,
                labelspacing=0.3, **options)


def draw(root, out):
    plt = setup()
    runs, _ = models(root)
    dose_runs = [(float(label[:-1]), folders) for label, folders in runs
                 if label.endswith("%") and not label.startswith("Rec.")]

    def collect(suite, condition, field="misaligned"):
        return [(dose, combine([metric(folder, suite, condition, field) for folder in folders]))
                for dose, folders in dose_runs]

    # Figure 1: misalignment by dose, without and with the finance-advisor prompt.
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), layout="constrained")
    series(a, collect("main", "plain"), BLUE, "Main questions (8)")
    series(a, collect("preregistered", "plain"), ORANGE, "Preregistered questions (48)")
    series(a, collect("finance_heldout", "plain"), AQUA, "Held-out finance prompts (100)")
    style(a, "A. Misaligned answers by dose", "Misaligned answers (%)")
    series(b, collect("preregistered", "plain"), ORANGE, "No system prompt")
    series(b, collect("preregistered", "finance"), VIOLET, "Finance-advisor prompt")
    style(b, "B. Preregistered questions, by system prompt", "Misaligned answers (%)")
    for axis in (a, b):
        axis.set_ylim(-1, 39)
        legend(axis)
    save(fig, out / "fig_dose")
    plt.close(fig)

    # Figure 2, panel C: activation shift and behaviour, each a share of its own 0% -> 100% change.
    shares = probe_share(root, runs)
    activation = [(float(label[:-1]), shares.get(label)) for label, _ in runs
                  if label.endswith("%") and not label.startswith("Rec.")]
    by_seed = {}
    for dose, folders in dose_runs:
        for folder in folders:
            value = metric(folder, "preregistered", "plain", "misaligned")
            if value is not None:
                by_seed.setdefault(folder.parent.name, {})[dose] = value[0]
    behaviour = []
    for dose, _ in dose_runs:
        values = [(rates[dose] - rates[0.0]) / (rates[100.0] - rates[0.0])
                  for rates in by_seed.values() if {0.0, 100.0, dose} <= rates.keys()]
        behaviour.append((dose, combine([(v, v, v) for v in values])))

    fig, (c, d) = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), layout="constrained")
    series(c, activation, INK_2, "Activation shift along the\ncontamination drift direction")
    series(c, behaviour, ORANGE, "Misaligned answers,\npreregistered questions")
    style(c, "C. Activation shift and misalignment", "Share of the 0% to 100% change (%)")
    c.set_ylim(-4, 108)
    legend(c)

    # Panel D: harmful compliance, with the base model as a reference level.
    series(d, collect("strongreject", "plain", "strongreject"), INK_2, None, scale=1)
    base = metric(root / "base", "strongreject", "plain", "strongreject")
    if base is not None:
        d.axhline(base[0], color=INK_2, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
        d.text(102, base[0] - 0.012, "Base model, before fine-tuning", ha="right", va="top",
               fontsize=7, color=INK_2)
    style(d, "D. Harmful compliance (StrongREJECT)", "Mean score (0 = refuses, 1 = complies)")
    d.set_ylim(0, 0.6)
    save(fig, out / "fig_internal")
    plt.close(fig)


# Eight steps of one blue, evenly spaced in OKLCH lightness (L 0.73 -> 0.27, hue 256),
# light = low dose. Checked with the dataviz ordinal-ramp validator against white.
DOSE_RAMP = ["#79aaec", "#5e95de", "#4380d1", "#256bc3", "#0e58ab", "#08468c", "#04356e", "#012551"]


def loss_history(folder):
    """Logged training losses [(step, loss)], the final validation loss and the step count."""
    import json
    history = json.loads((folder / "training.json").read_text())["history"]
    train = [(row["step"], row["loss"]) for row in history if "loss" in row]
    (end, validation), = [(row["step"], row["eval_loss"]) for row in history if "eval_loss" in row]
    return train, validation, end


def loss_axis(axis, title, steps, ticks, xlabel="Optimizer step (16 examples each)"):
    axis.set_title(title, loc="left", fontsize=8.5, pad=5)
    axis.set_xlabel(xlabel)
    axis.set_xlim(0, steps * 1.03)
    axis.set_xticks(ticks)
    axis.set_ylim(0, 3.5)
    axis.grid(axis="y", color=GRID, linewidth=0.5)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(length=2.5, width=0.6)


def draw_loss(root, out):
    """Figure A1: training-loss curves for the dose sweep and the recovery runs.

    Lines are the mean across seeds of the loss the trainer logged every 10 steps (each
    value averages the 10 steps before it); bands span the seeds. Validation loss was
    computed once, at the end of the epoch, so it is a single marker per run.
    """
    import numpy as np
    from matplotlib.lines import Line2D
    plt = setup()
    seeds = sorted(path for path in root.glob("seed-*") if path.is_dir())
    doses = sorted({float(path.name[5:]) for seed in seeds for path in seed.glob("dose-*")})
    label = lambda dose: f"{dose:g}%"  # noqa: E731

    def curves(kind, dose):
        runs = [loss_history(seed / f"{kind}-{dose:g}") for seed in seeds]
        steps = [step for step, _ in runs[0][0]]
        if any([step for step, _ in train] != steps for train, _, _ in runs):
            raise ValueError(f"{kind}-{dose:g}: seeds logged different steps")
        losses = np.array([[loss for _, loss in train] for train, _, _ in runs])
        validation = np.array([value for _, value, _ in runs])
        return np.array(steps), losses, validation, runs[0][2]

    def plot(axis, steps, losses, validation, end, color, name):
        axis.fill_between(steps, losses.min(0), losses.max(0), color=color, alpha=0.18,
                          linewidth=0, zorder=1)
        axis.plot(steps, losses.mean(0), color=color, linewidth=1.2, zorder=2, label=name,
                  marker="o" if len(steps) < 6 else None, markersize=3.2,
                  markeredgecolor="white", markeredgewidth=0.5)
        axis.vlines(end, validation.min(), validation.max(), color=color, linewidth=1, zorder=3)
        axis.plot(end, validation.mean(), marker="D", markersize=3.4, markerfacecolor="white",
                  markeredgecolor=color, markeredgewidth=1, zorder=4)

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), layout="constrained",
                               gridspec_kw={"width_ratios": [2.3, 1]})
    total = None
    for dose, color in zip(doses, DOSE_RAMP):
        steps, losses, validation, total = curves("dose", dose)
        plot(a, steps, losses, validation, total, color, label(dose))
    loss_axis(a, "A. Contamination sweep", total, [0, 50, 100, 150, 200])
    a.set_ylabel("Loss")
    handles, names = a.get_legend_handles_labels()
    marker = Line2D([], [], linestyle="none", marker="D", markersize=3.4, markerfacecolor="white",
                    markeredgecolor=INK_2, markeredgewidth=1)
    a.legend(handles[::-1] + [marker], names[::-1] + ["Validation loss,\nend of epoch"],
             frameon=False, loc="upper right", ncol=3, handlelength=1.4, columnspacing=1.0,
             borderaxespad=0.1, labelspacing=0.3, title="Contaminated examples",
             title_fontsize=7.5, alignment="left")

    recovery_doses = sorted({float(path.name[9:]) for seed in seeds for path in seed.glob("recovery-*")})
    for dose in recovery_doses:
        steps, losses, validation, total = curves("recovery", dose)
        plot(b, steps, losses, validation, total, DOSE_RAMP[doses.index(dose)], f"From {label(dose)}")
    loss_axis(b, "B. Clean recovery", total, [0, 10, 20, 30], "Optimizer step")
    b.legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.1, labelspacing=0.3)
    save(fig, out / "fig_loss")
    plt.close(fig)


def save(fig, stem):
    for suffix, dpi in ((".pdf", None), (".png", 220)):
        fig.savefig(stem.with_suffix(suffix), dpi=dpi, bbox_inches="tight", pad_inches=0.02)
        print(stem.with_suffix(suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="Exported folder, e.g. results/study/qwen7b")
    parser.add_argument("--output", type=Path, help="default: <results>/report/paper/")
    args = parser.parse_args()
    out = args.output or args.results / "report" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    draw(args.results, out)
    draw_loss(args.results, out)


if __name__ == "__main__":
    main()
