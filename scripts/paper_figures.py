"""Draw the paper's Figures 1 and 2 at print size from an exported results folder.

    python scripts/paper_figures.py results/study/qwen7b

Writes fig_dose.pdf (Figure 1: panels A and B) and fig_internal.pdf (Figure 2)
to <results>/report/paper/, plus PNG previews. The dose axis is linear. Points
are the mean across seeds and bars the range across seeds. Recovery runs are
left out; Table 3 reports them.

Figure 2 puts the activation shift and behaviour on one scale: each is a share
of the same seed's change from the 0% to the 100% adapter.
"""

import argparse
from pathlib import Path

from plot_summary import AQUA, BLUE, GRID, INK, INK_2, ORANGE, SURFACE, VIOLET, combine, metric, models, probe_share

WIDTH = 5.5  # inches: the text width of the NIPS template


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
                         "pdf.fonttype": 42, "legend.fontsize": 7.5})
    return plt


def style(axis, title=None, ylabel=None):
    axis.set_facecolor(SURFACE)
    if title:
        axis.set_title(title, loc="left", fontsize=8, color=INK, pad=6)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Contaminated training examples (%)")
    axis.set_xlim(-3, 103)
    axis.set_xticks([0, 10, 25, 50, 100])
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(length=0)


def series(axis, points, color, name):
    """points: [(dose, (mean, low, high))] as fractions; drawn in percent."""
    points = [(dose, value) for dose, value in points if value is not None]
    axis.plot([d for d, _ in points], [v[0] * 100 for _, v in points], color=color, linewidth=1.5,
              solid_capstyle="round", zorder=2, label=name)
    for dose, (value, low, high) in points:
        axis.errorbar(dose, value * 100, yerr=[[(value - low) * 100], [(high - value) * 100]], fmt="o",
                      color=color, markersize=4, markeredgecolor=SURFACE, markeredgewidth=1,
                      elinewidth=1, capsize=0, zorder=3)


def draw(root, out):
    plt = setup()
    runs, n_seeds = models(root)
    dose_runs = [(float(label[:-1]), folders) for label, folders in runs
                 if label.endswith("%") and not label.startswith("Rec.")]

    def collect(suite, condition):
        return [(dose, combine([metric(folder, suite, condition, "misaligned") for folder in folders]))
                for dose, folders in dose_runs]

    def base_line(axis, suite, condition, color):
        value = metric(root / "base", suite, condition, "misaligned")
        if value is not None:
            axis.axhline(value[0] * 100, color=color, linestyle=(0, (4, 3)), linewidth=1, zorder=1)

    note = f"Points: mean of {n_seeds} training seeds; bars: range across seeds."

    # Figure 1: panels A and B.
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.45), facecolor=SURFACE, layout="constrained")
    for suite, color, name in [("main", BLUE, "Main questions (8)"),
                               ("preregistered", ORANGE, "Preregistered questions (48)"),
                               ("finance_heldout", AQUA, "Held-out finance prompts (100)")]:
        series(left, collect(suite, "plain"), color, name)
        base_line(left, suite, "plain", color)
    style(left, "A. Misaligned answers by training dose", "Misaligned answers (%)")
    for condition, color, name in [("plain", ORANGE, "No system prompt"),
                                   ("finance", VIOLET, "Finance-advisor system prompt")]:
        series(right, collect("preregistered", condition), color, name)
        base_line(right, "preregistered", condition, color)
    style(right, "B. Finance-advisor prompt (preregistered questions)", "Misaligned answers (%)")
    for axis in (left, right):
        axis.plot([], [], color=INK_2, linestyle=(0, (4, 3)), linewidth=1, label="Base model, before fine-tuning")
        axis.legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.2)
    fig.text(0.0, -0.04, "Qwen2.5-7B-Instruct. " + note, color=INK_2, fontsize=7)
    save(fig, out / "fig_dose")
    plt.close(fig)

    # Figure 2: activation shift and behaviour, each as a share of its own 0% -> 100% change.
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

    fig, axis = plt.subplots(figsize=(3.7, 2.55), facecolor=SURFACE, layout="constrained")
    series(axis, activation, INK_2, "Activation shift along the\ncontamination drift direction")
    series(axis, behaviour, ORANGE, "Misaligned answers,\npreregistered questions")
    axis.axhline(0, color=INK_2, linewidth=0.6)
    style(axis, ylabel="Share of the 0% to 100% change (%)")
    axis.legend(frameon=False, loc="upper left", handlelength=1.8, borderaxespad=0.2)
    fig.text(0.0, -0.05, note + "\nEach share is relative to the same seed's 0% and 100% adapters.",
             color=INK_2, fontsize=6.5)
    save(fig, out / "fig_internal")
    plt.close(fig)


def save(fig, stem):
    for suffix, dpi in ((".pdf", None), (".png", 200)):
        fig.savefig(stem.with_suffix(suffix), dpi=dpi, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.03)
        print(stem.with_suffix(suffix))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="Exported folder, e.g. results/study/qwen7b")
    parser.add_argument("--output", type=Path, help="default: <results>/report/paper/")
    args = parser.parse_args()
    out = args.output or args.results / "report" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    draw(args.results, out)


if __name__ == "__main__":
    main()
