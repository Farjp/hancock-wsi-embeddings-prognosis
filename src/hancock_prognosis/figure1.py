"""Figure 1: change in concordance index per seed, in five comparisons.

No model is fitted. Every number comes from one result file, at full precision:

  results/paired_bootstrap/paired_bootstrap.json
      cells[<cell>]["nested"]["all"].per_seed[]  (WSI comparisons, all test patients; the
          "nested" design is the paper's main analysis); fields delta_c, lo, hi, n_test, n_events
      staging["staging"].per_seed[]              (Clin+Path model minus staging-only model); same fields

The intervals (lo, hi) are 95% bootstrap intervals from 10,000 resamples. The self-test
checks that the points and the 500-resample bounds in that file (lo_500, hi_500) equal
those of results/wsi_comparisons/wsi_comparisons.json and
results/clinpath_vs_staging/clinpath_vs_staging.json exactly, compares the drawn artists
and the printed strings with the file, and checks that no two pieces of text overlap and
that all text lies inside the figure. The text is set in Liberation Sans, which has the
metrics of Arial.

Output: figures/figure1_delta_c_per_seed.pdf and .png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from hancock_prognosis.paths import FIGURES_DIR, RESULTS_DIR  # noqa: E402

RECHECK = RESULTS_DIR / "paired_bootstrap" / "paired_bootstrap.json"
# The two files that hold the 500-resample intervals; used only by the self-test.
NODAL_OLD = RESULTS_DIR / "wsi_comparisons" / "wsi_comparisons.json"
STAGING_OLD = RESULTS_DIR / "clinpath_vs_staging" / "clinpath_vs_staging.json"
N_BOOT = 10000
SEEDS = (42, 7, 123)

ACCENT = "#2a78d6"  # 95% CI above zero
MUTED = "#52514e"  # 95% CI includes zero, and the line at zero
INK = "#0b0b0b"  # all text
HAIRLINE = "#c9c8c3"

# Layout, in inches.
WIDTH = 7.0
X_LABEL = 0.04
X_SEED_RIGHT = 2.28
PLOT_LEFT = 2.42
PLOT_RIGHT = 5.42
X_VALUE = 5.56
# The printed value is set in four pieces at fixed positions, because the font's kerning
# narrows "11" and would otherwise pull the columns out of line.
X_VALUE_COLUMNS = (X_VALUE, X_VALUE + 0.397, X_VALUE + 0.833, X_VALUE + 0.964)
PITCH = 0.2  # height of one row
TOP_MARGIN = 0.04
BOTTOM_BAND = 0.62
COMPARISON_GAP = 0.45  # in rows
GROUP_GAP = 0.8  # in rows
XLIM = (-0.1, 0.3)
XTICKS = (-0.1, 0.0, 0.1, 0.2, 0.3)
XTICK_LABELS = ("−0.1", "0", "+0.1", "+0.2", "+0.3")
FONT = 8.5


def fmt(value):
    """Three decimals with a sign and a true minus, rounded from the full-precision value."""
    return f"{value:+.3f}".replace("-", "−")


def value_pieces(point, lo, hi):
    return (fmt(point), f"({fmt(lo)}", "to", f"{fmt(hi)})")


def fmt_row(point, lo, hi):
    return " ".join(value_pieces(point, lo, hi))


def load_comparisons():
    """The five comparisons in the order drawn. Each row keeps the file's unrounded values."""
    recheck = json.loads(RECHECK.read_text())
    assert recheck["B"] == N_BOOT, recheck["B"]

    def rows_of(block, key):
        assert tuple(s["seed"] for s in block["per_seed"]) == SEEDS, key
        assert all(s["n_boot"] == N_BOOT for s in block["per_seed"]), key
        return [
            dict(seed=s["seed"], point=s["delta_c"], lo=s["lo"], hi=s["hi"],
                 n_test=s["n_test"], n_events=s["n_events"])
            for s in block["per_seed"]
        ]

    def wsi(cell_key, label):
        block = recheck["cells"][cell_key]["nested"]["all"]
        return dict(key=cell_key, label=label, rows=rows_of(block, cell_key),
                    stored_excl_zero=block["n_seeds_lo_above_zero"])

    def stage():
        block = recheck["staging"]["staging"]
        return dict(key="staging", label="All patients", rows=rows_of(block, "staging"),
                    stored_excl_zero=block["n_seeds_lo_above_zero"])

    return [
        ("Cancer-specific survival: WSI added to the Clin+Path model", [
            wsi("css_pt", "Primary-tumor WSI"),
            wsi("css_ln", "Lymph-node WSI"),
        ]),
        ("Recurrence: WSI added to the Clin+Path model", [
            wsi("rec_pt", "Primary-tumor WSI"),
            wsi("rec_ln", "Lymph-node WSI"),
        ]),
        ("Cancer-specific survival: Clin+Path model compared with the staging-only model", [stage()]),
    ]


def draw(groups):
    plt.rcParams.update({
        "font.family": "Liberation Sans",  # metric-compatible with Arial
        "font.size": FONT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    # Row positions, top to bottom, in row units.
    y = 0.0
    header_y = y
    y -= 1.25
    placed = []
    for g_index, (title, comparisons) in enumerate(groups):
        if g_index:
            y -= GROUP_GAP
        group_y = y
        y -= 1.0
        placed_comparisons = []
        for c_index, comparison in enumerate(comparisons):
            if c_index:
                y -= COMPARISON_GAP
            ys = []
            for _ in comparison["rows"]:
                ys.append(y)
                y -= 1.0
            placed_comparisons.append((comparison, ys))
        placed.append((title, group_y, placed_comparisons))
    y_top = header_y + 0.6
    y_bottom = y + 0.5

    height_plot = (y_top - y_bottom) * PITCH
    height = TOP_MARGIN + height_plot + BOTTOM_BAND
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([PLOT_LEFT / WIDTH, BOTTOM_BAND / height,
                       (PLOT_RIGHT - PLOT_LEFT) / WIDTH, height_plot / height])
    ax.set_xlim(*XLIM)
    ax.set_ylim(y_bottom, y_top)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.set_yticks([])
    ax.set_xticks(XTICKS)
    ax.set_xticklabels(XTICK_LABELS)
    ax.tick_params(axis="x", length=3, width=0.7, color=MUTED, labelcolor=INK, labelsize=FONT, pad=2)
    ax.set_xlabel("Change in concordance index of the more extensive model (Δc)",
                  fontsize=FONT, color=INK, labelpad=4)
    ax.patch.set_alpha(0)

    inches_y = blended_transform_factory(fig.dpi_scale_trans, ax.transData)
    text_kw = dict(transform=inches_y, va="center", color=INK, fontsize=FONT, clip_on=False)
    texts = []

    def put(x, row_y, string, **kw):
        t = ax.text(x, row_y, string, **{**text_kw, **kw})
        texts.append(t)
        return t

    put(X_SEED_RIGHT, header_y, "Seed", ha="right", fontweight="bold")
    put(X_VALUE, header_y, "Δc (95% CI)", ha="left", fontweight="bold")
    rule_y = header_y - 0.55
    ax.add_line(Line2D([X_LABEL, WIDTH - 0.02], [rule_y, rule_y], transform=inches_y, color=HAIRLINE,
                       lw=0.6, clip_on=False, zorder=0))

    drawn = []
    for title, group_y, placed_comparisons in placed:
        put(X_LABEL, group_y, title, ha="left", fontweight="bold")
        first = placed_comparisons[0][1][0]
        last = placed_comparisons[-1][1][-1]
        ax.plot([0, 0], [first + 0.5, last - 0.5], color=MUTED, lw=0.7, linestyle=(0, (3, 2.5)), zorder=1,
                gid="zero")
        for comparison, ys in placed_comparisons:
            counts = {(r["n_test"], r["n_events"]) for r in comparison["rows"]}
            assert len(counts) == 1, comparison["key"]
            n_test, n_events = counts.pop()
            put(X_LABEL, ys[0], comparison["label"], ha="left")
            put(X_LABEL, ys[1], f"{n_test} test patients, {n_events} events", ha="left")
            for row, row_y in zip(comparison["rows"], ys):
                above = row["lo"] > 0
                color = ACCENT if above else MUTED
                line, = ax.plot([row["lo"], row["hi"]], [row_y, row_y], color=color, lw=1.4,
                                solid_capstyle="butt", zorder=2)
                marker, = ax.plot([row["point"]], [row_y], linestyle="none", marker="o", markersize=5.5,
                                  markerfacecolor=color if above else "white", markeredgecolor=color,
                                  markeredgewidth=1.1, zorder=3)
                seed_text = put(X_SEED_RIGHT, row_y, str(row["seed"]), ha="right")
                value_texts = [put(x, row_y, piece, ha="left") for x, piece in
                               zip(X_VALUE_COLUMNS, value_pieces(row["point"], row["lo"], row["hi"]))]
                drawn.append(dict(key=comparison["key"], seed=row["seed"], line=line, marker=marker,
                                  seed_text=seed_text, value_texts=value_texts, y=row_y))

    handles = [
        Line2D([0], [0], color=ACCENT, lw=1.4, solid_capstyle="butt", marker="o", markersize=5.5,
               markerfacecolor=ACCENT, markeredgecolor=ACCENT, markeredgewidth=1.1,
               label="95% CI above zero"),
        Line2D([0], [0], color=MUTED, lw=1.4, solid_capstyle="butt", marker="o", markersize=5.5,
               markerfacecolor="white", markeredgecolor=MUTED, markeredgewidth=1.1,
               label="95% CI includes zero"),
    ]
    legend = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(X_LABEL / WIDTH, 0.012),
                        frameon=False, fontsize=FONT, handlelength=2.2, handletextpad=0.6, labelspacing=0.35,
                        borderpad=0, borderaxespad=0, labelcolor=INK)
    return fig, ax, drawn, texts, legend


def selftest(fig, ax, drawn, texts, legend):
    """Compare what was drawn with a fresh read of the JSON files. Prints PASS n/n."""
    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))

    recheck = json.loads(RECHECK.read_text())
    nodal_old = json.loads(NODAL_OLD.read_text())
    staging_old = json.loads(STAGING_OLD.read_text())
    wsi_keys = ("css_pt", "css_ln", "rec_pt", "rec_ln")
    expected = {}
    stored_count = {}
    for key in wsi_keys:
        block = recheck["cells"][key]["nested"]["all"]
        stored_count[key] = block["n_seeds_lo_above_zero"]
        for s in block["per_seed"]:
            expected[(key, s["seed"])] = (s["delta_c"], s["lo"], s["hi"])
    block = recheck["staging"]["staging"]
    stored_count["staging"] = block["n_seeds_lo_above_zero"]
    for s in block["per_seed"]:
        expected[("staging", s["seed"])] = (s["delta_c"], s["lo"], s["hi"])

    # Tie the 10,000-resample file to the two others: the points and the 500-resample bounds are identical.
    check("recheck ran 10,000 resamples", recheck["B"] == N_BOOT)
    for key in wsi_keys + ("staging",):
        block = recheck["staging"]["staging"] if key == "staging" else recheck["cells"][key]["nested"]["all"]
        check(f"{key} every drawn seed row has n_boot 10000", all(s["n_boot"] == N_BOOT for s in block["per_seed"]))
        if key == "staging":
            old = [(s["seed"], s["delta_full_minus_staging"]["point"], s["delta_full_minus_staging"]["ci_lo"],
                    s["delta_full_minus_staging"]["ci_hi"]) for s in staging_old["per_seed"]]
        else:
            old_block = nodal_old["cells"][key]["test_c"]["nested"]
            old = [(s["seed"], s["delta_c"], s["delta_ci_lo"], s["delta_ci_hi"]) for s in old_block["per_seed"]]
        new = [(s["seed"], s["delta_c"], s["lo_500"], s["hi_500"]) for s in block["per_seed"]]
        check(f"{key} points and 500-resample bounds equal the other file's exactly", new == old)

    check("15 rows drawn", len(drawn) == 15)
    above = {}
    for d in drawn:
        point, lo, hi = expected[(d["key"], d["seed"])]
        tag = f'{d["key"]}/{d["seed"]}'
        check(f"{tag} interval", list(d["line"].get_xdata()) == [lo, hi])
        check(f"{tag} point", list(d["marker"].get_xdata()) == [point])
        check(f"{tag} point inside interval", lo <= point <= hi)
        check(f"{tag} inside the axis", XLIM[0] < lo and hi < XLIM[1])
        printed = " ".join(t.get_text() for t in d["value_texts"])
        check(f"{tag} printed value", printed == fmt_row(point, lo, hi))
        check(f"{tag} printed seed", d["seed_text"].get_text() == str(d["seed"]))
        check(f"{tag} interval not below zero", hi > 0)
        filled = d["marker"].get_markerfacecolor() == ACCENT
        check(f"{tag} marker filled only when the interval is above zero", filled == (lo > 0))
        above[d["key"]] = above.get(d["key"], 0) + (lo > 0)
    n_above = sum(above.values())
    check("intervals above zero: count equals the file's", n_above == sum(stored_count.values()))
    check(f"{n_above} intervals above zero, {15 - n_above} include zero", n_above == 5)
    check("no WSI comparison above zero in more than one seed", max(above[k] for k in wsi_keys) <= 1)
    check("staging comparison above zero in all three seeds", above["staging"] == 3)
    for key in wsi_keys + ("staging",):
        check(f"{key} count equals the stored count", above[key] == stored_count[key])
    check("WSI counts are 1, 1, 0, 0", [above[k] for k in wsi_keys] == [1, 1, 0, 0])

    # Text must not overlap and must lie inside the figure.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = [(t.get_text(), t) for t in texts]
    items += [(t.get_text(), t) for t in ax.get_xticklabels()]
    items.append((ax.xaxis.label.get_text(), ax.xaxis.label))
    items += [(t.get_text(), t) for t in legend.get_texts()]
    boxes = [(name, t.get_window_extent(renderer)) for name, t in items]
    fig_box = fig.bbox
    outside = [n for n, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > fig_box.x1 or b.y1 > fig_box.y1]
    check("all text inside the figure", not outside)
    overlaps = []
    for i, (name_a, a) in enumerate(boxes):
        for name_b, b in boxes[i + 1:]:
            if a.overlaps(b):
                overlaps.append((name_a, name_b))
    check("no two pieces of text overlap", not overlaps)
    legend_box = legend.get_window_extent(renderer)
    label_box = ax.xaxis.label.get_window_extent(renderer)
    check("legend does not touch the axis label", not legend_box.overlaps(label_box))

    failed = [name for name, ok in checks if not ok]
    if outside:
        print("outside:", outside)
    if overlaps:
        print("overlaps:", overlaps)
    print(f"PASS {len(checks) - len(failed)}/{len(checks)}")
    for name in failed:
        print("FAILED:", name)
    return not failed


def main():
    parser = argparse.ArgumentParser(description="Draw Figure 1 and run its self-test.")
    parser.add_argument("--out", type=Path, default=FIGURES_DIR)
    parser.add_argument("--stem", default="figure1_delta_c_per_seed")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = load_comparisons()
    fig, ax, drawn, texts, legend = draw(groups)
    ok = selftest(fig, ax, drawn, texts, legend)
    fig.savefig(args.out / f"{args.stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(args.out / f"{args.stem}.png", dpi=600)
    width, height = fig.get_size_inches()
    print(f"figure size {width:.2f} x {height:.2f} in; wrote {args.stem}.pdf and .png to {args.out}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
