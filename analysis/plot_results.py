"""Render the repository's wallet-screening charts from aggregate CSVs."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter


RESULTS = Path(__file__).resolve().parents[1] / "results"
BACKGROUND = "#f5f8fb"
INK = "#162538"
MUTED = "#45576d"
GRID = "#d9e2ec"
BASELINE = "#52658b"
ENHANCED = "#08766b"
FEATURES = ("activity", "activity_sna")
MODELS = ("XGBoost", "MLP")
METRICS = (("ap", "Average precision"), ("p_at_1pct", "Precision among top 1%"))
OBJECTIVES = {
    "tet_activity_sna": "Full-only TET",
    "dual_tet_activity_sna": "Dual-horizon TET",
    "cons_tet_activity_sna": "Consistency TET",
    "pc_tet_activity_sna": "PC-TET",
}


def figure(title, subtitle, note, *, height, columns=1, left=0.14, top=0.65):
    fig = plt.figure(figsize=(10, height), facecolor=BACKGROUND)
    fig.text(0.05, 0.94, title, ha="left", va="top", size=22, weight="bold", color=INK)
    fig.text(0.05, 0.83, subtitle, ha="left", va="top", size=11, color=MUTED)
    fig.text(0.05, 0.055, note, ha="left", va="bottom", size=9, color=MUTED)
    axes = fig.add_gridspec(
        1, columns, left=left, right=0.95, top=top, bottom=0.22, wspace=0.35
    ).subplots(squeeze=False)[0]
    for ax in axes:
        ax.set_facecolor(BACKGROUND)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", length=0, labelsize=10, colors=MUTED, pad=7)
    return fig, axes


def legend(fig, labels, *, lines=False):
    handles = [
        Line2D(
            [], [], label=label, color=color, marker=marker, markersize=7, linewidth=2,
            linestyle=style if lines else "none",
            markerfacecolor=BACKGROUND if marker == "o" else color,
            markeredgewidth=1.7,
        )
        for label, color, marker, style in zip(
            labels, (BASELINE, ENHANCED), ("o", "D"), ("--", "-"), strict=True
        )
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.77),
        frameon=False, ncols=2, fontsize=10, labelcolor=INK
    )


def save(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Wrote {path}")


def format_metric(value, metric):
    return f"{value:.1%}" if metric == "p_at_1pct" else f"{value:.3f}"


def score_axis(ax, metric, axis):
    ticker = ax.xaxis if axis == "x" else ax.yaxis
    ticker.set_ticks([0, 0.25, 0.50, 0.75, 1])
    ticker.set_major_formatter(
        PercentFormatter(xmax=1, decimals=0) if metric == "p_at_1pct" else FormatStrFormatter("%.2f")
    )
    if axis == "x":
        ax.set_xlim(0, 1)
    else:
        ax.set_ylim(0, 1)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)


def cohort_note(total, positives, label):
    alerts = (total + 99) // 100
    return f"Test set of {total:,} addresses with {positives:,} {label}. Top-1% budget of {alerts:,} addresses."


def tabular_chart(rows, output, filename, title, subtitle, note, *, added="counterparty features"):
    models = [model for model in MODELS if model in rows["model"].values]
    fig, axes = figure(
        title, subtitle,
        note + "\nMarkers show seed means. Lines span seed minima and maxima.",
        height=4.2, columns=2, left=0.16, top=0.59,
    )
    legend(fig, ("Activity only", f"Activity + {added}"))
    for ax, (metric, label) in zip(axes, METRICS, strict=True):
        score_axis(ax, metric, "x")
        ax.set_title(label, loc="left", color=INK, size=13, weight="bold", pad=12)
        positions = list(range(len(models)))
        ax.set_yticks(positions, models)
        ax.set_ylim(len(models) - 0.49, -0.51)
        for index, model in enumerate(models):
            subset = rows.loc[rows["model"].eq(model)]
            for feature, shift, color, marker in zip(
                FEATURES, (-0.19, 0.19), (BASELINE, ENHANCED), ("o", "D"), strict=True
            ):
                values = subset.loc[subset["features"].eq(feature), metric]
                if values.empty:
                    continue
                mean, low, high = values.mean(), values.min(), values.max()
                y = index + shift
                ax.hlines(y, low, high, color=color, linewidth=2)
                ax.plot(mean, y, marker=marker, markersize=7, color=color,
                        markerfacecolor=BACKGROUND if marker == "o" else color,
                        markeredgewidth=1.6, clip_on=False)
                label_left = high > 0.82
                ax.annotate(
                    format_metric(mean, metric), (low if label_left else high, y),
                    xytext=(-8 if label_left else 8, 0), textcoords="offset points",
                    ha="right" if label_left else "left", va="center", color=color,
                    fontsize=11, weight="bold",
                )
    save(fig, output, filename)


def horizon_chart(rows, output):
    rows = rows.assign(horizon=rows["task"].str.extract(r"H(\d+)$")[0].astype(int))
    total, positives = (int(rows[key].iloc[0]) for key in ("test_count", "test_illicit"))
    fig, axes = figure(
        "Bitcoin observation horizons",
        "XGBoost on the same test cohort at each horizon",
        f"Each point is one run (seed 42). Test set of {total:,} addresses with {positives:,} labeled illicit.",
        height=4.5, columns=2, left=0.10, top=0.60,
    )
    legend(fig, ("Activity only", "Activity + counterparty features"), lines=True)
    for ax, (metric, label) in zip(axes, METRICS, strict=True):
        score_axis(ax, metric, "y")
        ax.set_title(label, loc="left", color=INK, size=13, weight="bold", pad=10)
        ax.set_xticks(sorted(rows["horizon"].unique()))
        ax.set_xlabel("Observation horizon (time steps)", color=MUTED, labelpad=7)
        for feature, color, marker, style in zip(
            FEATURES, (BASELINE, ENHANCED), ("o", "D"), ("--", "-"), strict=True
        ):
            series = rows.loc[rows["feature_set"].eq(feature)].set_index("horizon")
            series = series.reindex(sorted(rows["horizon"].unique()))
            ax.plot(
                series.index, series[metric], color=color, marker=marker,
                markerfacecolor=BACKGROUND if marker == "o" else color,
                markeredgewidth=1.7, markersize=6, linewidth=2, linestyle=style,
            )
            for horizon, value in series[metric].dropna().items():
                ax.annotate(
                    format_metric(value, metric), (horizon, value),
                    xytext=(0, 9), textcoords="offset points", ha="center",
                    color=color, size=9, weight="bold",
                )
    save(fig, output, "bitcoin-horizons")


def temporal_chart(rows, output):
    means = rows.loc[rows["model"].isin(OBJECTIVES)].pivot_table(
        index="model", columns="view", values="ap", aggfunc="mean"
    ).reindex(OBJECTIVES)
    fig, (ax,) = figure(
        "Ethereum temporal models",
        "Average precision by training objective and observation window",
        "Points are means across seeds 13, 42 and 97. Both views use the same test addresses.",
        height=4.5, left=0.24, top=0.67,
    )
    ax.set_yticks(list(range(len(OBJECTIVES))), list(OBJECTIVES.values()))
    ax.set_ylim(len(OBJECTIVES) - 0.49, -0.51)
    # The dot plot uses a focused scale and labels both endpoints directly.
    ax.set_xlim(max(0, means.min().min() - 0.065), min(1, means.max().max() + 0.065))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Average precision", color=MUTED, labelpad=7)
    for index, (_, row) in enumerate(means.iterrows()):
        ax.hlines(index, row["prefix"], row["full"], color="#778ba2", linewidth=2)
        prefix_on_left = row["prefix"] <= row["full"]
        for view, color, marker, days in (
            ("prefix", BASELINE, "o", 28), ("full", ENHANCED, "D", 56)
        ):
            value = row[view]
            ax.plot(value, index, marker=marker, color=color, markersize=7, markeredgewidth=1.7,
                    markerfacecolor=BACKGROUND if marker == "o" else color)
            left = prefix_on_left == (view == "prefix")
            ax.annotate(
                f"{days}d  {value:.3f}", (value, index), xytext=(-9 if left else 9, 0),
                textcoords="offset points", ha="right" if left else "left", va="center",
                color=color, fontsize=10, weight="bold",
            )
    save(fig, output, "ethereum-temporal")


def bootstrap_chart(rows, output):
    rows = rows.sort_values(["model", "seed"], ascending=[False, True], ignore_index=True)
    test_sizes = "/".join(f"{size:,}" for size in sorted(rows["n"].unique()))
    repetitions = "/".join(str(count) for count in sorted(rows["replicates"].unique()))
    fig, (ax,) = figure(
        "Ethereum average precision gains",
        "Change in average precision when adding counterparty features",
        f"95% paired address-bootstrap percentile intervals. {repetitions} resamples per seed, {test_sizes} test addresses.",
        height=4.8, left=0.23, top=0.69,
    )
    ax.axvline(0, linestyle="--", linewidth=1.2, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%+.2f"))
    ax.set_xlabel("Change in average precision", color=MUTED, labelpad=7)
    labels = [f"{row.model}  /  Seed {row.seed}" for row in rows.itertuples()]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    low, high = min(0, rows["lower"].min()), max(0, rows["upper"].max())
    ax.set_xlim(low - 0.07 * (high - low), high + 0.22 * (high - low))
    for row in rows.itertuples():
        color = ENHANCED if row.model == "XGBoost" else BASELINE
        marker = "D" if row.model == "XGBoost" else "o"
        ax.hlines(row.Index, row.lower, row.upper, color=color, linewidth=2)
        ax.plot(row.ap_difference, row.Index, marker=marker, color=color, markersize=7,
                markerfacecolor=BACKGROUND if marker == "o" else color, markeredgewidth=1.7)
        ax.annotate(
            f"{row.ap_difference:+.3f}", (row.upper, row.Index),
            xytext=(8, 0), textcoords="offset points", va="center", color=color,
            fontsize=10, weight="bold",
        )
    save(fig, output, "ethereum-bootstrap")


def plot_bitcoin_results(master, output):
    wallet = master.loc[master["task"].eq("wallet H4") & master["model"].isin(MODELS)]
    transfer = master.loc[master["task"].eq("completed-profile transfer")]
    wallet_note = cohort_note(int(wallet["test_count"].iloc[0]), int(wallet["test_illicit"].iloc[0]), "labeled illicit")
    tabular_chart(
        wallet.rename(columns={"feature_set": "features"}), output, "bitcoin-tabular",
        "Bitcoin wallet screening (4 time steps)", "Elliptic++ chronological holdout", wallet_note,
    )
    transfer_note = cohort_note(int(transfer["test_count"].iloc[0]), int(transfer["test_illicit"].iloc[0]), "labeled phishing")
    transfer_features = transfer["feature_set"].replace({"activity_relation": "activity_sna"})
    tabular_chart(
        transfer.assign(features=transfer_features), output, "profile-transfer",
        "Real-CATS → Sup-CATS profile transfer", "External test on completed Ethereum profiles",
        transfer_note, added="relationship features",
    )
    horizon_chart(master.loc[master["task"].str.startswith("paired-wallet H")], output)


def plot_ethereum_results(master, bootstrap, cohorts, output):
    tabular = master.loc[master["model"].isin(MODELS) & master["view"].eq("full")]
    test = cohorts.set_index("split").loc["test"]
    tabular_chart(
        tabular, output, "ethereum-tabular", "Ethereum wallet screening (56 days)",
        "BERT4ETH chronological holdout",
        cohort_note(int(test["0"] + test["1"]), int(test["1"]), "labeled phishing"),
    )
    temporal_chart(master, output)
    bootstrap_chart(bootstrap, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    ethereum = args.results_dir / "ethereum_56day"
    plot_bitcoin_results(pd.read_csv(args.results_dir / "MASTER_RESULTS.csv"), args.output_dir)
    plot_ethereum_results(
        pd.read_csv(ethereum / "MASTER_EXTERNAL_RESULTS.csv"),
        pd.read_csv(ethereum / "paired_bootstrap.csv"),
        pd.read_csv(ethereum / "cohort_counts.csv"),
        args.output_dir,
    )


if __name__ == "__main__":
    main()
