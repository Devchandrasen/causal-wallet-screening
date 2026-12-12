"""Build a source-linked index of historical, matched, and controlled metric rows."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = "results/MASTER_RESULTS.csv"
ETHEREUM = "results/ethereum_56day/MASTER_EXTERNAL_RESULTS.csv"
MATCHED_BITCOIN = "revision/bitcoin_metrics.csv"
MATCHED_ETHEREUM = "revision/ethereum_metrics.csv"
REPLAYS = "verification/xgboost_controlled_runs.csv"
METRICS = ("ap", "f1", "precision", "recall", "roc_auc", "brier", "p_at_1pct", "threshold")
FIELDS = (
    "campaign", "run_kind", "dataset", "task", "view", "model", "feature_set", "seed",
    "profile", "train_count", "validation_count", "test_count", "test_positives",
    *METRICS, "source_csv", "source_row",
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized(path, rows, **fixed):
    for index, row in enumerate(rows, start=2):
        yield {
            "dataset": row.get("dataset", ""),
            "task": row.get("task", ""),
            "view": row.get("view", ""),
            "model": row.get("model") or row.get("learner", ""),
            "feature_set": row.get("feature_set") or row["features"],
            "seed": int(row["seed"].removesuffix(".0")) if row["seed"] else "",
            "profile": row.get("profile", ""),
            "train_count": row.get("train_count", ""),
            "validation_count": row.get("validation_count", ""),
            "test_count": row.get("test_count", ""),
            "test_positives": row.get("test_illicit", ""),
            **{metric: row[metric] for metric in METRICS},
            **fixed,
            "source_csv": path, "source_row": index,
        }


def cohort_counts(counts):
    return {
        **{f"{split}_count": counts[split]["size"] for split in ("train", "validation", "test")},
        "test_positives": counts["test"]["sum"],
    }


def combined_rows(root):
    btc_manifest = json.loads((root / "revision/bitcoin_manifest.json").read_text(encoding="utf-8"))
    eth_manifest = json.loads((root / "revision/ethereum_source_manifest.json").read_text(encoding="utf-8"))
    btc_cohort = cohort_counts(btc_manifest["cohorts"])
    eth_cohort = cohort_counts({
        row["split"]: {"size": row["0"] + row["1"], "sum": row["1"]}
        for row in eth_manifest["cohort_counts"]
    })
    original_eth = cohort_counts({
        row["split"]: {"size": int(row["0"]) + int(row["1"]), "sum": int(row["1"])}
        for row in read_csv(root / "results/ethereum_56day/cohort_counts.csv")
    })
    yield from normalized(
        HISTORICAL, read_csv(root / HISTORICAL), campaign="historical_main", run_kind="evaluation",
    )
    yield from normalized(
        ETHEREUM, read_csv(root / ETHEREUM), campaign="historical_ethereum", run_kind="evaluation",
        dataset="BERT4ETH", task="wallet screening", **original_eth,
    )
    yield from normalized(
        MATCHED_BITCOIN, read_csv(root / MATCHED_BITCOIN), campaign="matched_bitcoin",
        run_kind="evaluation", dataset="Elliptic++", task="wallet H4", view="full", **btc_cohort,
    )
    yield from normalized(
        MATCHED_ETHEREUM, read_csv(root / MATCHED_ETHEREUM), campaign="matched_ethereum",
        run_kind="evaluation", dataset="BERT4ETH", task="wallet screening", view="full", **eth_cohort,
    )
    replays = normalized(
        REPLAYS, read_csv(root / REPLAYS), campaign="controlled_xgboost_replays",
        run_kind="diagnostic", task="thread-setting replay", view="full", model="XGBoost",
    )
    for record in replays:
        if record["dataset"] == "Bitcoin":
            yield {**record, "dataset": "Elliptic++", **btc_cohort}
        elif record["dataset"] == "Ethereum":
            yield {**record, "dataset": "BERT4ETH", **eth_cohort}
        else:
            raise ValueError(f"Unknown replay dataset {record['dataset']}")


def write_combined(root, output):
    rows = list(combined_rows(root))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        sink = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        sink.writeheader()
        sink.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/combined_metrics.csv")
    args = parser.parse_args()
    write_combined(ROOT, args.output)


if __name__ == "__main__":
    main()
