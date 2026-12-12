"""Package the static dashboard with data from the tracked result CSVs."""

import argparse
import json
from pathlib import Path
from shutil import copy2

from combine_experiments import read_csv, write_combined

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"XGBoost", "MLP"}
FEATURES = {"activity", "activity_sna"}
OBJECTIVES = {
    "tet_activity_sna", "dual_tet_activity_sna", "cons_tet_activity_sna", "pc_tet_activity_sna"
}


def metrics(row, **fields):
    return {
        **fields, "model": row["model"], "seed": int(float(row["seed"])),
        "ap": float(row["ap"]), "p_at_1pct": float(row["p_at_1pct"]),
    }


def cohort(rows):
    (total, positives), = {
        (int(row["test_count"]), int(row["test_illicit"])) for row in rows
    }
    return {"total": total, "positives": positives}


def dashboard_data(results):
    bitcoin = read_csv(results / "MASTER_RESULTS.csv")
    primary = [
        row for row in bitcoin
        if row["dataset"] == "Elliptic++" and row["task"] == "wallet H4"
        and row["model"] in MODELS and row["feature_set"] in FEATURES
    ]
    horizons = [
        row for row in bitcoin
        if row["dataset"] == "Elliptic++" and row["task"].startswith("paired-wallet H")
        and row["model"] == "XGBoost" and row["feature_set"] in FEATURES
    ]
    transfer = [
        row for row in bitcoin
        if row["task"] == "completed-profile transfer" and row["model"] in MODELS
        and row["feature_set"] in {"activity", "activity_relation"}
    ]
    ethereum_dir = results / "ethereum_56day"
    ethereum = read_csv(ethereum_dir / "MASTER_EXTERNAL_RESULTS.csv")
    test, = (row for row in read_csv(ethereum_dir / "cohort_counts.csv") if row["split"] == "test")
    ethereum_cohort = {"total": int(test["0"]) + int(test["1"]), "positives": int(test["1"])}

    revision = results.parent / "revision"
    bitcoin_matched = read_csv(revision / "bitcoin_metrics.csv")
    ethereum_matched = read_csv(revision / "ethereum_metrics.csv")
    bitcoin_test = json.loads((revision / "bitcoin_manifest.json").read_text(encoding="utf-8"))["cohorts"]["test"]
    ethereum_test, = (
        row for row in json.loads((revision / "ethereum_source_manifest.json").read_text(encoding="utf-8"))["cohort_counts"]
        if row["split"] == "test"
    )

    return {
        "bitcoin-matched": {
            "cohort": {"total": bitcoin_test["size"], "positives": bitcoin_test["sum"]},
            "rows": [
                metrics({**row, "model": row["learner"]}, feature=row["features"]) for row in bitcoin_matched
                if row["learner"] in {"XGBoost", "HGB"} and row["features"] in FEATURES
            ],
        },
        "ethereum-matched": {
            "cohort": {"total": ethereum_test["0"] + ethereum_test["1"], "positives": ethereum_test["1"]},
            "rows": [
                metrics({**row, "model": row["learner"]}, feature=row["features"]) for row in ethereum_matched
                if row["learner"] in MODELS and row["features"] in FEATURES
            ],
        },
        "bitcoin-wallet": {
            "cohort": cohort(primary),
            "rows": [metrics(row, feature=row["feature_set"]) for row in primary],
        },
        "ethereum-wallet": {
            "cohort": ethereum_cohort,
            "rows": [
                metrics(row, feature=row["features"]) for row in ethereum
                if row["view"] == "full" and row["model"] in MODELS and row["features"] in FEATURES
            ],
        },
        "bitcoin-horizons": {
            "cohort": cohort(horizons),
            "rows": [
                metrics(row, feature=row["feature_set"], horizon=int(row["task"].removeprefix("paired-wallet H")))
                for row in horizons
            ],
        },
        "ethereum-temporal": {
            "cohort": ethereum_cohort,
            "rows": [metrics(row, window=row["view"]) for row in ethereum if row["model"] in OBJECTIVES],
        },
        "ethereum-bootstrap": {
            "cohort": ethereum_cohort,
            "rows": [
                {
                    "model": row["model"], "seed": int(row["seed"]), "n": int(row["n"]),
                    "replicates": int(row["replicates"]),
                    **{key: float(row[key]) for key in ("ap_difference", "lower", "upper")},
                }
                for row in read_csv(ethereum_dir / "paired_bootstrap.csv")
            ],
        },
        "profile-transfer": {
            "cohort": cohort(transfer),
            "rows": [metrics(row, feature=row["feature_set"]) for row in transfer],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    data = dashboard_data(ROOT / "results")
    if empty := [name for name, view in data.items() if not view["rows"]]:
        raise ValueError(f"No source rows for: {', '.join(empty)}")
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    args.output.mkdir(parents=True, exist_ok=True)
    write_combined(ROOT, args.output / "combined_metrics.csv")
    for filename in ("index.html", "style.css", "dashboard.js", "icon.png"):
        copy2(ROOT / "dashboard" / filename, args.output / filename)
    (args.output / "results.js").write_text(f"const walletResults = {payload};\n", encoding="utf-8")
    (args.output / ".nojekyll").touch()
    print(f"Dashboard built at {args.output.resolve()}")


if __name__ == "__main__":
    main()
