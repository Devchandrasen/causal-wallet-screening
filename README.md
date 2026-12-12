# Cutoff-Safe Counterparty Features and Temporal Models

Python tools for building wallet activity and counterparty features from transactions observed by a wallet-specific cutoff. The repository includes Bitcoin and Ethereum evaluation pipelines, aggregate metrics, and scripts for regenerating the charts.

[Interactive dashboard](https://devchandrasen.github.io/cutoff-safe-counterparty-features-and-temporal-models/) · [Combined metrics](results/combined_metrics.csv) · [v2.0.0 ZIP](https://github.com/Devchandrasen/cutoff-safe-counterparty-features-and-temporal-models/releases/download/v2.0.0/cutoff-safe-counterparty-features-and-temporal-models-v2.0.0.zip) · [Run the pipelines](#run-the-pipelines)

## Code availability

The repository provides experiment code, configurations, aggregate results, verification records, and instructions for reconstructing the data and rerunning the experiments. The software is distributed under the [MIT License](LICENSE).

The public archive of version 2.0.0 excludes per-address predictions, fitted models, and raw datasets. [GitHub v2.0.0](https://github.com/Devchandrasen/cutoff-safe-counterparty-features-and-temporal-models/releases/tag/v2.0.0) · [Zenodo DOI 10.5281/zenodo.25125154](https://doi.org/10.5281/zenodo.25125154)

## Experiment coverage

| Campaign | Metric rows | Source |
| --- | ---: | --- |
| Historical Bitcoin, transaction controls, and completed-profile transfer | 108 | [Metrics](results/MASTER_RESULTS.csv) |
| Historical 56-day Ethereum tabular and temporal models | 36 | [Metrics](results/ethereum_56day/MASTER_EXTERNAL_RESULTS.csv) |
| Matched four-step Bitcoin rerun and feature controls | 21 | [Metrics](revision/bitcoin_metrics.csv) |
| Matched 56-day Ethereum tabular rerun | 12 | [Metrics](revision/ethereum_metrics.csv) |
| Controlled XGBoost thread-setting replays | 30 | [Replay metrics](verification/xgboost_controlled_runs.csv) |

The combined CSV contains 207 rows, each linked to its source file and CSV row. Campaign labels distinguish historical results, matched reruns, and controlled replays. Use `python analysis/combine_experiments.py` to rebuild the index. [Combined metrics](results/combined_metrics.csv)

## Matched reruns and verification

The matched experiments cover the released wallet-feature audit, the validation-threshold sweep, paired cutoff-block sensitivity, and 56-day Ethereum tabular models. The December verification records include the extended threshold sweep, selected operating points, per-seed reconciliation, and replay checksums. [Matched outputs](revision/) · [Verification records and rerun commands](verification/)

With the pinned source data and dependencies listed below, run the following from the repository root.

~~~sh
python analysis/mandatory_revision.py --data PATH_TO_ELLIPTIC_FILES --output PATH_TO_NEW_BITCOIN_RUN
python analysis/audit_released_wallet_features.py --data PATH_TO_ELLIPTIC_FILES --output PATH_TO_NEW_BITCOIN_RUN/released_feature_audit.json
python analysis/bert4eth_causal_replication.py prepare --data PATH_TO_BERT4ETH_FILES --output PATH_TO_NEW_ETHEREUM_RUN
python analysis/bert4eth_causal_replication.py tabular --output PATH_TO_NEW_ETHEREUM_RUN
~~~

Include the pinned Elliptic++ file wallets_features.csv for the audit. The cutoff-block analysis uses six CPU threads and 2,000 resamples by default. The Ethereum rerun used OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, and MKL_NUM_THREADS set to 6. Keep the generated address-level scores and fitted models in the local experiment directories.

## Historical charts

### Bitcoin · Elliptic++

![Dot plots comparing activity-only and counterparty-enhanced features. Average precision and top-1% precision rise for both XGBoost and MLP on the four-step Bitcoin holdout.](results/figures/bitcoin-tabular.png)

### Ethereum · BERT4ETH transaction archives

![Dot plots showing that counterparty features increase average precision for both models in the 56-day Ethereum test. Top-1% precision rises for XGBoost and falls for MLP.](results/figures/ethereum-tabular.png)

| Chart | What it shows | Source data |
| --- | --- | --- |
| [Bitcoin observation horizons](results/figures/bitcoin-horizons.png) | XGBoost at 1, 2, 4, and 8 time steps on the same test addresses | [Bitcoin and transfer metrics](results/MASTER_RESULTS.csv) |
| [Ethereum temporal models](results/figures/ethereum-temporal.png) | Average precision at 28 and 56 days across four training objectives | [Ethereum metrics](results/ethereum_56day/MASTER_EXTERNAL_RESULTS.csv) |
| [Ethereum average precision gains](results/figures/ethereum-bootstrap.png) | Per-seed feature gains with paired 95% bootstrap intervals | [Bootstrap estimates](results/ethereum_56day/paired_bootstrap.csv) |
| [Real-CATS → Sup-CATS transfer](results/figures/profile-transfer.png) | Ranking and alert precision on completed Ethereum profiles | [Bitcoin and transfer metrics](results/MASTER_RESULTS.csv) |

Top-1% precision measures the share of labeled positives among the highest-scored 1% of test addresses, rounding the budget up to a whole address. The evaluations use retrospective dataset labels. Scores describe addresses and cannot establish a person's identity or conduct.

## Regenerate the charts

Use Python 3.12 in a virtual environment and run these commands from the repository root.

```sh
python -m pip install pandas==2.3.3 matplotlib==3.11.0
python analysis/plot_results.py
```

The script reads the checked-in CSVs and writes PNGs to `results/figures/`. Use `--output-dir` to write to another directory.

To preview the interactive dashboard locally, run `python analysis/build_dashboard.py` and open `_site/index.html`. GitHub Pages rebuilds from the tracked CSVs when dashboard sources or results change.

## Run the pipelines

Install the experiment environment with `python -m pip install -r analysis/requirements_analysis.txt`. The recorded runs used Python 3.12.10 and the CUDA 12.8 build of PyTorch. Select the PyTorch build for your machine.

### Bitcoin and completed-profile transfer

- **Elliptic++** uses `txs_features.csv`, `wallets_classes.csv`, `AddrTx_edgelist.csv`, and `TxAddr_edgelist.csv`. The transaction controls also read `txs_classes.csv` and `txs_edgelist.csv` from the checkout's `Transactions Dataset/` directory. [Pinned Elliptic++ checkout](https://github.com/git-disl/EllipticPlusPlus/tree/08fe6aded83afb97bf5a79a71130f542ca783c2e)
- **Real-CATS and Sup-CATS** use `BE.tsv`, `CE.tsv`, and `Sup-CATS.tsv`. [Pinned Real-CATS checkout](https://github.com/sjdseu/Real-CATS/tree/99623a1e588500d84379d58f17ec38e2d1816ed3)

```sh
python analysis/run_locked_pipeline.py --elliptic-data PATH_TO_ACTOR_FILES --elliptic-repo PATH_TO_ELLIPTIC_CHECKOUT --real-cats PATH_TO_REAL_CATS --output analysis/new_rerun --bundle results_preview/bitcoin
```

Start each new run in a fresh output directory. Use `--resume` to continue with the same configuration.

### Timestamped Ethereum

Place the phishing and normal transaction archives in one directory as `BERT4ETH_phish.zip` and `BERT4ETH_normal.zip`, alongside `phisher_account.txt` from the source checkout. [Pinned BERT4ETH checkout](https://github.com/git-disl/BERT4ETH/tree/9513ea4c5f8b7a411960b8a5f0a0a9c836d86647)

```sh
python analysis/bert4eth_causal_replication.py prepare --data PATH_TO_BERT4ETH_FILES --output analysis/external_new_rerun
python analysis/bert4eth_causal_replication.py tabular --output analysis/external_new_rerun
python analysis/bert4eth_causal_replication.py neural --output analysis/external_new_rerun
python analysis/summarize_bert4eth_replication.py --root analysis/external_new_rerun --bundle results_preview/ethereum
```

Each pipeline writes aggregate metrics and verification records to its run directory and PNG charts under the `--bundle` directory. Rechecking metrics and thresholds from individual predictions requires the files generated during fitting.

## Repository layout

| Path | Contents |
| --- | --- |
| [`analysis/`](analysis/) | Data reconstruction, training, verification, pinned settings, and chart generation |
| [`dashboard/`](dashboard/) | Interactive chart interface for GitHub Pages |
| [`results/`](results/) | 108 aggregate rows for Bitcoin, transaction controls, and completed-profile transfer, plus verification records |
| [`results/ethereum_56day/`](results/ethereum_56day/) | 36 aggregate metric rows, cohort counts, bootstrap estimates, and verification records |
| [`revision/`](revision/) | Matched Bitcoin and Ethereum runs, cutoff-block intervals, and the released-feature audit |
| [`verification/`](verification/) | Controlled replay metrics, extended threshold checks, and reconciliation |
| [`CITATION.cff`](CITATION.cff) | Software citation and contributor credits |

Obtain the source datasets from their respective providers. Their terms apply.
