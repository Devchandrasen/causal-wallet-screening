# Experiment verification

These records accompany the matched Bitcoin and Ethereum reruns.

| File | Contents |
| --- | --- |
| [Numerical reconciliation](numerical_reconciliation.csv) | Metrics and changes by dataset, feature set, learner, and seed |
| [Aggregate reconciliation](aggregate_reconciliation.csv) | Mean and sample standard deviation for each comparable group |
| [Selected thresholds](selected_thresholds.csv) | Validation-selected operating points, test alert counts, and prediction checksums |
| [Extended threshold sweep](threshold_sensitivity.csv) | 150 Bitcoin threshold rows with validation F1 and test operating metrics |
| [Controlled runs](xgboost_controlled_runs.csv) | 30 diagnostic rows across 10 XGBoost replay profiles |
| [Replay records](replays/) | Recorded settings, metric rows, and ordered matrix and prediction checksums |
| [Final verification](final_verification.json) | Recorded checks of input provenance, regeneration, thresholds, and sensitivity |

## Reproduce the checks

Use the pinned dependencies and source datasets listed in the [repository README](../README.md). Place the datasets in `data/bitcoin` and `data/ethereum`. Include `wallets_features.csv` in the Bitcoin directory. Run these PowerShell commands from the repository root with fresh output directories.

```powershell
$env:OMP_NUM_THREADS = '6'
$env:OPENBLAS_NUM_THREADS = '6'
$env:MKL_NUM_THREADS = '6'
foreach ($run in @('current', 'regenerated')) {
    python analysis/mandatory_revision.py --data data/bitcoin --output "runs/$run/bitcoin" --draws 2000 --threads 6
    python analysis/audit_released_wallet_features.py --data data/bitcoin --output "runs/$run/bitcoin/released_feature_audit.json"
    python analysis/bert4eth_causal_replication.py prepare --data data/ethereum --output "runs/$run/ethereum"
    python analysis/bert4eth_causal_replication.py tabular --output "runs/$run/ethereum"
}
python analysis/audit_reproduce.py prepare --data data/bitcoin --out runs/audit/evidence
python analysis/run_xgboost_probes.py --dataset bitcoin --inputs runs/audit/evidence/bitcoin_audit_inputs.parquet --out runs/audit/probes
python analysis/run_xgboost_probes.py --dataset ethereum --inputs runs/current/ethereum/wallet_samples.parquet --out runs/audit/probes
python analysis/verify_final_evidence.py --repository . --raw data --current runs/current --rebuilt runs/regenerated --audit runs/audit --export runs/verified
python analysis/collect_replay_records.py --probes runs/audit/probes --bitcoin runs/audit/evidence/bitcoin_audit_inputs.parquet --ethereum runs/current/ethereum/wallet_samples.parquet --out runs/verified/replays
```

The exact-score checks use the recorded software versions and thread settings. Keep fitted models, wallet-level predictions, and source data in the local run directories. The historical replay profile uses a reconstructed thread configuration and is compared with the recorded historical aggregates.
