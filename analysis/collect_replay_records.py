"""Check and export metadata from the saved thread-setting replays without fitting models."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from audit_reproduce import digest_array, digest_ids
from reconstruct_wallet_experiments import ACTIVITY, SNA


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probes', type=Path, required=True)
    parser.add_argument('--bitcoin', type=Path, required=True)
    parser.add_argument('--ethereum', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = {}
    cohorts = {}
    for dataset, path in [('bitcoin', args.bitcoin), ('ethereum', args.ethereum)]:
        features = {'activity': ACTIVITY, 'activity_sna': ACTIVITY + SNA}
        bins = ['first_step', 'cutoff'] if dataset == 'bitcoin' else ['first_timestamp', 'cutoff_timestamp']
        frame = pd.read_parquet(path)
        splits = {}
        for split, block in frame.groupby('split', sort=False):
            recorded = {'rows': len(block), 'positive': int(block.label.sum()),
                        'sha256': digest_ids(block, ['address', 'label', *bins])}
            splits[split] = {'ordered_cohort': recorded, 'feature_dtypes': block[ACTIVITY+SNA].dtypes.astype(str).to_dict(),
                             'matrix_sha256': {arm: digest_array(block[cols].to_numpy()) for arm,cols in features.items()}}
        inputs[dataset] = {'input_file': path.name, 'input_file_sha256': sha256(path), 'ordered_feature_columns': features,
                           'splits': splits}
        cohorts[dataset] = frame

    profiles = {}
    for csv in sorted(args.probes.glob('*.csv')):
        dataset, profile = csv.stem.split('_', 1)
        recorder = csv.with_suffix('.json')
        predictions = csv.with_suffix('.npz')
        recorded_settings = json.loads(recorder.read_text(encoding='utf-8'))
        assert recorded_settings['ordered_cohorts'] == {
            k: value['ordered_cohort'] for k,value in inputs[dataset]['splits'].items()}
        records = pd.read_csv(csv, float_precision='round_trip')
        assert records.dataset.eq(dataset).all() and records.profile.eq(profile).all()
        test = cohorts[dataset].loc[cohorts[dataset].split.eq('test'), 'label'].to_numpy()
        with np.load(predictions, allow_pickle=False) as scores:
            for item in records.itertuples(index=False):
                suffix = f'{item.seed}_{item.features}'
                val, tst = [scores[f'{phase}_{suffix}'] for phase in ('validation', 'test')]
                assert len(val)==inputs[dataset]['splits']['validation']['ordered_cohort']['rows']
                assert len(tst)==len(test)
                assert digest_array(val)==item.validation_score_sha256
                assert digest_array(tst)==item.test_score_sha256
                assert str(tst.dtype)==item.score_dtype
                alert = tst >= item.threshold
                assert int(alert.sum())==item.test_alerts and int(test[alert].sum())==item.test_true_positives
        for source in (csv, recorder):
            shutil.copy2(source, args.out/source.name)
        profiles[csv.stem] = {'dataset': dataset, 'matrix_manifest_key': dataset, 'stored_model_rows': len(records),
                              'record_metrics_sha256': sha256(csv), 'record_settings_sha256': sha256(recorder),
                              'local_prediction_container_sha256': sha256(predictions),
                              'validation_test_prediction_digests_and_alert_counts_verified': True}

    assert len(profiles) == 10
    evidence = {
        'description': 'Records from the completed controlled replays. This export performs no model training.',
        'qualification': ('Historical original per-address prediction files and runtime thread telemetry were unavailable. '
                          'The replay setting labelled historical_recipe was compared with the recorded historical aggregates.'),
        'checksum_convention': ('SHA-256 of ordered NumPy C-contiguous value bytes in their recorded dtype for predictions; '
                                'matrix digests use DataFrame.to_numpy() in the listed feature order. File digests cover whole files.'),
        'matrices': inputs,
        'profiles': profiles,
    }
    (args.out/'replay_matrix_and_prediction_checksums.json').write_text(json.dumps(evidence, indent=2)+'\n',encoding='utf-8')
    print(f"Verified {len(profiles)} replay profiles and {sum(p['stored_model_rows'] for p in profiles.values())} rows from saved records.")


if __name__ == '__main__':
    main()
