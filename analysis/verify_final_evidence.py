"""Check the archived results, fresh score records, and final numerical evidence."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import brier_score_loss

from audit_reproduce import digest_array
from audit_utils import sha256
from mandatory_revision import FEATURES, LIFETIME, SHAPE, components, threshold_sensitivity
from reconstruct_wallet_experiments import (
    ACTIVITY, SNA, evaluate, load_raw, pair_features, select_f1_threshold,
)


SCORES = ['ap', 'f1', 'precision', 'recall', 'roc_auc', 'brier', 'p_at_1pct', 'threshold']
METRIC_KEYS = ['dataset', 'learner', 'features', 'seed']
ORDER = ['learner', 'features', 'seed', 'address']


def load_eth_scores(path):
    return pd.concat([pd.read_parquet(path / f'{split}_predictions.parquet').assign(split=split)
                      for split in ('validation', 'test')], ignore_index=True)


def compare_csv(current, regenerated, keys):
    a, b = [pd.read_csv(path).sort_values(keys).reset_index(drop=True) for path in (current, regenerated)]
    pd.testing.assert_frame_equal(a, b, rtol=0, atol=5e-13)


def threshold_grid(labels, scores):
    unique = np.unique(scores)
    grid = unique if len(unique) <= 4000 else np.quantile(scores, np.linspace(0, 1, 4001))
    grid = np.unique(grid)
    order = np.argsort(scores)
    i = np.searchsorted(scores[order], grid, side='left')
    trailing_positive = np.r_[np.cumsum(labels[order][::-1])[::-1], 0]
    hit = trailing_positive[i]
    count = len(labels) - i
    return grid, 2 * hit / np.maximum(count + labels.sum(), 1)


def verify_thresholds(all_scores, metrics, dataset, case):
    selected_values, sweep = [], []
    topology = 'first_step' if dataset == 'Bitcoin' else 'first_timestamp'
    first_ids = {}
    for split in ('validation', 'test'):
        first_ids[split] = None
    for (learner, arm, seed), group in all_scores.groupby(ORDER[:3], sort=False):
        validation = group.loc[group.split.eq('validation')]
        test = group.loc[group.split.eq('test')]
        for name, part in [('validation', validation), ('test', test)]:
            ident = part[['address', 'label', topology]].reset_index(drop=True)
            assert part.address.is_unique
            if first_ids[name] is None:
                first_ids[name] = ident
            else:
                pd.testing.assert_frame_equal(ident, first_ids[name], check_exact=True)
        assert not set(validation.address).intersection(test.address)
        dtype = np.float32 if learner == 'XGBoost' else np.float64
        vs, ys = validation.score.to_numpy(dtype=dtype), validation.label.to_numpy()
        ts, yt = test.score.to_numpy(dtype=dtype), test.label.to_numpy()
        threshold = select_f1_threshold(ys, vs)
        np.testing.assert_array_equal(group.threshold, np.repeat(threshold, len(group)))
        grid, values = threshold_grid(ys, vs)
        at_threshold = np.flatnonzero(grid == threshold)
        assert len(at_threshold) == 1 and abs(values[at_threshold[0]] - values.max()) < 1e-14
        # The audit computes the chosen point from validation before evaluating test.
        archived = metrics.loc[metrics.learner.eq(learner) & metrics.features.eq(arm) & metrics.seed.eq(seed)]
        assert len(archived) == 1
        result = evaluate(yt, ts, threshold)
        np.testing.assert_allclose([result[field] for field in SCORES],
                                   [archived.iloc[0][field] for field in SCORES], rtol=0, atol=5e-13)
        ranked = np.argsort(-ts, kind='mergesort')
        k = int(np.ceil(len(ts) * .01))
        hits = int(yt[ranked[:k]].sum())
        alerts = ts >= threshold
        selected_values.append({'dataset': dataset, 'role': case, 'learner': learner, 'features': arm,
                                'seed': seed, 'threshold': threshold, 'validation_f1': values[at_threshold[0]],
                                'maximum_validation_f1': values.max(), 'validation_f1_gap': 0.,
                                'selected_in_validation': True, 'test_positive': int(yt.sum()),
                                'test_alerts': int(alerts.sum()), 'test_true_positives': int(yt[alerts].sum()),
                                'top_k': k, 'top_k_true_positives': hits, 'recall_at_k': hits / yt.sum(),
                                'validation_score_sha256': digest_array(vs), 'test_score_sha256': digest_array(ts)})
        if dataset == 'Bitcoin' and learner == 'XGBoost' and arm == 'activity_sna':
            # Match the archived sweep, which compares the saved, promoted scores
            # to float64 cut points. The selected operating point uses the native
            # score dtype in the model metrics and is checked above.
            for cut, value in zip(grid, values):
                if value < values.max() - .01:
                    continue
                selected = test.score.to_numpy() >= cut
                count, tp = int(selected.sum()), int(yt[selected].sum())
                sweep.append({'seed': seed, 'threshold': cut, 'validation_f1': value,
                              'maximum_validation_f1': values.max(), 'validation_f1_gap': values.max()-value,
                              'selected_in_validation': bool(cut == threshold), 'test_alerts': count,
                              'precision': tp/count if count else 0., 'recall': tp/yt.sum(),
                              'f1': 2*tp/(count+yt.sum())})
    return pd.DataFrame(selected_values), pd.DataFrame(sweep)


def check_features(data, frame, original_scores):
    tx_time, _, inputs, outputs = load_raw(data)
    wallet = frame[['address', 'cutoff', 'split']]
    tx_side = {
        'in': inputs.groupby('txId')['input_address'].agg(set),
        'out': outputs.groupby('txId')['output_address'].agg(set),
    }
    tx_step = tx_time.set_index('txId')['Time step'].to_dict()
    addressed = pd.concat([inputs[['txId', 'input_address']].rename(columns={'input_address': 'address'}),
                           outputs[['txId', 'output_address']].rename(columns={'output_address': 'address'})],
                          ignore_index=True).drop_duplicates()
    incidents = addressed.merge(wallet, on='address', validate='many_to_one')
    incidents['step'] = incidents.txId.map(tx_step)
    late = incidents.loc[incidents.step.gt(incidents.cutoff) & incidents.split.eq('test'), 'address'].unique()
    indexed = frame.set_index('address')
    pair_val = indexed.loc[indexed.split.eq('test'), SNA].to_numpy()
    late_val = indexed.loc[indexed.split.eq('test'), LIFETIME].to_numpy()
    changed = indexed.loc[indexed.split.eq('test')].index[np.any(pair_val != late_val, axis=1)]
    assert set(late) == set(changed) and len(changed) == 403
    visible = incidents.loc[incidents.step.le(incidents.cutoff)]
    # Count incidence-list address sets directly, then aggregate once per wallet/transaction.
    shape = visible.assign(inputs=visible.txId.map(tx_side['in'].map(len)).fillna(0),
                           outputs=visible.txId.map(tx_side['out'].map(len)).fillna(0))
    shape = shape.groupby('address').agg(mean_inputs=('inputs', 'mean'), max_inputs=('inputs', 'max'),
                                         mean_outputs=('outputs', 'mean'), max_outputs=('outputs', 'max'))
    np.testing.assert_array_equal(shape.loc[indexed.index, SHAPE], indexed[SHAPE])
    # Reconstruct projected counts independently for every changed test wallet and
    # a deterministic sample from each split. Matching after-cutoff feature values
    # must come from the same transaction projection rather than a second model.
    chosen = set(changed)
    for _, group in indexed.groupby('split'):
        chosen.update(group.sort_index().iloc[::max(1, len(group)//130)].index)
    for address, rows in incidents.loc[incidents.address.isin(chosen)].groupby('address'):
        cutoff = int(indexed.loc[address, 'cutoff'])
        for endpoint, cols in [(cutoff, SNA), (int(tx_time['Time step'].max()), LIFETIME)]:
            incoming, outgoing = Counter(), Counter()
            for tx_id in rows.loc[rows.step.le(endpoint), 'txId']:
                a, b = tx_side['in'].get(tx_id, set()), tx_side['out'].get(tx_id, set())
                if address in b:
                    incoming.update(a - {address})
                if address in a:
                    outgoing.update(b - {address})
            by_dir = (incoming, outgoing)
            totals = [sum(counter.values()) for counter in by_dir]
            distinct = [len(counter) for counter in by_dir]
            union = len(incoming.keys() | outgoing.keys())
            reciprocal = len(incoming.keys() & outgoing.keys())
            repeat = [1 - d/max(1, n) if union else 0 for d, n in zip(distinct, totals)]
            maxima = [max(counter.values(), default=0)/max(1, n) for counter, n in zip(by_dir, totals)]
            features = [*distinct, union, *totals, *repeat, reciprocal, reciprocal/max(1, union),
                        *maxima, union/max(1, sum(totals))]
            np.testing.assert_allclose(features, indexed.loc[address, cols].to_numpy(dtype=float), rtol=0, atol=1e-14)
    # Verify component diagnostics using a sparse bipartite address–transaction graph.
    reference = original_scores.loc[
        original_scores.split.eq('test') & original_scores.learner.eq('XGBoost') &
        original_scores.seed.eq(42) & original_scores.features.eq('activity')]
    test = visible.loc[visible.split.eq('test')]
    wallet_code = pd.Series(np.arange(len(reference)), index=reference.address)
    u = test.address.map(wallet_code).to_numpy()
    t, tx_labels = pd.factorize(test.txId)
    v = t + len(reference)
    n = len(reference) + len(tx_labels)
    graph = coo_matrix((np.ones(len(u), dtype='int8'), (u, v)), shape=(n, n)).tocsr()
    _, membership = connected_components(graph, directed=False)
    independent = membership[:len(reference)]
    implementation = components(reference, visible)
    pairs = pd.DataFrame({'a': independent, 'b': implementation}).drop_duplicates()
    assert len(pairs) == pairs.a.nunique() == pairs.b.nunique()
    sizes = np.bincount(independent)
    positives = np.bincount(independent, weights=reference.label)
    return {'structural_activity_exact_wallets': len(shape), 'independent_counterparty_wallets': len(chosen),
            'changed_test_wallets': len(changed), 'test_components': len(pairs),
            'positive_components': int(np.count_nonzero(positives)),
            'largest_wallet_share': sizes.max()/len(reference),
            'largest_positive_share': positives.max()/reference.label.sum()}


def reconcile(repository, originals, package):
    old_bitcoin = pd.read_csv(repository/'results/MASTER_RESULTS.csv')
    old_bitcoin = (old_bitcoin.loc[old_bitcoin.task.eq('wallet H4') & old_bitcoin.model.isin(['XGBoost', 'HGB'])]
                   .rename(columns={'model': 'learner', 'feature_set': 'features'}).assign(dataset='Bitcoin'))
    old_eth = pd.read_csv(repository/'results/ethereum_56day/MASTER_EXTERNAL_RESULTS.csv')
    old_eth = (old_eth.loc[old_eth.view.eq('full') & old_eth.model.isin(['XGBoost', 'MLP'])]
               .rename(columns={'model': 'learner'}).assign(dataset='Ethereum'))
    historical = pd.concat([old_bitcoin, old_eth], ignore_index=True)
    current = pd.concat([originals['Bitcoin'].assign(dataset='Bitcoin'), originals['Ethereum'].assign(dataset='Ethereum')])
    compare = historical[METRIC_KEYS+SCORES].merge(current[METRIC_KEYS+SCORES], on=METRIC_KEYS,
                                                   how='outer', suffixes=('_historical', '_current'),
                                                   indicator=True, validate='one_to_one')
    assert (compare._merge == 'left_only').sum() == 0
    compare['status'] = np.where(compare._merge.eq('both'), 'paired historical and current', 'new current result')
    for metric in SCORES:
        compare[metric+'_delta_current_minus_historical'] = compare[metric+'_current'] - compare[metric+'_historical']
    compare.drop(columns='_merge').sort_values(METRIC_KEYS).to_csv(package/'numerical_reconciliation.csv', index=False)
    rows = []
    group = METRIC_KEYS[:-1]
    for era, results in [('historical', historical), ('current', current)]:
        for match, arm in results.groupby(group):
            info = dict(zip(group, match))
            seeds = ','.join(str(int(s)) for s in sorted(arm.seed))
            for metric in SCORES:
                rows.append({**info, 'era': era, 'metric': metric, 'mean': arm[metric].mean(), 'sample_sd': arm[metric].std(),
                             'n_seeds': len(arm), 'seeds': seeds})
    pd.DataFrame(rows).to_csv(package/'aggregate_reconciliation.csv', index=False)
    return historical, current, {'paired_rows': int(compare._merge.eq('both').sum()),
                                 'new_current_rows': int(compare._merge.eq('right_only').sum())}


def verify_probes(probes, historical, current, selected, all_scores, out):
    rows = pd.concat([pd.read_csv(file) for file in sorted(probes.glob('*.csv'))], ignore_index=True)
    rows['dataset'] = rows.dataset.str.capitalize()
    rows.to_csv(out/'xgboost_controlled_runs.csv', index=False)
    key = ['dataset', 'seed', 'features']
    report = {}
    for profile, reference in [('historical_recipe', historical), ('current_recipe', current)]:
        cases = rows.loc[rows.profile.eq(profile)]
        canonical = reference.loc[reference.learner.eq('XGBoost') & reference.features.isin(['activity','activity_sna'])]
        merged = cases.merge(canonical, on=key, suffixes=('_probe', '_reference'), validate='one_to_one')
        assert len(merged) == 12
        report[profile+'_max_abs_difference_by_dataset'] = {}
        report[profile+'_max_abs_difference_by_metric'] = {}
        for dataset, pairs in merged.groupby('dataset'):
            delta = np.abs(pairs[[m+'_probe' for m in SCORES]].to_numpy() -
                           pairs[[m+'_reference' for m in SCORES]].to_numpy())
            report[profile+'_max_abs_difference_by_dataset'][dataset] = float(delta.max())
            report[profile+'_max_abs_difference_by_metric'][dataset] = dict(zip(SCORES, delta.max(axis=0).tolist()))
        if profile == 'current_recipe':
            hashes = rows.loc[rows.profile.eq(profile)].merge(
                selected.loc[selected.learner.eq('XGBoost')], on=key, suffixes=('_probe','_recorded'))
            for field in ('test_score_sha256', 'validation_score_sha256'):
                assert hashes[field+'_probe'].equals(hashes[field+'_recorded'])
            report['current_score_digests_matched'] = len(hashes)
    score_fields = ['test_score_sha256','validation_score_sha256']
    targeted = rows.loc[rows.seed.eq(97) & rows.features.eq('activity_sna')]
    assertions = {
        'Bitcoin': {
            'current_recipe': ['current_numpy_target','only_estimator_six','only_openmp_six','default_estimator_six_env'],
        },
        'Ethereum': {'current_recipe': ['only_openmp_six'], 'historical_recipe': ['only_blas_six']},
    }
    for dataset, comparisons in assertions.items():
        test_rows = targeted.loc[targeted.dataset.eq(dataset)].set_index('profile')
        for reference, profiles in comparisons.items():
            for profile in profiles:
                pd.testing.assert_series_equal(test_rows.loc[reference,score_fields],
                                               test_rows.loc[profile,score_fields], check_names=False)
    report['seed97_matching_score_digests'] = assertions
    report['historical_replay_float64_brier_max_abs_difference'] = {}
    for dataset in ('Bitcoin','Ethereum'):
        names = historical.loc[historical.dataset.eq(dataset) & historical.learner.eq('XGBoost')]
        cur = all_scores[dataset]
        example = cur.loc[cur.learner.eq('XGBoost') & cur.features.eq('activity') & cur.seed.eq(97) & cur.split.eq('test')]
        deltas = []
        with np.load(probes/f'{dataset.lower()}_historical_recipe.npz') as predictions:
            for row in names.itertuples(index=False):
                score = predictions[f'test_{int(row.seed)}_{row.features}']
                deltas.append(abs(brier_score_loss(example.label, score.astype('float64')) - row.brier))
        report['historical_replay_float64_brier_max_abs_difference'][dataset] = float(max(deltas))
        assert max(deltas) < 1e-14
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('repository', 'raw', 'current', 'rebuilt', 'audit', 'export'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.export.mkdir(parents=True, exist_ok=True)
    btc, eth = args.current/'bitcoin', args.current/'ethereum'
    rebuilt_btc, rebuilt_eth = args.rebuilt/'bitcoin', args.rebuilt/'ethereum'
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    verified_sources = {p.name: sha256(p) for directory in ('bitcoin','ethereum')
                        for p in sorted((args.raw/directory).iterdir()) if p.is_file()}
    provenance = read(args.repository/'results/PROVENANCE_VERIFICATION.json')
    for row in provenance['raw_source_checks']:
        if row['run_family'] == 'primary':
            assert verified_sources[row['file']] == row['sha256']
    archived_eth = read(args.repository/'results/ethereum_56day/PREPARED.json')
    current_eth, regenerated_eth = read(eth/'PREPARED.json'), read(rebuilt_eth/'PREPARED.json')
    for row in archived_eth['source_records']:
        assert verified_sources[row['archive']] == row['sha256']
    assert verified_sources['phisher_account.txt'] == archived_eth['label_sha256']
    for field in ('sample_sha256', 'source_records', 'cohort_counts'):
        assert archived_eth[field] == current_eth[field] == regenerated_eth[field]
    checkout_scripts = {}
    for field, name in [('adapter_sha256', 'bert4eth_causal_replication.py'),
                        ('protocol_sha256', 'bert4eth_external_protocol.json')]:
        path = args.repository/'analysis'/name
        normalized = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        assert archived_eth[field] == normalized
        working_copy_hash = sha256(path)
        assert current_eth[field] in {normalized, working_copy_hash}
        assert regenerated_eth[field] in {normalized, working_copy_hash}
        checkout_scripts[name] = {'git_lf_sha256': normalized, 'windows_checkout_sha256': regenerated_eth[field]}
    assert sha256(eth/'wallet_samples.parquet') == sha256(rebuilt_eth/'wallet_samples.parquet') == archived_eth['sample_sha256']
    assert verified_sources['wallets_features.csv'] == read(btc/'released_feature_audit.json')['wallet_feature_sha256']
    assert read(btc/'released_feature_audit.json') == read(rebuilt_btc/'released_feature_audit.json')
    bitcoin_scores = pd.read_parquet(btc/'bitcoin_scores.parquet')
    ethereum_scores = load_eth_scores(eth/'tabular')
    pd.testing.assert_frame_equal(bitcoin_scores, pd.read_parquet(rebuilt_btc/'bitcoin_scores.parquet'), check_exact=True)
    pd.testing.assert_frame_equal(ethereum_scores, load_eth_scores(rebuilt_eth/'tabular'), check_exact=True)
    originals = {'Bitcoin': pd.read_csv(btc/'bitcoin_metrics.csv'), 'Ethereum': pd.read_csv(eth/'tabular/metrics.csv')}
    compare_csv(btc/'bitcoin_metrics.csv', rebuilt_btc/'bitcoin_metrics.csv', ORDER[:3])
    compare_csv(eth/'tabular/metrics.csv', rebuilt_eth/'tabular/metrics.csv', ORDER[:3])
    compare_csv(btc/'paired_intervals.csv', rebuilt_btc/'paired_intervals.csv', ['contrast','metric'])
    compare_csv(args.repository/'revision/bitcoin_metrics.csv', btc/'bitcoin_metrics.csv', ORDER[:3])
    compare_csv(args.repository/'revision/ethereum_metrics.csv', eth/'tabular/metrics.csv', ORDER[:3])
    compare_csv(args.repository/'revision/paired_intervals.csv', btc/'paired_intervals.csv', ['contrast','metric'])
    btc_select, sweep = verify_thresholds(bitcoin_scores, originals['Bitcoin'], 'Bitcoin', 'current tables')
    eth_select, _ = verify_thresholds(ethereum_scores, originals['Ethereum'], 'Ethereum', 'current tables')
    selected = pd.concat([btc_select, eth_select], ignore_index=True)
    selected.to_csv(args.export/'selected_thresholds.csv', index=False)
    old_sweep = pd.read_csv(btc/'threshold_sensitivity.csv')
    pd.testing.assert_frame_equal(sweep[old_sweep.columns], old_sweep, rtol=0, atol=5e-13, check_dtype=False)
    check = bitcoin_scores.loc[bitcoin_scores.learner.eq('XGBoost') & bitcoin_scores.features.eq('activity_sna')].copy()
    test = check.split.eq('test')
    check.loc[test, 'label'] = np.random.default_rng(42).permutation(check.loc[test,'label'])
    perturbed = threshold_sensitivity(check)
    pd.testing.assert_frame_equal(old_sweep.iloc[:,:3], perturbed.iloc[:,:3], rtol=0, atol=5e-13)
    sweep.to_csv(args.export/'threshold_sensitivity_extended.csv', index=False)
    historical, current, reconciliation = reconcile(args.repository, originals, args.export)
    probe_report = verify_probes(args.audit/'probes', historical, current, selected,
                                 {'Bitcoin': bitcoin_scores, 'Ethereum': ethereum_scores}, args.export)
    audit_input = pd.read_parquet(args.audit/'evidence/bitcoin_audit_inputs.parquet')
    feature_checks = check_features(args.raw/'bitcoin', audit_input, bitcoin_scores)
    historical_name = '2cf17f1'
    snapshot_paths = ['analysis/reconstruct_wallet_experiments.py', 'analysis/bert4eth_causal_replication.py',
                      'results/MASTER_RESULTS.csv', 'results/ethereum_56day/MASTER_EXTERNAL_RESULTS.csv']
    git_blobs = {}
    local_git = (args.repository/'.git').exists()
    if not local_git:
        saved_blobs = read(args.repository/'verification/historical_git_blobs.json')
    for path in snapshot_paths:
        if local_git:
            historical_blob = subprocess.check_output(
                ['git','-C',str(args.repository),'rev-parse',f'{historical_name}:{path}'], text=True).strip()
        else:
            historical_blob = saved_blobs[path]
        data = (args.repository/path).read_bytes().replace(b'\r\n', b'\n')
        current_blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        assert historical_blob == current_blob
        git_blobs[path] = historical_blob
    (args.export/'historical_git_blobs.json').write_text(json.dumps(git_blobs,indent=2)+'\n',encoding='utf-8')
    summary = {'verified_raw_sources': verified_sources, 'historical_record_paths_byte_identical': snapshot_paths,
               'bitcoin_input_comparison': read(args.audit/'evidence/bitcoin_audit_inputs.json'),
               'ethereum_sample_sha256_matches_historical_record': archived_eth['sample_sha256'],
               'ethereum_script_line_endings': checkout_scripts,
               'regenerated_bitcoin_groups_exact_scores': len(btc_select),
               'regenerated_ethereum_groups_exact_scores': len(eth_select), 'independent_feature_checks': feature_checks,
               'regenerated_bitcoin_moving_block_rows': 9, 'threshold_sweep_rows': len(sweep),
               'test_label_permutation_check': 'validation candidate grid and selection unchanged',
               'reconciliation': reconciliation, 'controlled_probes': probe_report}
    (args.export/'final_verification.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('verified_raw_sources','bitcoin_input_comparison')},indent=2))


if __name__ == '__main__':
    main()
