"""Check released Elliptic++ transaction counts against each wallet cutoff."""

import argparse
import json
from pathlib import Path

import pandas as pd

from audit_utils import sha256
from reconstruct_wallet_experiments import build_wallet_index, load_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, labels, inputs, outputs = load_raw(args.data)
    wallets, events = build_wallet_index(labels, inputs, outputs)
    test = wallets.loc[wallets['split'].eq('test'), ['address', 'cutoff', 'first_step']]
    incident = events.merge(test, on='address', validate='many_to_one')
    total = incident.groupby('address')['txId'].nunique().rename('release_window_tx')
    safe = incident.loc[incident['Time step'] <= incident['cutoff']].groupby('address')['txId'].nunique().rename('cutoff_tx')
    late = incident.groupby('address')['Time step'].max().rename('last_observed_step')
    source = args.data / 'wallets_features.csv'
    columns = ['address', 'Time step', 'total_txs', 'first_block_appeared_in',
               'last_block_appeared_in', 'lifetime_in_blocks']
    released = pd.read_csv(source, usecols=columns, dtype={'address': 'string'}).merge(test, on='address', validate='many_to_one')
    cutoff_rows = (released.loc[released['Time step'] <= released['cutoff']]
                   .sort_values('Time step', kind='stable').drop_duplicates('address', keep='last')
                   .join(total, on='address').join(safe, on='address').join(late, on='address'))
    late_wallets = cutoff_rows.loc[cutoff_rows['last_observed_step'] > cutoff_rows['cutoff']]
    confirmed = late_wallets.loc[late_wallets['total_txs'].eq(late_wallets['release_window_tx']) &
                                 (late_wallets['total_txs'] > late_wallets['cutoff_tx']) &
                                 late_wallets['lifetime_in_blocks'].eq(late_wallets['last_block_appeared_in'] -
                                                                      late_wallets['first_block_appeared_in'])]
    confirmed = confirmed.sort_values(['cutoff', 'address'])
    example_fields = ['Time step', 'first_step', 'cutoff', 'last_observed_step', 'cutoff_tx', 'total_txs', 'lifetime_in_blocks']
    summary = {'wallet_feature_sha256': sha256(source), 'test_wallets': len(test),
               'matched_with_released_row_by_cutoff': len(cutoff_rows),
               'matched_with_post_cutoff_transaction': len(late_wallets),
               'confirmed_count_leakage_with_matching_released_total': len(confirmed),
               'examples': confirmed[example_fields].head(3).to_dict('records')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
