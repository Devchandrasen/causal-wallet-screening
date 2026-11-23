"""Recompute saved metrics and render charts from the verified results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from plot_results import plot_bitcoin_results
from reconstruct_wallet_experiments import evaluate
from audit_utils import sha256, save_json, environment

METRICS=['ap','precision','recall','f1','roc_auc','brier','p_at_1pct']


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('analysis/locked_20261002'))
    p.add_argument('--bundle',type=Path,default=Path('revision_bundle'));p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args();root=args.root
    rows=[];validation_checks=[]
    def add(frame,metadata,counts,expected=None,prefix=False):
        threshold=float(frame.threshold.iloc[0])
        result=evaluate(frame.label.to_numpy(),frame.score.to_numpy(),threshold)
        if expected is not None:
            for key in METRICS+['threshold']:
                assert np.isclose(result[key],float(expected[key]),rtol=2e-6,atol=1e-7),(metadata,key,result[key],expected[key])
            validation_checks.append({'dataset':metadata['dataset'],'model':metadata['model'],'features':metadata['feature_set'],'seed':metadata['seed'],'metrics_recomputed':True})
        rows.append({**metadata,'train_count':counts[0],'validation_count':counts[1],'test_count':len(frame),
                     'test_illicit':int(frame.label.sum()),'validation_threshold':threshold,**result})
    counts_csv=pd.read_csv(root/'primary'/'cohort_counts.csv').set_index('split')
    counts=[int(counts_csv.loc[s,'size']) for s in ['train','validation','test']]
    manifest=json.loads((root/'primary'/'manifest.json').read_text())
    primary=pd.read_csv(root/'primary'/'model_metrics.csv')
    predictions=pd.read_parquet(root/'primary'/'test_predictions.parquet')
    for _,metric in primary.iterrows():
        frame=predictions[(predictions.learner==metric.learner)&(predictions.seed==metric.seed)&(predictions.features==metric.features)]
        add(frame,{'dataset':'Elliptic++','task':'wallet H4','model':metric.learner,'feature_set':metric.features,'seed':metric.seed,
                   'run_timestamp':manifest['run_timestamp'],'configuration_hash':manifest['configuration_hash']},counts,metric)
    neural_frames=[]
    mlp_dir=root/'mlp_sensitivity'
    if (mlp_dir/'manifest.json').exists():
        mlp_metrics=pd.read_csv(mlp_dir/'metrics.csv');mlp_preds=pd.read_parquet(mlp_dir/'test_predictions.parquet')
        for _,metric in mlp_metrics.iterrows():
            frame=mlp_preds[(mlp_preds.seed==metric.seed)&(mlp_preds.features==metric.features)]
            add(frame,{'dataset':'Elliptic++','task':'wallet H4','model':'MLP','feature_set':metric.features,'seed':metric.seed,
                'run_timestamp':metric.run_timestamp,'configuration_hash':metric.configuration_hash,'elapsed_seconds':metric.elapsed_seconds},counts,metric)
    elif not args.allow_partial:
        raise RuntimeError('Incomplete tabular MLP sensitivity')
    for directory in sorted((root/'neural').glob('*')):
        if not (directory/'manifest.json').exists():
            if args.allow_partial:continue
            raise RuntimeError(f'Incomplete neural run: {directory}')
        metric=pd.read_csv(directory/'metrics.csv').iloc[0]
        m=json.loads((directory/'manifest.json').read_text())
        frame=pd.read_parquet(directory/'test_predictions.parquet')
        metadata={'dataset':'Elliptic++','task':'wallet H4','model':metric.model,'feature_set':metric.variant,
            'seed':metric.seed,'max_tokens':metric.max_tokens,'run_timestamp':metric.run_timestamp,'configuration_hash':m['configuration_hash'],
            'elapsed_seconds':metric.elapsed_seconds,'parameter_count':metric.parameter_count}
        add(frame,metadata,counts,metric)
        prefix=frame.copy();prefix['score']=prefix.prefix_score;prefix['threshold']=prefix.prefix_threshold
        add(prefix,{**metadata,'task':'wallet H2 prefix'},counts,{k:metric['prefix_'+k] for k in METRICS+['threshold']})
        neural_frames.append(metric)
    neural=pd.DataFrame(neural_frames)
    if not args.allow_partial:
        assert len(neural) == 21, f'Expected 21 completed TET runs, found {len(neural)}'
        for cap in [8,16,32]:
            selected=neural[(neural.variant=='pc_tet_activity_sna')&(neural.max_tokens==cap)]
            assert set(selected.seed)=={13,42,97}, f'Missing cap {cap} seeds'
        for family in ['ego','tgat']:
            complete=[d for d in (root/family).glob('seed*') if (d/'manifest.json').exists()]
            assert len(complete)==3, f'Expected three completed {family} runs'
    neural.to_csv(root/'neural_run_metrics.csv',index=False)
    for directory in sorted((root/'ego').glob('seed*')):
        if not (directory/'manifest.json').exists():continue
        metric_table=pd.read_csv(directory/'ego_model_metrics.csv')
        frames=pd.read_parquet(directory/'ego_test_predictions.parquet')
        m=json.loads((directory/'manifest.json').read_text())
        for _,metric in metric_table.iterrows():
            frame=frames[frames.variant==metric.variant]
            add(frame,{'dataset':'Elliptic++','task':'wallet H4','model':'CausalEgoSAGE','feature_set':metric.variant,'seed':metric.seed,
                'run_timestamp':metric.run_timestamp,'configuration_hash':m['configuration_hash'],
                'elapsed_seconds':metric.elapsed_seconds,'parameter_count':metric.parameter_count},counts,metric)
    for directory in sorted((root/'tgat').glob('seed*')):
        if not (directory/'manifest.json').exists():continue
        metric=pd.read_csv(directory/'metrics.csv').iloc[0]
        add(pd.read_parquet(directory/'test_predictions.parquet'),{'dataset':'Elliptic++','task':'wallet H4','model':'TGAT (causal adaptation)',
            'feature_set':'activity_sna + two-hop events','seed':metric.seed,'run_timestamp':metric.run_timestamp,
            'configuration_hash':metric.configuration_hash,'elapsed_seconds':metric.elapsed_seconds,'parameter_count':metric.parameter_count},counts,metric)
    ext=pd.read_csv(root/'external'/'real_cats_external_metrics.csv')
    extpred=pd.read_parquet(root/'external'/'test_predictions.parquet')
    extmanifest=json.loads((root/'external'/'manifest.json').read_text())
    extcounts=[extmanifest['train_count'],extmanifest['validation_count'],extmanifest['external_rows']]
    for _,metric in ext.iterrows():
        frame=extpred[(extpred.learner==metric.learner)&(extpred.seed==metric.seed)&(extpred.features==metric.features)]
        add(frame,{'dataset':'Real-CATS to Sup-CATS','task':'completed-profile transfer','model':metric.learner,'feature_set':metric.features,'seed':metric.seed,
            'run_timestamp':metric.run_timestamp,'configuration_hash':metric.configuration_hash,'elapsed_seconds':metric.elapsed_seconds},extcounts,metric)
    tx=pd.read_csv(root/'transactions'/'metrics.csv')
    txpred=pd.read_parquet(root/'transactions'/'test_predictions.parquet')
    txcounts=pd.read_csv(root/'transactions'/'cohort_counts.csv').set_index('split')
    for _,metric in tx.iterrows():
        frame=txpred[(txpred['view']==metric['view'])&(txpred.seed==metric.seed)&(txpred.features==metric.features)]
        add(frame,{'dataset':metric['view'],'task':'transaction creation','model':'XGBoost','feature_set':metric.features,'seed':metric.seed,
            'run_timestamp':metric.run_timestamp,'configuration_hash':metric.configuration_hash},[int(txcounts.loc[s,'size']) for s in ['train','validation','test']],metric)
    for _,metric in pd.read_csv(root/'horizons'/'metrics.csv').iterrows():
        directory=root/'horizons'/f'H{int(metric.horizon)}'
        c=pd.read_csv(root/'horizons'/'cohort_counts.csv').set_index('horizon').loc[metric.horizon]
        add(pd.read_parquet(directory/f'{metric.features}_test_predictions.parquet'),{'dataset':'Elliptic++','task':f'paired-wallet H{int(metric.horizon)}',
            'model':'XGBoost','feature_set':metric.features,'seed':42,'run_timestamp':manifest['run_timestamp'],
            'configuration_hash':sha256(directory/'wallet_samples.parquet')},[int(c['train']),int(c.validation),int(c.test)],metric)
    calibration=pd.read_csv(root/'controls'/'calibration_metrics.csv').iloc[0]
    add(pd.read_parquet(root/'controls'/'platt_test_predictions.parquet'),{'dataset':'Elliptic++','task':'wallet H4','model':'XGBoost + validation Platt',
        'feature_set':'activity_sna','seed':42,'run_timestamp':manifest['run_timestamp'],'configuration_hash':sha256(root/'controls'/'platt_model.joblib')},counts,calibration)
    permutation=pd.read_csv(root/'controls'/'label_permutation_metrics.csv')
    perm_pred=pd.read_parquet(root/'controls'/'label_permutation_test_predictions.parquet')
    for _,metric in permutation.iterrows():
        add(perm_pred[perm_pred.seed==metric.seed],{'dataset':'Elliptic++','task':'wallet H4 label shuffle','model':'XGBoost','feature_set':'activity_sna',
            'seed':metric.seed,'run_timestamp':manifest['run_timestamp'],'configuration_hash':sha256(root/'controls'/'manifest.json')},counts,metric)
    recency=pd.read_csv(root/'primary'/'recency_weighting.csv')
    rp=pd.read_parquet(root/'primary'/'recency_test_predictions.parquet')
    for _,metric in recency.iterrows():
        add(rp[rp.decay==metric.decay],{'dataset':'Elliptic++','task':'wallet H4 recency','model':'XGBoost','feature_set':'activity_sna','seed':42,
            'recency_lambda':metric.decay,'run_timestamp':manifest['run_timestamp'],'configuration_hash':manifest['configuration_hash']},counts,metric)
    master=pd.DataFrame(rows);master.to_csv(root/'MASTER_RESULTS.csv',index=False)
    save_json(root/'METRIC_VERIFICATION.json',{'verified_rows':len(validation_checks),'checks':validation_checks,'environment':environment()})
    summary=master.groupby(['dataset','task','model','feature_set','max_tokens'],dropna=False)[METRICS].agg(['mean','std'])
    summary.to_csv(root/'SUMMARY_RESULTS.csv')
    print(f'Verified {len(validation_checks)} metric rows from saved predictions',flush=True)
    # Verify token truncation by class and split, with pair-event weighted retention.
    samples=pd.read_parquet(root/'primary'/'wallet_samples.parquet')
    pairs=pd.read_parquet(root/'primary'/'neural_views_v2'/'full_pairs.parquet')
    pairs=pairs.sort_values(['address','pair_total','relative_first','counterparty'],ascending=[True,False,True,True],kind='stable')
    pairs['rank']=pairs.groupby('address').cumcount()
    total=pairs.groupby('address').agg(counterparties=('pair_total','size'),events=('pair_total','sum'))
    token_rows=[]
    for cap in [8,16,32]:
        retained=pairs[pairs['rank']<cap].groupby('address').pair_total.sum()
        data=samples[['address','label','split']].merge(total,on='address',how='left').fillna(0)
        data['retained']=data.address.map(retained).fillna(0)
        for (split,label),group in data.groupby(['split','label']):
            token_rows.append({'cap':cap,'split':split,'label':label,'wallets':len(group),'over_cap_fraction':float((group.counterparties>cap).mean()),
                               'pair_event_retention':float(group.retained.sum()/group.events.sum()),
                               'pair_event_count':float(group.events.sum()),'retained_event_count':float(group.retained.sum())})
    token_audit=pd.DataFrame(token_rows);token_audit.to_csv(root/'TOKEN_CAP_AUDIT.csv',index=False)
    plot_bitcoin_results(master, args.bundle / 'figures')


if __name__=='__main__':main()
