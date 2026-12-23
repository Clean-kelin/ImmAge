"""Mouse-level evaluation and contribution summaries, kept separate from model selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data import ARTIFACTS
from .modeling import FEATURE_KEY, PREDICTION_KEY
from .provenance import save_artifact, verify_artifact, write_json, sha256


def metrics(frame):
    y, pred = frame.true_age.to_numpy(), frame.predicted_age.to_numpy()
    error = pred-y
    denominator = np.sum((y-y.mean())**2)
    return {'n_predictions':len(frame),'n_mice':int(frame.mouse_id.nunique()),
            'mae':float(np.mean(np.abs(error))),'rmse':float(np.sqrt(np.mean(error**2))),
            'r2':float(1-np.sum(error**2)/denominator) if denominator else None}


def cluster_interval(values, draws, seed):
    values = np.asarray(values,float)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0,len(values),size=(draws,len(values)))].mean(1)
    return np.quantile(samples,[.025,.975]).tolist()


def source_predictions(source):
    source = Path(source).resolve()
    manifest = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='complete' or manifest['command'] not in ('fit','ensemble'):
        raise ValueError(f'Not a completed fit/ensemble run: {source}')
    verify_artifact(source/'predictions.csv')
    return pd.read_csv(source/'predictions.csv',dtype={'mouse_id':str}), manifest


def summarize(config, run, source_runs):
    frames, local = [], []
    expected_hashes = None
    for source in source_runs:
        source = Path(source).resolve()
        p, manifest = source_predictions(source)
        h = json.loads((source/'input_artifacts.json').read_text(encoding='utf-8'))
        if expected_hashes is not None and any(expected_hashes[key]!=h[key] for key in expected_hashes.keys() & h.keys()):
            raise ValueError('Cannot compare runs from different processed inputs/folds')
        expected_hashes = {**(expected_hashes or {}),**h}
        frames.append(p)
        for path in source.glob('jobs/*/*/*/local_contributions.csv.gz'):
            verify_artifact(path)
            local.append(pd.read_csv(path,dtype={'mouse_id':str},keep_default_na=False))
    frame = pd.concat(frames,ignore_index=True)
    if frame.duplicated(PREDICTION_KEY).any():
        raise ValueError('Overlapping predictions across source runs; select one result per model/split')
    folds = pd.read_csv(ARTIFACTS/'cv/folds_mouse_level.csv',dtype={'mouse_id':str})
    if expected_hashes['cv/folds_mouse_level.csv'] != sha256(ARTIFACTS/'cv/folds_mouse_level.csv'):
        raise ValueError('Current frozen folds differ from run folds')
    merged = frame.merge(folds[['repeat','outer_fold','mouse_id','role']],on=['repeat','outer_fold','mouse_id'],validate='many_to_one')
    if len(merged)!=len(frame) or not merged.role.eq('test').all():
        raise ValueError('Non-test or unknown prediction identity')
    summary = []
    total_expected = len(set(folds.mouse_id))*config['cv']['repeats']*len(config['core_organs'])
    for name,g in frame.groupby('model'):
        summary.append({'model':name,'organ':'overall','full_protocol_complete':len(g)==total_expected,**metrics(g)})
        for organ,part in g.groupby('organ'):
            summary.append({'model':name,'organ':organ,
                            'full_protocol_complete':len(part)==len(set(folds.mouse_id))*config['cv']['repeats'],**metrics(part)})
    pd.DataFrame(summary).to_csv(run/'metrics.csv',index=False)
    paired = []
    if 'pb_en' in set(frame.model):
        pb = frame[frame.model=='pb_en'].copy()
        for name,g in frame[frame.model!='pb_en'].groupby('model'):
            keys = ['repeat','outer_fold','mouse_id','organ']
            m = g.merge(pb[keys+['predicted_age','true_age']],on=keys,suffixes=('','_pb'),validate='one_to_one')
            if len(m)!=len(g) or not np.allclose(m.true_age,m.true_age_pb):
                raise ValueError(f'PB baseline does not cover all comparisons for {name}')
            m['delta'] = np.abs(m.predicted_age-m.true_age)-np.abs(m.predicted_age_pb-m.true_age)
            for organ,part in [('overall',m)]+list(m.groupby('organ')):
                a = part.groupby('mouse_id').delta.mean().to_numpy()
                ci = cluster_interval(a,config['statistics']['bootstrap_draws'],config['statistics']['seed'])
                paired.append({'model':name,'organ':organ,'n_mice':len(a),'delta_mae_mouse_mean':float(a.mean()),
                               'ci_low':ci[0],'ci_high':ci[1],
                               'inference_scope':'conditional on stored CV predictions; not retraining or model-selection uncertainty'})
    pd.DataFrame(paired).to_csv(run/'paired_mouse_intervals.csv',index=False)
    if local:
        local = pd.concat(local,ignore_index=True)
        keys = ['repeat','outer_fold','mouse_id','organ','model']+FEATURE_KEY
        if local.duplicated(keys).any():
            raise ValueError('Duplicate local contribution')
        averaged = average_repeats(frame,local)
        averaged.to_csv(run/'mouse_average_contributions.csv.gz',index=False,compression='gzip')
        feature_global(frame,averaged).to_csv(run/'global_feature_importance.csv',index=False)
        branches = averaged.groupby(['mouse_id','organ','model','branch']).contribution_months.sum().reset_index()
        branches.to_csv(run/'mouse_branch_contributions.csv',index=False)
    write_json(run/'summary_definition.json',{'source_runs':[str(Path(p).resolve()) for p in source_runs],
               'full_protocol_expected_predictions_per_model':total_expected,
               'global_importance':'mean across mice of absolute repeat-averaged ensemble contribution; absent features count as zero',
               'intervals':'mouse-cluster bootstrap of stored paired errors; exploratory organ comparisons without multiplicity claims'})
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    for path in list(run.glob('*.csv'))+list(run.glob('*.csv.gz')):
        save_artifact(path,run)


def average_repeats(predictions,local):
    # Divide by every observed repeat prediction for that mouse, including repeats where a feature is absent.
    denominator = predictions.groupby(['mouse_id','organ','model']).size().rename('n_repeats_observed')
    keys = ['mouse_id','organ','model']+FEATURE_KEY
    averaged = local.groupby(keys,dropna=False).contribution_months.sum().reset_index()
    averaged = averaged.merge(denominator,on=['mouse_id','organ','model'],validate='many_to_one')
    averaged['contribution_months'] /= averaged.n_repeats_observed
    return averaged


def feature_global(predictions,averaged):
    frame = averaged.copy()
    frame['absolute_contribution'] = np.abs(frame.contribution_months)
    denominator = predictions.groupby(['organ','model']).mouse_id.nunique().rename('n_mice')
    keys = ['organ','model']+FEATURE_KEY
    out = frame.groupby(keys,dropna=False).agg(sum_abs=('absolute_contribution','sum'),sum_signed=('contribution_months','sum')).reset_index()
    out = out.merge(denominator,on=['organ','model'],validate='many_to_one')
    out['global_importance_months'] = out.sum_abs/out.n_mice
    out['mean_signed_contribution_months'] = out.sum_signed/out.n_mice
    return out.drop(columns=['sum_abs','sum_signed']).sort_values(['organ','model','global_importance_months'],ascending=[True,True,False])


def pathways(config,run,source_run,gmt,id_type):
    source_run, gmt = Path(source_run).resolve(),Path(gmt).resolve()
    manifest = json.loads((source_run/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='complete' or manifest['command']!='summarize':
        raise ValueError('Pathways requires a completed summarize run')
    path = source_run/'mouse_average_contributions.csv.gz'
    verify_artifact(path)
    local = pd.read_csv(path,dtype={'mouse_id':str},keep_default_na=False)
    local = local[local.branch=='expression']
    gene_sets = {}
    for line in gmt.read_text(encoding='utf-8-sig').splitlines():
        fields = line.split('\t')
        if len(fields)<3:
            raise ValueError('GMT requires name, description, genes separated by tabs')
        name = fields[0]
        if name in gene_sets:
            raise ValueError(f'Duplicate pathway {name}')
        gene_sets[name] = set(fields[2:])
    rows, coverage = [], []
    for organ,part in local.groupby('organ'):
        input_npz = ARTIFACTS/'pseudobulk'/f'{organ}.npz'
        verify_artifact(input_npz)
        with np.load(input_npz,allow_pickle=False) as data:
            universe = set(data['gene_id' if id_type=='gene_id' else 'gene_symbol'])
        for name,genes in gene_sets.items():
            measured = genes & universe
            chosen = part[part[id_type].isin(genes)]
            coverage.append({'organ':organ,'pathway':name,'n_set_members':len(genes),
                             'n_measured_members':len(measured),'n_contributing_members':chosen[id_type].nunique()})
            if chosen.empty:
                continue
            grouped = chosen.groupby(['mouse_id','organ','model','cell_type']).contribution_months.sum().reset_index()
            grouped['pathway'] = name
            rows.append(grouped)
    pd.DataFrame(coverage).to_csv(run/'pathway_coverage.csv',index=False)
    if rows:
        result = pd.concat(rows,ignore_index=True)
        result.to_csv(run/'mouse_pathway_contributions.csv',index=False)
        counts = local.groupby(['organ','model']).mouse_id.nunique().rename('n_mice')
        result['absolute_contribution'] = np.abs(result.contribution_months)
        global_ = result.groupby(['organ','model','cell_type','pathway']).absolute_contribution.sum().reset_index()
        global_ = global_.merge(counts,on=['organ','model'],validate='many_to_one')
        global_['importance_months'] = global_.absolute_contribution/global_.n_mice
        global_.drop(columns='absolute_contribution').to_csv(run/'global_pathway_importance.csv',index=False)
    write_json(run/'pathway_definition.json',{'source_run':str(source_run),'gmt':str(gmt),'gmt_sha256':sha256(gmt),
               'id_type':id_type,'method':'descriptive sum of out-of-sample gene contributions within pathway and cell type',
               'limitations':['overlapping pathways double-count genes across pathways',
                             'not enrichment significance or biochemical activation',
                             'large pathways may accumulate more contribution',
                             'this stage does not estimate bootstrap pathway-rank stability; member contribution records retained upstream']})
    for path in list(run.glob('*.csv')):
        save_artifact(path,run)
