"""Nested EN comparisons, paired bootstrap ensembles, and exact linear contributions."""
import json
from pathlib import Path
import pickle
import warnings
import time
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

from .data import ARTIFACTS, load_organ
from .features import FeatureBuilder
from .provenance import ROOT, save_artifact, verify_artifact, write_json, sha256

PREDICTION_KEY = ['repeat', 'outer_fold', 'mouse_id', 'organ', 'model']
FEATURE_KEY = ['branch', 'cell_type', 'gene_id', 'gene_symbol']


def inputs(config, run, organs=None):
    paths = [ARTIFACTS/'cv/folds_mouse_level.csv', ARTIFACTS/'tables/mouse_organ_master.csv']
    hashes = {p.relative_to(ARTIFACTS).as_posix(): verify_artifact(p)['sha256'] for p in paths}
    folds = pd.read_csv(paths[0], dtype={'mouse_id': str})
    master = pd.read_csv(paths[1], dtype={'mouse_id': str})
    from .cv import validate_splits
    checks, _ = validate_splits(folds, master, config)
    if not all(checks.values()):
        raise ValueError(f'Invalid frozen folds: {checks}')
    for organ in organs or config['core_organs']:
        p = ARTIFACTS/'pseudobulk'/f'{organ}.npz'
        hashes[p.relative_to(ARTIFACTS).as_posix()] = verify_artifact(p)['sha256']
    if config['features'].get('strategy') == 'union_hvg_age_prior':
        for key in ['prior_source', 'prior_manifest', 'prior_matches', 'prior_audit']:
            relative = config['features'][key]
            hashes[relative] = sha256(ROOT / relative)
    write_json(run/'input_artifacts.json', hashes)
    return folds, master, hashes


def preflight(config, run, organs=None, repeat=None, fold=None):
    """Count actual outer-training union panels; no model fitting or test scoring."""
    folds, master, _ = inputs(config, run, organs)
    cohort = sorted(set(folds.mouse_id))
    rows, type_rows = [], []
    for organ in organs or config['core_organs']:
        data = load_organ(organ, cohort)
        ages = master[master.organ == organ].set_index('mouse_id').age_months
        y = ages.reindex(data.mice).to_numpy(float)
        for (r, f), split in folds.groupby(['repeat', 'outer_fold']):
            if (repeat is not None and r != repeat) or (fold is not None and f != fold):
                continue
            train = np.array([data.mouse_position[m] for m in split.loc[split.role == 'train', 'mouse_id']])
            builder = FeatureBuilder(config['features'], 'joint_en').fit(data, train, y)
            table = builder.feature_table()
            expression = table[table.branch == 'expression']
            sources = expression.selection_sources.str.split(';')
            counts = {source: int(sources.apply(lambda value: source in value).sum())
                      for source in ['hvg', 'age', 'prior']}
            row = {'organ': organ, 'repeat': int(r), 'outer_fold': int(f),
                   'n_train_mice': len(train), 'n_cell_types': expression.cell_type.nunique(),
                   'n_expression_features': len(expression), 'n_composition_features': len(table) - len(expression),
                   **{f'n_{key}_features': value for key, value in counts.items()},
                   'n_multisource_features': int(sources.apply(len).gt(1).sum()),
                   'n_unique_expression_genes': expression.gene_id.nunique()}
            rows.append(row)
            for ct, group in expression.groupby('cell_type'):
                type_rows.append({'organ': organ, 'repeat': int(r), 'outer_fold': int(f),
                                  'cell_type': ct, 'n_features': len(group)})
            print(f'Panel {organ} r{r} f{f}: expression={len(expression)}, prior={counts["prior"]}, types={row["n_cell_types"]}', flush=True)
    if not rows:
        raise ValueError('No preflight jobs selected')
    frame = pd.DataFrame(rows)
    frame.to_csv(run/'feature_panel_counts.csv', index=False)
    pd.DataFrame(type_rows).to_csv(run/'feature_panel_counts_by_celltype.csv', index=False)
    summary = frame.groupby('organ').agg(
        n_panels=('n_expression_features', 'size'),
        expression_min=('n_expression_features', 'min'),
        expression_median=('n_expression_features', 'median'),
        expression_max=('n_expression_features', 'max'),
        prior_median=('n_prior_features', 'median')).reset_index()
    summary.to_csv(run/'feature_panel_summary.csv', index=False)
    write_json(run/'scope.json', {'trained_models': 0, 'test_predictions': 0,
               'selection_scope': 'outer training mice only; inner fold isolation verified separately by tests',
               'size_reference_not_cap': 3000})
    for name in ['feature_panel_counts.csv', 'feature_panel_counts_by_celltype.csv', 'feature_panel_summary.csv', 'scope.json']:
        save_artifact(run/name, run)


def en_fit(x, y, alpha, ratio, settings):
    if settings.get('solver', 'coordinate_descent') == 'dual_newton':
        from .dual_en import DualElasticNet
        model = DualElasticNet(alpha, ratio, tol=settings['tol'], max_iter=settings['max_iter'],
                               gradient_tol=settings.get('gradient_tol',1e-9)).fit(x,y)
        return model, model.converged_
    if settings.get('solver', 'coordinate_descent') != 'coordinate_descent':
        raise ValueError('Unknown EN solver')
    model = ElasticNet(alpha=float(alpha), l1_ratio=float(ratio), max_iter=settings['max_iter'],
                       tol=settings['tol'], selection='cyclic', fit_intercept=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    if settings.get('require_dual_gap', False):
        threshold = settings['tol']*float(np.var(y))
        converged &= bool(np.isfinite(model.dual_gap_) and 0 <= model.dual_gap_ <= threshold)
    return model, converged


def select_en(data, y, train, inner_labels, kind, config, checkpoint_dir=None):
    """No fitted feature transform is shared between inner training and validation."""
    if checkpoint_dir is not None and not config['en'].get('require_dual_gap',False):
        raise ValueError('Inner model checkpoints require solver diagnostics')
    prepared, audit = [], []
    for fold in sorted(set(inner_labels)):
        fit = train[inner_labels != fold]
        valid = train[inner_labels == fold]
        if set(data.mice[fit]) & set(data.mice[valid]):
            raise ValueError('Inner mouse overlap')
        builder = FeatureBuilder(config['features'], kind).fit(data, fit, y)
        prepared.append((fold, builder.transform(data, fit), y[fit], builder.transform(data, valid), y[valid]))
        audit.append({'inner_fold':int(fold), 'train_mice':data.mice[fit].tolist(),
                      'validation_mice':data.mice[valid].tolist(),
                      'features':builder.feature_table().to_dict('records'), 'reliability':builder.audit})
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True,exist_ok=True)
            saved = prepared[-1]
            np.savez_compressed(checkpoint_dir/f'inner_{fold}_input.npz',xtrain=saved[1],ytrain=saved[2],
                xvalidation=saved[3],yvalidation=saved[4],fit_mice=data.mice[fit],validation_mice=data.mice[valid])
            with (checkpoint_dir/f'inner_{fold}_builder.pkl').open('wb') as stream:
                pickle.dump(builder,stream)
    scores = []
    for alpha in config['en']['alphas']:
        for ratio in config['en']['l1_ratios']:
            errors, convergence, solver = [], [], []
            for fold, xtr, ytr, xval, yval in prepared:
                started = time.perf_counter()
                model, ok = en_fit(xtr, ytr, alpha, ratio, config['en'])
                elapsed = time.perf_counter()-started
                errors.extend(np.abs(model.predict(xval)-yval).tolist())
                convergence.append(ok)
                if config['en'].get('require_dual_gap', False):
                    diagnostic = {'inner_fold':int(fold),'n_iter':int(model.n_iter_),
                        'dual_gap':float(model.dual_gap_),'dual_gap_threshold':float(model.tol*np.var(ytr)),
                        'iteration_limit_reached':bool(model.n_iter_>=model.max_iter),'optimization_ok':bool(ok)}
                    if hasattr(model,'certificate_'):
                        diagnostic.update(model.certificate_,fit_seconds=elapsed,solver='dual_newton')
                    solver.append(diagnostic)
                if checkpoint_dir is not None:
                    stem=f'alpha_{alpha:g}_ratio_{ratio:g}_inner_{fold}'
                    with (checkpoint_dir/f'{stem}.pkl').open('wb') as stream:
                        pickle.dump(model,stream)
                    write_json(checkpoint_dir/f'{stem}.json',dict(alpha=float(alpha),l1_ratio=float(ratio),
                        **diagnostic,model_sha256=sha256(checkpoint_dir/f'{stem}.pkl')))
                    write_json(checkpoint_dir/'progress.json',{'model':kind,'completed_inner_fits':len(scores)*len(prepared)+len(convergence),
                        'total_inner_fits':len(config['en']['alphas'])*len(config['en']['l1_ratios'])*len(prepared),
                        'alpha':float(alpha),'l1_ratio':float(ratio),'inner_fold':int(fold),'optimization_ok':bool(ok)})
            row = {'alpha':float(alpha), 'l1_ratio':float(ratio), 'inner_mae':float(np.mean(errors)),
                   'all_inner_fits_converged':all(convergence), 'n_validation_predictions':len(errors)}
            if solver:
                row['inner_solver_diagnostics'] = json.dumps(solver)
            scores.append(row)
            if checkpoint_dir is not None:
                pd.DataFrame(scores).to_csv(checkpoint_dir/'candidate_scores.csv',index=False)
    scores = pd.DataFrame(scores)
    if config['en'].get('require_all_candidates_converged', False) and not scores.all_inner_fits_converged.all():
        error = ValueError('Parameter grid contains insufficient-precision fits; review solver budget before selecting parameters')
        error.scores, error.audit = scores, audit
        raise error
    eligible = scores[scores.all_inner_fits_converged]
    if eligible.empty:
        raise ValueError('No converged EN parameter candidate; inspect training scale and max_iter')
    # Deterministic exact ties prefer stronger regularization, then more sparsity.
    best = eligible.sort_values(['inner_mae','alpha','l1_ratio'], ascending=[True,False,False]).iloc[0]
    return {'alpha':float(best.alpha), 'l1_ratio':float(best.l1_ratio)}, scores, audit


def predictions(data, y, test, values, repeat, fold, model):
    return pd.DataFrame({'repeat':int(repeat), 'outer_fold':int(fold), 'mouse_id':data.mice[test],
                         'organ':data.organ, 'true_age':y[test], 'predicted_age':values, 'model':model})


def contribute(builder, model, data, reference, test):
    """Reference is always the original outer training mice, not a member's resample."""
    xr = builder.transform(data, reference)
    xt = builder.transform(data, test)
    baseline = float(model.predict(xr).mean())
    contributions = (xt-xr.mean(axis=0))*model.coef_[None,:]
    predicted = model.predict(xt)
    if not np.allclose(baseline+contributions.sum(axis=1), predicted, atol=1e-7, rtol=1e-7):
        raise AssertionError('Contribution additivity failed')
    return baseline, contributions, predicted


def local_frame(builder, values, data, test, repeat, fold, name, member):
    f = builder.feature_table()[FEATURE_KEY]
    parts = []
    for row, mouse in enumerate(data.mice[test]):
        frame = f.copy()
        frame['mouse_id'], frame['organ'] = mouse, data.organ
        frame['repeat'], frame['outer_fold'] = int(repeat), int(fold)
        frame['model'], frame['member'] = name, member
        frame['contribution_months'] = values[row]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def fit(config, run, organs=None, repeat=None, fold=None, models=None):
    folds, master, _ = inputs(config, run, organs)
    cohort = sorted(set(folds.mouse_id))
    all_predictions = []
    for organ in organs or config['core_organs']:
        data = load_organ(organ, cohort)
        ages = master[master.organ==organ].set_index('mouse_id').age_months
        y = ages.reindex(data.mice).to_numpy(float)
        for (r, f), split in folds.groupby(['repeat','outer_fold']):
            if (repeat is not None and r != repeat) or (fold is not None and f != fold):
                continue
            train_rows, test_rows = split[split.role=='train'], split[split.role=='test']
            train = np.array([data.mouse_position[m] for m in train_rows.mouse_id])
            test = np.array([data.mouse_position[m] for m in test_rows.mouse_id])
            for name in models:
                print(f'Fit {organ} repeat={r} fold={f} model={name}', flush=True)
                job = run / 'jobs' / organ / f'r{r}_f{f}' / name
                job.mkdir(parents=True)
                try:
                    checkpoints = job/'inner_checkpoints' if config['en'].get('save_inner_models',False) else None
                    params, scores, audit = select_en(data, y, train, train_rows.inner_fold.to_numpy(), name, config, checkpoints)
                except ValueError as error:
                    if hasattr(error, 'scores'):
                        error.scores.to_csv(job/'inner_search_failed.csv', index=False)
                        write_json(job/'inner_feature_audit.json', error.audit)
                        save_artifact(job/'inner_search_failed.csv', run)
                        save_artifact(job/'inner_feature_audit.json', run)
                    raise
                scores.to_csv(job/'inner_search.csv', index=False)
                write_json(job/'inner_feature_audit.json', audit)
                builder = FeatureBuilder(config['features'], name).fit(data, train, y)
                model, ok = en_fit(builder.transform(data, train), y[train], params['alpha'], params['l1_ratio'], config['en'])
                if not ok:
                    raise ValueError(f'Final model not converged: {organ} {name}')
                baseline, contributions, pred = contribute(builder, model, data, train, test)
                p = predictions(data, y, test, pred, r, f, name)
                p['reference_prediction'] = baseline
                p.to_csv(job/'predictions.csv', index=False)
                local_frame(builder, contributions, data, test, r, f, name, -1).to_csv(job/'local_contributions.csv.gz', index=False, compression='gzip')
                features = builder.feature_table()
                features['coefficient_standardized'] = model.coef_
                features['coefficient_raw_log_or_clr'] = model.coef_/builder.scaler.scale_
                features.to_csv(job/'features_and_coefficients.csv', index=False)
                write_json(job/'reliability_audit.json', builder.audit)
                fit_info = {'params':params, 'n_features':len(builder.entries),
                           'train_mice':data.mice[train].tolist(), 'test_mice':data.mice[test].tolist(),
                           'converged':ok, 'n_iter':int(model.n_iter_), 'intercept':float(model.intercept_)}
                if config['en'].get('require_dual_gap', False):
                    fit_info.update(dual_gap=float(model.dual_gap_),dual_gap_threshold=float(model.tol*np.var(y[train])),
                        tol=float(model.tol),max_iter=int(model.max_iter),iteration_limit_reached=bool(model.n_iter_>=model.max_iter))
                    if hasattr(model,'certificate_'):
                        fit_info.update(solver='dual_newton',gradient_tol=model.gradient_tol,**model.certificate_)
                    if builder.comp_types:
                        builder.composition_qc(data,test).to_csv(job/'composition_qc.csv',index=False)
                write_json(job/'fit.json', fit_info)
                with (job/'model.pkl').open('wb') as stream:
                    pickle.dump({'builder':builder,'model':model}, stream)
                for path in [p for p in job.rglob('*') if p.is_file() and not p.name.endswith('.provenance.json')]:
                    save_artifact(path, run)
                all_predictions.append(p)
                print(f'  MAE={np.abs(pred-y[test]).mean():.4f}, features={len(builder.entries)}, params={params}', flush=True)
    if not all_predictions:
        raise ValueError('No model jobs selected')
    output = pd.concat(all_predictions, ignore_index=True)
    if output.duplicated(PREDICTION_KEY).any():
        raise ValueError('Duplicate predictions')
    output.to_csv(run/'predictions.csv', index=False)
    save_artifact(run/'predictions.csv', run)


def stratified_draw(train_mice, age_of, seed):
    rng = np.random.default_rng(seed)
    result = []
    for age in sorted({age_of[m] for m in train_mice}):
        group = sorted(m for m in train_mice if age_of[m]==age)
        result.extend(rng.choice(group, size=len(group), replace=True).tolist())
    return result


def ensemble(config, run, baseline_run, organs=None, repeat=None, fold=None, models=None, members=None):
    baseline_run = Path(baseline_run).resolve()
    original = json.loads((baseline_run/'manifest.json').read_text(encoding='utf-8'))
    if original['status'] != 'complete' or original['command'] != 'fit':
        raise ValueError('Baseline must be a completed fit invocation')
    for key in ['features','en','cv','core_organs','qc','ages_months']:
        if original['config'][key] != config[key]:
            raise ValueError(f'Baseline config differs: {key}')
    folds, master, hashes = inputs(config, run, organs)
    baseline_hashes = json.loads((baseline_run/'input_artifacts.json').read_text(encoding='utf-8'))
    if any(baseline_hashes.get(key) != digest for key,digest in hashes.items()):
        raise ValueError('Baseline processed inputs differ')
    for relative, old_hash in original['source_sha256'].items():
        if relative.startswith('clock/') and sha256(ROOT / relative) != old_hash:
            raise ValueError(f'Baseline implementation differs: {relative}; rerun baseline')
    count = members if members is not None else config['ensemble']['members']
    if count < 2:
        raise ValueError('Ensemble requires at least two members')
    cohort = sorted(set(folds.mouse_id))
    age_of = master.drop_duplicates('mouse_id').set_index('mouse_id').age_months.to_dict()
    write_json(run/'ensemble_definition.json', {'baseline_run':str(baseline_run),'members':count,
                'hyperparameters':'fixed per original outer-training inner CV',
                'reference':'same original outer-training mice across all members',
                'panel':'fixed original outer-training feature identity/order and composition categories',
                'preprocessing':'imputation and scaling refit per draw; absent types become constant columns',
                'stability_scope':'conditional on the fixed outer-training panel; no independent OOB validation'})
    frames = []
    for (r, f), split in folds.groupby(['repeat','outer_fold']):
        if (repeat is not None and r != repeat) or (fold is not None and f != fold):
            continue
        train_mice = split.loc[split.role=='train','mouse_id'].tolist()
        draws = [stratified_draw(train_mice, age_of, config['ensemble']['seed']+r*100000+f*1000+b) for b in range(count)]
        write_json(run/f'bootstrap_draws_r{r}_f{f}.json', draws)
        for organ in organs or config['core_organs']:
            data = load_organ(organ, cohort)
            y = np.array([age_of[m] for m in data.mice])
            reference = np.array([data.mouse_position[m] for m in train_mice])
            test = np.array([data.mouse_position[m] for m in split.loc[split.role=='test','mouse_id']])
            for name in models:
                baseline_job = baseline_run/'jobs'/organ/f'r{r}_f{f}'/name
                verify_artifact(baseline_job/'fit.json')
                params = json.loads((baseline_job/'fit.json').read_text(encoding='utf-8'))['params']
                verify_artifact(baseline_job/'model.pkl')
                with (baseline_job/'model.pkl').open('rb') as stream:
                    panel = pickle.load(stream)['builder']
                if panel.training_mice != train_mice:
                    raise ValueError('Baseline panel training identities differ from the outer split')
                job = run/'jobs'/organ/f'r{r}_f{f}'/name
                job.mkdir(parents=True)
                predictions_list, baselines, local_parts, coeffs = [], [], [], []
                for b, draw in enumerate(draws):
                    train = np.array([data.mouse_position[m] for m in draw])
                    builder = FeatureBuilder(config['features'], name).fit_fixed_panel(data, train, panel)
                    if builder.entries != panel.entries or builder.comp_types != panel.comp_types:
                        raise AssertionError('Bootstrap panel changed')
                    model, ok = en_fit(builder.transform(data, train), y[train], params['alpha'],params['l1_ratio'],config['en'])
                    if not ok:
                        raise ValueError(f'Ensemble member not converged: {organ} r{r} f{f} {name} b{b}')
                    baseline, values, pred = contribute(builder, model, data, reference, test)
                    predictions_list.append(pred)
                    baselines.append(baseline)
                    local = local_frame(builder, values, data, test, r, f, name+'_ensemble', b)
                    local_parts.append(local)
                    ft = builder.feature_table()
                    ft['member'], ft['coefficient'] = b, model.coef_
                    coeffs.append(ft)
                    with (job/f'member_{b:03d}.pkl').open('wb') as stream:
                        pickle.dump({'builder':builder,'model':model}, stream)
                    print(f'Ensemble {organ} r{r} f{f} {name}: {b+1}/{count}', flush=True)
                local = pd.concat(local_parts, ignore_index=True)
                local_keys = ['repeat','outer_fold','mouse_id','organ','model']+FEATURE_KEY
                # Average over all B fixed-panel members, including zero contributions.
                mean_local = local.groupby(local_keys, dropna=False).contribution_months.sum().div(count).reset_index()
                pred = np.mean(predictions_list, axis=0)
                baseline = float(np.mean(baselines))
                sums = mean_local.groupby('mouse_id').contribution_months.sum().reindex(data.mice[test]).to_numpy()
                if not np.allclose(baseline+sums,pred,atol=1e-7):
                    raise AssertionError('Ensemble additivity failed')
                p = predictions(data,y,test,pred,r,f,name+'_ensemble')
                p['reference_prediction'], p['n_members'] = baseline, count
                p.to_csv(job/'predictions.csv',index=False)
                mean_local.to_csv(job/'local_contributions.csv.gz',index=False,compression='gzip')
                # Full member records allow a later GMT analysis to check pathway stability.
                local.to_csv(job/'member_contributions.csv.gz',index=False,compression='gzip')
                cf = pd.concat(coeffs,ignore_index=True)
                cf.to_csv(job/'member_features_coefficients.csv.gz',index=False,compression='gzip')
                rows = []
                for key,g in cf.groupby(FEATURE_KEY,dropna=False):
                    nonzero = g.coefficient[np.abs(g.coefficient)>1e-12]
                    positive, negative = int((nonzero>0).sum()), int((nonzero<0).sum())
                    rows.append(dict(zip(FEATURE_KEY,key))|{'feature_inclusion_frequency':len(g)/count,
                                'nonzero_frequency':len(nonzero)/count,'positive_count':positive,'negative_count':negative,
                                'stability_scope':'conditional_fixed_panel',
                                'sign_consistency_nonzero':max(positive,negative)/len(nonzero) if len(nonzero) else None})
                pd.DataFrame(rows).to_csv(job/'feature_stability.csv',index=False)
                for path in list(job.iterdir()):
                    save_artifact(path,run)
                frames.append(p)
    if not frames:
        raise ValueError('No ensemble jobs selected')
    output = pd.concat(frames,ignore_index=True)
    if output.duplicated(PREDICTION_KEY).any():
        raise ValueError('Duplicate ensemble predictions')
    output.to_csv(run/'predictions.csv',index=False)
    save_artifact(run/'predictions.csv',run)
