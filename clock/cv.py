"""Preserve supplied split algorithm and validate mouse-level invariants."""
import numpy as np
import pandas as pd
from .data import ARTIFACTS
from .provenance import save_artifact, verify_artifact, write_json


def stratified_folds(mice, n_folds, seed, fold_col):
    rng = np.random.default_rng(seed)
    assignment = pd.Series(index=mice.index, dtype='int64')
    for _, idx in mice.groupby('age_group', observed=True).groups.items():
        shuffled = rng.permutation(np.asarray(idx))
        for position, row in enumerate(shuffled):
            assignment.loc[row] = position % n_folds + 1
    assignment.name = fold_col
    return assignment


def build_splits(config, run):
    path = ARTIFACTS / 'tables/mouse_organ_master.csv'
    verify_artifact(path)
    master = pd.read_csv(path, dtype={'mouse_id': str})
    if master.duplicated(['mouse_id', 'organ']).any():
        raise ValueError('Duplicate mouse-organ')
    core = set(config['core_organs'])
    cohort = [mouse for mouse, grp in master.groupby('mouse_id') if core.issubset(set(grp.organ))]
    mice = master[master.mouse_id.isin(cohort)].drop_duplicates('mouse_id')[['mouse_id', 'age_group']].sort_values('mouse_id').reset_index(drop=True)
    c = config['cv']
    if len(mice) == 0 or mice.groupby('age_group').size().min() < c['outer_folds']:
        raise ValueError('Insufficient complete mice per age for outer folds')
    frames = []
    for repeat in range(1, c['repeats']+1):
        outer_seed = c['base_seed']+repeat
        outer = stratified_folds(mice, c['outer_folds'], outer_seed, 'outer_fold')
        for fold in range(1, c['outer_folds']+1):
            inner_seed = c['base_seed']+1000*repeat+fold
            test = mice.loc[outer.eq(fold)].copy()
            train = mice.loc[~outer.eq(fold)].reset_index(drop=True)
            if train.groupby('age_group').size().min() < c['inner_folds']:
                raise ValueError('Insufficient training mice per age for inner folds')
            train['inner_fold'] = stratified_folds(train, c['inner_folds'], inner_seed, 'inner_fold').to_numpy().astype(int)
            test['inner_fold'] = -1
            train['role'], test['role'] = 'train', 'test'
            frame = pd.concat([train, test], ignore_index=True)
            frame['repeat'], frame['outer_fold'] = repeat, fold
            frame['outer_seed'], frame['inner_seed'] = outer_seed, inner_seed
            frames.append(frame)
    folds = pd.concat(frames).sort_values(['repeat', 'outer_fold', 'role', 'mouse_id']).reset_index(drop=True)
    folds = folds[['repeat', 'outer_fold', 'mouse_id', 'age_group', 'role', 'inner_fold', 'outer_seed', 'inner_seed']]
    checks, summary = validate_splits(folds, master, config)
    if not all(checks.values()):
        raise ValueError(f'Invalid split: {checks}')
    output = ARTIFACTS / 'cv'
    output.mkdir(exist_ok=True)
    target = output / 'folds_mouse_level.csv'
    if target.exists():
        verify_artifact(target)
        old = pd.read_csv(target, dtype={'mouse_id': str})
        pd.testing.assert_frame_equal(old, folds, check_dtype=False)
    else:
        folds.to_csv(target, index=False)
        save_artifact(target, run)
    bags = master[master.organ.isin(core)&master.mouse_id.isin(cohort)]
    joined = folds.merge(bags.drop(columns='age_group'), on='mouse_id', validate='many_to_many')
    joined.to_csv(output / 'folds_mouse_organ_level.csv', index=False)
    save_artifact(output / 'folds_mouse_organ_level.csv', run)
    summary.update({'checks': checks, 'source_master_sha256': verify_artifact(path)['sha256']})
    write_json(output / 'validation.json', summary)
    print(f'Fixed cohort: {len(mice)} mice x {len(core)} organs; age counts {mice.age_group.value_counts().to_dict()}', flush=True)


def validate_splits(folds, master, config):
    expected = set(folds.mouse_id)
    age_groups = {f'{int(a):02d}_months' for a in config['ages_months']}
    checks = {'unique_mouse_split_key': not folds.duplicated(['repeat','outer_fold','mouse_id']).any(),
              'all_age_groups_each_outer_test': True, 'disjoint_complete_outer': True,
              'all_age_groups_each_inner_validation': True, 'mouse_metadata_consistent': True,
              'all_mice_test_once_each_repeat': True, 'complete_organs': True}
    for _, grp in folds.groupby(['repeat', 'outer_fold']):
        train, test = grp[grp.role=='train'], grp[grp.role=='test']
        checks['disjoint_complete_outer'] &= set(train.mouse_id).isdisjoint(test.mouse_id) and set(grp.mouse_id)==expected
        checks['all_age_groups_each_outer_test'] &= set(test.age_group)==age_groups
        for _, sub in train.groupby('inner_fold'):
            checks['all_age_groups_each_inner_validation'] &= set(sub.age_group)==age_groups
    for _, grp in folds.groupby('repeat'):
        count = grp[grp.role=='test'].groupby('mouse_id').size()
        checks['all_mice_test_once_each_repeat'] &= set(count.index)==expected and bool((count==1).all())
    checks['mouse_metadata_consistent'] = bool((master.groupby('mouse_id')[['age_months','sex']].nunique()<=1).all().all())
    for mouse in expected:
        checks['complete_organs'] &= set(config['core_organs']).issubset(set(master.loc[master.mouse_id==mouse,'organ']))
    checks = {k:bool(v) for k,v in checks.items()}
    return checks, {'n_mice':len(expected), 'n_organs':len(config['core_organs']),
                    'n_outer_splits':len(folds.groupby(['repeat','outer_fold'])), 'settings':config['cv']}
