"""Read h5ad directly and aggregate raw_counts in bounded CSR chunks."""
from collections import Counter
import json
import re
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .provenance import ROOT, sha256, save_artifact, verify_artifact, write_json

ARTIFACTS = ROOT / 'artifacts'


def strings(values):
    return np.asarray([v.decode('utf-8') if isinstance(v, bytes) else str(v) for v in values])


def column(group, name):
    node = group[name]
    if isinstance(node, h5py.Group):
        if node.attrs.get('encoding-type') != 'categorical':
            raise ValueError(f'Unsupported encoding: {node.name}')
        categories, codes = node['categories'][:], node['codes'][:]
        if categories.dtype.kind in 'OSU':
            categories = strings(categories)
        result = np.empty(len(codes), dtype=object)
        result[codes >= 0] = categories[codes[codes >= 0]]
        result[codes < 0] = None
        return result
    result = node[:]
    return strings(result) if result.dtype.kind in 'OSU' else result


def cell_metadata(handle):
    names = ['ID', 'Genotype', 'Sex', 'Age_group', 'UMI_count', 'Gene_count',
             'Organ_name', 'Doublet_scores', 'Main_cell_type', 'Sub_cell_type']
    return pd.DataFrame({name: column(handle['obs'], name) for name in names})


def qc_mask(obs, config):
    genotype = obs.Genotype.astype('string').str.strip().str.upper()
    numeric = obs[['UMI_count', 'Gene_count', 'Doublet_scores']].apply(pd.to_numeric, errors='coerce')
    age = pd.to_numeric(obs.Age_group.astype('string').str.extract(r'^(\d+(?:\.\d+)?)_months$')[0], errors='coerce')
    valid = (genotype.eq(config['qc']['genotype']).fillna(False).to_numpy(dtype=bool)
             & np.isfinite(numeric).all(axis=1).to_numpy()
             & (numeric.UMI_count > 0).to_numpy() & (numeric.Gene_count > 0).to_numpy()
             & age.isin(config['ages_months']).to_numpy())
    if not valid.any():
        raise ValueError('No valid WT cells')
    keep = valid.copy()
    thresholds = {}
    for name in ['UMI_count', 'Gene_count']:
        q1, q3 = np.quantile(np.log1p(numeric.loc[valid, name].to_numpy(float)), [.25, .75])
        k = config['qc']['log1p_iqr_multiplier']
        low, high = np.expm1([q1-k*(q3-q1), q3+k*(q3-q1)])
        keep &= numeric[name].between(low, high).to_numpy()
        thresholds[name] = [float(low), float(high)]
    after_iqr = int(keep.sum())
    keep &= (numeric.Doublet_scores <= config['qc']['doublet_max']).to_numpy()
    report = {'input_cells': len(obs), 'valid_wt_cells': int(valid.sum()),
              'after_iqr_cells': after_iqr, 'kept_cells': int(keep.sum()),
              'thresholds': thresholds, 'doublet_max': config['qc']['doublet_max']}
    return keep, age.to_numpy(float), report


def clean_observations(obs, keep, ages, organ):
    selected = obs.loc[keep].copy()
    if selected[['ID', 'Sex', 'Main_cell_type', 'Sub_cell_type']].isna().any().any():
        raise ValueError(f'{organ}: missing donor or cell annotation')
    selected['mouse_id'] = selected.ID.map(lambda value: str(int(value)) if float(value).is_integer() else str(value))
    selected['age_months'] = ages[keep]
    selected['age_group'] = selected.age_months.map(lambda value: f'{int(value):02d}_months')
    selected['sex'] = selected.Sex.astype(str).str.strip().map({'Female': 'F', 'Male': 'M', 'F': 'F', 'M': 'M'})
    if selected.sex.isna().any():
        raise ValueError(f'{organ}: unknown sex coding')
    selected['organ'] = organ
    selected['cell_type'] = selected.Main_cell_type.astype(str).str.strip()
    selected['subtype'] = selected.Sub_cell_type.astype(str).str.strip()
    if (selected.cell_type == '').any():
        raise ValueError(f'{organ}: empty main cell type')
    return selected


def prepare(config, run, aggregate=False, organs=None, full_hash=False, chunk_rows=20000):
    from pathlib import Path
    ARTIFACTS.mkdir(exist_ok=True)
    files = sorted(Path(config['_input_dir']).glob('GSE247719_PanSci_*_adata.h5ad'))
    if not files:
        raise FileNotFoundError('No PanSci h5ad files')
    master, main_types, subtypes, reports, inventory = [], [], [], [], []
    for path in files:
        match = re.fullmatch(r'GSE247719_PanSci_\d+_(.+)_adata.h5ad', path.name)
        organ = match.group(1)
        if organs and organ not in organs:
            continue
        print(f'Reading {organ}: metadata and QC', flush=True)
        stat = path.stat()
        digest = sha256(path) if full_hash else None
        with h5py.File(path, 'r') as handle:
            if 'raw_counts' not in handle['layers']:
                raise ValueError(f'{organ}: raw_counts layer required; no automatic fallback to X')
            raw = handle['layers/raw_counts']
            if raw.attrs.get('encoding-type') != 'csr_matrix':
                raise ValueError(f'{organ}: raw_counts must be CSR')
            obs = cell_metadata(handle)
            observed_organs = set(obs.Organ_name.dropna().astype(str).unique())
            if observed_organs != {organ}:
                raise ValueError(f'{path.name}: organ annotation mismatch {observed_organs}')
            keep, ages, report = qc_mask(obs, config)
            selected = clean_observations(obs, keep, ages, organ)
            # No age, sex or organ inconsistencies are silently resolved by first-row selection.
            donor = selected.groupby('mouse_id')[['age_months', 'sex']].nunique()
            if (donor > 1).any().any():
                raise ValueError(f'{organ}: inconsistent mouse metadata')
            bag = selected.groupby(['mouse_id', 'organ', 'age_group', 'age_months', 'sex']).size().rename('n_cells').reset_index()
            bag['genotype'] = 'WT'
            master.append(bag)
            main_types.append(selected.groupby(['mouse_id', 'organ', 'cell_type']).size().rename('n_cells').reset_index())
            subtypes.append(selected.groupby(['mouse_id', 'organ', 'cell_type', 'subtype']).size().rename('n_cells').reset_index())
            report['organ'], report['n_mice'] = organ, int(bag.mouse_id.nunique())
            reports.append(report)
            mask_path = ARTIFACTS / 'qc' / f'{organ}_kept_rows.npy'
            mask_path.parent.mkdir(exist_ok=True)
            np.save(mask_path, np.flatnonzero(keep))
            save_artifact(mask_path, run)
            # Raw IDs and all library molecules are preserved; protein coding is projected only after library sums.
            gene_id = strings(column(handle['var'], 'gene_id'))
            gene_name = strings(column(handle['var'], 'gene_name'))
            gene_type = strings(column(handle['var'], 'gene_type'))
            if len(set(gene_id)) != len(gene_id):
                raise ValueError(f'{organ}: duplicate gene_id')
            identity = {'path': str(path.resolve()), 'organ': organ, 'size_bytes': stat.st_size,
                        'mtime_ns': stat.st_mtime_ns, 'sha256': digest, 'shape': list(map(int, raw.attrs['shape'])),
                        'matrix_source': 'layers/raw_counts', 'gene_order_sha256': __import__('hashlib').sha256('\n'.join(gene_id).encode()).hexdigest()}
            inventory.append(identity)
            if aggregate:
                output = ARTIFACTS / 'pseudobulk' / f'{organ}.npz'
                output.parent.mkdir(exist_ok=True)
                signature = {'raw': identity, 'qc': config['qc'], 'ages': config['ages_months']}
                signature_path = output.with_suffix('.input.json')
                if output.exists():
                    verify_artifact(output)
                    previous = json.loads(signature_path.read_text(encoding='utf-8'))
                    # A newly requested full digest does not invalidate an otherwise identical aggregation.
                    previous['raw']['sha256'] = digest
                    if previous != signature:
                        raise ValueError(f'{organ}: existing aggregation has different inputs; use a new project/config')
                    print(f'  Verified existing aggregation {output.name}', flush=True)
                else:
                    aggregate_raw(raw, selected, keep, gene_id, gene_name, gene_type, output, chunk_rows)
                    write_json(signature_path, signature)
                    save_artifact(output, run)
            print(f'  {report["kept_cells"]:,} cells; {report["n_mice"]} mice', flush=True)
    if not master:
        raise ValueError('No selected organs')
    master = pd.concat(master, ignore_index=True)
    if (master.groupby('mouse_id')[['age_months', 'sex']].nunique() > 1).any().any():
        raise ValueError('Cross-organ mouse age or sex mismatch')
    table_dir = ARTIFACTS / 'tables'
    table_dir.mkdir(exist_ok=True)
    # Partial preparation cannot overwrite a complete canonical cohort table.
    destination = run / 'partial_tables' if organs else table_dir
    destination.mkdir(exist_ok=True)
    for name, frame in [('mouse_organ_master', master), ('main_celltype_counts', pd.concat(main_types)), ('subtype_counts', pd.concat(subtypes))]:
        path = destination / f'{name}.csv'
        frame.to_csv(path, index=False)
        save_artifact(path, run)
    write_json(run / 'raw_inventory.json', inventory)
    write_json(run / 'qc_report.json', reports)
    if not organs:
        write_json(ARTIFACTS / 'raw_inventory.json', inventory)
        write_json(ARTIFACTS / 'qc_report.json', reports)
    overview = master.groupby('age_months').mouse_id.nunique().to_dict()
    print(f'QC complete: {master.mouse_id.nunique()} mice, {len(master)} bags, age counts {overview}', flush=True)
    return master


def aggregate_raw(raw, selected, keep, gene_id, gene_name, gene_type, output, chunk_rows):
    pairs = sorted(set(zip(selected.mouse_id, selected.cell_type)))
    lookup = {key: i for i, key in enumerate(pairs)}
    group = np.full(len(keep), -1, dtype=np.int32)
    group[np.flatnonzero(keep)] = [lookup[key] for key in zip(selected.mouse_id, selected.cell_type)]
    coding = gene_type == 'protein_coding'
    if not coding.any():
        raise ValueError('No protein_coding genes')
    n_genes, n_groups = int(coding.sum()), len(pairs)
    sums = np.zeros((n_groups, n_genes), dtype=np.float64)
    library = np.zeros(n_groups, dtype=np.float64)
    n_cells = np.bincount(group[keep], minlength=n_groups).astype(np.int64)
    shape = raw.attrs['shape']
    for start in range(0, len(keep), chunk_rows):
        stop = min(start + chunk_rows, len(keep))
        valid = group[start:stop] >= 0
        if not valid.any():
            continue
        ptr = raw['indptr'][start:stop+1]
        lo, hi = int(ptr[0]), int(ptr[-1])
        values = raw['data'][lo:hi]
        if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values, np.rint(values), atol=1e-6, rtol=0):
            raise ValueError('raw_counts contains negative, nonfinite or noninteger values')
        matrix = sparse.csr_matrix((values, raw['indices'][lo:hi], ptr-lo), shape=(stop-start, int(shape[1])))[valid]
        labels = group[start:stop][valid]
        weight = sparse.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))), shape=(n_groups, len(labels)))
        library += np.asarray(weight @ np.asarray(matrix.sum(axis=1)).ravel()).ravel()
        sums += (weight @ matrix[:, coding]).toarray()
        if start % (chunk_rows*25) == 0:
            print(f'  aggregate {start:,}/{len(keep):,} cells', flush=True)
    if not np.allclose(library.sum(), selected.UMI_count.astype(float).sum()):
        print('  NOTE: raw library sum differs from annotated UMI_count; using actual full raw_counts library.', flush=True)
    np.savez_compressed(output, counts=sums, library_size=library, n_cells=n_cells,
                        mouse_id=np.asarray([p[0] for p in pairs]), cell_type=np.asarray([p[1] for p in pairs]),
                        gene_id=gene_id[coding], gene_symbol=gene_name[coding])


def load_organ(organ, cohort):
    from .features import OrganData
    path = ARTIFACTS / 'pseudobulk' / f'{organ}.npz'
    verify_artifact(path)
    with np.load(path, allow_pickle=False) as data:
        rows = np.isin(data['mouse_id'], cohort)
        return OrganData(organ=organ, mice=np.asarray(cohort), counts=data['counts'][rows],
                         library=data['library_size'][rows], cells=data['n_cells'][rows],
                         row_mice=data['mouse_id'][rows], types=data['cell_type'][rows],
                         genes=data['gene_id'], symbols=data['gene_symbol'])
