"""Fit every type, gene, imputation and scaling decision on training mice only."""
from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

MODELS = ('pb_en', 'celltype_en', 'joint_en', 'composition_en')


@dataclass
class OrganData:
    organ: str
    mice: np.ndarray
    counts: np.ndarray
    library: np.ndarray
    cells: np.ndarray
    row_mice: np.ndarray
    types: np.ndarray
    genes: np.ndarray
    symbols: np.ndarray

    def __post_init__(self):
        self.mouse_position = {m: i for i, m in enumerate(self.mice)}
        self.row_position = {(m, t): i for i, (m, t) in enumerate(zip(self.row_mice, self.types))}
        if len(self.row_position) != len(self.row_mice):
            raise ValueError('Duplicate mouse-type aggregate')
        self.type_names = sorted(set(self.types))
        self.normalized = np.log1p(self.counts / np.maximum(self.library[:, None], 1) * 1e6)
        self.type_cells = np.zeros((len(self.mice), len(self.type_names)))
        self.total_counts = np.zeros((len(self.mice), len(self.genes)))
        self.total_library = np.zeros(len(self.mice))
        types = {t: i for i, t in enumerate(self.type_names)}
        for row, (m, t) in enumerate(zip(self.row_mice, self.types)):
            i = self.mouse_position[m]
            self.type_cells[i, types[t]] = self.cells[row]
            self.total_counts[i] += self.counts[row]
            self.total_library[i] += self.library[row]
        if (self.type_cells.sum(axis=1) <= 0).any():
            raise ValueError('Cohort mouse missing an organ')

    def type_matrix(self, ct, min_cells):
        x = np.full((len(self.mice), len(self.genes)), np.nan)
        for i, mouse in enumerate(self.mice):
            row = self.row_position.get((mouse, ct))
            if row is not None and self.cells[row] >= min_cells:
                x[i] = self.normalized[row]
        return x


def rank_genes(values, genes, fraction):
    """values contains only reliable training records, including bootstrap multiplicity."""
    if len(values) < 2:
        return np.array([], dtype=int)
    detected = (values > 0).sum(axis=0) >= math.ceil(fraction * len(values))
    variance = np.var(values, axis=0)
    keep = np.flatnonzero(detected & (variance > 0))
    return keep[np.lexsort((genes[keep], -variance[keep]))]


def balanced_take(ranks, budget):
    """Round-robin across cell types, preserving the within-type ranking."""
    if budget <= 0:
        return []
    selected = []
    for position in range(max((len(v) for v in ranks.values()), default=0)):
        for ct in sorted(ranks):
            if position < len(ranks[ct]):
                selected.append((ct, int(ranks[ct][position])))
                if len(selected) == budget:
                    return selected
    return selected


def prior_gene_ids(settings, organ):
    """Consume the frozen annotation-only mapping after checking its source hashes."""
    from .provenance import ROOT, sha256
    paths = {key: ROOT / settings[key] for key in
             ('prior_source', 'prior_manifest', 'prior_matches', 'prior_audit')}
    manifest = json.loads(paths['prior_manifest'].read_text(encoding='utf-8'))
    audit = json.loads(paths['prior_audit'].read_text(encoding='utf-8'))
    expected = manifest['output_sha256'][paths['prior_source'].name]
    if sha256(paths['prior_source']) != expected or audit['source_sha256'] != expected:
        raise ValueError('Aging Map source changed')
    if sha256(paths['prior_matches']) != audit['matches_sha256']:
        raise ValueError('Aging Map annotation matches changed')
    with paths['prior_matches'].open(encoding='utf-8', newline='') as stream:
        return {r['project_gene_id'] for r in csv.DictReader(stream, delimiter='\t')
                if r['organ'] == organ and r['project_gene_id']}


class FeatureBuilder:
    def __init__(self, settings, model):
        if model not in MODELS:
            raise ValueError(model)
        self.settings, self.model = settings, model

    def fit(self, data, train, y=None):
        train = np.asarray(train, dtype=int)
        unique = np.unique(train)
        s = self.settings
        self.features, self.entries, self.fill_values, self.audit = [], [], [], []
        if self.model == 'pb_en':
            x = np.log1p(data.total_counts / data.total_library[:, None] * 1e6)
            detected = (data.total_counts[train] > 0).sum(0) >= math.ceil(s['min_detected_fraction']*len(train))
            genes = np.flatnonzero(detected & (x[train].var(0) > 0))
            for gene in genes:
                self.entries.append(('pb', '', int(gene)))
                self.features.append({'branch': 'expression', 'cell_type': '__whole_organ__',
                                      'gene_id': str(data.genes[gene]), 'gene_symbol': str(data.symbols[gene])})
                self.fill_values.append(0.)
        elif self.model in ('celltype_en', 'joint_en'):
            required = max(2, math.ceil(s['min_mouse_fraction'] * len(unique)))
            ranks, matrices = {}, {}
            for ct in data.type_names:
                x = data.type_matrix(ct, s['min_cells'])
                reliable = np.isfinite(x[:, 0])
                n = int(reliable[unique].sum())
                qualified = n >= required
                self.audit.append({'cell_type': ct, 'n_unique_training_mice': len(unique),
                                   'n_reliable_training_mice': n, 'required': required, 'qualified': qualified})
                if qualified:
                    rank = rank_genes(x[train][reliable[train]], data.genes, s['min_detected_fraction'])
                    if len(rank):
                        ranks[ct], matrices[ct] = rank, x
            sources = {}
            if s.get('strategy', 'hvg') == 'union_hvg_age_prior':
                if y is None or not np.isfinite(np.asarray(y)[train]).all():
                    raise ValueError('Union selection requires finite training ages')
                prior = prior_gene_ids(s, data.organ)
                annotation = hashlib.sha256(json.dumps(
                    [data.genes.tolist(), data.symbols.tolist()], ensure_ascii=False).encode('utf-8')).hexdigest()
                from .provenance import ROOT
                prior_audit = json.loads((ROOT / s['prior_audit']).read_text(encoding='utf-8'))
                if annotation != prior_audit['project_gene_annotation_sha256'].get(data.organ):
                    raise ValueError('Prior matching does not correspond to this gene annotation')
                age_ranks = {}
                for ct, rank in ranks.items():
                    values = matrices[ct][train]
                    reliable = np.isfinite(values[:, 0])
                    values = values[reliable]
                    ages = np.asarray(y)[train][reliable]
                    centered_y = ages - ages.mean()
                    centered_x = values[:, rank] - values[:, rank].mean(axis=0)
                    denominator = np.sqrt((centered_x**2).sum(0) * (centered_y**2).sum())
                    correlations = np.divide(centered_y @ centered_x, denominator,
                                             out=np.full(len(rank), np.nan), where=denominator > 0)
                    valid = np.isfinite(correlations)
                    age_ranks[ct] = rank[valid][np.lexsort((data.genes[rank[valid]], -np.abs(correlations[valid])))]
                    for gene in rank:
                        if str(data.genes[gene]) in prior:
                            sources.setdefault((ct, int(gene)), set()).add('prior')
                for source, selected in [('hvg', balanced_take(ranks, s['hvg_budget'])),
                                         ('age', balanced_take(age_ranks, s['age_budget']))]:
                    for key in selected:
                        sources.setdefault(key, set()).add(source)
                selected = sorted(sources, key=lambda key: (key[0], str(data.genes[key[1]])))
            else:
                selected = balanced_take(ranks, s['budget'])
            for ct, gene in selected:
                self.entries.append(('ct', ct, gene))
                feature = {'branch': 'expression', 'cell_type': ct,
                           'gene_id': str(data.genes[gene]), 'gene_symbol': str(data.symbols[gene])}
                if sources:
                    feature['selection_sources'] = ';'.join(sorted(sources[(ct, gene)]))
                self.features.append(feature)
                self.fill_values.append(float(np.nanmean(matrices[ct][train, gene])))
            if not self.entries:
                raise ValueError(f'{data.organ}: no reliable expression features in training subset')
        self.comp_types = []
        self.composition_transform = s.get('composition_transform', 'count_clr_v1')
        if self.composition_transform not in ('count_clr_v1', 'proportion_clr_v2'):
            raise ValueError('Unknown composition transform')
        if self.model in ('joint_en', 'composition_en'):
            threshold = max(1, math.ceil(s['min_mouse_fraction']*len(unique)))
            for j, ct in enumerate(data.type_names):
                if (data.type_cells[unique, j] > 0).sum() >= threshold:
                    self.comp_types.append(ct)
            self.include_other = True
            if self.composition_transform == 'proportion_clr_v2':
                excluded = [j for j, ct in enumerate(data.type_names) if ct not in self.comp_types]
                self.include_other = bool(data.type_cells[unique][:, excluded].sum() > 0)
                self.composition_zero_delta = float(s['composition_zero_delta'])
                n_categories = len(self.comp_types) + int(self.include_other)
                if not 0 < self.composition_zero_delta * n_categories < 1:
                    raise ValueError('Invalid composition zero replacement mass')
            for ct in self.comp_types + (['__Other__'] if self.include_other else []):
                self.entries.append(('composition', ct, -1))
                self.features.append({'branch': 'composition', 'cell_type': ct, 'gene_id': '', 'gene_symbol': ''})
                self.fill_values.append(0.)
        self.fill_values = np.asarray(self.fill_values)
        if not self.entries:
            raise ValueError('No features')
        self.scaler = StandardScaler().fit(self.raw_transform(data, train))
        self.training_mice = data.mice[train].tolist()
        return self

    def fit_fixed_panel(self, data, train, panel):
        """Freeze identity/order/categories, but refit imputation and scaling on the draw."""
        train = np.asarray(train, dtype=int)
        self.entries = list(panel.entries)
        self.features = [dict(feature) for feature in panel.features]
        self.comp_types = list(panel.comp_types)
        self.composition_transform = getattr(panel, 'composition_transform', 'count_clr_v1')
        self.include_other = getattr(panel, 'include_other', True)
        if self.composition_transform == 'proportion_clr_v2':
            self.composition_zero_delta = panel.composition_zero_delta
        self.fill_values = np.zeros(len(self.entries))
        self.audit, matrices = [], {}
        for j, (branch, ct, gene) in enumerate(self.entries):
            if branch != 'ct':
                continue
            if ct not in matrices:
                matrices[ct] = data.type_matrix(ct, self.settings['min_cells'])[train]
                self.audit.append({'cell_type': ct, 'fixed_panel': True,
                                   'n_reliable_training_records': int(np.isfinite(matrices[ct][:, 0]).sum())})
            values = matrices[ct][:, gene]
            reliable = np.isfinite(values)
            # If an entire type is absent in a draw, its training columns are constant.
            # EN then assigns zero coefficients; no original-training fallback is used.
            self.fill_values[j] = float(values[reliable].mean()) if reliable.any() else 0.
        self.scaler = StandardScaler().fit(self.raw_transform(data, train))
        self.training_mice = data.mice[train].tolist()
        self.fixed_panel = True
        return self

    def composition_counts(self, data, indices):
        """Frozen categories; unseen types enter Other only if fitted on training data."""
        positions = {t: j for j, t in enumerate(data.type_names)}
        counts = np.column_stack([data.type_cells[indices, positions[t]] if t in positions
                                  else np.zeros(len(indices)) for t in self.comp_types]) if self.comp_types else np.empty((len(indices), 0))
        total = data.type_cells[indices].sum(1)
        other = total-counts.sum(1)
        if getattr(self, 'include_other', True):
            return np.column_stack([counts, other]), np.zeros(len(indices))
        return counts, other/total

    def composition_qc(self, data, indices):
        indices = np.asarray(indices, dtype=int)
        counts, excluded = self.composition_counts(data, indices)
        return pd.DataFrame({'mouse_id': data.mice[indices], 'excluded_cell_fraction': excluded,
                             'retained_cells': counts.sum(1), 'zero_categories': (counts == 0).sum(1)})

    def raw_transform(self, data, indices):
        indices = np.asarray(indices, dtype=int)
        x = np.zeros((len(indices), len(self.entries)))
        matrices = {}
        pb = None
        if self.model == 'pb_en':
            pb = np.log1p(data.total_counts[indices] / data.total_library[indices, None] * 1e6)
        comp = None
        if any(branch == 'composition' for branch, _, _ in self.entries):
            counts, _ = self.composition_counts(data, indices)
            if getattr(self, 'composition_transform', 'count_clr_v1') == 'proportion_clr_v2':
                if (counts.sum(1) <= 0).any():
                    raise ValueError('No cells in frozen composition categories; inspect excluded types')
                proportions = counts/counts.sum(1, keepdims=True)
                zeros = proportions == 0
                mass = zeros.sum(1, keepdims=True)*self.composition_zero_delta
                replaced = np.where(zeros, self.composition_zero_delta, proportions*(1-mass))
                logged = np.log(replaced)
            else:
                # Legacy path preserves old model.pkl predictions exactly.
                logged = np.log(counts + self.settings['pseudocount'])
            comp = logged-logged.mean(1, keepdims=True)
        comp_column = 0
        for j, (branch, ct, gene) in enumerate(self.entries):
            if branch == 'pb':
                values = pb[:, gene]
            elif branch == 'ct':
                if ct not in matrices:
                    matrices[ct] = data.type_matrix(ct, self.settings['min_cells'])[indices]
                values = matrices[ct][:, gene]
            else:
                if comp is None:
                    raise ValueError('No composition types')
                values = comp[:, comp_column]
                comp_column += 1
            x[:, j] = np.where(np.isfinite(values), values, self.fill_values[j])
        return x

    def transform(self, data, indices):
        return self.scaler.transform(self.raw_transform(data, indices))

    def feature_table(self):
        frame = pd.DataFrame(self.features)
        if 'selection_sources' in frame:
            frame['selection_sources'] = frame['selection_sources'].fillna('')
        frame['feature_index'] = np.arange(len(frame))
        frame['imputation_value'] = self.fill_values
        frame['training_mean'] = self.scaler.mean_
        frame['training_scale'] = self.scaler.scale_
        return frame
