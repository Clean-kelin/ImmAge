"""Every invocation has its own immutable input, code and environment record."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback

# All data and results live under AGING_WORKDIR so the code tree stays read-only.
ROOT = Path(os.environ.get('AGING_WORKDIR', Path(__file__).resolve().parents[1])).resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def configuration(path=None):
    path = Path(path).resolve() if path else ROOT / 'config.json'
    config = json.loads(path.read_text(encoding='utf-8'))
    config['_config_path'] = str(path)
    config['_input_dir'] = str((ROOT / config['input_dir']).resolve())
    return config


class Tee:
    def __init__(self, original, log):
        self.original, self.log = original, log
    def write(self, value):
        self.original.write(value)
        self.log.write(value)
        self.log.flush()
    def flush(self):
        self.original.flush()
        self.log.flush()


@contextmanager
def recorded_run(command, config, arguments):
    stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    run = ROOT / 'runs' / f'{stamp}_{command}'
    run.mkdir(parents=True)
    source = run / 'source'
    source.mkdir()
    paths = [ROOT / 'run.py', ROOT / 'config.json', ROOT / 'requirements.txt']
    selected_config = Path(config.get('_config_path', ROOT/'config.json'))
    if selected_config.resolve() != (ROOT/'config.json').resolve():
        paths.append(selected_config)
    paths += [ROOT / name for name in ['run.ps1', 'pytest.ini'] if (ROOT / name).exists()]
    paths += sorted((ROOT / 'clock').glob('*.py')) + sorted((ROOT / 'tests').glob('*.py'))
    paths += [ROOT / 'feature_selection_plan.json'] if (ROOT / 'feature_selection_plan.json').exists() else []
    if config['features'].get('strategy') == 'union_hvg_age_prior':
        paths += [ROOT / config['features'][key] for key in
                  ['prior_source', 'prior_manifest', 'prior_matches', 'prior_audit']]
        paths += sorted((ROOT / 'tools').glob('*aging_map.py'))
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else Path('selected_config.json')
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[relative.as_posix()] = sha256(path)
    packages = {}
    for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'h5py', 'pytest']:
        packages[name] = version(name)
    source_inputs = {}
    for key in ['source_plan', 'source_split_script']:
        path = (ROOT / config[key]).resolve()
        if not path.exists():
            raise FileNotFoundError(f'Missing declared source: {path}')
        source_inputs[key] = {'path':str(path),'sha256':sha256(path)}
    metadata = {'command': command, 'arguments': arguments, 'started_at': datetime.now().astimezone().isoformat(),
                'config': config, 'source_sha256': hashes, 'python': sys.version,
                'source_inputs': source_inputs,
                'executable': sys.executable, 'platform': platform.platform(), 'packages': packages,
                'status': 'running'}
    resolved = dict(config)
    resolved['input_dir'] = config['_input_dir']
    for key in ['source_plan', 'source_split_script']:
        resolved[key] = source_inputs[key]['path']
    write_json(run / 'resolved_config.json', resolved)
    write_json(run / 'manifest.json', metadata)
    previous_out, previous_err = sys.stdout, sys.stderr
    with (run / 'console.log').open('w', encoding='utf-8') as log:
        sys.stdout, sys.stderr = Tee(previous_out, log), Tee(previous_err, log)
        try:
            print(f'Run directory: {run}', flush=True)
            yield run
        except BaseException as error:
            traceback.print_exc()
            metadata['status'], metadata['error'] = 'failed', repr(error)
            raise
        else:
            metadata['status'] = 'complete'
        finally:
            metadata['finished_at'] = datetime.now().astimezone().isoformat()
            write_json(run / 'manifest.json', metadata)
            sys.stdout, sys.stderr = previous_out, previous_err


def save_artifact(path, producer_run):
    path = Path(path)
    write_json(path.with_suffix(path.suffix + '.provenance.json'),
               {'sha256': sha256(path), 'producer_run': str(producer_run),
                'size_bytes': path.stat().st_size})


def verify_artifact(path):
    path = Path(path)
    info = json.loads(path.with_suffix(path.suffix + '.provenance.json').read_text(encoding='utf-8'))
    if sha256(path) != info['sha256']:
        raise ValueError(f'Artifact changed: {path}')
    return info
