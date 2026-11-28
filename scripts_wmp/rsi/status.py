"""One line per finished rsi run (results/rsi/*/*.json) plus running/failed jobs.
usage: python scripts_wmp/rsi/status.py"""
import json
from pathlib import Path
import numpy as np

for d in sorted(Path('results/rsi').iterdir()):
    if not d.is_dir():
        continue
    log = (d/'log').read_text() if (d/'log').exists() else ''
    state = 'done' if 'EVAL_EXIT=0' in log else ('FAILED' if 'EVAL_EXIT=' in log else 'running')
    js = sorted(d.glob('*.json'))
    n_cfg = len((d/'configs.txt').read_text().splitlines()) if (d/'configs.txt').exists() else len(js)
    print(f'{d.name}: {state} ({len(js)}/{n_cfg} configs)')
    for f in js:
        r = json.loads(f.read_text())
        m = np.mean([e['max_placed'] for e in r['episodes']])
        print(f'    n{len(r["episodes"])} max {m:.3f}  {json.dumps(r["config"])}')
