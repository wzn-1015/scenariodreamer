"""Test causal motion-profile guards on cached path decisions."""

import argparse
import json
from pathlib import Path

import numpy as np


KEYS = ('ade_m', 'fde_m', 'token_nll', 'sample_energy_m', 'accel_w1_m_s2',
        'yaw_w1_rad_s', 'over_6m_s2_pct')
REPORTS = ('original', 'unguarded', 'relative_guard', 'history_guard')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def motion_quantiles(trajectory):
    speed = np.linalg.norm(np.diff(trajectory[:, :2], axis=0), axis=1)/.1
    acceleration = np.abs(speed[3:]-speed[:-3])/.3
    yaw = np.abs((np.diff(trajectory[:, 4])+np.pi) % (2*np.pi)-np.pi)/.1
    return np.array([np.quantile(acceleration,.95), np.quantile(yaw,.95)])


def measure(manifest_dir, cache_dir):
    manifest = read(manifest_dir / 'manifest.json')
    protocol = read(cache_dir / 'protocol.json')
    lookup = {row['scene']: row for row in manifest['scenes']}
    t = manifest['evaluation_first_frame'] - manifest['first_frame']
    rows = []
    for name in protocol['scene_names']:
        result = read(cache_dir / f'{name}.json')['arms']
        native = result['native_argmax']
        candidate = result['geometry_trajectory_medoid']
        shape = motion_quantiles(np.asarray(candidate['trajectory']))
        native_shape = motion_quantiles(np.asarray(native['trajectory']))
        with np.load(manifest_dir / lookup[name]['file']) as raw:
            history_shape = motion_quantiles(raw['actors'][1, t-8:t+1])
        relative = bool((shape <= native_shape + 1e-8).all())
        historical = bool((shape <= np.maximum(native_shape, history_shape + np.array([.25,.025]))).all())
        def fallback(enabled):
            chosen = candidate if enabled else native
            # The decoder choice never changes the calibrated posterior.
            return [candidate[key] if key in ('token_nll', 'sample_energy_m') else chosen[key] for key in KEYS]
        rows.append({'scene': name, 'relative': relative, 'history': historical,
                     'original': [native[k] for k in KEYS], 'unguarded': fallback(True),
                     'relative_guard': fallback(relative), 'history_guard': fallback(historical)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('general-input', 'general-cache', 'output'):
        p.add_argument(f'--{flag}', type=Path, required=True)
    for flag in ('balanced-input', 'balanced-cache'):
        p.add_argument(f'--{flag}', type=Path)
    args = p.parse_args()
    out = args.output
    out.mkdir(exist_ok=True)
    dest = out / 'completion.json'
    if dest.exists():
        return
    groups = [measure(args.general_input, args.general_cache)]
    if (args.balanced_input is None) != (args.balanced_cache is None):
        raise ValueError('Pass both balanced-cohort paths')
    if args.balanced_input is not None:
        groups.append(measure(args.balanced_input, args.balanced_cache))
        if {r['scene'] for r in groups[0]} & {r['scene'] for r in groups[1]}:
            raise ValueError('Overlapping records')
    size = sum(map(len,groups))
    rng = np.random.default_rng(20261211)
    idx = [rng.integers(len(rows), size=(2000,len(rows))) for rows in groups]
    summary = {}
    for arm in REPORTS:
        values = [np.array([r[arm] for r in rows]) for rows in groups]
        baseline = [np.array([r['original'] for r in rows]) for rows in groups]
        delta = sum((v-b)[i].sum(1) for v,b,i in zip(values,baseline,idx,strict=True))/size
        mean = dict(zip(KEYS,np.concatenate(values).mean(0).tolist(),strict=True))
        ci = dict(zip(KEYS,np.quantile(delta,[.025,.975],axis=0).T.tolist(),strict=True))
        summary[arm] = {'means': mean, 'ci95_delta': ci}
    overall = [r for rows in groups for r in rows]
    counts = {key: sum(r[key] for r in overall) for key in ('relative','history')}
    (out/'three_line_table.html').write_text(
        '<!doctype html><meta charset=utf-8><title>自然性回退对照</title>'
        '<style>table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
        'td,th{padding:8px;text-align:right}</style><h1>自然性回退对照</h1>'
        '<table><thead><tr><th>指标</th>' + ''.join(f'<th>{a}</th>' for a in REPORTS) + '</tr></thead><tbody>' +
        ''.join(f'<tr><th>{key}</th>' + ''.join(f'<td>{summary[a]["means"][key]:.6g}</td>' for a in REPORTS)
                + '</tr>' for key in KEYS) + '</tbody></table>', encoding='utf-8')
    with dest.open('x',encoding='utf-8') as file:
        json.dump({'counts':counts,'summary':summary,'rows':overall,'scenes':[len(g) for g in groups],
                   'exploratory':True,'closed_loop':False,'confirmation':False},file,indent=2)
    print(json.dumps({'counts': counts, 'joint': {a: {k: summary[a]['means'][k] for k in ('ade_m','token_nll','accel_w1_m_s2','yaw_w1_rad_s')}
                                                  for a in REPORTS}}, indent=2))


if __name__ == '__main__':
    main()
