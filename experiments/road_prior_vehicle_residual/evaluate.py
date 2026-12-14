"""Replay the corrected replacement on the preceding fixed static cohort."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.road_prior_geometry import evaluate as static
from experiments.road_prior_geometry import report
from experiments.road_prior_vector.model import build_decoder

ARM = 'vehicle_residual_replace'
PREVIOUS = ROOT / 'experiments/road_prior_geometry'


def read(path):
    return json.loads(path.read_text())


def add_matched_control(directory):
    provenance = {}
    for seed in (0, 1, 2):
        current = directory / f'static_seed{seed}'
        previous = PREVIOUS / f'static_seed{seed}'
        assert read(current / 'scene_manifest.json')['sources'] == read(previous / 'scene_manifest.json')['sources']
        assert read(current / 'reference_manifest.json') == read(previous / 'reference_manifest.json')
        control = PREVIOUS / f'training/control_seed{seed}/best.pt'
        expected = read(previous / 'protocol.json')['weights']['control']
        assert static.reference.sha(control) == expected
        provenance[str(seed)] = {'control_checkpoint_sha256': expected,
                                 'previous_static_sha256': static.reference.sha(previous / 'static_metrics.json')}
        for name in ('static_metrics.json', 'supplementary_road_metrics.json', 'road_scene_totals.json'):
            result = read(current / name)
            source = read(previous / name)
            left = result['arms']['official'] if name == 'static_metrics.json' else result['official']
            right = source['arms']['official'] if name == 'static_metrics.json' else source['official']
            if isinstance(left, dict):
                assert left.keys() == right.keys()
                np.testing.assert_allclose(list(left.values()), list(right.values()), atol=1e-10, rtol=1e-10)
            else:
                np.testing.assert_allclose(left, right, atol=1e-10, rtol=1e-10)
            if name == 'static_metrics.json':
                result['arms']['control'] = source['arms']['control']
            else:
                result['control'] = source['control']
            (current / name).write_text(json.dumps(result, indent=2), encoding='utf-8')
    (directory / 'control_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')


def main(directory=HERE, arm=ARM, title='车辆特征残差替换分支静态对比'):
    static.main(directory=directory, arms=('official', arm), decoder_builder=build_decoder,
                latent_cache=PREVIOUS / 'latent_cache')
    add_matched_control(directory)
    label = '车辆残差替换 L2A' if arm == ARM else '原始 L2A 后标量门控'
    report.main(directory=directory, arms={'official': '官方权重基线', 'control': '同条件微调对照',
                                         arm: label},
                pairs=((arm, 'control'), (arm, 'official')), title=title)


if __name__ == '__main__':
    main()
