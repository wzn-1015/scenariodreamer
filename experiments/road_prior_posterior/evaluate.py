"""Static diagnostic evaluation on the registered development cohort."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.road_prior_geometry import evaluate as static
from experiments.road_prior_geometry import report
from experiments.road_prior_vehicle_residual.evaluate import add_matched_control
from experiments.road_prior_posterior.train import build_decoder


if __name__ == '__main__':
    static.main(directory=HERE, arms=('official', 'posterior_control', 'posterior_retain'),
                decoder_builder=build_decoder, latent_cache=ROOT / 'experiments/road_prior_geometry/latent_cache')
    add_matched_control(HERE)
    report.main(directory=HERE, arms={'official': '官方权重基线', 'control': '均值潜变量微调',
                'posterior_control': '后验采样微调', 'posterior_retain': '后验采样＋标量门控'},
                pairs=(('posterior_control', 'control'), ('posterior_retain', 'posterior_control'),
                       ('posterior_retain', 'official')), title='后验采样与解码器生成质量诊断')
