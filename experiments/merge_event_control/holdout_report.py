"""Report the locked collision comparison and a source-shard bootstrap sensitivity check."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def shard_interval(rows, manifest, seeds, reference, treatment, metric):
    by_key = {(r['scene'], r['seed'], r['arm']): r for r in rows}
    shards = defaultdict(list)
    for case in manifest['scenes']:
        scene = case['scene']
        shard = case['source'].split('_')[0]
        differences = [int(by_key[scene, seed, treatment][metric]) - int(by_key[scene, seed, reference][metric])
                       for seed in seeds]
        shards[shard].append(float(np.mean(differences)))
    totals = np.asarray([sum(values) for values in shards.values()])
    counts = np.asarray([len(values) for values in shards.values()])
    choices = np.random.default_rng(47).integers(0, len(shards), (10000, len(shards)))
    estimates = totals[choices].sum(axis=1) / counts[choices].sum(axis=1) * 100
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def main(round_dir, cohort):
    rows = json.loads((round_dir / 'collision_rows.json').read_text(encoding='utf-8'))
    manifest = json.loads((cohort / 'cohort_testing.json').read_text(encoding='utf-8'))
    summaries = json.loads((round_dir / 'collision_summary.json').read_text(encoding='utf-8'))
    summary = summaries[-1]
    n = summary['pairs_per_arm']
    metrics = {'target_collision': '指定车对碰撞', 'qualified_collision': '符合碰撞前条件',
               'qualified_merge_collision': '符合条件且在汇入范围', 'unrelated_collision': '与第三方碰撞',
               'target_left_corridor': '目标车曾离开走廊'}
    candidates = {'original': '原始 CtRL-Sim', 'target_rtg': '指定车回报倾斜',
                  'track_ahead': '路线引导候选', 'risk_distance': '平面风险', 'risk_route': '道路路线风险'}
    scenes = len(manifest['scenes'])
    shard_count = len({case['source'].split('_')[0] for case in manifest['scenes']})
    lines = ['# 独立分片确认结果', '',
             f'{scenes} 个冻结初态来自 {shard_count} 个与开发队列不重叠的数据分片。'
             f'每种方法有 {n} 个场景与种子配对，种子为 {summary["seeds"]}。', '',
             '| 方法 | ' + ' | '.join(metrics.values()) + ' |',
             '|---|' + '---:|' * len(metrics)]
    for arm, counts in summary['counts'].items():
        lines.append('| ' + candidates.get(arm, arm) + ' | ' + ' | '.join(f'{counts[key]}/{n}' for key in metrics) + ' |')
    lines += ['', '| 道路路线风险相对平面风险 | 差值（百分点） | 95% 区间，按场景 | 95% 区间，按分片 |',
              '|---|---:|---:|---:|']
    for comparison in summary['comparisons']:
        if comparison['reference'] != 'risk_distance':
            continue
        metric = comparison['metric']
        scene_ci = comparison['scene_bootstrap_ci95_pp']
        shard_ci = shard_interval(rows, manifest, summary['seeds'], 'risk_distance', 'risk_route', metric)
        lines.append(f'| {metrics[metric]} | {comparison["delta_pp"]:+.1f} | '
                     f'[{scene_ci[0]:.1f}, {scene_ci[1]:.1f}] | [{shard_ci[0]:.1f}, {shard_ci[1]:.1f}] |')
    motion_path = round_dir / 'motion_risk_distance_vs_risk_route.json'
    if motion_path.is_file():
        motion = json.loads(motion_path.read_text(encoding='utf-8'))
        lines += ['', f'同窗运动诊断覆盖 {motion["observed_pairs"]}/{motion["all_pairs"]} 个配对。', '',
                  '| 方法 | 绝对加速度 P95 (m/s²) | 绝对急动度 P95 (m/s³) | 绝对角速度 P95 (rad/s) |',
                  '|---|---:|---:|---:|']
        for arm, values in motion['medians'].items():
            lines.append(f'| {candidates[arm]} | {values["abs_accel_p95_m_s2"]:.2f} | '
                         f'{values["abs_jerk_p95_m_s3"]:.2f} | {values["abs_yaw_rate_p95_rad_s"]:.3f} |')
    lines += ['', '首要指标使用事先固定的汇入范围。走廊与运动统计为闭环仿真的内部质量指标。'
              '第三方接触在自车或指定车与其他交通参与者之间判定。这里未接入真实未来轨迹。', '']
    (round_dir / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(round_dir / 'RESULTS.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('cohort', type=Path)
    args = parser.parse_args()
    main(args.round_dir, args.cohort)
