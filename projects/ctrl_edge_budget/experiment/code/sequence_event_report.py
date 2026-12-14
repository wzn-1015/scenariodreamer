"""Build a reproducible paired-bootstrap report from frozen scene scores."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import audit
import sequence_events as exp


METHODS = (*exp.METHODS, 'E4')
STRATA = (*exp.EVENTS, 'quiet_low_speed', 'all', 'dynamic_macro')
METRICS = {
    'token_nll': 'Action NLL (nat/token)', 'ade_m': 'ADE (m)', 'fde_m': 'FDE (m)',
    'speed_w1_m_s': 'Speed W1 (m/s)', 'accel_w1_m_s2': 'Acceleration W1 (m/s²)',
    'yaw_w1_rad_s': 'Yaw-rate W1 (rad/s)',
}
LABELS = dict(zip(STRATA, ('Acceleration', 'Braking', 'Turning', 'Straight',
                           'Quiet low speed', 'All windows', 'Dynamic macro'), strict=True))
CONTROLS = {'native': 'CtRL-Sim', 'E0': 'Geometry', 'E1': 'Physical', 'E2': 'Shuffled',
            'E3': 'Persistence', 'E4': 'Distance-matched'}


def quantile(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def resample(values, masks, draws):
    points, simulations, deviations = {}, {}, {}
    for name, mask in masks.items():
        if not mask.any():
            points[name] = np.full(values.shape[1:], np.nan)
            deviations[name] = points[name].copy()
        else:
            group = values[mask]
            points[name] = group.mean(axis=0)
            deviations[name] = group.std(axis=0, ddof=1) if len(group) > 1 else np.full(group.shape[1:], np.nan)
        selected = mask[draws]
        size = selected.sum(1)[:, None, None]
        numerator = (values[draws] * selected[..., None, None]).sum(1)
        simulations[name] = np.divide(numerator, size, out=np.full_like(numerator, np.nan), where=size > 0)
    dynamic = exp.EVENTS[:3]
    points['dynamic_macro'] = np.mean([points[name] for name in dynamic], axis=0)
    simulations['dynamic_macro'] = np.mean([simulations[name] for name in dynamic], axis=0)
    # Descriptive SD of the equal-weight mixture of the three event groups.
    if all(masks[name].any() for name in dynamic):
        moment = np.mean([(values[masks[name]]**2).mean(0) for name in dynamic], axis=0)
        deviations['dynamic_macro'] = np.sqrt(np.maximum(0, moment - points['dynamic_macro']**2))
    else:
        deviations['dynamic_macro'] = np.full(values.shape[1:], np.nan)
    return points, simulations, deviations


def scalar(value):
    return float(value) if np.isfinite(value) else None


def holm(rows):
    """Keep missing tests at p=1 so an empty stratum cannot shrink the family."""
    adjusted = 0.
    ordered = sorted(rows, key=lambda r: 1. if r['p_centered'] is None else r['p_centered'])
    for rank, row in enumerate(ordered):
        p = 1. if row['p_centered'] is None else row['p_centered']
        adjusted = max(adjusted, min(1., (len(rows)-rank)*p))
        row['p_holm'] = adjusted if row['p_centered'] is not None else None


def analyse(records):
    values = np.array([[[r['scores'][arm][key] for key in METRICS] for arm in METHODS] for r in records])
    assert np.isfinite(values).all()
    masks = {name: np.array([name in r['events'] for r in records]) for name in STRATA[:5]}
    masks['all'] = np.ones(len(records), dtype=bool)
    draws = np.random.default_rng(exp.BOOT_SEED).integers(len(records), size=(exp.BOOT_DRAWS, len(records)))
    points, sims, sd = resample(values, masks, draws)
    count = {name: int(mask.sum()) for name, mask in masks.items()}
    counts = {'scene_counts': count, 'window_counts': count.copy(), 'unique_dynamic': int(
        np.logical_or.reduce([masks[name] for name in exp.EVENTS[:3]]).sum()),
        'overlap_matrix': {a: {b: int((masks[a] & masks[b]).sum()) for b in STRATA[:5]} for a in STRATA[:5]},
        'patterns': dict(Counter('+'.join(r['events']) for r in records))}
    summary, paired, family = {}, {}, []
    i = METHODS.index('E1')
    for group in STRATA:
        n = counts['unique_dynamic'] if group == 'dynamic_macro' else count[group]
        min_size = min(count[g] for g in exp.EVENTS[:3]) if group == 'dynamic_macro' else n
        summary[group] = {'n': n, 'exploratory_small_n': min_size < exp.MIN_GROUP, 'metrics': {}}
        paired[group] = {}
        for k, metric in enumerate(METRICS):
            summary[group]['metrics'][metric] = {}
            for j, method in enumerate(METHODS):
                summary[group]['metrics'][metric][method] = {
                    'mean': scalar(points[group][j, k]), 'sd': scalar(sd[group][j, k]),
                    'ci95': quantile(sims[group][:, j, k])}
            paired[group][metric] = {}
            for baseline in ('E3', 'E4', 'native', 'E0', 'E2'):
                j = METHODS.index(baseline)
                delta = points[group][i, k] - points[group][j, k]
                draws_delta = sims[group][:, i, k] - sims[group][:, j, k]
                finite = draws_delta[np.isfinite(draws_delta)]
                p = (1+np.count_nonzero(np.abs(finite-delta) >= abs(delta))) / (len(finite)+1) if len(finite) else None
                cell = {'delta': scalar(delta), 'ci95': quantile(draws_delta), 'p_centered': p,
                        'valid_draws': len(finite)}
                paired[group][metric][f'E1−{baseline}'] = cell
                if metric == 'token_nll' and baseline in ('E3', 'E4') and group in (*exp.EVENTS, 'dynamic_macro'):
                    family.append(cell)
    holm(family)
    return counts, summary, paired


def save_text(path, content):
    if not path.exists():
        pending = path.with_suffix(path.suffix + '.tmp')
        pending.write_text(content, encoding='utf-8')
        pending.replace(path)
    elif path.read_text(encoding='utf-8') != content:
        raise ValueError(f'Report differs from existing artifact: {path}')


def table(out, summary, paired):
    header = '<th>分层</th><th>n</th><th>指标</th>' + ''.join(
        f'<th>{name}<br>{CONTROLS[name]}</th>' for name in METHODS)
    header += '<th>E1 − E3<br>95% CI</th><th>E1 − E4<br>95% CI</th>'
    body = []
    for group, block in summary.items():
        for metric, label in METRICS.items():
            cells = []
            for method in METHODS:
                row = block['metrics'][metric][method]
                cells.append(f'{fmt(row["mean"])} ± {fmt(row["sd"])}')
            for comp in ('E1−E3', 'E1−E4'):
                row = paired[group][metric][comp]
                corrected = f'<br>Holm p={fmt(row["p_holm"])}' if 'p_holm' in row else ''
                cells.append(f'{fmt(row["delta"])} {interval(row["ci95"])}{corrected}')
            name = LABELS[group] + (' *' if block['exploratory_small_n'] else '')
            body.append('<tr>' + ''.join(f'<td>{x}</td>' for x in (name, block['n'], label, *cells)) + '</tr>')
    save_text(out / 'three_line_table.html', '<!doctype html><meta charset="utf-8">'
              '<title>运动事件分层三线表</title><style>body{font:15px system-ui;margin:2rem}'
              'table{border-collapse:collapse;border-block:2px solid}thead{border-bottom:1px solid}'
              'td,th{padding:.4rem .6rem;text-align:right;white-space:nowrap}</style>'
              '<h1>运动事件分层三线表</h1><p>均值 ± 场景标准差。每个方法使用相同场景。'
              '* 组内少于 10 个场景，或宏平均包含小组。</p>'
              '<table><thead><tr>' + header + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table>')


def fmt(value):
    return '—' if value is None else f'{value:.5f}'


def interval(bounds):
    return '—' if bounds is None else f'[{bounds[0]:+.5f}, {bounds[1]:+.5f}]'


def plot_scores(out, summary, metric, filename):
    if (out / filename).exists():
        return
    groups = exp.EVENTS
    fig, ax = plt.subplots(figsize=(10.4, 5.2), layout='constrained')
    x = np.arange(len(groups))
    colors = ('#626978', '#5998A5', '#B53E42', '#C99432', '#3C7155', '#785399')
    for i, (method, color) in enumerate(zip(METHODS, colors, strict=True)):
        for j, group in enumerate(groups):
            row = summary[group]['metrics'][metric][method]
            if row['mean'] is None:
                continue
            low, high = row['ci95']
            ax.plot(x[j]+(i-2.5)*.115, row['mean'], marker='o', color=color,
                    label=f'{method} {CONTROLS[method]}' if j == 0 else None)
            ax.vlines(x[j]+(i-2.5)*.115, low, high, color=color, linewidth=1.3)
    ax.set(xticks=x, xticklabels=[f'{LABELS[g]}\n(n={summary[g]["n"]})' for g in groups],
           ylabel=METRICS[metric], xlabel='Recorded motion event')
    ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.16), frameon=False)
    ax.grid(axis='y', alpha=.25)
    fig.savefig(out / filename, dpi=200)
    plt.close(fig)


def plot_delta(out, summary, paired):
    path = out / 'fig3_paired_delta.png'
    if path.exists():
        return
    groups = (*exp.EVENTS, 'dynamic_macro')
    fig, axes = plt.subplots(ncols=2, figsize=(10.8, 4.5), sharey=True, layout='constrained')
    for ax, metric in zip(axes, ('token_nll', 'ade_m'), strict=True):
        ax.axvline(0, color='#666666', linewidth=1, linestyle='--')
        for position, group in enumerate(groups):
            row = paired[group][metric]['E1−E3']
            if row['ci95'] is None:
                continue
            low, high = row['ci95']
            ax.hlines(position, low, high, color='#B53E42', linewidth=2)
            ax.plot(row['delta'], position, 'o', color='#B53E42')
        ax.set(xlabel=f'E1 − E3  |  {METRICS[metric]}', yticks=range(len(groups)),
               yticklabels=[f'{LABELS[g]} (n={summary[g]["n"]})' for g in groups])
        ax.grid(axis='x', alpha=.2)
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def verdict(summary, paired):
    def wins(group):
        if summary[group]['exploratory_small_n']:
            return False
        rows = paired[group]['token_nll']
        return all(r['ci95'] and r['ci95'][1] < 0 and r['p_holm'] < .05
                   for r in (rows['E1−E3'], rows['E1−E4']))
    if all(wins(g) for g in (*exp.EVENTS[:3], 'dynamic_macro')):
        return 'A', 'Go。动态各组均超过两种强对照，冻结方法后独立确认。'
    if wins('turning') and not wins('acceleration') and not wins('braking'):
        return 'B', '只保留转向条件化假设，在独立开发集复查。'
    row = paired['dynamic_macro']['token_nll']['E1−E3']
    if row['ci95'] and row['ci95'][0] > 0 and row['p_holm'] < .05:
        return 'C', 'No-Go。物理耦合在动态宏平均上落后纯持续性，保留纯持续性作为强基线。'
    if not any(wins(g) for g in exp.EVENTS[:3]):
        return 'D', 'No-Go。分层差异不足以支持稳定额外贡献，停止当前改进方向。'
    return 'mixed', 'No-Go。局部有改善，未达到普遍或仅转向的冻结门槛。'


def report(out, protocol, counts, summary, paired, decision, runtime, control, changes):
    thresholds = protocol['thresholds']
    rows = ['# 运动事件分层下的物理耦合与 Token 持续性', '', decision[1], '',
            '## 问题与实验组', '',
            '检验冻结 CtRL-Sim 物理因果耦合是否在动态事件中提供超出上一动作持续性的收益。'
            '共 81 个已评分窗口，每个场景一个 1 秒窗口。原生模型也是同场参照。', '',
            '- E0 使用冻结 k-disks 逐步几何边际。E1 使用速度差、对齐速度向量差和环绕航向增量差的转移代价。'
            'E2 在行列施加同一个 token 置换。E3 保留对角偏好，非对角能量统一为相同最大代价。'
            'E4 按四角点平均距离划分每行的八个等秩径向壳，在壳内独立置换 E1 代价并保留对角。', '',
            '- E1–E4 同样使用强度 2.0、混合 0.4、384 token 支持和相同 Sinkhorn 缩放及舍入。'
            '一元后验与转移只读取当前及已观察历史。首帧直接用几何后验，此后用上一已观察 token。'
            '预检发现旧批式提前停止会使截短前缀的一个 log 概率改变约 3.4×10⁻⁵。'
            '已保留原失败日志，E1–E4 均改为每对独立判断收敛，从冻结 logits 计算。原生与 E0 直接复用旧评分。',
            '动作 NLL 为逐步因果评分。旧整窗联合或平滑边际分数不进入检验。', '',
            '## 事件和统计口径', '',
            f'阈值来自 20 个旧校准窗口峰值的第 65 百分位，并使用预设下限。加速 ≥ {thresholds["acceleration"]:.4f} m/s²，'
            f'制动减速度 ≥ {thresholds["braking"]:.4f} m/s²，转向 ≥ {thresholds["turning"]:.4f} rad/s。'
            '使用 0.3 s 运动差，转向要求局部速度至少 1 m/s。动态事件允许重叠。'
            '无动态标签且窗口中位速度至少 1 m/s 的归为直行组，低速安静窗口独立列出并纳入全量。'
            '标签取自事后记录，只用于分层。ADE/FDE 从记录的起点积分，不将积分轨迹或未来真值回喂 CtRL-Sim。', '',
            '同一场景抽样索引跨方法和分层共享。10,000 次配对 bootstrap，区间为点态 95% 百分位。'
            'p 值由以观测差中心化的 bootstrap 双侧计算。五个汇总层级的两项主要 NLL 对照共同做 Holm 校正。'
            '动态宏平均对加速、制动、转向等权，保留重叠；组内不足 10 个窗口标为探索性。', '',
            '| 分层 | n | E1 NLL | E3 NLL | E4 NLL | E1−E3 差与 95% CI | E1−E4 差与 95% CI |',
            '| --- | ---: | ---: | ---: | ---: | --- | --- |']
    for group in STRATA:
        stats = summary[group]
        m = stats['metrics']['token_nll']
        d = paired[group]['token_nll']
        cells = [f'{fmt(d[c]["delta"])} {interval(d[c]["ci95"])}' for c in ('E1−E3', 'E1−E4')]
        rows.append('| ' + ' | '.join([LABELS[group], str(stats['n']), *(fmt(m[a]['mean']) for a in ('E1','E3','E4')),
                                      *cells]) + ' |')
    native = summary['all']['metrics']['token_nll']['native']['mean']
    dynamics = counts['overlap_matrix']
    h1 = np.mean([r['E1']['conditional_entropy_nats'] for r in control['fit_diagnostics']])
    h4 = np.mean([r['E4']['conditional_entropy_nats'] for r in control['fit_diagnostics']])
    failures = sorted(p.name for p in (out/'scenes').glob('*.failure.txt'))
    rows += ['', f'全量原生 CtRL-Sim NLL 为 {native:.5f} nat/token。动态标签共覆盖 {counts["unique_dynamic"]} 个场景。'
             f'加速×制动 {dynamics["acceleration"]["braking"]}，加速×转向 {dynamics["acceleration"]["turning"]}，'
             f'制动×转向 {dynamics["braking"]["turning"]}。完整指标、标准差和全部重叠见下方产物。', '',
             '## 验证、负结果与决策', '',
             f'- E4 精确匹配每个壳内代价的多重集和对角元素，换位后有 '
             f'{control["changed_off_diagonal_fraction"]:.1%} 的非对角代价值变化。'
             f'原始归一化核行熵最大差 {control["row_kernel_entropy_max_error_nats"]:.2g} nat。'
             f'旧校准池的观测条件行熵 E1 为 {h1:.5f}、E4 为 {h4:.5f} nat，'
             '均值差来自保留边际后的条件分配。边际检查及前缀不变性通过。', '',
             '- E1、E2、E3 独立停止相对旧批式停止的逐场 NLL 最大绝对差为 '
             + ' / '.join(f'{changes[a]:.2g}' for a in ('E1', 'E2', 'E3')) + ' nat/token。', '',
             f'- 全部 {runtime["scenes"]} 个有效窗口保留，分层结果显示所有组。'
             f'逐场失败日志 {len(failures)} 份。旧可见性排除和冒烟名单见协议，旧未舍入失败日志保留。', '',
             f'- 决策 {decision[0]}。{decision[1]} 当前数据是已用于上一轮的开发集，结论用于筛选方法。'
             '若开展新方向，优先研究历史动作持续性失效时的分布校准，例如比较加减速方向反转的历史条件触发与纯持续性，'
             '使用分离的新开发队列，先冻结选择规则。', '',
             '## 产物和复现', '',
             '[审计](audit.md) · [协议](protocol.json) · [运行日志](run.log) · '
             '[首次前缀检查日志](../sequence_event_stratification/run.log) · [三线表](three_line_table.html) · '
             '[汇总](summary.json) · [配对区间与 Holm](paired_bootstrap.json) · [事件计数](event_counts.json) · '
             '[E4 验证](control_validation.json) · [NLL 图](fig1_event_nll.png) · [ADE 图](fig2_event_ade.png) · '
             '[配对差图](fig3_paired_delta.png) · [逐场结果](scenes/)', '',
             '```powershell', "$p = 'projects/ctrl_edge_budget/experiment'",
             "$py = 'D:/download_software/3anaconda/envs/scenario-dreamer/python.exe'",
             "$env:OPENBLAS_NUM_THREADS = '2'", "$env:OMP_NUM_THREADS = '4'",
             "$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = '1'",
             '$out = "$p/experiment_results/sequence_event_stratification_v2"',
             '& $py -u "$p/code/sequence_events.py" --output $out --audit-only',
             '& $py -u "$p/code/sequence_events.py" --output $out',
             '& $py -u "$p/code/sequence_event_report.py" --output $out', '```', '',
             '[CtRL-Sim 论文](https://proceedings.mlr.press/v270/rowe25a.html) · '
             '[Sinkhorn 边际舍入](https://arxiv.org/abs/1705.09634)', '']
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if (out / 'completion.json').exists():
        print(f'Already complete: {out}', flush=True)
        return
    protocol = audit.load(out / 'protocol.json')
    assert protocol['code'][Path(__file__).relative_to(audit.ROOT).as_posix()] == audit.digest(Path(__file__))
    runtime = audit.load(out/'scoring_complete.json')
    ids = [scene for c in protocol['cohorts'] for scene in c['included_scenes']]
    assert len(ids) == len(set(ids)) == runtime['scenes']
    records = [audit.load(out / 'scenes' / f'{s}.json') for s in ids]
    assert [row['scene'] for row in records] == ids
    counts, summary, paired = analyse(records)
    decision = verdict(summary, paired)
    control = audit.load(out/'control_validation.json')
    exp.write_new_or_check(out/'event_counts.json', counts)
    exp.write_new_or_check(out/'summary.json', {'groups': summary, 'decision': list(decision)})
    exp.write_new_or_check(out/'paired_bootstrap.json', paired)
    table(out, summary, paired)
    plot_scores(out, summary, 'token_nll', 'fig1_event_nll.png')
    plot_scores(out, summary, 'ade_m', 'fig2_event_ade.png')
    plot_delta(out, summary, paired)
    changes = {a: max(abs(r['nll_difference_from_previous_batch_stopping'][a]) for r in records)
               for a in ('E1', 'E2', 'E3')}
    save_text(out/'event_stratified_report_zh.md',
              report(out, protocol, counts, summary, paired, decision, runtime, control, changes))
    audit.save(out/'completion.json', {**runtime, 'closed_loop': False, 'confirmation': False,
                                       'decision': list(decision), 'bootstrap_draws':exp.BOOT_DRAWS})
    print(f'Complete. Counts={counts["scene_counts"]}. Decision {decision[0]}', flush=True)


if __name__ == '__main__':
    main()
