import json
from pathlib import Path
import shutil

root = Path(r'D:\scenario-dreamer')
here = root / 'experiments/merge_event_control'
cohort = here / 'waymo_prospective'
round_dir = cohort / 'rounds/long_obstacles_seed0'
work = Path(__file__).resolve().parent
output = work.parent / 'outputs'
complete = json.loads((round_dir / 'completion.json').read_text(encoding='utf-8'))
summary = json.loads((cohort / 'summary_long_obstacles_simple_routes.json').read_text(encoding='utf-8'))
arms = summary['arms']
n = len(summary['matched_cases'])
assert n == 14
lines = ['# 周边车辆预测时域单变量消融（2026-12-02）', '',
         '固定修正后的独立队列14个场景、种子0。仅将旧多车联合前瞻中周边车辆匀速外推时域从1.2秒延长到3.2秒；候选集、每步32个候选预算、随机扰动、目标间隔、IDM自车和仿真时长均沿用旧设置。', '',
         f'本轮新增{complete["new_rollouts"]}条回放，复用42条已保存对照。场景、地图和对照轨迹的SHA-256在运行前后完全一致。旧打分默认路径通过41组逐元素一致性检查。', '',
         '| 指定顺序 | 原始CtRL-Sim成功 | 旧联合前瞻成功 | 延长时域成功 | 相对旧联合前瞻新增/丢失成功 | 相对旧联合前瞻差值及95%场景重采样区间 |',
         '|---|---:|---:|---:|---:|---|']
for label, new, old, metric in [('目标车后行', 'envelope_long_obstacles', 'envelope', 'target_behind'),
                                 ('目标车先行', 'envelope_long_obstacles_ahead', 'envelope_ahead', 'target_ahead')]:
    compare = complete['comparisons_to_joint_lookahead'][new]
    lo, hi = compare['scene_bootstrap_ci95_pp']
    lines.append(f'| {label} | {arms["original"][metric]}/{n} | {arms[old][metric]}/{n} | {arms[new][metric]}/{n} | {compare["new_successes"]}/{compare["lost_successes"]} | {compare["delta_pp"]:+.1f}个百分点 [{lo:+.1f}, {hi:+.1f}] |')
lines += ['', '| 指定顺序 | 旧→新：自车碰撞 | 旧→新：目标车与背景车碰撞 | 旧→新：目标车偏离走廊 |', '|---|---:|---:|---:|']
for label, new, old in [('目标车后行', 'envelope_long_obstacles', 'envelope'), ('目标车先行', 'envelope_long_obstacles_ahead', 'envelope_ahead')]:
    cells = [f'{arms[old][metric]}/{n} → {arms[new][metric]}/{n}' for metric in ('collision', 'target_background_collision', 'target_corridor_loss')]
    lines.append('| ' + ' | '.join([label, *cells]) + ' |')
lines += ['', f'两种顺序均成功：旧联合前瞻{summary["both_orders_successful"]["envelope"]}/{n}，延长时域{summary["both_orders_successful"]["envelope_long_obstacles"]}/{n}。', '',
          '区间按14个场景配对重采样10000次，仅描述小样本不确定性。全部场景进入统计；既有的短路线观察截断另行保留，未因失败而筛除案例。', '',
          '完整指标表如下。', '']
body = (cohort / 'RESULTS_long_obstacles_simple_routes.md').read_text(encoding='utf-8')
deliverable = '\n'.join(lines) + '\n' + body
(output / 'long_obstacles_results.md').write_text(deliverable, encoding='utf-8')
(round_dir / 'RESULTS.md').write_text(deliverable, encoding='utf-8')
(output / 'long_obstacles_comparison.json').write_text(json.dumps({'completion': complete, 'summary': summary}, ensure_ascii=False, indent=2), encoding='utf-8')
for name in ('prepare_round.py', 'verify_round.py', 'run_round.py', 'finalize_round.py'):
    shutil.copy2(work / name, round_dir / name)

protocol = here / 'PROTOCOL.md'
text = protocol.read_text(encoding='utf-8')
heading = '## 周边车辆预测时域消融（2026-12-02）'
if heading not in text:
    paragraph = [heading, '', '固定修正后的14个独立场景和种子0，新增 `envelope_long_obstacles` 与 `envelope_long_obstacles_ahead`。唯一改动是旧联合前瞻的周边车匀速外推时域由1.2秒延长到3.2秒；候选集、32个候选预算和随机扰动保持原设置。复用42条原始及联合前瞻对照，新增28条轨迹。旧方法默认打分41组检查完全一致，运行前后地图、队列和对照轨迹的SHA-256相同。', '']
    for label, new, old, metric in [('后行', 'envelope_long_obstacles', 'envelope', 'target_behind'), ('先行', 'envelope_long_obstacles_ahead', 'envelope_ahead', 'target_ahead')]:
        a, b = arms[new], arms[old]
        paragraph.append(f'{label}目标成功由{b[metric]}/{n}变为{a[metric]}/{n}；自车碰撞由{b["collision"]}/{n}变为{a["collision"]}/{n}；目标车与背景车碰撞由{b["target_background_collision"]}/{n}变为{a["target_background_collision"]}/{n}。')
    paragraph += ['', f'双顺序成功：旧联合前瞻{summary["both_orders_successful"]["envelope"]}/{n}，新版本{summary["both_orders_successful"]["envelope_long_obstacles"]}/{n}。完整配对指标见 `waymo_prospective/RESULTS_long_obstacles_simple_routes.md`，预登记、代码备份、校验及相对旧联合前瞻的变化见 `waymo_prospective/rounds/long_obstacles_seed0/`。该轮已完成，续跑应跳过已有新方法轨迹，每次仅登记一个新消融因素。', '', '```powershell', 'python experiments/merge_event_control/rollout.py --prospective --fast-idm --seeds 0 --arms original envelope envelope_ahead envelope_long_obstacles envelope_long_obstacles_ahead', 'python experiments/merge_event_control/evaluate.py --prospective', 'python experiments/merge_event_control/report.py --prospective --simple-routes --tag long_obstacles --arms original envelope envelope_ahead envelope_long_obstacles envelope_long_obstacles_ahead', '```', '']
    protocol.write_text(text.rstrip() + '\n\n' + '\n'.join(paragraph), encoding='utf-8')
print('\n'.join(lines))
