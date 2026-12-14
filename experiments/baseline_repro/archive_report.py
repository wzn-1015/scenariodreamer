"""Archive and report existing baseline evidence; performs no experiments."""
import hashlib
import csv
import json
from pathlib import Path
import subprocess
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    audit = json.loads((OUT / 'audit.json').read_text())
    verification = {'checkpoints': {}, 'source_commit': subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    for name, record in audit['checkpoints'].items():
        actual = digest(ROOT / 'checkpoints' / name / 'last.ckpt')
        assert actual == record['sha256'], name
        verification['checkpoints'][name] = actual
    verification['eval_set_sha256'] = digest(ROOT / 'metadata/waymo_eval_set.pkl')
    assert verification['eval_set_sha256'] == audit['evaluation_set']['file_sha256']
    verification['official_source_diff'] = subprocess.check_output(
        ['git', 'diff', 'HEAD', '--', 'eval.py', 'metrics.py', 'utils/metrics_helpers.py', 'models', 'nn_modules', 'policies', 'simulator.py'],
        cwd=ROOT, text=True)
    assert verification['official_source_diff'] == ''
    rows = list(csv.DictReader((OUT / 'idm_seed0_scenes.csv').open(encoding='utf-8')))
    closed = json.loads((OUT / 'idm_seed0_metrics.json').read_text())
    assert len(rows) == closed['n_scenes'] == 75
    mapping = {'collision': 'collision_rate', 'off_route': 'off_route_rate',
               'completed': 'completed_rate', 'progress': 'progress_mean'}
    verification['closed_loop_csv_differences'] = {
        dest: sum(float(row[src]) for row in rows) / len(rows) - closed[dest]
        for src, dest in mapping.items()}
    assert max(map(abs, verification['closed_loop_csv_differences'].values())) < 1e-10
    verification['archived_files_byte_identical'] = {
        name: (OUT / name).read_bytes() == (ROOT / 'runs/baseline_20261201' / name).read_bytes()
        for name in ('scene_metrics.json', 'idm_seed0_metrics.json', 'idm_seed0_scenes.csv', 'idm_seed0_config.yaml')}
    assert all(verification['archived_files_byte_identical'].values())
    verification['unified_inputs'] = {
        name: {'sha256': digest(ROOT / 'runs/baseline_20261201/scene_metrics' / name),
               'bytes': (ROOT / 'runs/baseline_20261201/scene_metrics' / name).stat().st_size}
        for name in ('generated.bin', 'ground_truth.bin', 'unified_index.json')}
    generations = []
    for path in sorted((ROOT / 'slurm_logs').glob('gen_initial*/.hydra/config.yaml')):
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        ev = cfg['ldm']['eval']
        generations.append({'log_directory': path.parent.parent.name,
                            'config_sha256': digest(path),
                            **{k: ev.get(k) for k in ('seed', 'sample_offset', 'num_samples', 'batch_size')},
                            'num_l2l_blocks': cfg['ldm']['model']['num_l2l_blocks']})
    (OUT / 'generation_seed_manifest.json').write_text(json.dumps(generations, indent=2), encoding='utf-8')
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    original = json.loads((OUT / 'scene_metrics.json').read_text())
    result = json.loads((OUT / 'reevaluated_metrics.json').read_text())
    expected = [38.80, 13.56, .21, .81, .10, .26, .26, 1.29,
                .05, .03, .08, .43, .29, .38, 4.01]
    rows, flags = [], []
    items = list(result['lane_metrics'].items()) + list(result['agent_metrics'].items())
    assert len(items) == len(expected) == 15
    for (key, value), ref in zip(items, expected):
        delta = value - ref
        relative = delta / ref * 100
        rows.append(f'| {key} | {ref:.2f} | {value:.6f}（Δ={delta:+.6f}；{relative:+.2f}%） |')
        if abs(relative) > 20:
            flags.append(f'- `{key}`：{value:.6f} 对 {ref:.2f}，差值 {delta:+.6f}，相对偏差 {relative:+.2f}%。')
    differences = {key: result[group][key] - original[group][key]
                   for group in ('lane_metrics', 'agent_metrics') for key in result[group]}
    max_difference = max(map(abs, differences.values()))
    text = '''# Scenario Dreamer 官方公开权重基线评估

范围：仅评估已有缓存、归档已有结果；未训练、未生成新场景、未运行新闭环实验、未改模型或官方指标代码。

## 15 项初始场景指标

比较基准为仓库 README 的 **Scenario Dreamer L Waymo / 250k-step 公开权重**，不是论文 165k-step 数值。保留官方 JSD、Frechet 缩放；collision_rate 单位为 %，其差值为百分点。Δ=本地−官方，相对偏差=Δ/官方×100%。为保持指定三列，差值放在本地值单元格。

| 指标名 | 官方 README 期望值 | 本地复现值（差值；相对偏差） |
|---|---:|---:|
'''
    text += '\n'.join(rows)
    text += f'''

生成样本数 **50,000**，有效样本数 **50,000**；测试集为 `metadata/waymo_eval_set.pkl` 指定的 **50,000** 个唯一文件，引用文件全部存在。评估随机种子 **0**。缓存历史生成采用 batch=1、多次分块重启，不能将其描述为“单次 seed=0 生成 50,000 个场景”。已提取全部 {len(generations)} 份历史 Hydra 配置的 seed/offset/样本数到 `generation_seed_manifest.json`；存在重启/重叠记录，日志条目不是独立样本计数，也不能仅凭配置判断每个文件最终由哪次重启写入。示例：gen_initial seed=0；00293 seed=293；00500 seed=500；49500 seed=49500。

## 执行方式与证据边界

2026-12-06 实际尝试用户指定命令：

```powershell
python eval.py dataset_name=waymo model_name=ldm ldm.eval.mode=metrics
```

该官方入口在计算前报错：`TypeError: Metrics.__init__() takes 2 positional arguments but 3 were given`。原因是 `eval.py:45` 调用 `Metrics(cfg, cfg_ae)`，但 `metrics.py` 仅接受 `cfg`。此外默认 run_name 指向 Base，评估 Large 必须显式指定 Large 的缓存路径/run_name。未改动这两个官方文件，不能声称上述命令成功完成。

本次替代入口：

```powershell
& D:/download_software/3anaconda/envs/scenario-dreamer/python.exe -u experiments/baseline_repro/evaluate_cached.py
```

它重新执行未修改的 `compute_lane_metrics` 和 `compute_agent_metrics`，不读取历史分阶段指标结果。输入为此前从全部原始缓存转换得到的磁盘统一格式对象（`runs/baseline_20261201/scene_metrics/generated.bin`、`ground_truth.bin`、`unified_index.json`），不是本次重新转换全部原始 pickle。转换和原始输入计数的既有审计见 `audit.json`、`conversion_equivalence.json`；后者仅证明当时抽查的 16 对串行/线程转换字节一致，不是对所有磁盘缓存的独立完整性证明。

本次重算结果见 `reevaluated_metrics.json`，与原始归档 `scene_metrics.json` 的最大绝对差为 **{max_difference:.12g}**；逐项差值见 `reevaluation_comparison.json`。原始 `scene_metrics.json` 原样复制，未伪装为本次官方入口的输出。

## Checkpoint 与输入校验

本次重新计算 SHA-256，全部匹配 README（`verification.json`）。

'''
    for name, sha in verification['checkpoints'].items():
        text += f'- `{name}/last.ckpt`：`{sha}`\n'
    text += f"\n测试集清单 SHA-256：`{verification['eval_set_sha256']}`。\n"
    text += f"\n评估源代码提交：`{verification['source_commit']}`。统一格式输入缓存的本次 SHA-256 和大小见 `verification.json`，用于固定本次重算输入。\n"
    text += '''
## 超过 20% 的偏差排查

'''
    text += '\n'.join(flags)
    text += '''

已核查：

- LDM、AE 权重哈希匹配；官方模型、指标、策略文件无本次修改，排除明显权重错配与本地指标公式改写。
- 生成/GT 各 50,000，既有转换记录的有效图为 50,000；测试集清单哈希匹配，未发现缺失引用。不是用少量新生成样本代替 50k。
- 历史抽查的 4 份生成配置经路径规范化后，模型/数据配置与 Large 设置无实质差异（`cache_provenance_summary.json`、`cache_config_comparison.json`）；历史 Large 为 3 个 L2L block。不能把仅做 metrics 时配置中的默认 1 个 block 当作历史生成确实使用 Base 的证据，metrics 不执行模型。
- 三项异常均属于车道拓扑分布 Frechet。实现先构建关键点图，对度数、可达节点数、最短路径跳数统计后计算距离，connectivity/convenience 另乘 10；保留这些官方缩放，没有再缩放来追平 README。车辆 JSD、路线长度接近也不能保证图拓扑分布完全匹配。
- 已确认历史生成批大小/分块重置种子不同于单次生成；环境中 NumPy 1.26.4、SciPy 1.11.4，与 environment.yml 的 1.21.5/1.10.1 不同。这些是待验证因素，不能在没有对照实验时认定为根因。
- 当前权重哈希和配置一致，不能单独证明历史缓存的每一步采样实现都与官方完全相同；历史生成代码版本及每个样本最终写入轮次尚未完整追溯。此处保留来源局限，不以当前源码干净倒推历史采样过程完全一致。

结论：上述三项尚未对齐，根因未被唯一确定。按要求不新增生成、不同种子或依赖版本对照实验；本报告不将结果称为“全部指标复现成功”。

## 已有闭环结果：75 环境 IDM 基线，非论文表 4 复现

原样归档 `idm_seed0_metrics.json`、`idm_seed0_scenes.csv`（75 行）、`idm_seed0_config.yaml`。自车碰撞率 **34.6667%**，偏离路线率 **0%**，路线完成率 **61.3333%**，平均 progress **148.3193 m**。偏离路线率不能直接当成表 4 的 Offroad 指标；初始场景车辆碰撞率也不是闭环自车碰撞率。本次没有重跑闭环。

| 设置 | 本地已有闭环 | 论文表 4 |
|---|---|---|
| 场景来源 | 仓库附带的官方预生成 200 m 示例环境；不是本次 50k 初始场景缓存 | Waymo held-out 测试场景；另有专门生成的 SD 55 m / 100 m 环境 |
| 数量 | 75 个，未筛掉任何环境 | 每种设置 250 个 |
| 路线长度 | 200 m | Waymo 平均约 55 m；SD 为 55 m / 100 m |
| 自车策略 | 规则 IDM | GPUDrive 中训练的 PPO RL planner（100 个训练场景） |
| 随机种子 | 单种子 0 | 5 个种子，报告均值±标准差 |
| 其他交通参与者 | 公开 1M-step CtRL-Sim，tilt=+10，车辆/行人/骑行者 | Log Replay 或 CtRL-Sim 正/负 tilt，依表中行设置 |
| 时间与几何设置 | 400 步，dt=0.1 s；agent_scale=1.0 | 本地未逐项对齐论文全部仿真配置，不视为可直接比较 |

特别澄清：历史 `idm_seed0_metrics.json` 的 environment_set 文本提到“paper ... 500m set”，这是旧说明中的错误，归档保持原样；表 4 实际为 **55/100 m**，不是 500 m。论文中其他长距离环境示例不能替代表 4 的定义。当前 README 的更新 PPO 结果也不能代替原论文表 4。

论文来源：[Scenario Dreamer, Table 4](https://arxiv.org/html/2503.22496v1)（表题明确 250 scenes、55m/100m、5 seeds）；参考数值来源为本仓库 `README.md` 的 Expected Performance，而非表 4。

## 归档与可核对范围

原始结果来自 `runs/baseline_20261201/`，本目录保存可提交的汇总、75 场景逐项结果、配置和审计证据。大型权重、原始数据及磁盘统一缓存未提交；外部可核对指标表及闭环 CSV 汇总，重新计算全部指标仍需本地输入缓存。`artifact_manifest.json` 提供已归档文件 SHA-256 和字节数。

提交状态：本次 `git add -- experiments/baseline_repro/scene_metrics.json` 被文件系统拒绝，报错 `Unable to create .git/index.lock: Permission denied`；当前会话对 `.git` 只有读权限。因此不能宣称已提交。完成归档核验后，可在有仓库写权限的终端执行本目录 `COMMIT_INSTRUCTIONS.txt` 中的精确命令。已有无关修改保留，不纳入提交。
'''
    (OUT / 'RESULTS.md').write_text(text, encoding='utf-8')
    manifest = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)}
                for p in sorted(OUT.iterdir()) if p.is_file() and p.name != 'artifact_manifest.json'}
    (OUT / 'artifact_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Report and archive hashes complete.', flush=True)


if __name__ == '__main__':
    main()
