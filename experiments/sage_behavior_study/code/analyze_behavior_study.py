"""Audit the full paired grid and report measured results, including failures."""
import argparse,csv,json,math,pathlib,time
import numpy as np
import torch
from behavior_protocol import BEHAVIOR_STORE,protocol
from behavior_rollout import trajectory_metrics
from behavior_statistics import RATE_METRICS,MEAN_METRICS,paired_difference,require_complete,summarize_method
from study_common import save_json,sha256

LABELS={'reference':'Frozen CtRL-Sim','weight_mix_0.0':'Realism expert',
        'weight_mix_0.5':'Weight mix 0.5','weight_mix_1.0':'Adversarial expert',
        'probability_mix_0.5':'Probability mix 0.5','rtg_control_0.0':'Native RTG 0',
        'rtg_control_-10.0':'Native RTG -10'}


def method_key(method,intensity):return method+('_'+str(intensity) if intensity is not None else '')


def exact_discordant_p(a,b):
    gained=int(((a==1)&(b==0)).sum());lost=int(((a==0)&(b==1)).sum());n=gained+lost
    probability=min(1.,2*sum(math.comb(n,k) for k in range(min(gained,lost)+1))/2**n) if n else 1.
    return {'gained_scenes':gained,'lost_scenes':lost,'exact_two_sided_mcnemar_p':probability,
            'multiplicity_adjustment':'none; descriptive/exploratory'}


def read_suite(p,policy,suite):
    scenes=p['test_scenes'] if suite=='primary' else p[suite+'_scenes']
    variants=(p['primary_variants'] if policy=='idm' else p['transfer_variants']) if suite=='primary' else p[suite+'_variants']
    seeds=(p['test_seeds'] if policy=='idm' else [p['transfer_seed']]) if suite=='primary' else p['robustness_seeds'] if suite=='robustness' else p['test_seeds']
    folder=BEHAVIOR_STORE/'evaluation'/('test' if suite=='primary' else suite)/policy
    keys=[method_key(*v) for v in variants]
    expected={(s,seed,key) for s in scenes for seed in seeds for key in keys}
    rows=[];observed=[];by_method={key:{} for key in keys}
    digest=sha256(BEHAVIOR_STORE/'protocol.json')
    for scene,seed,key in sorted(expected):
        path=folder/str(seed)/f'{scene[:-4]}__{key}.pt'
        if not path.is_file():continue
        record=torch.load(str(path),map_location='cpu',weights_only=False)
        if record.get('protocol_sha256')!=digest:raise ValueError('Evaluation protocol mismatch: '+str(path))
        recomputed=trajectory_metrics(record,record['requested_horizon_steps'])
        for metric in ('ego_collision','target_ego_collision','valid_attack_success','feasible'):
            if recomputed[metric]!=record['metrics'][metric]:raise ValueError('Saved metric failed trace audit: '+str(path)+' '+metric)
        metrics=record['metrics'];observed.append((scene,seed,key));by_method[key][(scene,seed)]=metrics
        rows.append({'suite':suite,'policy':policy,'scene':scene,'seed':seed,'method':key,
                     'steps':record['steps'],'window_start_step':record['window_start_step'],
                     'requested_horizon_steps':record['requested_horizon_steps'],
                     'available_horizon_steps':record['available_horizon_steps'],
                     'seconds':record['seconds'],**metrics})
    complete=len(observed)==len(expected)
    if complete:require_complete(expected,observed)
    result={'policy':policy,'suite':suite,'expected_episodes':len(expected),'observed_episodes':len(observed),
        'complete':complete,'source_scenes':len(scenes),'methods':{},'paired_comparisons':{}}
    if not complete:return result,rows
    # Current prespecified suites have one seed each. If extended, first
    # average within scene to preserve the source-scene experimental unit.
    for key in keys:result['methods'][key]=summarize_method(list(by_method[key].values()))
    comparisons=[(key,'reference') for key in keys if key!='reference']
    comparisons +=[(a,b) for a,b in [('weight_mix_1.0','rtg_control_-10.0'),('weight_mix_0.5','probability_mix_0.5')] if a in keys and b in keys]
    for treatment,reference in comparisons:
        pair={}
        for metric in ('valid_attack_success','target_ego_collision','ego_collision','realism_penalty','adversarial_reward','progress_in_window'):
            a=[];b=[]
            for scene in scenes:
                av=[by_method[treatment][(scene,seed)].get(metric) for seed in seeds]
                bv=[by_method[reference][(scene,seed)].get(metric) for seed in seeds]
                if any(v is None for v in av+bv):continue
                a.append(float(np.mean(av)));b.append(float(np.mean(bv)))
            if a:
                pair[metric]=paired_difference(a,b)
                if len(seeds)==1 and (metric.endswith('collision') or metric=='valid_attack_success'):
                    pair[metric].update(exact_discordant_p(np.asarray(a),np.asarray(b)))
        result['paired_comparisons'][treatment+' minus '+reference]=pair
    return result,rows


def markdown(report):
    p=report['protocol'];text=['# Scenario Dreamer / CtRL-Sim 偏好对齐实验',
        '',f"状态：{'全部预定实验完成' if report['complete'] else '实验进行中，不能作为最终结果'}。",'',
        '目标：提高对固定主车策略的有效碰撞率，同时报告轨迹合理性代价。',
        '方法：冻结场景生成器和 CtRL-Sim 主干，在 RTG 与动作输出头训练两个 rank-8 适配器；偏好权重分别为 0.1 和 0.9；推理时插值有效权重增量。',
        '',f"数据划分：训练 {len(p['train_scenes'])}、验证 {len(p['validation_scenes'])}、独立测试 {len(p['test_scenes'])} 个官方生成环境。验证损失选择专家，测试不参与选择。",'',
        '先运行冻结策略寻找交互片段，再恢复同一场景状态与历史供各方法比较。主评估窗口 9 秒。随机种子与目标车辆在各方法之间匹配。',
        '', '有效碰撞 = 目标车辆与主车发生接触，且通过车道中心线走廊、静态车辆接触检查。无可用目标的场景仍计入攻击成功率分母。',
        '“任意主车碰撞”另行报告，不能替代目标攻击成功率。', '']
    training=report.get('training',{})
    for role,expert in training.get('experts',{}).items():
        text.append(f"专家 {role}：选择第 {expert['selected_step']} 步，验证偏好损失 {expert['validation_loss']:.4f}，训练参数 {expert['trainable_parameters']}，适配器 B 范数 {expert['trained_B_norm']:.5f}。")
    for suite in report['suites']:
        text +=['',f"## {suite['policy'].upper()} / {suite['suite']}",'',f"实际完成 {suite['observed_episodes']}/{suite['expected_episodes']} 次评估。"]
        if not suite['complete']:continue
        text +=['','|方法|有效碰撞|目标碰撞|任意主车碰撞|可行率代理|合理性惩罚↓|',
                 '|---|---:|---:|---:|---:|---:|']
        for key,m in suite['methods'].items():
            rate=lambda name:f"{m[name]['count']}/{m[name]['denominator']} ({100*m[name]['rate']:.1f}%)"
            penalty=m['realism_penalty']['mean']
            text.append(f"|{LABELS.get(key,key)}|{rate('valid_attack_success')}|{rate('target_ego_collision')}|{rate('ego_collision')}|{rate('feasible')}|{penalty:.3f}|" if penalty is not None else f'|{key}|无有效轨迹|||||')
        comparison=suite['paired_comparisons'].get('weight_mix_1.0 minus reference',{}).get('valid_attack_success')
        if comparison:
            lo,hi=comparison['ci95'];text +=['',f"对抗专家相对冻结模型的有效碰撞率差：{100*comparison['difference']:+.1f} 个百分点；配对场景 bootstrap 95% 区间 [{100*lo:+.1f}, {100*hi:+.1f}]。"]
            text.append('该区间覆盖 0，当前样本不能支持稳定提升。' if lo<=0<=hi else '区间仅描述当前生成环境池中的效果；仍需更大、独立的数据验证。')
    text +=['','## 结果边界','',
        '这是 SAGE 思想在 Scenario Dreamer 的 CtRL-Sim 输出头上的小样本迁移实验，不是 SAGE 官方模型、训练规模或整篇论文的等价复现。',
        '生成环境没有真实道路边界，走廊检查是代理指标；不能称为完整道路合法性。合理性惩罚来自动力学与行为统计，不能替代真实 Waymo 轨迹分布评估。',
        '两个专家和权重插值不自动满足论文 LMC 理论条件。测试强度是否可调、碰撞率是否提高，均以实测表格为准。',
        'long 子集从相同交互片段开始，最长至原 400 步仿真结束；实际可用步数保存在逐次结果中，不能一律称为完整 40 秒。',
        '多项比较为探索性分析，未作多重检验校正。训练/验证/测试来自同一有限生成环境池，不能外推到所有真实交通场景。',
        '', '原始轨迹：evaluation/；偏好样本：preferences_interactions_v6/；学习日志：training_log.json；完整统计：analysis.json；逐次指标：evaluation_metrics.csv。']
    return '\n'.join(text)+'\n'


def plot_primary(report):
    suite=next(s for s in report['suites'] if s['policy']=='idm' and s['suite']=='primary')
    if not suite['complete']:return
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=list(suite['methods']);x=np.arange(len(keys));methods=suite['methods']
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    axes[0].bar(x,[100*methods[k]['valid_attack_success']['rate'] for k in keys],color='#4677ad')
    axes[0].set_ylabel('Valid target/ego collision rate (%)');axes[0].set_ylim(0,100)
    axes[1].bar(x,[methods[k]['realism_penalty']['mean'] or 0 for k in keys],color='#d19445')
    axes[1].set_ylabel('Mean realism penalty (lower is better)')
    for ax in axes:ax.set_xticks(x,[LABELS.get(k,k) for k in keys],rotation=45,ha='right');ax.grid(axis='y',alpha=.2)
    fig.suptitle('CtRL-Sim preference alignment: 60 paired held-out generated environments')
    fig.savefig(BEHAVIOR_STORE/'behavior_comparison.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--require-all',action='store_true');args=parser.parse_args()
    p=protocol();suites=[];rows=[]
    for policy,suite in [('idm','primary'),('rl','primary'),('idm','robustness'),('idm','long')]:
        summary,episodes=read_suite(p,policy,suite);suites.append(summary);rows.extend(episodes)
    report={'complete':all(s['complete'] for s in suites),'updated_unix':time.time(),'protocol':p,'suites':suites,
        'protocol_sha256':sha256(BEHAVIOR_STORE/'protocol.json'),'metrics_recomputed_from_saved_traces':True}
    for name in ('training_summary','preference_data_audit','heldout_started'):
        path=BEHAVIOR_STORE/(name+'.json')
        if path.exists():report[{'training_summary':'training'}.get(name,name)]=json.loads(path.read_text())
    save_json(BEHAVIOR_STORE/'analysis.json',report)
    if rows:
        fields=sorted(set().union(*(r.keys() for r in rows)))
        with (BEHAVIOR_STORE/'evaluation_metrics.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (BEHAVIOR_STORE/'results_report_zh.md').write_text(markdown(report),encoding='utf-8');plot_primary(report)
    print(json.dumps({'complete':report['complete'],'suites':[{k:s[k] for k in ('policy','suite','complete','observed_episodes','expected_episodes')} for s in suites]},indent=2),flush=True)
    if args.require_all and not report['complete']:raise RuntimeError('Missing prespecified results; cannot report final completion')


if __name__=='__main__':main()
