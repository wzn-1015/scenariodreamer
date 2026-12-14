from full_stats import *
from pathlib import Path
import zipfile,hashlib
s=load(F/"summary.json");pairs=load(F/"comparisons.json");motion=load(F/"motion.json")
assert load(F/"verification.json")["verified"]
def line(*v):return "| "+" | ".join(map(str,v))+" |"
def head(*h):return [line(*h),line(*["---"]*len(h))]
cn=["原生 CtRL-Sim","仅运动约束","目标 RTG −10＋背景调整","固定制动","固定制动＋背景调整","延长制动＋背景调整"]
en=["Native","Motion filter","RTG $-10$ + BG","Fixed","Fixed + BG","Extended + BG"]
selectors=["首个候选","固定散列","最大最小净距","优先零交叠","最小车道外侵","交叠与边界联合排序"]
md=["# 自动驾驶场景生成实验结果","", "## 核心结论","","延长制动在 44 个有合格前车的初态中触发 16 次 E1，但指定车辆碰撞只有 1 次，与固定制动相同。唯一发生碰撞的初态缺少道路外缘观测。所有方法均未获得联合确认有效的指定碰撞。背景调整减少了非目标交叠，效果对车身安全余量敏感。不能据此声称提高合理碰撞率或超过外部方法。","",
"## 实验范围与核验","","WOMD v1.1.0 validation 分片 00003，48 个开发窗口，每窗 3 个种子，每池 4 个 Scenario Dreamer 候选。576 个原生闭环回放全部完成。49 个候选有前车角色，排除 5 个初始车身交叠后剩 44 个初态，来自 17 个窗口。每个合格初态另做 5 种对照，共 220 条结果。合计 796 条，711 条新执行，85 条复用。6 种选样方法共享 576 个原生结果；动态表的原生行也来自这 576 条。","",
"运行步长 0.1 秒，上限 80 步。保留原生提前终止，共记录 36,724 步。原生组中 44 条仅 1 步，43 条到达路线终点，1 条因碰撞终止。所有初态与缓存逐值一致，核对 796 份轨迹哈希、角色身份与车身交叠对象集合，执行及计算失败为 0。该集合多轮用于开发，不构成盲测。","",
"## 表 1　同初态控制对照","","每行均为 44 个相同初态。除原生外均启用运动约束。首列百分数为指定碰撞率，其余为初态数。","",*head("方法","指定碰撞","低 TTC","E1","非目标交叠","运动通过","外缘越界 / 可测","联合 E1 通过 / 未知","联合碰撞通过")]
tex=[r'% Input in a LaTeX document with booktabs. Development results only.']
def tab(caption,label,h,rows,note):
    assert all(len(row)==len(h) for row in rows)
    tex.extend([r'\begin{table*}[t]',r'\centering\small',r'\caption{'+caption+r'}',r'\label{tab:'+label+r'}',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{l'+'r'*(len(h)-1)+'}',r'\toprule',' & '.join(h)+r' \\',r'\midrule'])
    for row in rows:tex.append(' & '.join(str(x) for x in row)+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular}',r'\par\smallskip\begin{minipage}{0.97\textwidth}\footnotesize '+note+r'\end{minipage}',r'\end{table*}',''])
def pct(v,n=44):return f'{v*100/n:.2f}'
data=[]
for k,n,e in zip(arms,cn,en):
    v=s[k];z=[v['low_ttc'],v['event_yield'],v['other'],v['kin'],f'{v["road"]}/{v["road_n"]}',f'{v["valid_yield"]} / {v["E1_unknown"]}',v['confirmed_hit']]
    md.append(line(n,f'{v["hit_yield"]}/44 ({pct(v["hit_yield"])}%)',*z))
    data.append([e,v['hit_yield'],*z[:5],v['valid_yield'],v['E1_unknown'],v['confirmed_hit']])
tab('Matched closed-loop results on 44 initial states from 17 development windows. Entries are counts.','matched',['Policy','Hit','Low TTC','E1','Other','Kin.','Edge','E1 pass','E1 unk.','Hit pass'],data,'BG denotes background action adjustment. Hit counts ego contact with the designated lead. Other counts any new overlap outside that pair. Kin. counts motion checks passed. Edge gives violations over measurable runs. An unknown road status cannot establish a valid hit.')
md+=["","指定碰撞是自车与事前指派前车新发生的车身交叠，面积大于 0.0001 m²。低 TTC 为目标 TTC≤1.5 秒。E1 要求同路线、正净距前车在 0.3 秒内平均减速度至少 3 m/s²，从急减速起点后 10 帧内出现低 TTC 或新目标接触，且同期自车减速度达到 1 m/s² 或发生目标接触。E1 和指定碰撞不互为子集。非目标交叠包括背景车之间的交叠。","",
"运动约束检查车速、加速度、偏航速率和步间位移。联合通过要求同时满足事件、运动质量、无初始或非目标交叠、无观测到的真实外缘越界，且双方各有至少一个外缘支持帧。每组 44 条中仅 16 条有任意车辆外缘观测，延长组仅 3 条有双方外缘观测。原始规则不要求全程覆盖，因此联合通过也不能证明全程合规。","",
"**逐例核验。** 记录 19、种子 261214、候选 2（从 0 编号）在固定制动两组于第 24 帧、延长组于第 23 帧发生接触。相对速度模分别为 4.82、4.82、6.29 m/s。三次均触发仿真器碰撞终止，双方外缘支持均为 0 帧。以 0.02 秒间隔对两端均可见的车对插值，没有检出其他指定碰撞。记录 45、种子 261215、候选 3 是延长组唯一联合通过的 E1，最小 TTC 为 0.949 秒，最小车身净距为 1.95 米，双方各有 4 帧外缘支持。","",
"## 表 2　道路先验及静态选样","","每行是 144 个窗口与种子配对池的选择结果。动态交叠统计任意车辆对，不能解释为目标碰撞。","",*head("方法","初态交叠","新动态交叠","自车碰撞终止","有前车","E1","运动通过","越界 / 可测")]
data=[]
for k,n in zip(modes,selectors):
    v=s[k];z=[v[x] for x in ("t0","dynamic","terminal_hit","eligible","event_yield","kin")]+[f'{v["road"]}/{v["road_n"]}']
    md.append(line(k+" "+n,*z));data.append([k,*z])
tab('Selection from four shared candidates per pool across 144 pools in 48 development windows.','selection',['Selector','Initial','Dynamic','Ego term.','Lead','E1','Kin.','Edge'],data,'M0 selects the first sample, M1 a deterministic hash, M2 the largest minimum clearance, M3 prioritizes no initial overlap, M4 minimizes lane encroachment and M5 combines overlap and lane geometry. Dynamic counts any newly overlapping pair. Edge gives violations over measurable runs.')
md+=["","M5 和 M2 初始交叠均为 1/144，新动态交叠均为 16/144。M5 相对 M2 的窗口平均动态交叠率差为 0.00 个百分点，95% 区间为 [−4.17, 4.17]。没有证据表明联合道路评分优于简单净距排序。","",
"## 表 3　窗口配对差异","","按窗口内配对差的均值等权汇总，区别于表 1 的候选加权比例。按窗口重采样 4,000 次，随机种子 261219。双侧符号翻转使用 4,000 次随机化，按每个端点的五个比较做 Holm 校正。不同窗口的父日志独立性未核实。","",*head("比较","指标","窗口平均差（百分点）","95% 区间","校正 p")]
for a,b,k,title,name in [('extend','long','hit_yield','延长 vs 固定，均有背景调整','指定碰撞'),('extend','long','event_yield','延长 vs 固定，均有背景调整','E1'),('extend','tilt','event_yield','延长 vs 负 RTG，均有背景调整','E1'),('extend','tilt','low_ttc','延长 vs 负 RTG，均有背景调整','低 TTC'),('long','brake','other','固定制动加背景调整 vs 固定制动','非目标交叠')]:
    z=next(t for t in pairs if (t["a"],t["b"],t["metric"])==(a,b,k))
    md.append(line(title,name,round(100*z["delta"],2),"无不一致对" if z["uninformative"] else f'[{z["lo"]*100:.2f}, {z["hi"]*100:.2f}]',"—" if z["uninformative"] else round(z["holm"],4)))
md+=["","延长组 E1 覆盖 11 个窗口，固定加背景调整组覆盖 8 个。主要端点为两组的指定碰撞，命中同一初态，无法据此宣称等效或改进。次要端点及消融只用于形成假设。","",
"## 表 4　真实运动分布参考","","同窗口参考匹配 38 个初态、21 辆不同参考车；真实急减速参考从 48 窗口中的 65 个急减速片段选取，匹配 44 个初态、22 辆不同参考车。均选择距离真实自车 50 米内、初速差不超过 3 m/s、有完整 2 秒记录的非自车。急减速参考按 0.3 秒内平均减速度至少 3 m/s² 筛选，不保证道路或角色一致。参考车可重复使用。","",*head("方法","同窗加速度 JSD","同窗急动度 JSD","急减速加速度 JSD","急减速急动度 JSD")]
data=[]
for k,n,e in zip(arms,cn,en):
    z=[f'{motion[m]["results"][k][v]["jsd"]:.4f}' for m in ["same_window","hard_braking"] for v in ["acc","jerk"]]
    md.append(line(n,*z));data.append([e,*z])
tab('Exploratory motion divergence of target vehicles relative to recorded traffic.','motion',['Policy','Acc. (local)','Jerk (local)','Acc. (braking)','Jerk (braking)'],data,'Base-2 Jensen--Shannon divergence over 0.5-second speed differences and their derivatives. Local matches cover 38 initial states. Braking matches cover 44. Reference tracks can be reused.')
md+=["","取速度标量 0.5 秒差分为加速度，再差分得到急动度，使用重叠窗口和以 2 为底的 Jensen–Shannon 散度。越低表示越接近此参考分布。该诊断不是官方指标。延长组的急动度较固定组更接近急减速参考，但加速度偏差更大。硬约束通过不能代表自然。","",
"## 实验边界","","当前比较限于同一套 Scenario Dreamer 初态、冻结 CtRL-Sim 和 ContinuousIDM。RTG 组只将目标车偏置从 +10 调为 −10，背景车维持 +10。固定组前 13 步按 5 m/s² 参考从原动作词表选取动作，延长组按初速延长至名义停车并保持 5 步，总计最多 40 步。背景调整使用 0.6 秒前瞻。没有完成其他规划器、其他事件类型、未参与调参的确认集或外部模型同协议比较。不能将表中数字用作外部领先或泛化结论。"]
(F/"RESULTS_zh.md").write_text("\n".join(md)+"\n",encoding="utf8")
(F/"tables.tex").write_text("\n".join(tex)+"\n",encoding="utf8")
rows_tex=[]
for a,b,v,label in [("extend","long","hit_yield","Extended vs. fixed (BG), hit"),("extend","long","event_yield","Extended vs. fixed (BG), E1"),("extend","tilt","event_yield","Extended vs. RTG (BG), E1"),("extend","tilt","low_ttc","Extended vs. RTG (BG), low TTC"),("long","brake","other","Fixed with vs. without BG, other")]:
    z=next(t for t in pairs if (t['a'],t['b'],t['metric'])==(a,b,v))
    rows_tex.append([label,f'{100*z["delta"]:.2f}',"--" if z["uninformative"] else f'[{z["lo"]*100:.2f}, {z["hi"]*100:.2f}]',"--" if z["uninformative"] else f'{z["holm"]:.4f}'])
tab('Paired differences with equal weight per development window.','paired',['Comparison','Difference (pp)','95\\% CI','Holm $p$'],rows_tex,'Differences are first minus second. We resampled 17 windows 4,000 times and used paired sign flips with Holm adjustment within each endpoint. Dashes mark zero discordant observations. Confidence intervals are unadjusted.')
(F/"tables.tex").write_text("\n".join(tex)+"\n",encoding="utf8")
