from edge_checks import P,read
import json,numpy as np
from scipy.stats import binomtest
D=P/"e1_v4"
def line(*v):return "| "+" | ".join(map(str,v))+" |"
def table(*v):return [line(*v),line(*(["---"]*len(v)))]
def num(a,k):return sum(x[k] is True for x in a)
def labels(a,k):return [x["ordinal"] for x in a if x[k] is True]
def match(old,new,k):
    assert [x["ordinal"] for x in old]==[x["ordinal"] for x in new]
    a=set(labels(old,k));b=set(labels(new,k));n=len(a^b)
    return dict(removed=sorted(a-b),added=sorted(b-a),p=binomtest(len(a-b),n).pvalue if n else 1.)
s=["# 跟驰场景生成的候选复核与稳健性检验","","## 设计与可支持的结论","",
"本轮只换初态候选，在原有开发窗口内，按种子和候选编号取首个未用于 v2 配对、同路线前车合格且无初始交叠的候选。17 个旧窗口中 11 个可配对，另外 6 个没有第二个合格候选。三组共享相同自车规划器、种子、冻结 CtRL-Sim、动作可行约束和指定前车制动。对照组不做额外背景车调整，单车组用 0.3 秒前瞻，联合组在单车调整后仍有背景车之间的下一步交叠时尝试联合替换。指定前车与普通车辆之间的冲突不触发双背景车联合替换。","",
"主比较在运行前固定为单车组与制动对照的非目标新交叠窗口数，使用双侧精确 McNemar 检验。联合组、目标 E1、运动学、外缘和车身尺寸敏感性为次要指标。0.02 秒插值为事后诊断。v3 和 v4 共享来源，不合并分母。父日志独立性未核验。复核期间未访问最终确认集。"]
stats={}
for family,arms in [("v4",["brake","single","joint"]),("v3",["brake","short","long"])]:
    rows=read(D/(family+"_audit.json"));sweep=read(D/(family+"_sweep.json"))
    assert len(rows)==len(sweep)==(33 if family=="v4" else 51)
    names=["制动对照","逐车调整 0.3 s","联合调整 0.3 s" if family=="v4" else "逐车调整 0.6 s"]
    s+=["","## "+("替换候选，11 个窗口" if family=="v4" else "原候选，17 个窗口"),"",*table("方法","非目标交叠","E1","运动通过","观测到越界","联合未知","联合通过","联合动作次数")]
    groups=[[x for x in rows if x["arm"]==a] for a in arms]
    stats[family]={}
    for a,g,name in zip(arms,groups,names):
        s.append(line(name,num(g,"any0"),num(g,"target_event"),num(g,"kinematics_ok"),num(g,"road_off_edge"),sum(x["valid_target"] is None for x in g),num(g,"valid_target"),sum(x["joint"] for x in g)))
        stats[family][a]=dict(collisions=labels(g,"any0"),events=labels(g,"target_event"),valid=labels(g,"valid_target"),vs_brake=match(groups[0],g,"any0"),event_change=match(groups[0],g,"target_event"),changed_windows=sum(x["single"]>0 for x in g),joint_windows=sum(x["joint"]>0 for x in g))
    s+=["",*table("方法","原尺寸","每侧加 5 cm","其中初态","每侧加 10 cm","其中初态","含帧间插值","发生动作替换的窗口")]
    for a,g,name in zip(arms,groups,names):
        hits=sum(bool(x["original_pair_frames"] or x["interpolated_pair_frames"]) for x in sweep if x["arm"]==a)
        s.append(line(name,*[num(g,k) for k in ["any0","any5","init5","any10","init10"]],hits,sum(bool(x["single"] or x["joint"]) for x in g)))
    z=stats[family][arms[1]]["vs_brake"]
    s+=["",f'逐车调整相对对照消除的交叠窗口为 {z["removed"]}，新增 {z["added"]}，双侧精确 p = {z["p"]:.5f}。空列表表示无对应窗口。']
    if family=="v4":
        s+=["",*table("记录","种子","候选","对照交叠","逐车交叠","联合交叠","逐车替换次数","联合替换次数","三组 E1（依次）")]
        for a,b,h in zip(*groups):s.append(line(a["ordinal"],a["seed"],a["cid"],*[int(x["any0"]) for x in (a,b,h)],b["single"],h["joint"]," / ".join(str(int(x["target_event"])) for x in (a,b,h))))
s+=["","## 解释边界","",
"车身膨胀检验保持轨迹不变，每侧向外增加相同距离，按窗口计任意非目标交叠，含初态；初态列为其中的子集。此检验不等于改变车辆尺寸重新仿真。插值仅处理两端均可见的车对，位置线性、航向按最短角差插值，不是连续碰撞证明。原始交叠用 Shapely 逐帧重算并核对碰撞对象集合。原始测量缺失不计为通过。","",
"## 面向 ICCV 的证据缺口","",
"已有 SAFE-SIM 区分对抗与非对抗车辆，JARD 研究对抗动作和规避响应的联合生成。当前代码是推理期车辆动作调整，尚未证明在方法上超越这些工作。候选研究问题是能否用尽量少的背景车动作干预，在保留指定事件的同时改善非目标车对的最小净距。下一阶段优先比较无干预、简单恒速预测、带安全余量的最小干预，以及受模型动作概率约束的调整。固定生成预算，单独报告无候选、运行失败、不可测、事件保留、非目标风险、动作分布偏移和耗时。","",
"需用未参与调参的道路来源、其他自车规划器、其他交互类型和统一预算外部基线验证。先做来源去重、样本量设计和盲测方案冻结。上述是本研究的验证建议。投稿前根据 2027 当届指南另审匿名、篇幅、补充材料及数据和代码许可。","",
"参考 [ICCV 2027](https://iccv.thecvf.com/) · [2025 评审指南](https://iccv.thecvf.com/Conferences/2025/ReviewerGuidelines) · [SAFE-SIM](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157.pdf) · [JARD 预印本](https://arxiv.org/abs/2612.01195)","",
"## 复核","",
"按顺序运行上级目录的 replicate_e1.py、replicate_audit.py、replicate_sweep.py、replicate_report.py。使用项目 CUDA 环境并将仓库根目录加入 PYTHONPATH。design.json 固定输入、主要比较和代码哈希。v4_audit.csv 为逐次记录，v4_sweep.json 为插值诊断。"]
(D/"stats.json").write_text(json.dumps(stats,indent=2))
(D/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
newrows=read(D/"v4_audit.json")
oldrows=read(D/"v3_audit.json")
common={x["ordinal"] for x in newrows}
assert len(common)==11
extra=["","## 同一组 11 个窗口上的复核","","相同记录的两组候选存在初态差异，部分还更换了种子。不能据此把两轮差异归因于某个单独因素。","",*table("候选批次","方法","非目标交叠","E1","联合通过","每侧加 5 cm","每侧加 10 cm")]
for tag,rows,arms in [("原候选",oldrows,["brake","short"]),("替换候选",newrows,["brake","single"])]:
    for arm in arms:
        g=[x for x in rows if x["ordinal"] in common and x["arm"]==arm]
        assert len(g)==11
        extra.append(line(tag,"对照" if arm=="brake" else "逐车调整",*[num(g,k) for k in ["any0","target_event","valid_target","any5","any10"]]))
s[2:2]=extra
(D/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
s.insert(s.index("## 设计与可支持的结论"),"")
s[2:2]=["**结论**　逐车调整在替换候选上消除记录 104 的交叠，记录 45 仍失败。每侧加 5 cm 后优势消失。联合分支没有一次实际联合替换，无法评估增量。唯一 E1 位于记录 53，角色道路外缘支持不足，联合结果未知。","",
"**事后诊断**　case45.py 固定目标前车在各自轨迹中的下一步，重建背景车所有可行动作。对照首次交叠在第 31 帧，面积 0.360 m²，12 个动作均无法分离。逐车与联合组首次交叠在第 32 帧，面积 1.573 m²，11 个动作均无法分离。这个结论只针对该时刻、该词表和固定前车。见 case45.json。",""]
(D/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
