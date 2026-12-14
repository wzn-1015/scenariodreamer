from edge_checks import P,read,np,json
from scipy.stats import binomtest
import hashlib
D=P/"e1_v5"
def line(*v):return "| "+" | ".join(map(str,v))+" |"
def tbl(*v):return [line(*v),line(*["---"]*len(v))]
arms={"control":"无引导 +10","tilt":"目标 RTG −10 ＋背景调整","brake":"固定制动","long":"固定制动＋背景调整","extend":"延长制动＋背景调整"}
groups={k:read(D/(k+"_audit.json")) for k in arms}
def count(a,k):return sum(x[k] is True for x in a)
def med(a,k):return round(float(np.median([x[k] for x in a if x[k]!=None])),3)
def compare(a,b,k):
    assert [(x['sid'],x['seed'],x['cid']) for x in a]==[(x['sid'],x['seed'],x['cid']) for x in b]
    plus=[x["ordinal"] for x,y in zip(a,b) if not x[k] and y[k]]
    minus=[x["ordinal"] for x,y in zip(a,b) if x[k] and not y[k]]
    p=binomtest(len(plus),len(plus)+len(minus)).pvalue if plus or minus else None
    return plus,minus,p
s=["# E1 目标碰撞率与运动合理性对照","","## 方案","","17 个既有开发窗口各取 v2 同一初态与同种子，每个分支最多 80 步，每步 0.1 秒。复用 51 条历史轨迹，新增 34 条。5 组共享连续 IDM、冻结 CtRL-Sim 和动作可行性约束。负向偏置组仅在指定前车预测回报时用 −10，其他车保持 +10。固定制动组前 13 步用词表动作跟踪 5 m/s² 减速参考。延长组保留前 13 步，之后按初速跟踪至名义停车再保持 5 步，总长最多 40 步。背景调整采用 0.6 秒前瞻。","",
"主要比较为延长与固定制动，两组均有背景调整。主要指标为指定前车与自车初态无交叠、随后同帧可见且车身矩形交叠面积大于 0.0001 m²。用角点重建逐帧计算并与仿真轨迹中的对象对核对。指定接触、仿真器自车碰撞终止、低 TTC、E1 和非目标交叠口径不同。E1 要求同路线前车急减速，在规定时间内出现低 TTC 或目标接触并有后车响应或目标接触。未知不能计为通过。","",
"## 同窗口实验","",*tbl("方法","指定碰撞","自车碰撞终止","TTC≤1.5秒","E1","非目标交叠","运动通过","观测到越界","全程缺外缘观测","联合确认碰撞")]
for k,g in groups.items():
    assert len(g)==17
    s.append(line(arms[k],*[count(g,v) for v in ["target_hit","sim_ego_hit","low_ttc","E1","non_target","kin","road"]],sum(x['road'] is None for x in g),count(g,"joint_contact")))
s+=["","各列为窗口数，分母都是 17。非目标交叠包含背景车之间的接触。运动通过只表示没有超出项目硬阈值，不能据此认定自然。","",*tbl("方法","最小净距中位数 m","净距小于 1 m","前车速度曾低于 0.5 m/s","自车速度曾低于 0.5 m/s","联合通过 E1","联合未知 E1")]
for k,g in groups.items():s.append(line(arms[k],med(g,"min_distance"),*[count(g,v) for v in ["below1m","target_stopped","ego_stopped","valid_E1"]],sum(x["valid_E1"] is None for x in g)))
s+=["","## 配对结果","",*tbl("由前者至后者","指标","新增记录","消失记录","双侧精确 p")]
for old,new,var in [("long","extend","target_hit"),("long","extend","E1"),("tilt","extend","target_hit"),("tilt","extend","E1"),("brake","long","non_target")]:
    plus,minus,p=compare(groups[old],groups[new],var)
    s.append(line(arms[old]+" → "+arms[new],var,plus,minus,"无不一致对" if p is None else round(p,5)))
s+=["","次要指标未作多重检验校正。重复开发样本，父日志未去重，不能估算跨地图泛化。零事件不证明方法等效。","","## 事后自然性诊断",""]
ref=read(D/"motion_reference.json")
s+=[f'同一 WOMD 窗口选择 50 米内有完整前 2 秒记录、初始速度最接近且差不超过 3 m/s 的非自车，与五组均可见的前车匹配。得到 {len(ref["matches"])} 组。参考车辆没有匹配事件类型、道路角色与制动意图。按速度标量每 0.5 秒差分加速度和急动度；采用重叠时间窗。JSD 为以 2 为底的 Jensen-Shannon 散度，越低表示与该参考分布越接近，不是官方评测。',"",*tbl("方法","加速度 JSD","急动度 JSD","绝对加速度 P95","绝对急动度 P95")]
for k,v in ref["results"].items():
    s.append(line(arms.get(k,k),*[round(v[u][w],4) for w in ("jsd_bits","abs_p95") for u in ("acc","jerk")]))
s+=["","## 文献与复核","","[CtRL-Sim](https://arxiv.org/abs/2403.19918) 提供回报条件化行为模型。[SAFE-SIM](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03157.pdf) 区分指定对手和其他车辆的碰撞。[JARD](https://arxiv.org/abs/2612.01195) 研究联合对抗和响应生成。[初态生成研究](https://arxiv.org/abs/2609.20103) 已利用闭环反馈优化初始场景。本轮为本地推理期干预消融，没有复现外部论文的整套协议。","","复核顺序为 contact_e1.py、tilt_e1.py、contact_audit.py、motion_reference.py、contact_report.py。design.json 与 tilt/design.json 固定两批输入和设定，metrics.csv 存放逐条结果。保留旧开发数据与确认集隔离。"]
(D/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
s[2:2]=["**研究结论**　5 组指定碰撞全部为 0/17。延长制动相对固定制动加背景调整，在 13 个窗口改变过前车动作，新增 3 次、丢失 1 次 E1。记录 53 出现外缘越界，56 存在非目标交叠，其余 7 次角色道路证据不足。E1 提高没有转化为目标碰撞，不能声称胜过外部算法。","","**取舍**　保留背景车调整作对照。延长组前车全部降到 0.5 m/s 以下，加速度分布比固定制动更偏离参考。停止把统一延长制动作为主要方法。优先比较初态与规划器的交互，加入可避免性及真实急刹事件匹配对照。",""]
probe=read(D/"frozen_speed.json")
s+=["","## 事后离线诊断","","固定每次回放中已经发生的目标车轨迹，让自车沿原路线以初速行驶，初始位姿偏差随路线切向旋转。最多 4 秒，按 0.1 秒检测。路线结束、目标不可见或回放提前结束时截断，未观察到交叠的截断记录单列。其他车辆不对替换自车重新响应。该结果只反映几何冲突机会，不能当作真实闭环碰撞率或归因证明。","",*tbl("分支","离线交叠","完整 4 秒无交叠","不足 4 秒未观测到交叠")]
for label in ["control","tilt","long","extend"]:
    x=[z for z in probe if z["arm"]==label]
    s.append(line(arms[label],sum(v["hit"]!=None for v in x),sum(v["hit"]==None and v["complete"] for v in x),sum(not v["complete"] for v in x)))
s+=["","复核本节请在生成报告前运行 frozen_speed.py。"]
(D/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
