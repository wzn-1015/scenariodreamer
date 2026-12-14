from pathlib import Path
from collections import Counter
import json,statistics,hashlib
P=Path(__file__).resolve().parent/"e1_v1"
rows=json.loads((P/"audit.json").read_text())
assert len(rows)==76
def key(x):return x["sid"],x["seed"],x["cid"]
A,B,C=({key(x):x for x in rows if x["mode"]==m} for m in ["fresh","pulse","fixed"])
assert len(A)==38 and len(B)==19 and B.keys()==C.keys() and B.keys()<=A.keys()
assert all(x["repeat"]!=False for x in A.values())
diag=Counter()
for f in (P/"feasible/diag").glob("*.json"):diag.update(json.loads(f.read_text()))
def n(a,k):return sum(x[k] is True for x in a)
def counts(a):
    a=list(a)
    return [len(a),*[n(a,k) for k in ["brake","risk","brake_risk","event","kin","non_target"]],sum(x["road"] is None for x in a),sum(x["valid"] is None for x in a),n(a,"valid")]
def line(*xs):return "| "+" | ".join(map(str,xs))+" |"
def header(*names):return [line(*names),line(*(["---"]*len(names)))]
arms={"原始全量":list(A.values()),"原始配对":[A[k] for k in B],"制动引导":list(B.values()),"制动引导＋动作约束":list(C.values())}
s=["# E1 跟驰急减速闭环实验","", "本轮仅用 tuning 集。8 窗口 × 3 种子 × 16 候选，共 384 个。45 个满足前车资格，38 个同时无初始车身交叠，覆盖 12 池、5 个窗口。记录 13 单独贡献 "+str(sum(x["ordinal"]==13 for x in A.values()))+" 个候选。覆盖不足的 12 池仍计入端到端分母。","",
"## 闭环结果","",*header("组别","回放","急减速","TTC≤1.5","急刹窗内风险","E1","全车运动通过","非目标交叠","无外缘观测","联合未知","联合通过")]
for name,a in arms.items():s.append(line(name,*counts(a)))
s+=["","原始配对是全量的子集。配对使用两种选法的并集，同池同候选只执行一次。同一车辆槽、初态和种子，背景车可随闭环改变。两种干预均为探索性，动作约束分支在看到部分制动结果后追加。","",
"急减速指同路线正净距前车在 0.3 秒内平均减速度至少 3 m/s²。按原代码从急刹窗口起点起算，后 10 帧内须有目标 TTC≤1.5 秒或新目标接触，同窗还要有自车减速度至少 1 m/s² 或目标接触。全程最低 TTC 不能替代该时间条件。联合判定沿用原始规则，同时检查运动学、车身交叠、道路外缘及角色观测支持。缺失不得算成功。","",
"## 两种排序的同池比较","",*header("策略","选择","有目标池","全程风险","E1 / 12 池","E1 / 24 请求","E1 窗口数","联合通过 / 24 请求")]
for name,a in list(arms.items())[1:]:
    for k,lab in [("shortest","最短时距"),("score","制动余量")]:
        b=[x for x in a if x[k]]
        assert len(b)==12
        s.append(line(name,lab,len(b),n(b,"risk"),str(n(b,"event"))+"/12",str(n(b,"event"))+"/24",len({x["sid"] for x in b if x["event"]}),str(n(b,"valid"))+"/24"))
s+=["","两种排序有 5 池选中相同候选，7 池有区别。全量也支持 M2、M5、首个合格候选和均匀随机选取的原始 E1 评价，因所有候选均未触发，四者的指定目标成功均为 0/24。未入选目标的请求记为未成功。","",
"## 逐例核查","",*header("分支","记录","种子","候选","首次急刹起点帧","最后急刹起点帧","首次风险帧","最小 TTC / s","E1","运动合格","非目标交叠","外缘越界","联合有效")]
def yn(x):return "未知" if x is None else ("是" if x else "否")
for name,a in arms.items():
    for x in a:
        if x["risk"] or x["event"]:
            s.append(line(name,x["ordinal"],x["seed"],x["cid"],x["first_brake"],x["last_brake"],x["first_risk"],round(x["ttc"],3) if x["ttc"]!=None else "NA",*[yn(x[k]) for k in ["event","kin","non_target","road","valid"]]))
s+=["","## 方法和审计","",
"制动余量取 0.3 至 1.3 秒各帧的预测净距减去 1.5 倍正闭合速度的最小值，越小越优。前车假定减速度 5 m/s²，自车假定延迟 1 秒再以 3 m/s² 制动。真实自车使用 ContinuousIDM，没有人为加入反应延迟。","",
"制动干预在前 13 步按速度目标选择原词表动作，候选速度不超过 45 m/s，向量加速度不超过 8 m/s²，偏航速率不超过 0.5 rad/s。无支持时沿用原选择。动作约束分支还对 CtRL-Sim 原输出中的超限动作做可行替换，随后应用相同制动选择。修复器计数为 "+str(dict(diag))+"。替换计数在目标覆盖前记录，不能当作最终动作变化次数。","",
"76 次新回放均复核轨迹哈希、初态、角色和步数。与历史重叠的 "+str(n(arms["原始全量"],"repeat"))+" 条在状态、可见性、活动掩码、动作、回报、自车计划上逐值一致。0.1 秒步长，上限 80 步，保留原生提前终止。完整表见 audit.csv，筛选及阈值见 design.json。","",
"同一窗口多种子及多候选相互依赖。窗口数量有限且父日志关系未知，结果只用于定位失败原因，不据此宣称泛化或显著性。"]
(P/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
s+=["","## 按窗口检查配对结果","",*header("记录","配对候选数","原始 E1","引导 E1","约束后 E1","约束后运动通过","约束后联合未知","约束后联合通过")]
for o in sorted({x["ordinal"] for x in B.values()}):
    keys=[k for k in B if B[k]["ordinal"]==o]
    sub=[C[k] for k in keys]
    s.append(line(o,len(keys),*[n([a[k] for k in keys],"event") for a in (A,B,C)],n(sub,"kin"),sum(x["valid"] is None for x in sub),n(sub,"valid")))
s+=["","## 离线预测与实际短时风险","",
"只在参与干预的 19 个候选上检查前 0.3 至 1.3 秒是否出现 TTC≤1.5 秒。未满足路线、可见性或闭合条件时该帧不产生风险证据。模型与仿真的行为假设不同，表中是观测命中数。","",*header("组别","预测有风险且观测到","预测有风险但未观测到","预测无风险但观测到","均未提示风险")]
for name,a in list(arms.items())[1:]:
    s.append(line(name,*[sum((x["initial_margin"]<=0)==pred and x["risk13"]==obs for x in a) for pred,obs in [(1,1),(1,0),(0,1),(0,0)]]))
s+=["","## 复核顺序","",
"在仓库根目录使用项目 CUDA 环境，设置 PYTHONPATH 为仓库根目录。依次执行同目录下 run_e1.py、paired_e1.py、feasible_e1.py、audit_e1.py、summarize_e1.py、report_e1.py。前三个脚本复用已完成的同配置记录，单独复核只需后三个脚本。保留原 K16 候选、brake_probe.json、WOMD 分片与权重。"]
(P/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
assert n(arms["制动引导＋动作约束"],"kin")==19 and n(arms["制动引导＋动作约束"],"event")==4
assert {k for k in B if B[k]["event"]}=={k for k in C if C[k]["event"]}
s[2:2]=["**结论：保留制动引导与动作约束作为开发基线，暂缓训练可达性预测器。** 同一批 19 个候选中，原始、制动、制动加约束分别触发 0、4、4 次 E1。动作约束保留了相同的 4 个事件并使全车运动通过从 0 提升至 19，但非目标交叠仍有 4 次，高于原始配对的 2 次。所有 E1 同出记录 13，均无道路外缘观测，联合有效性未知。","",
"离线余量预测的 3 个短时风险在对应的 1.3 秒内均未观测到。4 次 E1 首次风险均在第 16 或 17 帧。排序只比最短时距多触发 1 池，尚不能认定有效。下一轮应分别检验真实自车响应时序、独立窗口复现及外缘可观测性，保留本轮阈值和缺测标记。",""]
(P/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
