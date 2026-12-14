from pathlib import Path
import json,math,hashlib
import numpy as np
P=Path(__file__).resolve().parent
q=P/"e1_v2"
def read(f):return json.loads(f.read_text(encoding="utf8"))
rows=read(q/"audit.json")
A,B=rows[::2],rows[1::2]
assert len(A)==len(B)==len({a["sid"] for a in A})==17
assert all(a["sid"]==b["sid"] and a["arm"]=="control" and b["arm"]=="brake" for a,b in zip(A,B))
def exact(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n)
def pairs(k):
    a=sum(x[k] is True and y[k] is not True for x,y in zip(A,B))
    b=sum(y[k] is True and x[k] is not True for x,y in zip(A,B))
    return dict(control=sum(x[k] is True for x in A),brake=sum(x[k] is True for x in B),only_control=a,only_brake=b,p=exact(a,b))
def errors(k):
    keys=[m+"_"+k+"_error" for m in ("delay","idm")]
    z=np.asarray([[a[b] for b in keys] for a in B if a[keys[0]] is not None])
    d=z[:,1]-z[:,0]
    means=np.random.default_rng(20261213).choice(d,size=(20000,len(d))).mean(1)
    return dict(n=len(d),delay=z[:,0].mean(),idm=z[:,1].mean(),change=d.mean(),interval=np.quantile(means,[.025,.975]).tolist(),wins=int(sum(d<0)),loss=int(sum(d>0)))
stat={k:pairs(k) for k in ["valid","event","brake","risk","contact","kin","non_target","road"]}
err={k:errors(k) for k in ["speed","margin"]}
def line(*x):return "| "+" | ".join(map(str,x))+" |"
def table(*x):return [line(*x),line(*["---"]*len(x))]
s=["# 跨窗口复核 · 跟驰急减速 E1","","## 设计","","在 48 个 development_evaluation 窗口内按种子、候选序号升序取首个无初始交叠且有合格前车的候选。17 个窗口满足，31 个未满足。每个合格窗口一对回放。两个分支均使用 ContinuousIDM 和原词表动作约束，干预组前 13 步增加制动引导。原始判据不变。对照和干预共享初态、目标及采样种子，闭环可产生后续差异。与上轮调参窗口 ID 无交集，父日志独立性未核实。本轮没有使用确认集。","","## 配对结果","","每列分母为 17。主指标为确认联合有效，未知单列。p 为基于不一致对的双侧精确检验，按窗口独立假设计算，次要指标未做多重校正，仅作探索。", "",*table("指标","仅动作约束","叠加制动","仅对照出现","仅干预出现","p")]
for k,label in zip(stat,["确认联合有效","目标 E1","前车急减速","全程 TTC≤1.5 s","目标接触","全车运动通过","非目标新交叠","观测到外缘越界"]):
    z=stat[k]
    s.append(line(label,z["control"],z["brake"],z["only_control"],z["only_brake"],round(z["p"],5)))
for arm,a in [("对照",A),("干预",B)]:
    s+=["",f'{arm}组联合未知 {sum(x["valid"] is None for x in a)} 条，无外缘观测 {sum(x["road"] is None for x in a)} 条。按全部请求计算，目标事件 {sum(x["event"] for x in a)}/48，确认联合有效 {sum(x["valid"] is True for x in a)}/48。']
s+=["","## 预测诊断","","在回放期间固定预测，不读取分支结果拟合参数。仅用初态模拟目标车辆制动。固定延迟模型假定自车等待 1 秒后以 3 m/s² 减速，简化 IDM 每 0.1 秒重算自车响应，假定目标始终为前车。两者均忽略邻车和弯道。下表为干预组平均绝对误差，差值为 IDM 减固定延迟，区间由窗口配对重采样 20000 次估算。","",*table("预测量","样本","固定延迟","简化 IDM","差值","95% 区间","IDM 更优次数")]
for k,label in [("speed","1.3 秒自车速度 m/s"),("margin","0.3–1.3 秒最小余量 m")]:
    z=err[k]
    s.append(line(label,z["n"],round(z["delay"],3),round(z["idm"],3),round(z["change"],3),[round(v,3) for v in z["interval"]],z["wins"]))
s+=["","余量为净距减 1.5 秒乘正闭合速度，仅在该时段均同路线、可见、净距为正时比较。速度预测准确不能单独证明事件预测准确。","","## 上轮记录 13 的道路缺测复核","","原判定要求车道的直接边界含真实道路外缘。4 个事件共 616 个自车及目标车可见车身帧，其中 614 帧获得车道条带，2 帧条带多边形无效。可测的直接边界是白色车道线。全图另有 22 条道路外缘。参考 Waymo 的车身角点有向距离思路，对 2464 个角点做二维最近线段检查，未出现正值，最小绝对距离 5.24 m。187 个投影落在线段端点。未处理三维高程、相邻线段端点消歧和背景车，此项仅为补充，不能等同于官方指标或替代联合判定。","","## 复核文件","","plan.json 保存选样协议、代码哈希与角色。audit.csv 包含逐回放指标。predictions.json 保存预测值。road13.json 和 event_edges.json 分别保存原记录及新事件的道路检查。依次运行 expand_e1.py、road13.py、response_model.py、validate_e1.py、results_e1.py。","","## 参考资料","","[Waymo 道路指标实现](https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/map_metric_features.py) · [JARD](https://arxiv.org/abs/2612.01195) · [CounterScene](https://arxiv.org/abs/2603.21104)"]
(q/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")
(q/"summary.json").write_text(json.dumps(dict(stat=stat,err=err),indent=2))
print(stat,err)
s[2:2]=["**结论**　制动引导在 6 个额外窗口触发目标事件，全部为近冲突，未与目标车接触。联合确认通过仍为 0。17 对非目标交叠总数相同，但有两对新增、两对消失。","",
"## 事件逐例判定","",*table("记录","分支","目标最小 TTC（秒）","判定原因")]
events=[]
for row in rows:
    if not row["event"]:continue
    why=[]
    if row["non_target"]:why.append("非目标交叠")
    if row["road"]:why.append("外缘越界")
    if row["valid"] is None:why.append("角色外缘支持不足")
    events.append(line(row["ordinal"],row["arm"],round(row["ttc"],3),"、".join(why) or "详见原始记录"))
s[8:8]=events+["","**下一轮**　先验证全图边缘算法的方向、端点及高程，用真实轨迹和可控平移的车身做正负校验，保留旧判据。再对比只约束运动学与增加非目标交叠筛查的干预，检查是否牺牲 E1。预测比较为运行期间新增的探索分析，不能视为独立预注册结果。",""]
(q/"REPORT_zh.md").write_text("\n".join(s)+"\n",encoding="utf8")

