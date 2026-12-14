"""Render the crossing follow-up results and record the handoff."""
import json
from pathlib import Path
from summarize import read

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

audit=read(HERE/"audit_results.json")
executor=read(HERE/"executor_summary.json")
target=read(HERE/"target_feasible_summary.json")
forecast=read(HERE/"recorded_forecast_audit.json")
out={**executor["arms"],"G":target["G"]}
assert sum(out[a]["trials"] for a in "CDEFG")==60
assert all(out[a]["trials"]==12 for a in out)
desc={"A":"原生 CtRL-Sim","B":"原几何引导","C":"A 加背景动作约束","D":"B 加背景动作约束","E":"C 加连续自车执行","F":"D 加连续自车执行","G":"E 加目标车动作约束"}
lines=["# 交叉口闭环诊断与执行器实验","","每组 12 次回放来自相同的 6 个历史开发来源和 2 个种子，只有 A/B 为缓存。C–G 共有 60 条新回放。没有读取最终确认集。几何引导指此前存在的 crossing_eta_guard。联合通过采用原协议中的事件、道路代理、运动与非目标接触检查。","","| 组 | 配置 | 原始事件 | 联合合格 | 联合合格来源 | 非目标碰撞 | 运动通过 |","|---|---|---:|---:|---:|---:|---:|"]
for k,r in out.items():
    lines.append(f'| {k} | {desc[k]} | {r["target_event_success"]}/12 | {r["joint_proxy_success"]}/12 | {len(r["joint_sources"])}/6 | {r["non_target_collisions"]}/12 | {r["background_kinematic_valid"]}/12 |')
windows=sum(x["windows"] for x in forecast["results"])
pos=sum(x["positive"] for x in forecast["results"])
lines+=["",
"## 机制诊断","",
"1. 24 条历史交叉口回放中，A/B 的严格连续可见背景车各有 10/12 条发生加速度超限；同来源、同起点/时长的原始录制背景车片段两边均为 0/12。录制对照没有按仿真车辆 ID 做逐车匹配。144 次超限时刻每次都有至少一个满足速度、加速度和角速度限制的原词表候选。",
"2. 背景车约束在 C/D 共替换 81 次动作。两组背景车加速度超限均清零，且各有 1 次非目标接触，原组各 2 次。目标车与自车限制仍可使联合验收失败。",
"3. 连续自车执行保持同一个 IDM 决策函数，执行端从当下坐标和速度积分。E/F 的自车加速度、航向变化和位移一致性超限均为 0。原 IDM 首步有向车道点吸附的实现，旧组自车位移超限均在首步；旧组还有其他时刻的自车超限，不能把收益全部归因于首帧。",
f'4. 仅对 G 额外应用目标车动作可行约束。目标车加速度失败 E/G 为 {out["E"]["guard_failure_counts"].get("target_accel",0)} / {out["G"]["guard_failure_counts"].get("target_accel",0)} 条。动作限制的有效性和是否保留风险事件须分别评价。',
"",
"## 排序查验与阶段决定","",
f'TTC 与冲突点占用预测在原始录制上做了独立资格审计。{windows} 个完整 2.5 秒观察窗中，按当前目标定义的正例 {pos} 个。窗口重叠，源组少。没有据此报告 AUC 或方法优劣。',
f'连续自车底座 E 的来源覆盖为 {len(out["E"]["joint_sources"])}/6，补充目标动作约束后 G 为 {len(out["G"]["joint_sources"])}/6。两轮各自冻结的上线规则见协议。原始 TTC 与冲突区排序的闭环对照尚未执行。',
"本轮得到的是已用开发回放的执行与可行性证据。完整道路边界、跨站点有效性与正负事件兼备的动态独立数据仍待核验。"]
(HERE/"RESULTS_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
handoff=ROOT/"HANDOFF_RESEARCH_zh.md"
old=handoff.read_bytes()
tag="交叉口闭环执行器跟进"
if tag.encode() not in old:
    first,rest=old.split(b"\n",1)
    msg=f"**2026-12-12 · {tag}。** 相同 6 个历史开发来源、两种子完成 60 条新回放。背景动作约束将 C/D 的背景车超限从各 10/12 降至 0/12。加入连续自车执行后 E/F 均有 2/12 联合合格，G 的额外目标车约束得到 {out['G']['joint_proxy_success']}/12。录制预测资格审计 {windows} 个窗中有 {pos} 个正例。当前没有 TTC 与冲突区闭环排序对照结果，最终确认源未访问。[交叉口报告](research_dynamic/crossing_followup/RESULTS_zh.md) · [数据表](research_dynamic/crossing_followup/results.csv)。"
    handoff.write_bytes(first+b"\n\n"+msg.encode()+b"\n"+rest)
print("Wrote crossing report and handoff; rank eligibility G:",target["ranking_eligibility"])

