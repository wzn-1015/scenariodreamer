"""Build and verify the requested matrices and archive result displays."""
import html
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from audit_project import HERE, ROOT, LOG, LOCAL, TOPO, POOL, json_out, read, sha

NAMES = {"E0_official":"官方解码", "E2_spacing":"精确间距", "E4_target":"单 Token",
         "E4_local":"局部三车", "E4_protected":"三车保护", "E4_direct":"直接 XY 静态见证",
         "E7_random":"等范数随机"}
BLUE = "#193652"

def workbook(filename, specs):
    wb = Workbook()
    wb.remove(wb.active)
    for name, headers, rows, widths in specs:
        sh = wb.create_sheet(name)
        sh.sheet_view.showGridLines = False
        sh.freeze_panes = "C2"
        sh.append(headers)
        for row in rows:
            sh.append(row)
        sh.auto_filter.ref = sh.dimensions
        sh.row_dimensions[1].height = 33
        for col, width in enumerate(widths, start=1):
            sh.column_dimensions[get_column_letter(col)].width = width
        for row in sh.iter_rows():
            for c in row:
                if c.row == 1:
                    c.fill = PatternFill("solid", fgColor="193652")
                    c.font = Font(name="Microsoft YaHei", color="FFFFFF", bold=True, size=10)
                else:
                    c.font = Font(name="Microsoft YaHei", color="193652", size=10)
                    c.fill = PatternFill("solid", fgColor="EAF1F5" if c.row % 2 == 0 else "FFFFFF")
                    if isinstance(c.value, str) and c.value.startswith("https://") and " " not in c.value:
                        c.hyperlink = c.value
                        c.font = Font(name="Microsoft YaHei", color="175689", size=10, underline="single")
                c.alignment = Alignment(vertical="center", wrap_text=True)
            if row[0].row != 1:
                sh.row_dimensions[row[0].row].height = 64 if filename.startswith("PAPER") else 45
    path = HERE / filename
    wb.save(path)
    with ZipFile(path) as f:
        assert f.testzip() is None
    reread = load_workbook(path)
    for name, headers, rows, _ in specs:
        sheet = reread[name]
        assert sheet.max_row == len(rows)+1 and sheet.max_column == len(headers)
        assert list(next(sheet.values)) == headers
        assert all(c.data_type != "e" for row in sheet for c in row)
    reread.close()

def table(headers, rows):
    esc = lambda value: html.escape(str(value))
    return ("<table><thead><tr>"+"".join("<th>"+esc(h)+"</th>" for h in headers)+"</tr></thead><tbody>"+
        "".join("<tr>"+"".join("<td>"+esc(v)+"</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>")

def main():
    data = read("research_reset/logs/workbook_data.json")
    d = read("research_reset/summary.json")
    e = read("research_reset/logs/audit_evidence.json")
    n = d["eligible"]
    f = d["failure_count"]
    rows = [[NAMES[k], v["target"], v["joint"], 1000 * v["mean_background_max_m"], v["new_static_collision_scenes"]]
            for k,v in d["arm_results"].items()]
    routing_labels = {"learned":"学习路由", "closest_target":"最小目标误差",
                      "largest_background":"最大背景位移", "uniform_expectation":"均匀路由期望",
                      "full_second_arm":"补救全部失败", "oracle_quota_upper_bound":"六次预算理论上界"}
    routing = [[routing_labels[k], d["failure_count"] if k=="full_second_arm" else d["quota"], v, d["base_success"]+v]
               for k,v in d["additional_joint_wins"].items()]
    references = read(f"{LOCAL}/inputs.json")["real_reference_names"]
    historic = read("experiments/road_prior_geometry/static_seed0/reference_manifest.json")
    stages = read(f"{TOPO}/completion.json")
    official_archive = ROOT / "runs/autodl_baseline/scenario-dreamer-waymo-baseline-results.tar.gz"
    path_refs = [f"{TOPO}/stage0_audit.json", f"{LOCAL}/inputs.json",
                 "experiments/road_prior_geometry/static_seed0/reference_manifest.json"]
    lineage = {
        "local_64_reference_file_intersection_with_500": len(set(references) & set(historic)),
        "first_64_match_same_order": references == historic[:len(references)],
        "original_recording_proxy": "tfrecord shard + scenario ordinal parsed from filename where available. Canonical WOMD protobuf scenario_id not re-read.",
        "local_recording_proxies_unique": len({x.split("_")[0]+"_"+x.split("_")[1] for x in references}),
        "stage0_manifest_eligible": e["local_eligible"],
        "positional_link_overlap": e["linked_reference_overlap"],
        "baseline_archive_sha256": sha(official_archive),
        "topology_internal_hash_matches": {name: (ROOT / TOPO / name).is_file()
            and stages["sha256"][name] == sha(ROOT / TOPO / name) for name in stages["sha256"]},
        "manifest_hashes": {p: sha(ROOT / p) for p in path_refs}}
    json_out(LOG/"lineage_checks.json",lineage)
    assert lineage["first_64_match_same_order"]
    assert all(lineage["topology_internal_hash_matches"].values())

    workbook("PAPER_COMPARISON_MATRIX.xlsx", [("文献比较",
        ["论文","发表","阅读","问题","核心方法与结构","关键实验","对比基线","主要结果","局限","代码状态","关系与迁移空间","正文来源"],
        data["lit"], [35,22,17,30,47,40,31,51,42,42,46,54])])
    workbook("NOVELTY_MATRIX.xlsx", [("创新评分", ["ID","方向",*data["scores"],"等权总分","阶段决策"],
        [[r[0],r[1],*r[-1],sum(r[-1]),{"I1":"主要问题保留。静态路由 NO-GO","I7":"备用。未启动","I2":"候选任务基础"}.get(r[0],"暂缓")]
          for r in data["ideas"]], [10,36,*([15]*10),14,33]),
        ("最近论文逐项差异",["ID","论文","已覆盖","差异成立的条件"],data["diff"],[10,38,54,73])])
    workbook("EXPERIMENT_STATUS.xlsx", [("研究状态",["实验","状态","规模或数量","结论与口径","原始证据"],data["status"],[30,30,16,75,83]),
        ("静态档案重算", ["实验臂","目标成功计数","联合成功计数","平均最大背景位移 mm","新增静态碰撞场景"],rows,[24,22,22,27,27]),
        ("本轮补救路由", ["路由","名额","新增合格数","总体合格数"],routing,[31,15,20,20]),
        ("来源交叠", ["比较","数量","口径"],[
            ["历史生成开发源",e["local_sources"],"48 个编辑源包含于这 64 个"],
            ["500 真实参考与 64",lineage["local_64_reference_file_intersection_with_500"],"源参考文件名交集"],
            ["旧拓扑支持和静态编辑", e["linked_reference_overlap"],"按固定生成—参考对连接；裸 ID 不同"],
            ["重新哈希的开发潜变量批次",e["latent_batches_rehashed"],"16 个批次 SHA 匹配冻结记录"],
            ["最终确认源访问",0,"受保护"]],[43,16,66])])
    css = """body{max-width:940px;margin:45px auto;padding:0 22px;color:#193652;font:16px/1.6 'Microsoft YaHei',sans-serif}
h1{font-size:30px}h2{margin-top:34px}table{width:100%;border-collapse:collapse;border-top:2px solid;border-bottom:2px solid}
thead{border-bottom:1px solid}th,td{text-align:right;padding:7px 12px}th:first-child,td:first-child{text-align:left}p{color:#354e62}"""
    table_rows = [[a,b,c,f"{x:.2f}",z] for a,b,c,x,z in rows]
    route_rows = [[a,b,f"{x:.2f}",f"{z:.2f}"] for a,b,x,z in routing]
    document = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部编辑补救实验</title><style>'+css+'</style><main><h1>局部编辑补救实验</h1>'
    document += '<p>历史 64 源、48 个可编辑静态请求。重复使用的开发档案。阶段 1 NO-GO，动态 pilot 未启动。</p><h2>各编辑臂</h2>'
    document += table(["方法","目标成功 / 48","联合成功 / 48","背景最大位移的均值 / mm","新增静态碰撞"],table_rows)
    document += '<h2>单 Token 首次失败后的补救</h2>'
    document += table(["策略","补救名额","新增联合成功","总联合成功 / 48"],route_rows)
    document += '<p>直接 XY 只提供静态几何见证。各编辑器端点缺少实际等时预算、TTC/PET、动态越界、机制多样性和闭环真实性。均匀路由为精确期望。</p></main></html>'
    (HERE/"three_line_table.html").write_text(document,encoding="utf8")

    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False, "axes.spines.right":False})
    fig, ax = plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    names = ["Single token","Protected","Direct XY"]
    joint = [d["arm_results"][k]["joint"] for k in ("E4_target","E4_protected","E4_direct")]
    bars = ax[0].barh(names,joint,color=["#294E69","#5B8396","#9DB6BC"])
    ax[0].set(xlabel=f"Joint successes out of {n}", xlim=(0,n+8),title="Archived static requests")
    ax[0].bar_label(bars,padding=5)
    policies = ["Learned routing","Closest target","Largest background","Uniform (expected)","Oracle upper bound"]
    route = [d["additional_joint_wins"][k] for k in ("learned","closest_target","largest_background",
             "uniform_expectation","oracle_quota_upper_bound")]
    bars = ax[1].barh(policies,route,color=["#A45945","#294E69","#5B8396","#9DB6BC","#9DB6BC"])
    ax[1].set(xlabel=f"Additional successes among {f} first failures",xlim=(0,1.45),title="Six rescue slots")
    ax[1].bar_label(bars,labels=[f"{v:.2f}".rstrip("0").rstrip(".") for v in route],padding=5)
    for axes in ax:
        axes.invert_yaxis()
    fig.savefig(HERE/"figures"/"stage1_joint_success.png",dpi=180)
    fig.savefig(HERE/"figures"/"stage1_joint_success.svg")
    print("All three workbooks reloaded and archive lineage checked.")

if __name__ == "__main__":
    main()
