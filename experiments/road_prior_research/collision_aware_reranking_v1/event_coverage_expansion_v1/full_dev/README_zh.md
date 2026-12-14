# 数据复核说明

原项目为 D:\scenario-dreamer，代码基准提交为 675423469766bf2fd8a6b569ef1869a6f1e76993。结果包包含本实验目录的脚本、配置、输出及校验和。另一个轨迹包按方法存放 796 组 NPZ 及 JSON，以 all_runs.csv 的 trace_sha256 关联。轨迹用于本地核验，公开前需检查原始数据与模型许可并清除本机路径。

表格可使用 LaTeX 的 booktabs 宏包和 input 命令载入。已检查列数和环境配对，本机没有用论文模板编译。真实运动对比与插值检查属于探索性分析。原生 576 条及对应的 44 条子集不可相加。selectors.csv 的 864 行是 6 个选择器各 144 次索引复用。

从项目根目录设置 PYTHONPATH 为仓库根路径。项目 CUDA 环境中的运行顺序为 full_run.py、full_audit.py、verify_full.py、full_stats.py、full_motion.py、full_contacts.py、full_report.py、pack_full.py。full_run.py 支持同路径续跑，在 index 中有记录的项不重复执行。依赖原项目已有的冻结候选、协议、原始分片、生成地图、权重、旧缓存与运行环境。压缩包不含上述全部前置依赖，不能作为独立的从零训练包。协议里的 smoke 是复用原评价函数的接口键，实际运行清单以 protocol.json 为准。
