# DAV v0.11.65–72　运行和复核

2026-12-31。完整依赖位于 [GitHub 研究分支](https://github.com/jianhui12/agent-research/tree/research/dav-live-v0.11.72)。由 v64 的 ad17ebcf 接续。逐阶段先更新 GitHub，在 407-server 的 ~/agent/agent-research 原路径核对分支、跟踪文件和提交号后验证。v65、v66 由服务器直接抓取；v67 的两次直接抓取超时，后续由本机从 GitHub 拉取比对 SHA，再校验增量 Git 包、前置历史与目标引用，服务器仅快进。没有另建服务器开发目录或直接改源码。既有 results/ 保留。

## 运行清单

| 模块 | 运行提交 | 冻结结果 | 当时本阶段测试 |
|---|---|---|---:|
| dav.audit_ident | [cd065227](https://github.com/jianhui12/agent-research/commit/cd065227d82e9fdc060853e5e8ab48cb6ca70401) | [ident65.json](audit/ident65.json) | 3 |
| dav.audit_price | [08e83a6c](https://github.com/jianhui12/agent-research/commit/08e83a6c2baca4c160036f8412b62de65324d8e4) | [price66.json](audit/price66.json) | 28 |
| dav.audit_prompt | [5fea0a1c](https://github.com/jianhui12/agent-research/commit/5fea0a1c641d7470b706e59953699dfac5d18767) | [prompt67.json](audit/prompt67.json) | 33 |
| dav.audit_run | [b34a12af](https://github.com/jianhui12/agent-research/commit/b34a12af8a97ea95743eb5e0a5803526ff6397f8) | [dev68.json](audit/dev68.json) | 41 |
| dav.audit_calibrate | [d1bb3273](https://github.com/jianhui12/agent-research/commit/d1bb327345198e14b89cf3156ff1cfccd243db2d) | [cal69.json](audit/cal69.json) | 61 |
| dav.audit_hold main | [89d233c1](https://github.com/jianhui12/agent-research/commit/89d233c1233384d8d4763f17722de53cf6cb183c) | [main70.json](audit/main70.json) | 64 |
| dav.audit_hold alt | [89d233c1](https://github.com/jianhui12/agent-research/commit/89d233c1233384d8d4763f17722de53cf6cb183c) | [alt70.json](audit/alt70.json) | 64 |
| dav.audit_hold sweep | [89d233c1](https://github.com/jianhui12/agent-research/commit/89d233c1233384d8d4763f17722de53cf6cb183c) | [sweep70.json](audit/sweep70.json) | 64 |
| dav.audit_band | [30be48eb](https://github.com/jianhui12/agent-research/commit/30be48eb6747190ab920da91e6251d62c589141a) | [band71.json](audit/band71.json) | 68 |
| dav.audit_switch | [1a420da6](https://github.com/jianhui12/agent-research/commit/1a420da647f021a92af6c70a4dfde85ae512a6a5) | [switch72.json](audit/switch72.json) | 72 |

原始结果文件名为 results/dav_audit 加两位版本号、下划线、八位提交号、点、上表结果去掉版本号后的文件名。对应 tests.log 存单元测试。de0015d9 的 v72 首次运行在汇总未出现的 tail 计数时退出，324094f3 的回归测试又发现缺 pre 列。1a420da6 仅补齐计数字段后按相同键重算。首次运行没有可用的汇总，未将失败尝试计入样本。

## 分母与独立性

* v65 与 v66 为数学示例。v67 使用 196,608 人的随机提示试验，抽查 12,288 份历史。执行和离线对照共 393,216 条短对话，因没有执行写入，不计入端到端结果。
* v68 开发 270,336 条，v69 开发 172,032 条，均不进入确认。v70 开始前冻结了[主协议](DAV_audit_protocol.md)。主比较 786,432 人乘 10 臂，第二模拟器 524,288 人乘 6 臂，额度实验 131,072 人乘 5 档乘 3 臂，共 1,441,792 人、12,976,128 条策略轨迹。第二实现独立生成并核对订单，和第一实现共用服务调用、统计及授权策略代码。
* v71 仅回放 v70 主臂 96 条流，核对每流的八列数据，不增加样本。v72 为看过 v70 后的[独立探索性复验](DAV_audit_switch.md)，1,310,720 人乘 5 臂，共 6,553,600 条。两批独立闭环合计 2,752,512 位合成客户，19,529,728 条轨迹。不同情景含刻意违反假设的压力测试，不合并计算笼统成功率。
* v67 种子 117101+100j+k。v68、v69 分别 117501 至 117506、117601 至 117606。v70 主组 118101+100j+k，第二套 119101+100j+k，额度 120101+k。v72 取 121101+100j+k。k 均为 0 至 15，j 为对应情形的零基序号。确认性表述仅限 v70 事前指定的主判据。GitHub 提交只提供协议与执行的先后记录，并非第三方预注册。

## 复算

在完整仓库根目录，使用既有 Python 3.12.3 环境。模拟器与策略仅用标准库，测试使用 pytest。主实验和新样本复验各最多六个低优先级 CPU 工作进程。重算阶段分两路，每路至多六个工作进程。没有启动模型、查询 GPU 或使用 GPU 计算。

    set -euo pipefail
    export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
    py=.venv/bin/python
    nice -n 10 $py -B -m pytest -q tests/test_audit*.py tests/test_stream*.py tests/test_revise*.py
    nice -n 10 $py -B -m dav.audit_ident | cmp - docs/audit/ident65.json
    nice -n 10 $py -B -m dav.audit_price | cmp - docs/audit/price66.json
    nice -n 10 $py -B -m dav.audit_prompt | cmp - docs/audit/prompt67.json
    nice -n 10 $py -B -m dav.audit_run | cmp - docs/audit/dev68.json
    nice -n 10 $py -B -m dav.audit_calibrate | cmp - docs/audit/cal69.json
    nice -n 10 $py -B -m dav.audit_hold main | cmp - docs/audit/main70.json
    nice -n 10 $py -B -m dav.audit_hold alt | cmp - docs/audit/alt70.json
    nice -n 10 $py -B -m dav.audit_hold sweep | cmp - docs/audit/sweep70.json
    nice -n 10 $py -B -m dav.audit_band | cmp - docs/audit/band71.json
    nice -n 10 $py -B -m dav.audit_switch | cmp - docs/audit/switch72.json
    sha256sum docs/audit/*.json

[汇总校验测试](../tests/test_audit_archive.py)给出十个文件的原始摘要与逐流数值核对。在 1a420da6 上从头重算十个结果，均与运行归档逐字节一致。服务器复算记录为 results/dav_audit72_1a420da6.replay1.log、.replay2.log。最后一次执行使用原始的 switch 结果作字节对照，归档后摘要仍相同。结果只在本地与仓库保留汇总和复算代码，没有导出百万行私有状态。

## 图件

[Python 脚本](../figure/plot_audit.py)只读归档，附 [CSV](../figure/audit.csv) 和 [可编辑 SVG](../figure/audit.svg)。另在本地保留 PDF 与 600 dpi PNG。绘图采用本机 nature-figure 环境，Matplotlib、NumPy 和 Microsoft YaHei。对齐、PDF 字号和可见碰撞检查通过，最小文字 6.45 pt。原图不含投稿 TIFF。
