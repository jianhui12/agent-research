# v0.11.50–52 复算指南

## 可核对的版本

在 jianhui12/agent-research 依次由研究分支 research/dav-live-v0.11.49 的 e6da39ff49ce4815bab498eb87e72e27f292750b 接续。本地只留本阶段实现、测试、文稿、图件及聚合结果。GitHub 先发布并取得提交标识，再在 407-server 的 ~/agent/agent-research 核实已跟踪文件、分支和提交。407 直连 GitHub 超时，本轮按 GitHub 实际取回的增量包传输，依次检查包摘要、前置提交、FETCH_HEAD、跟踪引用及最终 HEAD。没有在服务器另建代码树或直接改文件。

| 用途 | GitHub 运行提交 | 原仓库 results/ 内输出 | 本仓库归档 |
|---|---|---|---|
| v50 封存轨迹 | [5735d65](https://github.com/jianhui12/agent-research/tree/5735d654ca0fe6199d2f2596cba0632a905f05d4) | dav_commit50_5735d654.history.json | [history50](commit/history50.json) |
| v51 仅开发 | [294a761](https://github.com/jianhui12/agent-research/tree/294a761c243df58fa2b65dd4e0781711e5b7298b) | dav_commit51_294a761c.fit.json | [fit51](commit/fit51.json) |
| v52 正式闭环 | [3bf4557](https://github.com/jianhui12/agent-research/tree/3bf45575114694eb2030789dd1ba25c1cabed232) | dav_commit52_3bf45575.bench.json | [bench52](commit/bench52.json) |
| v52 补充复核 | [421d83c](https://github.com/jianhui12/agent-research/tree/421d83c9a63bf5a60beb417fd5a2c608c3a13ba5) | dav_commit52_421d83c9.check.json | [check52](commit/check52.json) |
| 交换命题与汇总测试 | [04d7d0c](https://github.com/jianhui12/agent-research/tree/04d7d0cfa978e88cb4c7fcdb5c1daa20dcb8657f) | dav_commit52_04d7d0cf.tests.log | [归档测试](../tests/test_commit_archive.py) |

## CPU 环境与命令

服务器使用原虚拟环境，设置不可见的加速设备和单线程，单进程低优先级运行。不启动任何推理服务。以下在完成上述分支与 SHA 校验的原仓库中执行。不指定输出文件时只向终端打印，若保存重算结果须另选新文件。

    export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
    nice -n 10 .venv/bin/python -B -m pytest -q tests/test_commit*.py
    nice -n 10 .venv/bin/python -B -m dav.commit_history
    nice -n 10 .venv/bin/python -B -m dav.commit_fit
    nice -n 10 .venv/bin/python -B -m dav.commit_bench
    nice -n 10 .venv/bin/python -B -m dav.commit_check
    nice -n 10 .venv/bin/python -B -m pytest -q tests/test_commit*.py tests/test_lattice*.py tests/test_suffix*.py tests/test_link_events.py
    sha256sum docs/commit/*.json

前述历史审计需要 results/ 下 dav_live_lattice47、dav_live_field48、dav_live_closure49 的原始封存资料及旧审计。后面三个合成实验模块只需本仓库 Python 源码、标准库和归档表格。fit 独立展示开发集，bench 重新估计开发表再做校准和正式评测，check 直接读取已发布的 bench52.json，按原四组逐臂核对并运行额外客户。服务器测得 fit 约 8.35 秒，bench 约 95.44 秒，check 约 70.60 秒，不含测试与文件传输。归档四份 JSON 的完整 SHA-256 见 tests/test_commit_archive.py，服务器结果与 GitHub 文件逐字节一致。

## 测试范围

在 04d7d0c 上，新增的 9 个测试文件单独运行 **62 项通过**。按 test_commit 通配符运行包含 17 项历史测试，合计 79 项通过。再纳入旧版 lattice、suffix 与 link_events 模块，合计 **234 项通过**，用时 130.71 秒，覆盖与本次工作相关的离线回归。三组口径嵌套，不能相加。未运行全仓测试。

    nice -n 10 .venv/bin/python -B -m pytest -q tests/test_commit_archive.py tests/test_commit_cert.py tests/test_commit_check.py tests/test_commit_history.py tests/test_commit_oracle.py tests/test_commit_order.py tests/test_commit_plan.py tests/test_commit_risk.py tests/test_commit_world.py

## 读数和图件

* bench52 的 decisions 使用 H/b/r 入口。第三步余量有 Q 时，开发分母是最后一次补项之前的客户。regimes 中 overall 覆盖全部客户，by_h 分层，paths 只包括实际到达完整方案的客户。错误批准是曾经有一次，错单是最终已写入，不能互换。direct 是没有修订就写入，包括先审后复核、再次审批的情形。成功要求写对且有回执。
* paired 一律以 v52 减相应对照。原始双侧 p 值极小时浮点数会下溢。主比较有 2,316 个不一致对，全部由 v52 成功，按对称二项分布直接计算 $2^{-2315}$。图中每百人误写数与未修订执行条件风险使用不同分母。
* check52 的 attribution 按修订发生时点拆分，另有 sensitivity 的 shared 和 separate 两种对应同一批额外客户。模拟器完全可复算，未输出逐客真实对话或任何模型权重。
* [图源](../figure/plot_commit.py)从 [bench52.json](commit/bench52.json)生成[矢量图](../figure/commit.svg)、PDF、600 dpi PNG 和[作图表格](../figure/commit.csv)。本机使用 nature-figure 的 Python 环境与中文字体。已检查面板对齐、PDF 文字和图形碰撞，最小文字 6.75 pt，未见文字碰撞。未生成投稿 TIFF。

仅开发面板的 v47 用于拟合历史桶，closure49 两臂只作描述。正式实验使用单独的合成模型与不重叠的随机键，不能作为原任务成功率变化的证据。自然语言的旧隔离组仍未启用。
