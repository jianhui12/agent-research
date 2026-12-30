# v0.11.53–58　CPU 复算与数据边界

研究代码以 jianhui12/agent-research 的 research/dav-live-v0.11.52，提交 6cb44f2e558f22fceb91cfed56e31b8f94b528e4 为起点。依序在 research/dav-live-v0.11.53 至 research/dav-live-v0.11.58 上提交源代码、测试和中文说明。所有运行均在 407-server 原目录 ~/agent/agent-research，先核实当前工作树、分支和预期提交。v53 直接抓取 GitHub。之后直连超时，使用本机从 GitHub 已发布研究分支取得的增量 Git 包，核对摘要、前置版本、FETCH_HEAD、引用与 HEAD 后再验证。未在服务器另建工作副本或直接编辑源码。保留原 results/ 中实验输出和其他未追踪内容。

## 对应版本与正式输出

| 阶段 | 运行提交 | 服务器 results/ 内文件名 | 归档 |
|---|---|---|---|
| v53 沉默修订与部分识别 | [3fc4034](https://github.com/jianhui12/agent-research/tree/3fc40347961ec94a4a441c4a6c058c90e104523c) | dav_revise53_3fc40347.ident.json | [ident53](revise/ident53.json) |
| v54 压缩规划与独立展开 | [44593c7](https://github.com/jianhui12/agent-research/tree/44593c757477ab2768b5dec7938c90c95a65a244) | dav_revise54_44593c75.graph.json | [graph54](revise/graph54.json) |
| v55 固定场景博弈与主试验 | [72e4bcb](https://github.com/jianhui12/agent-research/tree/72e4bcb094d2dadf7aaa27dea7afc1f91b134753) | dav_revise55_72e4bcb0.bench.json | [bench55](revise/bench55.json) |
| v56 新增目标与连续参数 | [d60a037](https://github.com/jianhui12/agent-research/tree/d60a03700849b3c0dcb86e6a447616a9002baee9) | dav_revise56_d60a0370.moving.json | [moving56](revise/moving56.json) |
| v57 失真端点与全范围约束 | [afafc2c](https://github.com/jianhui12/agent-research/tree/afafc2cebdf63309babc0889ee9e1befbf7ace40) | dav_revise57_afafc2ce.envelope.json | [envelope57](revise/envelope57.json) |
| v58 批内校准与过期对照 | [0eb1b61](https://github.com/jianhui12/agent-research/tree/0eb1b619ea5562445e8988e54cae52bdb02c0770) | dav_revise58_0eb1b619.calibration.json | [calibration58](revise/calibration58.json) |

[聚合核对测试](../tests/test_revise_archive.py)给出六份文件的 SHA-256，逐轮核对分母、配对差、授权和客户种子。代码阶段提交 [02f7a69](https://github.com/jianhui12/agent-research/tree/02f7a69bce5c4a22563baf5a8a6904e9d10fceda) 的服务器摘要与归档一致。原始输出保持独立，正式客户可以按生成器和客户键复建。先导干预仅保存公开汇总，未把终局标签传入区间算法。

## 重现命令

在以上已核实的原仓库中使用原虚拟环境。以下默认只向终端输出，若保存重算结果请另取不冲突的文件名。v55–58 四个正式交互模块分别运行约 51.56、20.64、15.75、23.02 秒，时间取自服务器单个进程，不含测试、同步、排队及制图。

    export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
    nice -n 10 .venv/bin/python -B -m pytest -q tests/test_revise*.py
    nice -n 10 .venv/bin/python -B -m dav.revise_ident
    nice -n 10 .venv/bin/python -B -m dav.revise_graph
    nice -n 10 .venv/bin/python -B -m dav.revise_bench
    nice -n 10 .venv/bin/python -B -m dav.revise_continuum
    nice -n 10 .venv/bin/python -B -m dav.revise_envelope
    nice -n 10 .venv/bin/python -B -m dav.revise_calibrate
    nice -n 10 .venv/bin/python -B -m pytest -q tests/test_revise*.py tests/test_commit*.py tests/test_lattice*.py tests/test_suffix*.py tests/test_link_events.py
    sha256sum docs/revise/*.json

本次 CPU 实验没有调用大模型、访问外部 API 或调度 GPU。运行用 Python 3.12.3 和标准库，测试需要 pytest。完整研究分支包含历史模块，例如 v58 复用的 dav.commit_risk。阶段本地目录为研究增量，不能独立替代完整仓库。v56、v57 扩展了 v54 的可选分支，复查特定版本时以表中提交为准。

## 归档验证

在 02f7a69 上单独运行本阶段 12 个新增测试文件，95 项通过。合并 commit、lattice、suffix 和 link_events 相关模块后 329 项通过，135.35 秒，含前述 95 项，未跑全仓。服务器 results/ 中有 dav_revise58_02f7a69b.tests.log 和 dav_revise58_02f7a69b.regression.log。

扩展图与渠道后，按上述命令从同一份最终源码重算六个模块，将各模块标准输出流式送入 cmp 与 docs/revise 下对应归档逐字节比较。六份全部一致，记录为 results/dav_revise58_02f7a69b.replay.log。没有新增客户或重算副本。汇总提交仅补中文报告和复算信息。

## 口径说明

1. v53 是有理数例子，v54 是模型上求值。二者都没有正式服务样本。v55 到 v58 分别依照[主协议](DAV_revise_protocol.md)、[变更率方案](DAV_revise_continuum.md)、[核实渠道方案](DAV_revise_envelope.md)和[批次校准方案](DAV_revise_calibrate.md)解释。预先提交是研究仓库的时间记录，不是第三方预注册。
2. 每个种子下，按三档预算交叉两个线索让客户序号互不重叠。v55、v56、v57 正式种子依次为 115501–115506、115601–115609、115701–115716。v58 的先导与正式服务分别为 115801–115816 和 115901–115916。测试用 137 等开发键。各版本不混合统计。全部正式样本独立于其他阶段，模拟器设定与算法假设共享，不具备外部独立实验室或真实平台验证的含义。
3. v58 的 2,048 位先导客户每批只观察一次核实。另按全范围对照在同一批先导客户上模拟完整服务，不新增人数。32,768 条先导提问与 32,768 条先导对照均不在 2,850,816 条正式轨迹中。校准过期仅用于反事实诊断。
4. sampled success 用严格成功客户数除以分配到该臂的所有客户数。wrong 除以 writes 是实际写入错误率。max_write 是由逐叶概率展开求得的最大条件错单率。两者分母不同。早批按客户计，after_yes 在 v56 仍标识原商品更正，新增配送目标用 amended_ok 和 double_ok 单列。
5. [制图脚本](../figure/plot_revise.py)只读聚合结果，导出[可编辑矢量图](../figure/revise.svg)与[图表数据](../figure/revise.csv)，本机另保留 PDF 和 600 dpi PNG。沿用 nature-figure Python 环境。面板对齐、PDF 文本与渲染碰撞检查通过，最小文字 6.7 pt。提交的是研究图，未另存投稿 TIFF。
