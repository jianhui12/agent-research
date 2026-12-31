# v0.11.59–64　运行与复核记录

2026-12-31。仓库 [jianhui12/agent-research](https://github.com/jianhui12/agent-research/tree/research/dav-live-v0.11.64)。从 v58 的 2f7365c 接续。先在 GitHub 创建研究分支和提交，核对引用后同步 407-server 的 ~/agent/agent-research 原路径。服务器直连 GitHub 超时，本轮以本机从 GitHub 拉取并逐次核对的增量 Git 包中转。在原目录核对包摘要、前置历史、工作树、分支及新旧 SHA 后快进。没有另建服务器开发目录，也没有直接修改服务器源码。保留未跟踪 results/ 与历史文件。

## 运行版本

| 版本 | 执行提交 | 模块 | 原始档 | 当次测试 |
|---|---|---|---|---:|
| v0.11.59 | [8a79abfc](https://github.com/jianhui12/agent-research/commit/8a79abfc91b8d52095d05bb2ba2baa3366b9bf87) | dav.stream_ident | [ident59.json](stream/ident59.json) | 25 |
| v0.11.60 | [873e7041](https://github.com/jianhui12/agent-research/commit/873e70416fbd0b1f5346abbc99403d5a8f4469ee) | dav.stream_math | [math60.json](stream/math60.json) | 30 |
| v0.11.61 | [88ac9a6c](https://github.com/jianhui12/agent-research/commit/88ac9a6ce58af0428fbf2668436420fec3a6e1b4) | dav.stream_dev | [dev61.json](stream/dev61.json) | 38 |
| v0.11.62 | [a236f16a](https://github.com/jianhui12/agent-research/commit/a236f16a651c3eccf09ef27c67077ec68ca20f8d) | dav.stream_pair | [pair62.json](stream/pair62.json) | 44 |
| v0.11.63 | [e5faa716](https://github.com/jianhui12/agent-research/commit/e5faa716341cd8f20ac007bf64357e4f01b9b98e) | dav.stream_hold | [hold63.json](stream/hold63.json) | 47 |
| v0.11.64 | [6c9b9063](https://github.com/jianhui12/agent-research/commit/6c9b90630cba366125663646b330c45a4a7c9467) | dav.stream_recover | [recover64.json](stream/recover64.json) | 60 |
| v0.11.64 | [8a17d927](https://github.com/jianhui12/agent-research/commit/8a17d9272432cbb23cbb5bfd869a7a0db2fe5935) | dav.stream_trace | [trace64.json](stream/trace64.json) | 61 |

在 results/ 下，各批输出名为 dav_stream 加两位版本号、下划线、八位提交号、点、模块短名和 .json。测试日志以 .tests.log 结尾。首版非法输入测试和首版事后重放各一次单测未通过，对应 fa71a580 和 f811c8f9，两次均在长任务启动前拦截，修正后才运行。表中列运行成功的提交。提交时间只表示协议先于本地执行，不等于第三方注册。

## CPU 复算

在包含历史模块的研究仓库根目录执行。Python 3.12.3，测试用 pytest，模拟只用标准库。v63、v64 独立试验最多同时 4 个低优先级 CPU 进程，其余模块单进程。阶段文件夹只保存增量，不是可替代完整仓库的副本。原服务器使用既有依赖目录。下列命令只做比较，不覆盖归档。

    set -euo pipefail
    export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
    py=.venv/bin/python
    nice -n 10 $py -B -m pytest -q tests/test_stream*.py tests/test_revise*.py
    nice -n 10 $py -B -m dav.stream_ident | cmp - docs/stream/ident59.json
    nice -n 10 $py -B -m dav.stream_math | cmp - docs/stream/math60.json
    nice -n 10 $py -B -m dav.stream_dev | cmp - docs/stream/dev61.json
    nice -n 10 $py -B -m dav.stream_pair | cmp - docs/stream/pair62.json
    nice -n 10 $py -B -m dav.stream_hold | cmp - docs/stream/hold63.json
    nice -n 10 $py -B -m dav.stream_recover | cmp - docs/stream/recover64.json
    nice -n 10 $py -B -m dav.stream_trace | cmp - docs/stream/trace64.json
    sha256sum docs/stream/*.json

在 [fe64d4bb](https://github.com/jianhui12/agent-research/commit/fe64d4bbff5244c7b1c3cc5a2aff472cc1927ef1) 上新增 72 项测试通过，与 95 项 revise 回归合计 167 项通过。同一提交下，七个入口都从头重算，标准输出与归档逐字节一致。后续汇总加入图件数值测试，未改实验算法。相关记录为 results/dav_stream64_fe64d4bb.tests.log、.regression.log 和 .replay.log。[归档摘要与测试](DAV_stream_archive.md)

## 样本边界与制图

* v59、v60 是理论算例。v61、v62 用开发键 116101 至 116107、116201 至 116206，各臂合计 296,960 条开发轨迹。v63 七类新流的键是 116351+100j+k，j 从 0 至 6，k 从 0 至 15。主六类是 5,308,416 条轨迹，另有 294,912 条额外退出轨迹。v64 新实现的键是 116981+100j+k，j 从 0 到 2，k 从 0 到 15，共 1,671,168 条。原流逐单复核和逐字节复算都不增加客户数。
* [确认集](DAV_stream_protocol.md)与[独立机制](DAV_stream_recover.md)分别说明处理单位和交互接口。风险命题取决于条件检出率、退出和许可时序，实验没有用线上标签拟合这些假设。逐单记录在评分时流式汇总，未保存整批会话副本。
* [画图源码](../figure/plot_stream.py)从封存的汇总读取数值，附 [CSV](../figure/stream.csv) 和 [可编辑 SVG](../figure/stream.svg)。脚本使用本机 nature-figure 的 Python、Matplotlib 与 NumPy，中文字体为 Microsoft YaHei。本机另存 PDF 和 600 dpi PNG。对齐、PDF 文本、渲染碰撞检查与人工查看均已完成，最小文字 6.45 pt。静态扫描提示未导出 TIFF，且未识别自绘误差线。图 a、b 的横线和 CSV 保存了 95% 区间。未按期刊投稿规格另存栅格文件。
