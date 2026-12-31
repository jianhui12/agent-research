# v0.11.91–99　程序、归档与复算

[正式结果](DAV_relay_results.md) · [程序复核口径](DAV_relay_verify.md) · [论文评估](DAV_relay_paper.md)

## 版本和运行环境

从 v0.11.90 的 e330960322421e0fd2c7b3a85f880e08b3c94034 接续。在 [GitHub 研究分支](https://github.com/jianhui12/agent-research/tree/research/dav-live-v0.11.99)上按版本提交代码、测试和文档，服务器只在 407-server 的原仓库 ~/agent/agent-research 检查与运行。服务器直连 GitHub 超时后，由本机拉取已提交的版本并核对 SHA，以 Git 增量包传递。服务器校验包摘要、前置提交、分支与 SHA 后再取入切换或快进。保留未跟踪的 results/ 历史记录。没有在服务器编辑源码或另建工作副本。

Linux，Python 3.12.3，标准库模拟，使用既有虚拟环境和测试依赖，批量入口至多 8 个进程。全程 CPU。图在 Windows 单独生成。本地阶段目录只存增量源码，运行时需要该仓库先前模块。下表为运行各项数据时的提交，原始 JSON 由后继提交归档。全量回放请使用已收入数据的 v0.11.99 版本。

| 版本 | 运行提交 | 模块及参数 | 文件 |
|---|---|---|---|
| v0.11.91 | [8a7be622](https://github.com/jianhui12/agent-research/commit/8a7be6229b4445034f43e633c2cd7d186e79b201) | `dav.relay_ident` | [ident91.json](relay/ident91.json) |
| v0.11.92 | [c290e525](https://github.com/jianhui12/agent-research/commit/c290e525436112e74d7227c6d1434dc3956fb3ca) | `dav.relay_bank` | [bank92.json](relay/bank92.json) |
| v0.11.93 | [ff1c9d6b](https://github.com/jianhui12/agent-research/commit/ff1c9d6b8525d4f93fff13e15f1770abfa252faf) | `dav.relay_gate` | [gate93.json](relay/gate93.json) |
| v0.11.94 | [f326df8f](https://github.com/jianhui12/agent-research/commit/f326df8f370b002cf8790fc4b0e2da1a0298efc6) | `dav.relay_run` | [dev94.json](relay/dev94.json) |
| v0.11.95 | [0221e1fe](https://github.com/jianhui12/agent-research/commit/0221e1fe835207c4d2b854a40b5f95bc83a38c02) | `dav.relay_pilot` | [pilot95.json](relay/pilot95.json) |
| v0.11.96 | [ea1a6bc2](https://github.com/jianhui12/agent-research/commit/ea1a6bc256cfbca7959d028c4496190ac320e71a) | `dav.relay_trial` | [main96.json](relay/main96.json) |
| v0.11.97 | [4e6938ea](https://github.com/jianhui12/agent-research/commit/4e6938ea0bcea9f726f33a70799a64cbdc318490) | `dav.relay_shift` | [shift97.json](relay/shift97.json) |
| v0.11.98 | [8dac4d4c](https://github.com/jianhui12/agent-research/commit/8dac4d4c27a0fee2c5da46f9ef90c64145700e26) | `dav.relay_cost` | [cost98.json](relay/cost98.json) |
| v0.11.99 | [c35a8c26](https://github.com/jianhui12/agent-research/commit/c35a8c26b831776e5be84b8a2bf15a6368e8eb6e) | `dav.relay_long` | [long99.json](relay/long99.json) |
| v0.11.99 | [c35a8c26](https://github.com/jianhui12/agent-research/commit/c35a8c26b831776e5be84b8a2bf15a6368e8eb6e) | `dav.relay_repeat` | [repeat99.json](relay/repeat99.json) |
| v0.11.99 | [cc2bc318](https://github.com/jianhui12/agent-research/commit/cc2bc318987d72ae73f63fea681b0be56c0fa004) | `dav.relay_verify --all` | [verify99.json](relay/verify99.json) |
| v0.11.99 | [993f4a7f](https://github.com/jianhui12/agent-research/commit/993f4a7f7990c8f8c6d75944e711c2be820f12d1) | `dav.relay_openings` | [openings99.json](relay/openings99.json) |

v95 首次测试有一项失败，原因是选择保持原证据不变时做了多余的浮点运算。修正后 81 项通过，随后才运行第二批开发数据。第一批开发与第二批开发均不进正式估计。v96、v97、v98、v99 按各自新样本和事先写入仓库的比较方案运行。v99 的[联合下界](DAV_relay_joint.md)是见到结果后补充的理论问题。完整程序复算不改变预定比较。

## 在仓库根目录复核

以下命令采用本轮服务器已有路径。其他环境将 py 和测试包路径改成本地环境，保持 src 在模块搜索路径中。不要启用 Python 的 -O 选项，回放会逐项断言。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
py=.venv/bin/python
git branch --show-current
git rev-parse HEAD
git status -sb
nice -n 10 "$py" -B -m pytest -q tests/test_relay*.py --tb=short
nice -n 10 "$py" -B -m pytest -q tests/test_relay*.py tests/test_renew*.py tests/test_panel*.py tests/test_stream*.py tests/test_audit*.py --tb=short
nice -n 10 "$py" -B -m dav.relay_verify --all | cmp - docs/relay/verify99.json
nice -n 10 "$py" -B -m dav.relay_repeat | cmp - docs/relay/repeat99.json
nice -n 10 "$py" -B -m dav.relay_openings | cmp - docs/relay/openings99.json
"$py" -B -m dav.relay_price
```

去除 --all 可对逐流首尾做快速回放，同时仍检查全部汇总。单项运行时把表中模块放在 `python -B -m` 后，标准输出就是结果。原 JSON 不用覆盖。运行 v99 全量复核时，对开发和正式的 **478 个种子、3,098 条策略流、88,719,360 条到访轨迹**逐流从头执行，所有保存字段与配对摘要一致。独立的二元序列结果逐字节相同。开发集、配对复用、重放和二元序列不增加正式客户数。**正式部分为 436 条基础流、12,288,000 个不同模拟客户键、79,429,632 条策略轨迹。** 统计推断以整条基础流为重抽单位。

全量复算后补查[隔离后新发故障](DAV_relay_openings.md)。为 silent 场景补齐提前开放的计分分支，并重放所有带隐蔽复发的 544 条策略流。19,660,800 条到访轨迹对应的原归档字段无变化，新增三类开放次数另行保存。

下列是服务器正式输出与归档文件的 SHA-256 对照。在仓库根目录执行即可检查内容，包含开发数据和复核结果。

```bash
sha256sum -c <<'END'
431a3fb855d46db3e904ac1d27e144a3891640f5143b98f66634c6387aa5447e  docs/relay/bank92.json
9e525243b2e5c239bce576d7af84dbb969c9ff9637748a6e40078b0ef2ac1ec1  docs/relay/cost98.json
ccd46e055743c32bfeed6e20228c73b118aca0a5ed62eb0ccb41c96b61ec2978  docs/relay/dev94.json
74911b5ce09975adf224d3808b4f52639bd8e05761eeab9d5cec7aab62b8a9e4  docs/relay/gate93.json
c9ac5f4e30567bf5716a0e63767c3e8a21f15b2918cf8d51b609f191464f97f3  docs/relay/ident91.json
9c9034b77d4be1cc86b45a75edf443773b5e18b3173c55caf10182d1312ab1d3  docs/relay/long99.json
a9e26dcab56af01e718dbacc6586546239287f033a2fd4d6f4948dea8653933d  docs/relay/main96.json
e7f5481d3042b137b9c389e265b37d2b0174167297195727f2e9c8a45fe0dfd1  docs/relay/openings99.json
922484de0567affb62bd9dffc73c7f7bc04fb6ab4fb302c405d9193639cfe205  docs/relay/pilot95.json
7fc07f1cd6ad30a20198a8bd0116e6870fbc3ff6401a65db6f8fa89cfff44f63  docs/relay/repeat99.json
64d06ed333cf2009614c97848886fd23e1aa7f7b34deef7e548ac76e2bea3412  docs/relay/shift97.json
67d4f1ca3866ce8c2f5ef5034fb435bf614e54aa1f2b9f75c1572e55f1c1041e  docs/relay/verify99.json
END
```

## 结果图

[绘图程序](../figure/plot_relay.py)直接读取四批正式汇总，同步输出[绘图数值表](../figure/relay.csv)和[矢量图](../figure/relay.svg)。使用 Matplotlib、NumPy 和支持中文的字体。本机绘图区使用 Microsoft YaHei。可运行 `python figure/plot_relay.py` 生成 PDF、SVG、PNG 和 CSV。绘图不进入交易控制器。不同平台的字体、元数据和渲染可能不同，图像文件不要求字节一致。
