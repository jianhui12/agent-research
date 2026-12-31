# v0.11.100–109　如何复算试验

[定版分支](https://github.com/jianhui12/agent-research/tree/research/dav-live-v0.11.109) 从 [v99](https://github.com/jianhui12/agent-research/tree/bdbdb691813b819d128cdf5d2929a4f14acebd51) 接续。请在完整仓库中运行，以下相对路径均以仓库根目录为准。本机 v011100 是本轮增量镜像，没有复制旧版公共组件、模型或服务依赖。研究结论见[报告](DAV_tide_results.md)，核对规则见[全量复算方案](DAV_tide_verify.md)。

## 版本、程序和归档

每行列出产出数据时的提交。原始分支逐步增加代码与归档，以下复算从最后一版读齐全部结果。表中 0 指实验室服务器当时使用的 GPU 序号。

|v0.11|执行提交|Python 模块和参数|冻结文件|
|---|---|---|---|
|100|[825ba0f9](https://github.com/jianhui12/agent-research/commit/825ba0f94238a31887f69588099674842b5ab86b)|`dav.tide_cal`|[cal100.json](tide/cal100.json)|
|100|[bd4d2bac](https://github.com/jianhui12/agent-research/commit/bd4d2bac1b0efb89675b49edffc473b270dc8d3a)|`dav.tide_blind 0`|[blind100.json](tide/blind100.json)|
|101|[30946b5d](https://github.com/jianhui12/agent-research/commit/30946b5d7ea34206770dadf48657b6be0ca9996e)|`dav.tide_joint`|[joint101.json](tide/joint101.json)|
|102|[2d83f181](https://github.com/jianhui12/agent-research/commit/2d83f18180689a4902f828fe0541c4183586b4f1)|`dav.tide_replay 0`|[replay102.json](tide/replay102.json)|
|103|[a80b9561](https://github.com/jianhui12/agent-research/commit/a80b95619d7f6dc42f5de062b54ea2221ac2494e)|`dav.tide_run`|[dev103.json](tide/dev103.json)|
|104|[7596c864](https://github.com/jianhui12/agent-research/commit/7596c864904463cffdd18cf638f82535d64ff1c7)|`dav.tide_pilot`|[pilot104.json](tide/pilot104.json)|
|105|[2176442d](https://github.com/jianhui12/agent-research/commit/2176442d221b9f6ea1fcc8c170fee1aa31a1b2cc)|`dav.tide_trial`|[trial105.json](tide/trial105.json)|
|106|[1cc5ab57](https://github.com/jianhui12/agent-research/commit/1cc5ab5750b3140a38d5e3f4ff7a00a0029ee49a)|`dav.tide_query 0`|[query106.json](tide/query106.json)|
|107|[cb4fdab0](https://github.com/jianhui12/agent-research/commit/cb4fdab009e71996f299f0dcef63d8e8dbd507d0)|`dav.tide_age`|[age107.json](tide/age107.json)|
|108|[a0899d17](https://github.com/jianhui12/agent-research/commit/a0899d171c66b20c39b466d69c76a6dbd41760d7)|`dav.tide_final`|[final108.json](tide/final108.json)|
|109|[57e59626](https://github.com/jianhui12/agent-research/commit/57e596262171a97964fb63cb214a41fa8b1d8111)|`dav.tide_pilot --fresh`|[fresh109.json](tide/fresh109.json)|
|109|[57e59626](https://github.com/jianhui12/agent-research/commit/57e596262171a97964fb63cb214a41fa8b1d8111)|`dav.tide_verify --all`|[verify109.json](tide/verify109.json)|
|109|[b9b8f6a5](https://github.com/jianhui12/agent-research/commit/b9b8f6a5caeb1ed42eff081193e18b46f148425b)|`dav.tide_limit`|[limit109.json](tide/limit109.json)|

每轮先在 GitHub 更新代码、测试和中文方案。检查实验室 407-server 原目录的分支、未提交改动、上次与目标提交，再拉取，核对提交及文件树后开始测试。前段直接从 GitHub 拉取。后续服务器直接连接超时，改用本机拉取已发布的 Git 提交，核对 SHA 和树后传递仅含增量的 Git 包。原目录验证包及前置提交，更新远端跟踪引用并快进。服务器没有另建工作树或修改源码。各次输出按版本和提交前缀另存，历史 results/ 保持未跟踪。

## 不需要模型的复算

407-server 的 Python 为 3.12.3。闭环使用 16 个 CPU 进程，模型推理另行进行。设置单线程数值库。以下命令向标准输出写结果，不覆盖原始文件。安装环境必须与已有依赖兼容。禁止开启 Python 的断言优化。

```bash
cd ~/agent/agent-research
set -euo pipefail
git status -sb
git rev-parse HEAD HEAD^{tree}
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" MKL_NUM_THREADS=1 PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
nice -n 10 $py -B -m pytest -q tests/test_tide*.py --tb=short
nice -n 10 $py -B -m pytest -q tests/test_tide*.py tests/test_relay*.py tests/test_renew*.py tests/test_panel*.py tests/test_stream*.py tests/test_audit*.py --tb=short
nice -n 10 $py -B -m dav.tide_verify --all | cmp - docs/tide/verify109.json
nice -n 10 $py -B -m dav.tide_pilot --fresh | cmp - docs/tide/fresh109.json
nice -n 10 $py -B -m dav.tide_limit | cmp - docs/tide/limit109.json
for case in cal100 joint101 age107
do
    mod=$(echo "$case" | tr -d '0-9')
    nice -n 10 $py -B -m "dav.tide_$mod" | cmp - "docs/tide/$case.json"
done
```

[全量入口](../src/dav/tide_verify.py)在四批原始数据上逐行比较状态计数、预算和授权字段，并复算正式区间与模型离线评分。输出应有 full=true、streams=replayed=3480、formal_keys=364、customers=8945664、formal=66158592、total=82903040。每个条目是一条策略流的汇总，复算根据种子重新经历每次交互。对模型只重算冻结答案。复算代码与原程序共享环境，不能代替独立实现。补充样本另有[交叉检查](../tests/test_tide_archive.py)。重复运行数值完全相等的结论限定在本次环境。

## 另行调用模型

仅在已有同一镜像、模型卷和合适空闲设备时使用。服务器上使用 RTX 4090 的 0 号卡，Ollama 0.32.15，模型 qwen3:8b。镜像 ID 为 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`，模型摘要为 `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`。通过已存在的 ollama 卷只读加载，专用容器无网络，任务后退出。未进行参数训练。每批用独立键，三批 512、256、192 次正式调用，合计 960 次，另有预热。解码和排序参数在各入口中冻结。GPU 驱动和推理后端会影响实际判决，不假定再次调用的字节一致。

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
unset CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES
nice -n 10 $py -B -m dav.tide_blind 0
nice -n 10 $py -B -m dav.tide_replay 0
nice -n 10 $py -B -m dav.tide_query 0
```

## 保留的失败及核对记录

- v103 首轮发现负余额阻塞隔离副本，修正为仅准副本试执行。第二次旧检验在数值归零后又收到了在途证据，终止。本次以 a80b9561 从头生成开发数据，详见[联调说明](DAV_tide_run.md)。
- v109 初次全量审计 b7ceafed 因开发种子重用而中断。保留该记录，将测试改为检查精确重用集合、正式流完全独立，并另取 36 条新流复测。服务器两次失败留下的空输出不列入有效归档。
- v109 的[延长故障](DAV_tide_limit.md)是事后反例，单列 24 个新种子。四个故障场景配对复用同一批客户。再次运行得到相同输出，未改变正式比较。
- [图表程序](../figure/plot_tide.py)从归档现场计算[绘图表](../figure/tide.csv)。Windows 使用配置有 Matplotlib、NumPy 和微软雅黑的 Python 执行 `python figure/plot_tide.py`。仓库提供 [SVG](../figure/tide.svg)，本机同时保存 PDF、600 dpi PNG 和版面检查记录。

## 数据摘要核验

```bash
sha256sum -c <<'END'
74a3225ca505bdc491b88f2bf58b24bc246ba18a7b97fc9a08734441fdad9de2  docs/tide/age107.json
18f962b3bad5fa067a5e90aa3695c34a1663582f24388792d8ab25aa76a53c6a  docs/tide/blind100.json
8357c15f70af20d80b6b1f86f1b346f9808bae2e94ca065900a202c0ca33df3d  docs/tide/cal100.json
5a4c35c124b42d8661cd814478370edd625f631cd3bb760888562531290cd72c  docs/tide/dev103.json
14184352bff151be6db45abd9aefaaf5d4d179288f4feab22d077fad0e830bf0  docs/tide/final108.json
40e44992406f6ae3c4a5407594518ed96b20d9674a4671423c57e8aa9e71705b  docs/tide/fresh109.json
277f1615c8a0c0a7ca6ed1dd475c17653ec6f5e58a7ce29766f02c175183b885  docs/tide/joint101.json
2b8a76d315cf5d0680022593bd15cd822f473da36ec71d3d27b76baca96e316e  docs/tide/limit109.json
4a3f79371096e62d1337dc5966c099c38a6e013eb7b1f0921c59db8533d9952f  docs/tide/pilot104.json
bbc39a6f150c8a5d30adcb18934a28f7c58bbfee9a7a21052f446a1333ac3f48  docs/tide/query106.json
661b12ddce543ab493f8cf733f10beadf464ccb0a31b6dc40a1b5bd74e0d140d  docs/tide/replay102.json
1336347576afc663b05d124f7cf9133bf5d46d9ba75c075dbce8bb47bac6e920  docs/tide/trial105.json
61cfb15374be83ecabd1630d1a2634d3570de56ccb6dd14f5ef9736be0ceeddd  docs/tide/verify109.json
END
```
