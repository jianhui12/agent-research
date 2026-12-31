# DAV v0.11.110–123 复算说明

[GitHub 研究分支](https://github.com/jianhui12/agent-research/tree/research/dav-live-v0.11.123) 从 [v109](https://github.com/jianhui12/agent-research/commit/a7196017e9dbc515f7e5badc0e0b227efeab3875) 接续。使用完整仓库与固定依赖。本机 v011110 目录只镜像新增文件，另存图件 PDF、PNG 和版面检查，不复制模型、外部数据库或旧模块。

## 执行顺序与冻结文件

|v0.11|实际执行提交|模块与参数|原始统计或有限判决|
|---|---|---|---|
|110|[36455b0d](https://github.com/jianhui12/agent-research/commit/36455b0de3af502828c53913e44931cea4f0f937)|`dav.crest_orders`|[orders110](crest/orders110.json)|
|111|[1f02ac16](https://github.com/jianhui12/agent-research/commit/1f02ac16ff3800d95d8a4fcfcbaf9d856c6af0d7)|`dav.crest_joint`|[joint111](crest/joint111.json)|
|112|[e4cacdcf](https://github.com/jianhui12/agent-research/commit/e4cacdcf4336b923c561608b7367bed34a5c49ec)|`dav.crest_watch`|[watch112](crest/watch112.json)|
|113|[e241e9b6](https://github.com/jianhui12/agent-research/commit/e241e9b6feacec4e86cf075dff2133f5bf7ab8b3)|`dav.crest_live dev 0`|[dev113](crest/dev113.json)|
|114|[10dd66ca](https://github.com/jianhui12/agent-research/commit/10dd66cab9c0ecbc0a0af41d0ec0114c2f904efb)|`dav.crest_confirm`|[test114](crest/test114.json)|
|115|[f77ad706](https://github.com/jianhui12/agent-research/commit/f77ad706eb5fd17f31ce100f00b3f91448edf720)|`dav.crest_margin`|[margin115](crest/margin115.json)|
|116|[95a0edca](https://github.com/jianhui12/agent-research/commit/95a0edca787200413b1245ea0d622dc6edb3a2d9)|`dav.crest_run`|[pilot116](crest/pilot116.json)|
|117|[559175ab](https://github.com/jianhui12/agent-research/commit/559175ab70ea3c05ad8ab4751e7e4c5ced4ebecd)|`dav.crest_patch`|[patch117](crest/patch117.json)|
|118|[83baefd4](https://github.com/jianhui12/agent-research/commit/83baefd49999baf38f4251ce2b7678660ffa3c63)|`dav.crest_cadence`|[cadence118](crest/cadence118.json)|
|119|[50145197](https://github.com/jianhui12/agent-research/commit/50145197056940a1ee22dfed491a115ff704a9e6)|`dav.crest_trial main`|[main119](crest/main119.json)|
|119|[50145197](https://github.com/jianhui12/agent-research/commit/50145197056940a1ee22dfed491a115ff704a9e6)|`dav.crest_trial stress`|[stress119](crest/stress119.json)|
|119|[50145197](https://github.com/jianhui12/agent-research/commit/50145197056940a1ee22dfed491a115ff704a9e6)|`dav.crest_trial double`|[double119](crest/double119.json)|
|119|[50145197](https://github.com/jianhui12/agent-research/commit/50145197056940a1ee22dfed491a115ff704a9e6)|`dav.crest_trial triple`|[triple119](crest/triple119.json)|
|120|[eda48953](https://github.com/jianhui12/agent-research/commit/eda48953901f38a8438d9d511751a63e1d9cf7c6)|`dav.crest_patch --test`|[patch120](crest/patch120.json)|
|120|[eda48953](https://github.com/jianhui12/agent-research/commit/eda48953901f38a8438d9d511751a63e1d9cf7c6)|`dav.crest_rescore`|[rescore120](crest/rescore120.json)|
|121|[d1d4515e](https://github.com/jianhui12/agent-research/commit/d1d4515eacbe0f3931124ee5d6e103652d303dc4)|`dav.crest_post`|[post121](crest/post121.json)|
|121|[d1d4515e](https://github.com/jianhui12/agent-research/commit/d1d4515eacbe0f3931124ee5d6e103652d303dc4)|`dav.crest_verify`|[verify121](crest/verify121.json)|
|122|[596ca676](https://github.com/jianhui12/agent-research/commit/596ca67673421b6af745a225edca4ee380eacb52)|`dav.crest_span`|[span122](crest/span122.json)|

v123 只归档剩余统计、检查统计间的一致性、制作结果图和论文材料。所有文件先提交 GitHub。实验室 407-server 只在原工作树验证。v110–112 在原目录从 GitHub 直接拉取。v113 直连未能取得更新后，本机从 GitHub 取回目标提交，通过 Git 增量包传输至服务器原仓库，核对摘要、前置提交、分支、HEAD 和树标识后快进。v114 第一次运行被已有 GPU 锁文件的防覆盖选项拦住，改为追加打开锁并在同一提交重测后启动。GPU 进程使用单独的设备锁，独立 CPU 研究阶段可以继续。推理期间不改动已使用的模型模块和工具。已完成作业全部按版本与 SHA 前缀区分，原始结果不覆盖。实际启动参数可按上表复查。

## 无 GPU 的复算

本轮环境为 Linux Python 3.12.3。主客户流批次并发 16 个 CPU 进程，复算并发 28 个。外部库为 [Sierra 固定提交](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)，本次复用已有干净检出，脚本检查 HEAD 和状态。使用原始数据库的程序须在完整仓库根目录运行，不能使用 Python 的优化选项移除断言。以下命令写向标准输出，不覆盖结果。

```bash
cd ~/agent/agent-research
set -euo pipefail
git status -sb
git rev-parse HEAD HEAD^{tree}
git -C results/external_tau_59a200c rev-parse HEAD
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" MKL_NUM_THREADS=1 PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
nice -n 10 $py -B -m pytest -q tests/test_crest*.py --tb=short
nice -n 10 $py -B -m pytest -q tests/test_crest*.py tests/test_tide*.py tests/test_relay*.py tests/test_renew*.py tests/test_panel*.py tests/test_stream*.py tests/test_audit*.py --tb=short
nice -n 10 $py -B -m dav.crest_verify | cmp - docs/crest/verify121.json
nice -n 10 $py -B -m dav.crest_rescore | cmp - docs/crest/rescore120.json
nice -n 10 $py -B -m dav.crest_patch --test | cmp - docs/crest/patch120.json
nice -n 10 $py -B -m dav.crest_span | cmp - docs/crest/span122.json
nice -n 10 $py -B -m dav.crest_post | cmp - docs/crest/post121.json
for item in orders110 joint111 watch112 margin115
do
    mod=$(echo "$item" | tr -d '0-9')
    nice -n 10 $py -B -m "dav.crest_$mod" | cmp - "docs/crest/$item.json"
done
```

[复算程序](DAV_crest_verify.md)按冻结的种子重新产生全部交互和逐流统计，预期 replayed 为 6704，formal 为 7864320，with_prices 为 133693440，total 为 164757504。v116 的老数据没有追加的 bursts 计数，需用上述程序比对共有字段。v119 的价格反事实复用同一批用户。v121 的专项调查使用独立的 64 个新键，未放进论文主比较。模型组独立复审读取有限判决，在原始工具副本上由另一段计分逻辑检查每笔订单的目标和实际整库状态，不重新调用 GPU。

## 真实模型

服务器两次均使用 RTX 4090 的 GPU 0。Ollama 0.32.15，离线镜像 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`，既有 ollama 模型卷只读、临时容器无网络且退出后自动清理。Qwen3 8B 摘要 `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`，Gemma 2 9B 摘要 `ff02c3702f322b9e075e9568332d96c0a7028002f1a5a056e0a6784320a4db0b`。核对两者同时驻留显存。每位用户至多六次推理。每个模型 10 位开发和 168 位正式全部调用六次，共 2,136 次，另有预热。输入来自外部商品目录和本地构造的英文对话，原始用户与语句没有写入 GitHub。模型版本、种子与菜单已冻结，GPU 运行不声明比特一致。既有镜像、可用设备和挂载条件满足时才运行以下模型步骤。

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
unset CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES
nice -n 10 $py -B -m dav.crest_live dev 0
nice -n 10 $py -B -m dav.crest_confirm
```

## 图表和归档

[脚本](../figure/plot_crest.py)按正式统计重建[数据表](../figure/crest.csv)和 [SVG](../figure/crest.svg)。Windows 运行 `python figure/plot_crest.py`，需要 NumPy、Matplotlib 和中文字体，正式图使用微软雅黑。图中硬预算后的额外分析不与主比较合并。

```bash
sha256sum -c <<'END'
6b1cfc341e9879d2802f81fec6f19a9e1242f68bb59a27b3cf616e13e722f7c7  docs/crest/cadence118.json
7e13440ec91944e909a7d95453263498250e9e35726180769594428c888268f5  docs/crest/dev113.json
345b24c28f78aa1ce60d46ac2fd011b5db759ca307d0ad9710aa876f59cb350a  docs/crest/double119.json
003cfebc6aa7c8c8e647dfd5cf7133d62c2aeafceb32209e4b3852b12feaf2cb  docs/crest/joint111.json
1cbaf67d4ecb3d75cffa428ca429ef4bcb7982075b3c807f84737fd2c8af41ef  docs/crest/main119.json
f782daa5d45abcf0ef687f184e9a39d0c4549c435a7a4ffa382bca314861df53  docs/crest/margin115.json
e837e1de9c1c499c596e52b9cfca0a9c3eb2f5aba5319143d4c2e94a3f7bc702  docs/crest/orders110.json
af9eb04cda042348a9fc878d0036587eccc104c2b7262d7c9aa4f2c64a1369ea  docs/crest/patch117.json
f412476dc68d233c71ac124e6e4c86a81e2fd0f2fb9e6b88167a12e2b53ec3dc  docs/crest/patch120.json
e9457ac6e10e19504aa20468e9d2b7a906e2a2a838836b94388d5229410a0e3e  docs/crest/pilot116.json
844ddc977d6b1df5535a47135297b4624f9d114b576bec5878dd16c44da3bd59  docs/crest/post121.json
53b45616c25fc0af7ac6b79223cac0b330e3459ec015dc2a5bf9f0a33fd1032e  docs/crest/rescore120.json
80e3206b814bf56daffb03505b56093953cdaa9a4b5a2d6d1ebf12e0a1422caa  docs/crest/span122.json
0bdb538c0b4d4d4ab65de49e50dcec91eb7216383df8a8ffdd23bffedc99d08d  docs/crest/stress119.json
414bcd2a89684ce82f71e7b1ec47933053b2932008ac5227885b1d3f8b7f337d  docs/crest/test114.json
2f80cd4435ca8bb269c2b3331240c80acbdacc6acafca173973f91a259a59542  docs/crest/triple119.json
dd27b5f91a01c2da4f6464192ea0fbea0595a1149a9e37c3e9eb28b7c3abc8d1  docs/crest/verify121.json
041c193cc3989b742c56c04d355c8b1af5c120879d32652abdbbcdb8cfb4c77a  docs/crest/watch112.json
END
```
