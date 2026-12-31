# v0.11.73–80　复算与核对

[结论](DAV_panel_results.md) · [实验设计](DAV_panel_protocol.md) · [v79 新样本](DAV_panel_recheck.md) · [结果核对](DAV_panel_verify.md)

从 research/dav-live-v0.11.72 的 caaccd21238475883f97bc065c48064a6aaf1399 接续。每次先创建 GitHub 研究分支、提交代码与测试及中文说明，再在 407-server 的 ~/agent/agent-research 原仓库核对工作树、分支及 SHA 后运行。直连 GitHub 两次拉取超时，改用从 GitHub 取回的 Git 增量包中转。同步前核对来源、父提交、增量包摘要、目标引用及 HEAD。没有在服务器另建开发工作树或编辑代码。服务器仅用 CPU，Python 3.12.3，低优先级，开发 6、正式实验及重放 8 个进程。未调用模型、真实订单或服务器 GPU。

## 原始执行版本

| v0.11 | 执行提交 | 模块与参数 | 归档 |
|---|---|---|---|
| 73 | [7c9b1b93](https://github.com/jianhui12/agent-research/commit/7c9b1b9388c4c58b830e0392a2705427cd382092) | `dav.panel_ident` | [ident73.json](panel/ident73.json) |
| 74 | [a809f534](https://github.com/jianhui12/agent-research/commit/a809f534c63664b246d299eeec7da9c037a62908) | `dav.panel_risk` | [risk74.json](panel/risk74.json) |
| 75 | [57647d67](https://github.com/jianhui12/agent-research/commit/57647d67cbeb107f090694be08d92f3c2c5c1f0f) | `dav.panel_run` | [dev75.json](panel/dev75.json) |
| 76 | [3f8f0fc5](https://github.com/jianhui12/agent-research/commit/3f8f0fc519b8171ee1860eb7b7c34b703680bcbf) | `dav.panel_pilot` | [pilot76.json](panel/pilot76.json) |
| 77 | [95e56afa](https://github.com/jianhui12/agent-research/commit/95e56afa5813e6c8bab8e0e39208dcfd2afe84da) | `dav.panel_trial main` | [main77.json](panel/main77.json) |
| 77 | [95e56afa](https://github.com/jianhui12/agent-research/commit/95e56afa5813e6c8bab8e0e39208dcfd2afe84da) | `dav.panel_trial transfer` | [transfer77.json](panel/transfer77.json) |
| 77 | [95e56afa](https://github.com/jianhui12/agent-research/commit/95e56afa5813e6c8bab8e0e39208dcfd2afe84da) | `dav.panel_trial quota` | [quota77.json](panel/quota77.json) |
| 78 | [fb7dbed6](https://github.com/jianhui12/agent-research/commit/fb7dbed6f88ecee9e13cc3576be83ea3c8a60d91) | `dav.panel_fresh` | [fresh78.json](panel/fresh78.json) |
| 78 | [fb7dbed6](https://github.com/jianhui12/agent-research/commit/fb7dbed6f88ecee9e13cc3576be83ea3c8a60d91) | `dav.panel_analysis docs/panel/main77.json docs/panel/transfer77.json docs/panel/fresh78.json` | [ci78.json](panel/ci78.json) |
| 79 | [5707cc16](https://github.com/jianhui12/agent-research/commit/5707cc162d4fb1e4292856e4ca83f2dceeb28a69) | `dav.panel_recheck` | [recheck79.json](panel/recheck79.json) |
| 80 | [7051abdb](https://github.com/jianhui12/agent-research/commit/7051abdb965e18d5ca534694c2c43b67ffb8272d) | `dav.panel_verify` | [verify80.json](panel/verify80.json) |

在对应执行版本的仓库根目录，使用已有 Python 环境和 pytest。主环境需要历史文件 src/dav/audit_world.py。先运行测试，再用表中模块与参数替换示例。原始结果用不同 SHA 命名，下面的示例仅输出标准输出，不覆盖历史文件。

```bash
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 10 .venv/bin/python -B -m pytest -q tests/test_panel*.py
nice -n 10 .venv/bin/python -B -m dav.panel_trial main
```

原始 v78 计算区间时最后一个参数为刚生成的 results/dav_panel78_fb7dbed6.fresh.json。表中归档路径适用于已收录该结果的 v79 及以后提交。v75 初次提交 d7d09276 调高分层误报上限后，一项下界测试的例子不再满足非零条件。测试先行阻止了实验启动，调整测试表后才运行。v74 代数算例与 v75 起实际区间参数有别，见方案。

## 独立性与分母

主环境按客户键、通道、动作次数生成潜在响应。第二环境另行实现用户、授权与订单逻辑。抽签另用客户键的独立伪随机通道。策略只能看到动作回报和已送达的回溯。评分器在终止后读取真值。所有种子在代码中固定。相同客户键用于比较各策略，策略不同可以改变后续交互。开发组 173010–173013 与 176050–176053，主确认从 277100 起、迁移从 278100 起、名额从 279100 起、额外信任试验从 280100 起、复验从 281100 起。场景间隔与受损参考复用规则见原始协议。种子区间和脚本在运行前随 Git 提交，未作外部预注册。

| 键组 | 去重客户数 | 策略轨迹数 |
|---|---:|---:|
| v77 主确认 | 1,474,560 | 13,271,040 |
| v77 迁移和参考损坏 | 884,736 | 8,257,536 |
| v77 名额试验 | 589,824 | 4,718,592 |
| v78 独立信任比较 | 983,040 | 2,949,120 |
| v79 复验 | 2,064,384 | 10,321,920 |
| 合计 | 5,996,544 | 39,518,208 |

归档中的 rows 是场景与策略的总和。paired 对应各条流，固定顺序为成功、误写、写入、抽查。hot 统计达到 11,655 笔写入的流数，tail 统计达到后曾超 10% 的流数，fail 统计曾超过该账本可观测上界的流数。debt 表示发生过透支，crossed 表示三组历史区间有一组曾未覆盖。raw 无风险账，late 延迟追扣，二者不具备安全保证；两类参考破坏也不在保证内。pending 为最后一名客户结束时尚未回传数，bound、upper 和 lower 在排空后取值。它们是每条流端点之和，不能当作对全体同时成立的总体区间。pause 表示余额不足，probed 表示只探测不写。末尾因退出或步数不足的其他失败单列在原始指标中。

定版新增 105 项测试，连同前两阶段共 264 项通过。v80 逐流检查 1,868 条策略流，含开发共 41,361,408 条交易轨迹。重新运行首尾 402 条策略流、7,606,272 次交易，四项计数完全一致。另重算成对区间文件。没有对其余每次交易逐条回放。

```bash
nice -n 10 .venv/bin/python -B -m pytest -q tests/test_panel*.py tests/test_audit*.py tests/test_stream*.py
nice -n 10 .venv/bin/python -B -m dav.panel_verify
```

图由 figure/plot_panel.py 从冻结的 JSON 生成。Python、NumPy、Matplotlib 和可用中文字体即可。图中 95% 区间表示成对整流重抽的不确定性，与误写风险证明中的 95% 不同。定稿 SVG 与 CSV 入库，本机另存 PDF、PNG，图件通过布局、字号和碰撞检查。绘图脚本预检提示未提供投稿用 TIFF，本次研究记录未要求该格式。

## 原始 JSON 的 SHA-256

```
5f4bd5cd5de2adac1e04573a5eb2840a20cd2a4d9e4e760d5cb756ed50238261  docs/panel/ident73.json
e021c8d2a9507c096a63e4fa9daa432b92e3e0ca287ef4b9462d3541b9867b10  docs/panel/risk74.json
cdf1b3307136e93fbe2a9c1aa73c9bc84c3fbde02e94e64556b4a32cd560f8c7  docs/panel/dev75.json
5c4b1f53baeccc17fa98aae885ef8a5628c3a0463fb5036c427839cb76082d30  docs/panel/pilot76.json
ee18774b2b9d91e15f0aba767594698d412844fb509ab9e018bfb89360963e6a  docs/panel/main77.json
de16f3bc947a5b5879e15a8444bca290ba270ae1b1b76343a411c89b1dfc5207  docs/panel/transfer77.json
ae09cc3d654c0b377b1217970384b6371c70316392c10f846b0b1b925a512c8e  docs/panel/quota77.json
b39741251c4041dc9f369e95a35adf166132b00f9fd2025bc1561296867c947f  docs/panel/fresh78.json
f1a9ed62500a4242d1ac79e3695d2657f66e36a455f0c2bea3f85d89864a49db  docs/panel/ci78.json
d5c6012a198f060c97d7e87d7b766b6d03beebe6c895fbf46128537bc2f92227  docs/panel/recheck79.json
0e8ee24794bab298717bce3f9d336c5ded92603af293fe4a6be4c4a5371fdc9a  docs/panel/verify80.json
```
