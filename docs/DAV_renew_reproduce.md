# DAV v0.11.81–90　CPU 复算与证据归档

从 [v80 定版](https://github.com/jianhui12/agent-research/commit/e6735db01ac4409e2f08a530d8103b85f878242e) 继续开发。完整代码和依赖沿用 GitHub 仓库 jianhui12/agent-research，分支 research/dav-live-v0.11.81 至 research/dav-live-v0.11.90。每次先在 GitHub 保存代码、测试和中文方案，在 407-server 原目录核对工作树、分支与起始 SHA，拉取 GitHub 分支，确认 FETCH_HEAD 与目标提交一致，再做 CPU 验证。v90 服务器直连 GitHub 超时后，改由本机拉取该分支，核对父提交和文件对象，生成增量包，在服务器验证包摘要和前置提交后快进。未在服务器直接修改源文件，既有 results/ 保留。工作区 v01181 只收录阶段增量，不能单独当成完整仓库。

## 执行清单

| 版本 | 执行提交 | Python 模块 dav.renew_ 后缀 | 输出 |
|---|---|---|---|
| v81 | [c316e521](https://github.com/jianhui12/agent-research/commit/c316e521159f5557154748a48931a2642cdba7cd) | ident | [ident81](renew/ident81.json) |
| v82 | [cf319d1c](https://github.com/jianhui12/agent-research/commit/cf319d1ccdd1f061963af75cb72d452a9811d14f) | bound | [bound82](renew/bound82.json) |
| v83 | [c3328650](https://github.com/jianhui12/agent-research/commit/c332865092997a24a917fe08ad6b6a9eb321beb7) | run | [dev83](renew/dev83.json) |
| v84 | [95754ba4](https://github.com/jianhui12/agent-research/commit/95754ba4e47993bc372b19b8d739467dc17b8070) | pilot | [pilot84](renew/pilot84.json) |
| v85 | [7cf33724](https://github.com/jianhui12/agent-research/commit/7cf337248de96b19438b858180474eb9f5c5c489) | trial | [main85](renew/main85.json) |
| v86 | [417a743d](https://github.com/jianhui12/agent-research/commit/417a743d3f21793784859932a058cef8cf31e054) | handoff | [handoff86](renew/handoff86.json) |
| v87 | [1666e5fb](https://github.com/jianhui12/agent-research/commit/1666e5fb0a0b2cca0bf82246139b2410734ff529) | cost、stats | [cost87](renew/cost87.json)、[区间](renew/stats87.json) |
| v88 | [be3b4f29](https://github.com/jianhui12/agent-research/commit/be3b4f296937a3c96d2cd1a852357aed9ff78449) | same | [same88](renew/same88.json) |
| v89 | [b5e6bf54](https://github.com/jianhui12/agent-research/commit/b5e6bf54d7e58f35f9efa0746d562f9d0e4d5bf0) | verify | [verify89](renew/verify89.json)、[全量](renew/all89.json) |
| v90 | [26f9ba60](https://github.com/jianhui12/agent-research/commit/26f9ba6077b66c2c088f34a859ba7c6b5549d015) | watch | [watch90](renew/watch90.json) |
| v90 独立校验 | [05996f34](https://github.com/jianhui12/agent-research/commit/05996f347337f90f48279cd5bb6e975ed5fe4bc8) | null | [四组序列](renew/null90.json) |

v86 在 832e613f 首次运行测试时，有一项断言误以为分支复核命中错误后不能恢复任何额度。已知正确数也可能释放少量空间。修正为核对可写空间和目标是否达到，在 417a743d 执行正式实验。v87 使用当次新生成的 cost 文件计算 stats，和归档路径的内容相同。v88 的摘要为大整数，读取用 Python json，避免转为双精度后重新写回。

## 环境与命令

服务器 Python 3.12.3，现有虚拟环境和 pytest。模拟、推断与复核仅依赖 Python 标准库及仓库内模块。批量运行使用 8 个 CPU 工作者。所有命令从仓库根目录运行。复算建议使用新前缀并保留旧档，不向 docs 下的基准文件重定向。下面以最终版本的归档复算为例。

```bash
set -eu
set -o pipefail
set -o noclobber
git status -sb
git branch --show-current
git rev-parse HEAD
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
py=.venv/bin/python
nice -n 10 "$py" -B -m pytest -q tests/test_renew*.py
nice -n 10 "$py" -B -m pytest -q tests/test_renew*.py tests/test_panel*.py tests/test_stream*.py tests/test_audit*.py
nice -n 10 "$py" -B -m dav.renew_ident
nice -n 10 "$py" -B -m dav.renew_bound
nice -n 10 "$py" -B -m dav.renew_null | cmp - docs/renew/null90.json
nice -n 10 "$py" -B -m dav.renew_verify
nice -n 10 "$py" -B -m dav.renew_verify --all
nice -n 10 "$py" -B -m dav.renew_stats docs/renew/main85.json docs/renew/handoff86.json docs/renew/cost87.json | cmp - docs/renew/stats87.json
nice -n 10 "$py" -B -m dav.renew_watch | cmp - docs/renew/watch90.json
```

若需从头生成六份基础试验，依次运行模块 dav.renew_run、dav.renew_pilot、dav.renew_trial、dav.renew_handoff、dav.renew_cost、dav.renew_same，每个命令和上面的 watch 相同，只替换模块名及对应的归档文件。各版实际执行文件遵循 results/dav_renew<版本>_<执行提交前八位>.<输出类别>.json。共用额外依赖目录只为延续旧测试环境。

## 复算口径

- 每个场景、每种策略的汇总在 rows。逐流字段顺序在 fields，对应 paired 的每一行，种子各自按 seeds 排列。成功率为 success / n，写后错率为 wrong / writes。按全部到访的错误负担为 10000 × wrong / n。分母不互换。
- warm 为达到 11,655 次写入，over 为达到后曾出现累计误写比例超过 10%。miss 为实际错误曾高于内部界，violate 为曾突破允许的累计曲线。未达门槛不算通过比例检验。old 为历史复核数，probes 为未执行的付费候选探测，二者均计入 used。depleted 仅用于新批次账本，resume 需在历史复核释放后实际重新写入。premature 为修复前发生接管后写入的流。
- v89 核对开发和正式的六份归档、每个已存逐流字段合计及流键唯一性，复算 stats87。默认逐组重跑首尾两条流，--all 重跑全部已存逐流记录。不在 paired 保存的额外汇总字段没有受到逐项回放核对。v90 的新场景单独由 watch 入口运行与比对。回放不计入研究规模。
- 统计区间采用场景内整条客户流配对重抽 10,000 次，固定种子 20261231。每次重新选取各策略各场景表现最差的四分之一。95% 区间属于单项描述，不能解释为共同覆盖或线上风险保证。

[绘图脚本](../figure/plot_renew.py)读取 main85、same88、cost87、stats87。在本机用已配置的 nature-figure Python 运行，依赖 matplotlib、numpy 和中文字体。输出 [SVG](../figure/renew.svg)、[源数据](../figure/renew.csv)、PDF 与 600 dpi PNG。图中文字、对齐和碰撞检查通过。只有静态预检提示未另存投稿 TIFF。

## 归档摘要

下面是 13 份 JSON 的 SHA-256。文件采用 UTF-8、LF、末尾一个换行。执行 sha256sum -c 时应从仓库根目录读取此清单。

```text
9450371f1865f7946e3e147e3c6c6c952249f48dab476b047a4cc753f9404cd2  docs/renew/all89.json
1d8f1b0a23a94dd79c7ff489d0eda0d95ca9cf9ff81e974f49672aacce0ef4b5  docs/renew/bound82.json
b0e2763f407c62ed3fee386099caeade81022a0beb462a50fa6941bab25dfe01  docs/renew/cost87.json
2061590db95b4ec5c5df966b4bbf3ba5ce67e4affa4dce4590de31c1f81112b0  docs/renew/dev83.json
b3985de07032e4d1c755aa2e5a2d0e8e345d793af01a0a365dd4ebfbefe6a347  docs/renew/handoff86.json
0b8aef9275059083e26cefa1f69204ab4e72c8d76a7c77831b76c175dbda6720  docs/renew/ident81.json
f5bd92aff933e20b7a6a52cf6830456c3b12eb70e6d53040c3d4aa806d2e2908  docs/renew/main85.json
fbfe6621ada204e2045cac135082cd628f761e09944c63b478a0bedc6010f7a5  docs/renew/null90.json
6f19951b1119cf322dc36485980123b90136da349c7a1c5c6b0eb5dcd463d0c0  docs/renew/pilot84.json
29d6b03ab365edd824dabbedd833db37b194ff29dbe5a8d75a28f9cafe36b1a0  docs/renew/same88.json
76839e0d348f50d01a261fd0515889804485dbf55a76aeda51383285f05d4542  docs/renew/stats87.json
51089bb93cb1ab9194fed361f7395363b92155bcd8ff65a8f22efe4b37a98c87  docs/renew/verify89.json
e72ff3cfb579e8cd6912dc606a739c7be4b5711c25c09dc7eeafdba00b32f7b3  docs/renew/watch90.json
```
