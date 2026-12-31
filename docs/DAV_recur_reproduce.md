# v0.11.124 起复算说明

[研究结果](DAV_recur_results.md) · [中文论文大纲](DAV_recur_outline.md) · [GitHub 研究分支](https://github.com/jianhui12/agent-research/tree/research/dav-live-v0.11.140)

以研究仓库完整历史和原有依赖为准。本机 v011124 仅镜像阶段新增代码、检查与归档，另外保留排版文件。服务器仅在 407-server 原工作目录验证。GitHub 先更新，v124 至 v128 直接在服务器拉取，v129 起由本机从 GitHub 取回并校验增量包后送入原仓库，校验摘要、父提交和目标分支再运行。服务器不直接编辑源文件。历史输出不覆盖。

## 冻结时间线

[v123](https://github.com/jianhui12/agent-research/commit/4dff0ade0609932420410816e45c47dea8e6a03f) 之后的[首个方案](https://github.com/jianhui12/agent-research/blob/f4400971e14f47e2499175670b205c73162d6862/docs/DAV_recur_plan.md)在模型运行前固定。首次断言把“半入耳式”中的子串判成“入耳式”，[修正记录](DAV_recur_manifest.md)只改测试。随后冻结清单、开发试跑、正式确认。v126 在进程内导入交互、生成器与原有模型依赖，v127 起在其运行期间只增加其他研究模块及材料。已核对 v126 的三个核心文件到审计时没有任何改动。原始正式输出在整个双模型结束后一次写出。v129 结构化数据与 v126 交互分离。v131、134 不能当作 v124 主结果。v133 提交[次比较](https://github.com/jianhui12/agent-research/commit/8c6bce53b0d795cdcb5af86ffa8d42d03e80a2e3)并复算 v129、132。v137 验证 CPU 后，v138 只追加定性案例与测试，另对完成的正式日志重建数据库和次比较。v139 在结果揭盲后改变未改项的评分语义做敏感性检查，保留原始目标。下表模块参数是按定版仓库归档路径复算的等价写法。

|v0.11|实验代码提交|模块与参数|归档|
|---|---|---|---|
|124|[9d576955](https://github.com/jianhui12/agent-research/commit/9d576955586fcf7c21327163a6613899167e08de)|`dav.recur_cases`|[manifest124](recur/manifest124.json)|
|125|[6578c55b](https://github.com/jianhui12/agent-research/commit/6578c55b89e4d350c23bb232dff9262864575d62)|`dav.recur_live dev 0`|[dev125](recur/dev125.json)|
|126|[831e026e](https://github.com/jianhui12/agent-research/commit/831e026ed5024a2c5160eda6652e2413c37dea17)|`dav.recur_confirm 0`|[test126](recur/test126.json)|
|127|[f14bc9ac](https://github.com/jianhui12/agent-research/commit/f14bc9ac339af3f786ac75ee267102c3234daa00)|`dav.recur_exact`|[exact127](recur/exact127.json)|
|127|[f14bc9ac](https://github.com/jianhui12/agent-research/commit/f14bc9ac339af3f786ac75ee267102c3234daa00)|`dav.recur_common`|[common127](recur/common127.json)|
|128|[be0df2d4](https://github.com/jianhui12/agent-research/commit/be0df2d46ea2fb3b470bd2242ba9230db4b9ee89)|`dav.recur_blind`|[blind128](recur/blind128.json)|
|129|[0b2e44f0](https://github.com/jianhui12/agent-research/commit/0b2e44f0088d9e11e878989bc388f708ca1b0e4e)|`dav.recur_sim`|[sim129](recur/sim129.json)|
|130|[2d72407d](https://github.com/jianhui12/agent-research/commit/2d72407dfa3363441d278b0e15d2a275b2afeb60)|`dav.recur_cover`|[cover130](recur/cover130.json)|
|131|[63f5f136](https://github.com/jianhui12/agent-research/commit/63f5f13654f264b98bb9f44afa1f3f2aab074daa)|`dav.recur_flex`|[flex131](recur/flex131.json)|
|131|[63f5f136](https://github.com/jianhui12/agent-research/commit/63f5f13654f264b98bb9f44afa1f3f2aab074daa)|`dav.recur_audit docs/recur/dev125.json`|[auditdev131](recur/auditdev131.json)|
|132|[776131e7](https://github.com/jianhui12/agent-research/commit/776131e7736af417d5437bf23b0983c7f6e82926)|`dav.recur_fresh`|[fresh132](recur/fresh132.json)|
|134|[58f6c55b](https://github.com/jianhui12/agent-research/commit/58f6c55bec6384137b29d024ff6b3382b7b3fba3)|`dav.recur_frontier`|[frontier134](recur/frontier134.json)|
|135|[9314daa7](https://github.com/jianhui12/agent-research/commit/9314daa7c33d7635b1ff4b91e4df1620b48bde72)|`dav.recur_transfer`|[transfer135](recur/transfer135.json)|
|136|[ae44ace2](https://github.com/jianhui12/agent-research/commit/ae44ace28ce2718c984453e31f49a1df92f16737)|`dav.recur_risk`|[risk136](recur/risk136.json)|
|137|[a6efc434](https://github.com/jianhui12/agent-research/commit/a6efc434d71c11dad89e2611d938d0fd765a78b9)|`dav.recur_cross`|[cross137](recur/cross137.json)|
|138|[78044d7c](https://github.com/jianhui12/agent-research/commit/78044d7cc9e5f10e44897146d2b010ec9798c9cb)|`dav.recur_audit docs/recur/test126.json`|[audit138](recur/audit138.json)|
|138|[78044d7c](https://github.com/jianhui12/agent-research/commit/78044d7cc9e5f10e44897146d2b010ec9798c9cb)|`dav.recur_replay docs/recur/test126.json`|[replay138](recur/replay138.json)|
|138|[78044d7c](https://github.com/jianhui12/agent-research/commit/78044d7cc9e5f10e44897146d2b010ec9798c9cb)|`dav.recur_traces docs/recur/test126.json`|[traces138](recur/traces138.json)|
|139|[ba813c9e](https://github.com/jianhui12/agent-research/commit/ba813c9e807e1adbb0fd2ca724e8ea86f96f232a)|`dav.recur_semantics`|[semantics139](recur/semantics139.json)|

## 复算现有证据

不需要启用 GPU。使用 Linux 下原仓库虚拟环境，所有命令从仓库根目录执行。保留 Python 断言，勿用优化模式。跨版本测试还需要此前的外部依赖。CPU 密集作业使用 10 至 12 个低优先级进程，输出直接比较不落多余副本。大规模模拟只记录约定的逐流配对行、汇总及必要的全流摘要，种子和代码可重建原始轨迹。身份划分是内部冻结，未进行用户外招或第三方预注册。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
$py -B -m pytest -q tests/test_recur*.py tests/test_crest*.py tests/test_tide*.py tests/test_relay*.py tests/test_renew*.py tests/test_panel*.py tests/test_stream*.py tests/test_audit*.py --tb=short
nice -n 10 $py -B -m dav.recur_cases | cmp - docs/recur/manifest124.json
nice -n 10 $py -B -m dav.recur_exact | cmp - docs/recur/exact127.json
nice -n 10 $py -B -m dav.recur_common | cmp - docs/recur/common127.json
nice -n 10 $py -B -m dav.recur_blind | cmp - docs/recur/blind128.json
nice -n 10 $py -B -m dav.recur_sim | cmp - docs/recur/sim129.json
nice -n 10 $py -B -m dav.recur_cover | cmp - docs/recur/cover130.json
nice -n 10 $py -B -m dav.recur_flex | cmp - docs/recur/flex131.json
nice -n 10 $py -B -m dav.recur_audit docs/recur/dev125.json | cmp - docs/recur/auditdev131.json
nice -n 10 $py -B -m dav.recur_fresh | cmp - docs/recur/fresh132.json
nice -n 10 $py -B -m dav.recur_frontier | cmp - docs/recur/frontier134.json
nice -n 10 $py -B -m dav.recur_transfer | cmp - docs/recur/transfer135.json
nice -n 10 $py -B -m dav.recur_risk | cmp - docs/recur/risk136.json
nice -n 10 $py -B -m dav.recur_cross | cmp - docs/recur/cross137.json
nice -n 10 $py -B -m dav.recur_audit docs/recur/test126.json | cmp - docs/recur/audit138.json
nice -n 10 $py -B -m dav.recur_replay docs/recur/test126.json | cmp - docs/recur/replay138.json
nice -n 10 $py -B -m dav.recur_traces docs/recur/test126.json | cmp - docs/recur/traces138.json
nice -n 10 $py -B -m dav.recur_semantics | cmp - docs/recur/semantics139.json
```

## 模型和工具

原固定工具副本为 [Sierra τ-bench 59a200c6](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)，位于 results/external_tau_59a200c，要求工作树干净。执行原始零售改款函数，输入订单、用户和商品均在内存构造，不涉及真实账户和支付。模型选择日志与生成器可以重建每步提示及工具提案。日志没有保存原始聊天文本，独立程序的可见性检查仅覆盖当前代码重建的输入。

原实验使用 GPU 0，留出实验室另一张卡。Ollama 0.32.15，镜像 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`。Qwen3 8B 为 `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`，Gemma 2 9B 为 `ff02c3702f322b9e075e9568332d96c0a7028002f1a5a056e0a6784320a4db0b`。沿用 tau_worker 的只读模型卷、无网络容器、固定采样配置与调用种子，实际推理无法承诺跨设备逐比特一致。只有需要新推理、设备空闲且本地模型依赖满足时才单独运行。运行前使用全新输出文件，不能覆盖既有日志。

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
unset CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES
nice -n 10 $py -B -m dav.recur_live dev 0
nice -n 10 $py -B -m dav.recur_confirm 0
```

## 制图与论文大纲

[科研作图脚本](../figure/plot_recur.py)读取相邻归档，生成 [CSV](../figure/recur.csv) 和 [SVG](../figure/recur.svg) 及本机 PDF、PNG。使用 Windows、Matplotlib、NumPy 和微软雅黑，安装本机版面检查器时同时记录坐标轴对齐检查。[中文排版脚本](../figure/recur_outline.py)使用 ReportLab 与本机字体。

```powershell
python figure/plot_recur.py
python figure/recur_outline.py output/pdf/DAV_v011124_outline_zh.pdf
```

## 归档摘要

```bash
sha256sum -c <<'END'
8dabb2fb2935e50051cfa9c361cf3ad9f487490d9f43089910ff22e1fb1db769  docs/recur/audit138.json
35c4bb8b9bd9aa6431b2e771488d94a1389984aafec3cec3824a7c5321e35e19  docs/recur/auditdev131.json
31de5b1b891437d41814fbc80a0be1b50d763088f076f8625579a51ca14c71ac  docs/recur/blind128.json
d1f8d99dbcaf664d352aa98c1e19eb9db34cb0a78056fd47c1bd82b9cbf09230  docs/recur/common127.json
b208969c6c102f441fe6d8a72a5c816876424f1ea43033932faa437d4fd70368  docs/recur/cover130.json
f9ba52e8953889155ce9e38103c79b981f0c63ae24a37865112a9ceed7f4aaf4  docs/recur/cross137.json
68a876fa18be323b1100ac15e1e9f0e86e0bf2f748759efa397ce98978de4235  docs/recur/dev125.json
df05a4c8856be5cbc1f5056a4a4c366af69933c77dc27f9f37cdf0dbe9aeb5b8  docs/recur/exact127.json
39d0b485af4c51c360281864d672acc7efcefd1f8527741c38245e2e257b554f  docs/recur/flex131.json
97ea4bff1509155bf9ef1f7d6385307680803441cbcafd0e7498140c0cd428c6  docs/recur/fresh132.json
3e8131b6d383f38c37ece7853417684f1c8f5c41272559c9c2eefdd136a8a523  docs/recur/frontier134.json
1e4e2b5ed0777d5327dfab855561f6f3dbf06f39da8cffb35dec09d2767cc62d  docs/recur/manifest124.json
02ee644c0a42142ce255551f61f65256192594762b519abd5d94d5d32c85b986  docs/recur/replay138.json
85a06fc535a320c528ff4e8be6608747296cffa720656245b0df4d0d3ed263a2  docs/recur/risk136.json
a923c5f05e7821c6913988f052777a8c2f018ef420feed95e4e1a383b6356db7  docs/recur/semantics139.json
deb9102e056472f32760072ea13618c09a14701a2d17468e33f1b21700d16c99  docs/recur/sim129.json
572789036acd2c903835e338cd5931e89ff190bae8a014f18be8fd1261f7dfa6  docs/recur/test126.json
9d2c0f8295bfba381578ee0734cfdb80638afbe4a2b68b5bb4a9e5f21fd09754  docs/recur/traces138.json
d123c53a94287aa757249dc52bebeda355aff6962cf1eee488e41f1b57191b81  docs/recur/transfer135.json
END
```
