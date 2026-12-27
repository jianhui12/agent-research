# 复现实验的方法

## 环境

固定 [Sierra 仓库](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) 到 59a200c6d575d595120f1cb70fea53cef0632f6b，独立放到结果目录下 external_tau_59a200c。保持检出目录洁净。使用 Python 3.12、NumPy、pytest、Docker、可用的 NVIDIA GPU 以及含 Ollama 的本地镜像，设置 PYTHONPATH=src。模型缓存只读。原卷含 models 子目录，额外目录下是 manifests 和 blobs。新模型来自官方注册表，固定下列标识。代码核对模型清单，新下载另按清单核验每层 SHA-256。工作区不发布模型、原始任务或客户话语。

|模型|标签|清单 SHA-256|
|---|---|---|
|Qwen3|8b|500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41|
|Gemma 2|9b|ff02c3702f322b9e075e9568332d96c0a7028002f1a5a056e0a6784320a4db0b|
|Phi-4-mini|3.8b|78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753|
|Mistral|7b|6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf|

## 顺序

每次试验在新目录保存 manifest、summary、逐题结果和相邻日志。先单测、再用独立任务冒烟，通过后才按同一把锁串行 nohup 启动作业。第一组的模型表对应 ddae31f614b56d8a308c77abdeab265d81e392ae，第二组对应 df2c82b1beaf902529089d599b884c2a2ab6ac9d。跨版本复查须用记录表对应提交，不能用最新实现的计时替换原始计时。

```bash
# 示意使用全新输出名。冻结确认只接受原始开发表，不要在已经使用的确认集重复选模。
export PYTHONPATH=src
python -B -m pytest -q tests/test_tau*.py
base=(--root results/external_tau_59a200c --image "$IMAGE" --gpu "$GPU" --volume "$VOL")
python -m dav.tau_bank "${base[@]}" --part dry --out results/new_dry
python -m dav.tau_bank "${base[@]}" --part smoke --out results/new_smoke1
python -m dav.tau_bank "${base[@]}" --part dev --out results/new_dev1
python -m dav.tau_transfer "${base[@]}" --extra "$EXTRA" --previous results/new_smoke1 --part smoke --out results/new_smoke2
python -m dav.tau_transfer "${base[@]}" --extra "$EXTRA" --previous results/new_dev1 --part dev --out results/new_dev2
python -m dav.tau_replay --bank results/new_dev2 --out results/new_pair --level 3 --arms qwen v164 v169
python -m dav.tau_audit results/new_dev2
```

在线确认配置在 docs/tau_h1.json 和 docs/tau_h2.json，在线程序 dav.tau_online 运行时核对开发表的完整 SHA-256（含实测时延）。第一批在线代码 dcd58a2511ad86f63da7873134a2f8d968d447f0，第二批 1cdc536b0acacead635bf93b823f5d488a460a18。新生成的模型表具有不同的耗时记录，需要以新研究协议和新用户预先冻结配置。每题清空工具状态并重建所有写入，评分仅在各臂返回后进行。固定随机顺序可减少系统顺序效应，但无法消除模型内部前缀缓存。每次复核实际成本包含跨进程请求，保留晚到调用的实际耗时。
