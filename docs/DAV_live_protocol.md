# v0.11.0 运行约定

首先用隔离环境运行 pytest。原生环境会把完整任务对象放到 info 内，代理端只消费 observation、wiki 与工具签名；不传递 info、目标数据库或评分。官方用户类保留 system prompt 和 reset/step 的多轮消息，只替换本地生成接口。计算工具只执行限长的普通四则运算。模拟器和策略不共享隐式状态。确认不足统计由独立关键词代理定义，不能作为合规金标准。

python -m dav.live_run --root 原始目录 --pool 模型目录 --phase smoke --n 1 --arms plain count regen v0 --cache 开发缓存 --out 新目录。替换为 dev 递进开发；hold 指定 --freeze、移除 --cache。动作时限覆盖每次状态重置和工具、用户、模型、规划、评分，超时仍记录真实耗时。plain 不复核，regen 用相同提议与审核但采用提议，count 加入原有数量门，v0 使用审核决定。每臂独立重置，只在开发保存按完整请求摘要索引的输出，复用时重新计入原实测时间。首次容器注册异常在预热前发现，已增加空清单保护和启动接口测试。
