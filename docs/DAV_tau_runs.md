# 实验记录与复核

共 28 个有完整清单的作业，20 个开发回放为 CPU，8 个单卡作业包含采集、冒烟及确认，累计单卡墙钟 0.5408 小时，按启动预热到回收进程的总时长计，预算 12 GPU 小时。所有校准、开发和确认使用种子 15219。同一时刻至多一个实验，均在原目录加锁、独立输出。

|名称|PID|版本|完成|单卡秒|
|---|---|---|---|---|
|152smoke|4124308|[ddae31f6](https://github.com/jianhui12/agent-research/commit/ddae31f614b56d8a308c77abdeab265d81e392ae)|2/2|122.1983|
|152dev|4126183|[ddae31f6](https://github.com/jianhui12/agent-research/commit/ddae31f614b56d8a308c77abdeab265d81e392ae)|76/76|468.501|
|r152|4154369|[426c0011](https://github.com/jianhui12/agent-research/commit/426c00110e6915ca528768f74cff5d66d5c1123a)|13/13|CPU|
|r153|4154758|[20b73c53](https://github.com/jianhui12/agent-research/commit/20b73c536d833d4f4d2a0cd5511984f879acbe0b)|13/13|CPU|
|r154|4155011|[704bf99e](https://github.com/jianhui12/agent-research/commit/704bf99e02bd66b2e965d15df80d30a833e89092)|13/13|CPU|
|r155|4155270|[a79372fb](https://github.com/jianhui12/agent-research/commit/a79372fb16319394ec2d081426680db2ed25d85f)|25/25|CPU|
|r156b|4155909|[25570db0](https://github.com/jianhui12/agent-research/commit/25570db015148f7d786b1b85957487a7d943b901)|25/25|CPU|
|r157|4156247|[447e894c](https://github.com/jianhui12/agent-research/commit/447e894c62bf0162272a1f7605738e5177a54a5f)|25/25|CPU|
|r158|4156494|[b4c3e3af](https://github.com/jianhui12/agent-research/commit/b4c3e3af89c2be6032d2f3a3a6604b3d0e96fdb0)|43/43|CPU|
|r159|4156962|[ddf50e51](https://github.com/jianhui12/agent-research/commit/ddf50e511ac051ebb5f5d55b75e1d5096c3624f2)|43/43|CPU|
|r160|4157209|[56bb9fc2](https://github.com/jianhui12/agent-research/commit/56bb9fc200e3a2dd57b2440311ccc3c545677dfb)|43/43|CPU|
|r161|4157472|[c79267a2](https://github.com/jianhui12/agent-research/commit/c79267a2e4aafa0fd377ef983a18cfb76a12023d)|43/43|CPU|
|161check|4157814|[dcd58a25](https://github.com/jianhui12/agent-research/commit/dcd58a2511ad86f63da7873134a2f8d968d447f0)|2/2|119.8434|
|161h1|4160585|[dcd58a25](https://github.com/jianhui12/agent-research/commit/dcd58a2511ad86f63da7873134a2f8d968d447f0)|32/32|335.1712|
|162smoke|4177706|[df2c82b1](https://github.com/jianhui12/agent-research/commit/df2c82b1beaf902529089d599b884c2a2ab6ac9d)|2/2|66.2586|
|162dev|4179641|[df2c82b1](https://github.com/jianhui12/agent-research/commit/df2c82b1beaf902529089d599b884c2a2ab6ac9d)|76/76|347.8001|
|r162|14309|[df2c82b1](https://github.com/jianhui12/agent-research/commit/df2c82b1beaf902529089d599b884c2a2ab6ac9d)|13/13|CPU|
|r163|14812|[073426fe](https://github.com/jianhui12/agent-research/commit/073426fed9294c29721f7577dcfd9958d6cfc694)|13/13|CPU|
|r164|15144|[7e6e5766](https://github.com/jianhui12/agent-research/commit/7e6e57664ab4bb042f8cdde7179d72a529b45e9e)|13/13|CPU|
|r165|15466|[c6c6970b](https://github.com/jianhui12/agent-research/commit/c6c6970b6bd85be0f1e2c4b7a3c7c7961f0d5b5b)|25/25|CPU|
|r166|15873|[a8e6084c](https://github.com/jianhui12/agent-research/commit/a8e6084ccdd279b5cc95340b8862ed79a4339088)|25/25|CPU|
|r167|16205|[d9804b9d](https://github.com/jianhui12/agent-research/commit/d9804b9d14d5ce1325f88858481f173018585adf)|25/25|CPU|
|r168|16611|[f7dee419](https://github.com/jianhui12/agent-research/commit/f7dee419c0d124a9eb5dca1887395f7c8b0624a0)|43/43|CPU|
|r169|17310|[c8188515](https://github.com/jianhui12/agent-research/commit/c8188515d7e5d1ad245d558f42ceed40448ea03e)|43/43|CPU|
|r170|17773|[7a707600](https://github.com/jianhui12/agent-research/commit/7a7076007c22f1cf5fd91cdf67855152c192ae40)|43/43|CPU|
|r171|18106|[f4e59e74](https://github.com/jianhui12/agent-research/commit/f4e59e741d9cdb1ceb2d88fa807fc2751546c050)|43/43|CPU|
|171checkb|18835|[1cdc536b](https://github.com/jianhui12/agent-research/commit/1cdc536b0acacead635bf93b823f5d488a460a18)|2/2|131.9872|
|171h2|22116|[1cdc536b](https://github.com/jianhui12/agent-research/commit/1cdc536b0acacead635bf93b823f5d488a460a18)|32/32|355.1588|

.56 新增可见字段后，接口测试先失败，修复并新增来源不泄漏检查，正式结果使用 r156b。首次四模型在线冒烟在参数解析阶段退出，未使用显卡或确认题。恢复入口并验证 CLI 后改用 171checkb。两次故障未覆盖旧文件。核验每个 manifest、summary、任务表和日志，无未完成作业。归档分差、工具拒绝与格式失败另列，保留全部样本。

冻结代码 1cdc536b0acacead635bf93b823f5d488a460a18 整库回归 1062 通过。
