# v0.11.39 分组复算

在相同提交下依次执行 dav.link_audit lk39 与 dav.link_audit lk39r。工具调用、计时、克隆、首个分歧、主路径及重授权票据按原始历史复算，人工构造的测试不会进入成绩。复算使用与任务一致的 domain、split、index 及 id 四元组。每条交互由环境任务对象反查，模型与工具重放不需要网络。重复组只核对路径、时钟、批准和稳定性，不能作为新用户。

旧 tx_trial 在运行后的附属 diag 统计使用固定 train 查询，故复验批原始 summary.json 中的 found、multi、multi_ok 不作证据。这段逻辑不参与环境选择、模型输入、终止、奖励或配对分数。两组为遵守预登记使用同一冻结提交，归档阶段改为按行取目录，保留原输出。本文采用 link_audit 从原始记录按真实 split 重构的读单与参考数据。各臂重放还校验环境中的任务与所查对象相同。

metrics.strict_pairs 对用户级严格得分作 5000 次配对自举与双侧精确检验。strata 的四种操作层与 several、other 为两个不同维度，不可重复相加。several 只指参考动作中的 item_ids 长度超过一。flow 中未出现的计数为零，事件与同前缀对照详见[逐次核验](DAV_link_events.md)。无研究票据的 plain 不用于票据失败比较。dispatch 是动作交付前的内部事件，最终以历史中实际派发为准。
