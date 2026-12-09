# DAV Benchmark 运行管理优化（v0.5-runtime）

## 1. 改动范围

本分支以 `research/dav-exact-2step-v0.4` 为基础，**仅优化实验执行与保存方式**，不改变 Exact-AMCR、Exact-H1、Exact-H2、错误传播模型、恢复引擎、目标函数和环境种子机制。原分支及 main 保留。本次运行管理分支不是此前计划中的 Selective Recovery 算法分支。

旧的 Python API `run_benchmark(...)` 保留：串行运行、返回 rows/traces，遇到异常仍抛出。命令行 `python -m dav.benchmark` 改用新的持久化运行器。原有策略、参数、CSV 字段和最终排序规则保持不变。

## 2. 五项功能

| 功能 | 实现 |
| --- | --- |
| 实时进度 | 配对组完成数量、百分比、成功组、本轮失败组、已保存策略记录、耗时与预计剩余时间（ETA） |
| 增量保存 | 每个完整配对组结束后，SQLite 原子提交，再追加 CSV 与可选 JSONL |
| 断点续跑 | `--resume` 读取 SQLite，跳过已经提交的成功组，重试失败或未完成组 |
| 异常隔离 | 记录异常类型、完整 traceback、场景、拓扑、Episode 与三个种子；继续其他组 |
| 并行计算 | `--workers N` 使用独立进程执行配对组；主进程统一持久化 |

### 为什么以配对组作为任务单位？

一个配对组对应同一个 (scenario_id, topology, episode)，内部的全部策略使用相同环境种子、规划种子、图结构种子和初始真实状态。将六种策略分散到不同进程并不是必要条件；将不同 Episode 分配给不同进程，既可以并行，又保留原始配对语义。

为避免只保留某个 Episode 的部分策略、使成本对比产生选择偏差，只有全部策略计算成功且初始真实状态一致的组才进入主 CSV。某一策略发生程序异常时，整组标记失败，异常信息单独保存；后续组正常运行。续跑时重新执行整个失败组。不将算法自身的任务失败（SUCCESS=False、输出阻断等）误判为程序异常，也不伪造失败组的成本。

**有未解决的程序异常时，汇总只代表成功完成的配对组，不是完整样本，不能直接作为确认性实验结果。** 程序最终返回非零退出码（1），并在 manifest 标记 complete_with_failures。重复出现的确定性异常应单独诊断，不应盲目续跑。

### 多进程与种子一致性

父进程先按照原版本的 random.Random 逻辑生成全部种子及任务编号，再将任务交给 spawn 子进程。调度顺序不影响种子。每个进程只计算，不直接写结果文件。最多保留约 2×workers 个在途任务，避免大量 Future 与轨迹同时占用内存。子进程导入数值库前限制常用 BLAS/OpenMP 线程数为 1，减少线程超配。

默认 workers=1（便于调试且不改变资源占用预期）。多进程运行期间，即使暂时没有组完成，也会定期输出进度；单进程模式只在组结束时刷新。ETA 按当前批次已完成/失败组的平均吞吐量估算，初始可能显示待估算；Random DAG 复杂度更高时 ETA 会变化，不能视为承诺。

## 3. 输出文件

以 `results/example.csv` 为例：

- `example.csv`：主结果，运行中按组完成顺序追加；正常结束时按原实验任务顺序重建。
- `example.checkpoint.sqlite3`：权威检查点，保存实验配置、已提交配对组、轨迹及异常记录。
- `example.errors.jsonl`：所有历史异常尝试，包括后来成功重试的组。
- `example.manifest.json`：配置、代码摘要、Python/依赖版本、组数、记录数和运行状态；启动及结束时更新。异常强制终止后可能仍显示 running，以 SQLite 为准。
- `example.summary.csv`：运行结束后的成功配对组汇总；如全部异常则为空。
- `example.trace.jsonl`：仅指定 --trace 时生成。
- `example.lock`：Linux 文件锁；文件保留不表示进程仍在运行，锁在进程退出后自动释放。

SQLite 使用单写者、事务提交和 FULL 同步模式。CSV、JSONL 是导出副本；如果进程在数据库提交之后、文本写入之前中断，续跑时会从检查点重建文件，修复不完整行并避免重复记录。请保留检查点文件，不要手动修改其中的记录。对于网络文件系统，应确认 SQLite 和文件锁语义可靠，优先使用服务器本地磁盘。硬件损坏或磁盘空间耗尽仍可能导致故障，检查点不是备份。

## 4. 推荐的服务器配置

当前服务器报告 2 个 CPU 插槽，每个 32 个物理核心，每核心 2 线程，共 64 个物理核心、128 个逻辑 CPU。考虑共享服务器的其他任务、CPU 配额、NUMA、内存开销和随机图的复杂度，不建议一次使用全部 128 个逻辑 CPU。

先用 4 或 8 个进程运行小规模 Random DAG 测试，确认每组耗时、可用内存及搜索上限，再在允许占用资源的情况下尝试 16 个进程，并与 8 个进程比较吞吐量。不要直接承诺固定倍数加速。并行环境中的 seconds 字段受 CPU 竞争影响，不应与历史串行耗时直接当作算法复杂度对照。

查看资源：

    nproc
    free -h
    uptime
    cat /sys/fs/cgroup/cpu.max 2>/dev/null || true

## 5. 安装与验证（在旧实验结束后）

当前运行的 v0.4 实验无需修改。不要在实验运行过程中切换同一工作目录的代码。

    cd ~/agent/agent-research
    source .venv/bin/activate
    git status
    git -c http.proxy=http://127.0.0.1:17890 fetch origin research/dav-benchmark-runtime-v0.5
    git switch --track origin/research/dav-benchmark-runtime-v0.5
    pytest -v tests/test_benchmark_runtime.py
    pytest -q
    python -m dav.benchmark --help

新增 12 个测试用例（含参数化），如果 v0.4 为 168 个，则预计共收集 180 个。至少两个可用 CPU 时执行实际 spawn 并行一致性测试。测试必须在服务器实际执行后确认。

## 6. 小规模并行测试（nohup）

先测试 Random DAG 5 个 Episode：

    mkdir -p results/logs
    nohup python -u -m dav.benchmark \
        --profiles derived \
        --topologies random_dag \
        --policies amcr_exact exact_h1 exact_h2 terminal_amcr_exact terminal_exact_h1 terminal_exact_h2 \
        --verification-budgets 5 \
        --recovery-budgets 10 \
        --episodes 5 \
        --seed 45 \
        --workers 4 \
        --progress-interval 5 \
        --trace \
        --output results/runtime_random_dag_smoke_seed45.csv \
        > results/logs/runtime_random_dag_smoke_seed45.log 2>&1 < /dev/null &
    echo $! > results/logs/runtime_random_dag_smoke_seed45.pid

查看日志与进程：

    tail -f results/logs/runtime_random_dag_smoke_seed45.log
    ps -p "$(cat results/logs/runtime_random_dag_smoke_seed45.pid)" -o pid,etime,%cpu,%mem,stat,cmd
    pstree -p "$(cat results/logs/runtime_random_dag_smoke_seed45.pid)"

父进程的 CPU 使用率可能较低，应同时观察其子进程和服务器总体负载。

## 7. 大规模并行实验示例

以下是独立的新输出名，不覆盖旧 9000 条记录的实验。仅在小规模测试通过且需要重新运行或补充实验时使用：

    mkdir -p results/logs
    nohup python -u -m dav.benchmark \
        --profiles derived \
        --topologies fanout multi_output random_dag \
        --policies amcr_exact exact_h1 exact_h2 terminal_amcr_exact terminal_exact_h1 terminal_exact_h2 \
        --verification-budgets 5 \
        --recovery-budgets 10 \
        --episodes 500 \
        --seed 45 \
        --workers 16 \
        --progress-interval 10 \
        --output results/runtime_exact_h1_h2_500_seed45.csv \
        > results/logs/runtime_exact_h1_h2_500_seed45.log 2>&1 < /dev/null &
    echo $! > results/logs/runtime_exact_h1_h2_500_seed45.pid

上面共 1500 个配对组，每组 6 条策略记录，全部成功时为 9000 条。16 个进程只是测试通过后的候选设置，实际应根据资源配额调整。

## 8. 断点续跑

如确实需要中断，先确认 PID 对应本次任务，再向父进程发送 SIGTERM。运行器会尝试正常结束；并行模式需要等待已经开始的计算结束，未提交结果会在续跑时重新计算。避免直接 kill -9；强制退出时子进程可能仍存在，续跑前请检查旧进程已经结束。

续跑命令与原命令相同，额外添加 --resume，输出路径保持一致，日志推荐使用 >> 追加。workers 和 progress-interval 可以调整；实验参数、策略顺序、场景顺序、trace 开关、源代码 SHA256、Python 及 NumPy/NetworkX 版本必须一致。

    nohup python -u -m dav.benchmark \
        --profiles derived \
        --topologies fanout multi_output random_dag \
        --policies amcr_exact exact_h1 exact_h2 terminal_amcr_exact terminal_exact_h1 terminal_exact_h2 \
        --verification-budgets 5 \
        --recovery-budgets 10 \
        --episodes 500 \
        --seed 45 \
        --workers 8 \
        --progress-interval 10 \
        --resume \
        --output results/runtime_exact_h1_h2_500_seed45.csv \
        >> results/logs/runtime_exact_h1_h2_500_seed45.log 2>&1 < /dev/null &
    echo $! > results/logs/runtime_exact_h1_h2_500_seed45.pid

原 v0.4 实验没有 SQLite 检查点，无法使用本功能恢复此前尚未写入磁盘的数据。已生成的旧 CSV 不需要重新计算。对于旧任务，如果出现失败，需要根据实际已保存文件判断如何补跑，不得直接给旧 CSV 加 --resume。

## 9. 当前限制

- 本实现依赖 Linux flock；主要面向目前的 Linux 服务器。
- 没有组内中断恢复，已完成但尚未提交的计算会重做。
- 普通 Python 异常可隔离；工作进程崩溃、OOM、磁盘故障或进程池损坏等基础设施异常仍可能中止整批运行，但已经提交的组可恢复。
- 未改变 Exact-H2 搜索上限，也不静默降级为 Monte Carlo。Random DAG 仍可能产生 ExactLimitExceeded，应统计异常组。
- 汇总是完成时生成的，不是实时统计仪表盘。
- 本次仅完善实验运行框架，不新增 DAV 算法、风险函数、指标定义或真实 Agent 任务。
