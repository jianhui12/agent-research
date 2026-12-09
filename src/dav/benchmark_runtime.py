"""面向 Linux 服务器的可恢复 Benchmark 执行器。

SQLite 是唯一权威检查点。父进程独占写入，完整配对组原子提交；
CSV/JSONL 是可重建的导出文件，不用于决定哪些任务已完成。
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sqlite3
import sys
import tempfile
from time import monotonic
import traceback

from .benchmark import iter_episode_tasks, run_episode_group, summarize_benchmark


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _source_digest():
    root = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(str(path.relative_to(root)).encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _identity(task):
    sid, _, topology, ep, env, planner, graph, *_ = task
    return dict(scenario_id=sid, topology=topology, episode=ep,
                environment_seed=env, planner_seed=planner, graph_seed=graph)


def _execute(task):
    """子进程仅计算并返回完整组；程序异常与任务失败分别处理。"""
    try:
        rows, traces = run_episode_group(task)
        expected = list(task[7])
        if [r["policy"] for r in rows] != expected:
            raise AssertionError("Incomplete paired group")
        if task[-1] and [t["policy"] for t in traces] != expected:
            raise AssertionError("Incomplete paired trace group")
        # 在子进程检查序列化，避免无效数值污染检查点。
        return True, _json(dict(rows=rows, traces=traces))
    except Exception as exc:
        return False, _json(dict(**_identity(task), time=_now(),
                                 error_type=type(exc).__name__,
                                 message=str(exc), traceback=traceback.format_exc()))


@contextmanager
def _lock(path):
    # Linux flock：锁文件保留，进程退出后内核自动释放锁。
    import fcntl
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("该输出已有 Benchmark 进程占用，不能同时写入") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def _atomic_text(path):
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _write_json(path, value):
    with _atomic_text(path) as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def _write_csv(out, rows):
    if rows:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        if out.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def _rebuild_exports(db, output, trace_path, errors_path, trace):
    """从已提交记录重建导出；按原始实验顺序排列，不缓存全部轨迹。"""
    all_rows = []
    with _atomic_text(output) as out:
        for (payload,) in db.execute("SELECT payload FROM completed ORDER BY task_id"):
            rows = json.loads(payload)["rows"]
            _write_csv(out, rows)
            all_rows.extend(rows)
    if trace:
        with _atomic_text(trace_path) as out:
            for (payload,) in db.execute("SELECT payload FROM completed ORDER BY task_id"):
                for item in json.loads(payload)["traces"]:
                    out.write(_json(item) + "\n")
    with _atomic_text(errors_path) as out:
        for (payload,) in db.execute("SELECT payload FROM errors ORDER BY attempt"):
            out.write(payload + "\n")
    return all_rows


def _append_exports(output, trace_path, errors_path, trace, ok, payload):
    if not ok:
        with errors_path.open("a", encoding="utf-8") as out:
            out.write(payload + "\n")
        return
    data = json.loads(payload)
    with output.open("a", encoding="utf-8", newline="") as out:
        _write_csv(out, data["rows"])
    if trace:
        with trace_path.open("a", encoding="utf-8") as out:
            for item in data["traces"]:
                out.write(_json(item) + "\n")


def _duration(seconds):
    if seconds is None or not math.isfinite(seconds):
        return "待估算"
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class _Progress:
    def __init__(self, total, already, policies, interval):
        self.total, self.already, self.policies = total, already, policies
        self.interval = interval
        self.started = monotonic()
        self.last = -math.inf
        self.success = self.failed = 0

    def show(self, *, force=False):
        now = monotonic()
        if not force and now - self.last < self.interval:
            return
        self.last = now
        attempted = self.success + self.failed
        done = self.already + attempted
        elapsed = now - self.started
        remaining = self.total - done
        eta = elapsed * remaining / attempted if attempted else (0 if not remaining else None)
        width = 24
        filled = min(width, int(width * done / self.total))
        bar = "#" * filled + "-" * (width - filled)
        print(f"[{bar}] {done}/{self.total} 组 ({100*done/self.total:.1f}%) | "
              f"成功组 {self.already+self.success} | 本轮失败 {self.failed} | "
              f"已保存策略记录 {(self.already+self.success)*self.policies} | "
              f"耗时 {_duration(elapsed)} | ETA {_duration(eta)}", flush=True)


@contextmanager
def _single_thread_workers():
    # spawn 子进程在导入 NumPy 前继承这些设置，避免进程×BLAS 线程超配。
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    previous = {k: os.environ.get(k) for k in keys}
    for k in keys:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _results(pending, workers, progress):
    if workers == 1:
        # 保留原进程串行执行，便于调试；组内计算期间不刷新。
        for task_id, task in pending:
            yield task_id, _execute(task)
        return
    # 限制在途任务数量，避免为大型轨迹建立无界 Future 队列。
    with _single_thread_workers():
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
        inflight = {}
        iterator = iter(pending)

        def submit_one():
            try:
                task_id, task = next(iterator)
            except StopIteration:
                return
            inflight[pool.submit(_execute, task)] = task_id

        try:
            for _ in range(2 * workers):
                submit_one()
            while inflight:
                ready, _ = wait(inflight, timeout=progress.interval,
                                return_when=FIRST_COMPLETED)
                if not ready:
                    progress.show()
                    continue
                for future in ready:
                    task_id = inflight.pop(future)
                    # 进程崩溃、OOM 等基础设施错误不能冒充算法 Episode 异常。
                    yield task_id, future.result()
                    submit_one()
        finally:
            # Python 3.10+：取消尚未开始的任务，等待已运行的任务退出。
            # 未由父进程提交的结果会在 resume 时重新计算。
            pool.shutdown(wait=True, cancel_futures=True)


@contextmanager
def _interrupt_on_sigterm():
    # nohup 任务可用 kill PID 请求正常中断。只在主线程安装信号处理器。
    import threading
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = signal.getsignal(signal.SIGTERM)
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def run_managed(*, output, scenarios, topologies, policies, episodes=10,
                rollouts=64, posterior_samples=5000, seed=0, trace=False,
                workers=1, resume=False, progress_interval=10):
    """执行完整配对组；每组完成后持久化；失败组在续跑时重试。"""
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if type(workers) is not int or not 1 <= workers <= available:
        raise ValueError(f"workers 必须在 1 到 {available} 之间")
    if not math.isfinite(progress_interval) or progress_interval <= 0:
        raise ValueError("progress_interval 必须为有限正数")
    tasks = list(iter_episode_tasks(
        scenarios=scenarios, topologies=topologies, policies=policies,
        episodes=episodes, rollouts=rollouts, posterior_samples=posterior_samples,
        seed=seed, trace=trace))
    config = dict(format_version=1, seed=seed, episodes=episodes,
                  rollouts=rollouts, posterior_samples=posterior_samples,
                  topologies=list(topologies), policies=list(policies),
                  scenarios={k: asdict(v) for k, v in scenarios.items()},
                  scenario_order=list(scenarios), trace=trace,
                  source_sha256=_source_digest(),
                  python_version=sys.version.split()[0],
                  dependencies={k: importlib.metadata.version(k)
                                for k in ("numpy", "networkx")})
    signature = json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False)
    output = Path(output).resolve()
    summary_path = output.with_suffix(".summary.csv")
    manifest_path = output.with_suffix(".manifest.json")
    trace_path = output.with_suffix(".trace.jsonl")
    errors_path = output.with_suffix(".errors.jsonl")
    checkpoint = output.with_suffix(".checkpoint.sqlite3")
    lock_path = output.with_suffix(".lock")
    paths = [output, summary_path, manifest_path, trace_path, errors_path, checkpoint, lock_path]
    if len(set(paths)) != len(paths):
        raise ValueError("输出文件路径发生冲突，请使用新的 .csv 文件名")
    output.parent.mkdir(parents=True, exist_ok=True)
    with _lock(lock_path), _interrupt_on_sigterm():
        if resume:
            if not checkpoint.is_file():
                raise FileNotFoundError("没有可续跑的 SQLite 检查点；旧版 CSV 不支持直接 resume")
        elif any(p.exists() for p in paths[:-1]):
            raise FileExistsError("输出或检查点已存在，请使用 --resume 或更换输出文件名")
        db = sqlite3.connect(checkpoint)
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA journal_mode=DELETE")
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS completed (task_id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS errors (attempt INTEGER PRIMARY KEY, task_id INTEGER NOT NULL, payload TEXT NOT NULL)")
                previous = db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
                if resume:
                    if previous is None or previous[0] != signature:
                        raise ValueError("检查点配置/代码/依赖版本不匹配；请保持原配置或使用新输出")
                else:
                    db.execute("INSERT INTO meta VALUES ('config', ?)", (signature,))
            completed = {r[0] for r in db.execute("SELECT task_id FROM completed")}
            if any(not 0 <= i < len(tasks) for i in completed):
                raise ValueError("检查点任务编号超出配置范围")
            pending = [(i, t) for i, t in enumerate(tasks) if i not in completed]
            # 恢复时重建 CSV/trace，自动修复上次中断留下的半写入文件。
            _rebuild_exports(db, output, trace_path, errors_path, trace)
            progress = _Progress(len(tasks), len(completed), len(policies), progress_interval)
            def manifest(status):
                return dict(**config, status=status, workers=workers,
                            total_groups=len(tasks),
                            completed_groups=len(completed)+progress.success,
                            failed_this_run=progress.failed,
                            record_count=(len(completed)+progress.success)*len(policies),
                            updated_at=_now())
            _write_json(manifest_path, manifest("running"))
            print(f"配对组 {len(tasks)}，策略记录 {len(tasks)*len(policies)}；"
                  f"已完成 {len(completed)}，待运行 {len(pending)}，进程数 {workers}", flush=True)
            progress.show(force=True)
            stream = _results(pending, workers, progress)
            try:
                for task_id, (ok, payload) in stream:
                    # 原子提交整个配对组；单独保存失败记录，不伪造成本。
                    with db:
                        if ok:
                            db.execute("INSERT INTO completed VALUES (?, ?)", (task_id, payload))
                        else:
                            db.execute("INSERT INTO errors(task_id,payload) VALUES (?,?)", (task_id, payload))
                    if ok:
                        progress.success += 1
                    else:
                        progress.failed += 1
                        info = json.loads(payload)
                        print(f"配对组失败: {info['scenario_id']}/{info['topology']}/"
                              f"{info['episode']} {info['error_type']}: {info['message']}", flush=True)
                    _append_exports(output, trace_path, errors_path, trace, ok, payload)
                    progress.show(force=not ok)
            except BaseException:
                # SQLite 中已完成的组仍然有效，即使导出文件尚未更新。
                _write_json(manifest_path, manifest("interrupted"))
                raise
            finally:
                stream.close()
            progress.show(force=True)
            rows = _rebuild_exports(db, output, trace_path, errors_path, trace)
            summary = summarize_benchmark(rows)
            with _atomic_text(summary_path) as out:
                _write_csv(out, summary)
            _write_json(manifest_path, manifest("complete_with_failures" if progress.failed else "complete"))
            print(f"已保存 {len(rows)} 条成功配对记录至 {output}", flush=True)
            for x in summary:
                print(f"{x['scenario_id']:23} {x['topology']:12} {x['policy']:24} "
                      f"J={x['total_cost']:.3f} success={x['success']:.3f} "
                      f"completion={x['completion_rate']:.3f} "
                      f"V={x['verification_cost']:.2f} R={x['recovery_cost']:.2f}", flush=True)
            if progress.failed:
                print(f"本轮有 {progress.failed} 个配对组失败；详见 {errors_path}，"
                      "汇总仅包含完整配对组。使用 --resume 可重试失败组。", flush=True)
            return dict(completed=len(completed)+progress.success, failed=progress.failed,
                        total=len(tasks), record_count=len(rows))
        finally:
            db.close()
