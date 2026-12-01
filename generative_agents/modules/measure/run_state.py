"""断点状态:每跑完一步,原子地存一份完整快照;续跑时回到最近一份。

快照 = 配置、对话、全部记忆索引、事件日志长度、随机数状态、还没执行的注入/播种计划。
state.json 是提交点:它被替换之前,上一份快照始终完整可用。所以无论在哪一刻
断电、关机或被杀,续跑都回到最后一个完整的步,半步里写下的事件和记忆全部丢弃重做,
事件日志看起来和一口气跑完的一样(只有一个 run_start、一个 run_end)。
"""

import datetime
import json
import os
import random
import shutil
import time

STATE_FILE = "state.json"
SNAP_DIR = "snapshots"
PAUSE_FILE = "pauses.jsonl"


class CannotResume(RuntimeError):
    pass


def _fsync(path):
    with open(path, "rb+") as f:
        os.fsync(f.fileno())


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _copy_tree(src, dst):
    shutil.copytree(src, dst)
    for root, _, files in os.walk(dst):
        for name in files:
            _fsync(os.path.join(root, name))


def _rmtree(path):
    # Windows 上杀毒/索引服务偶尔短暂占用文件
    for attempt in range(5):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1)


def load_state(folder):
    path = os.path.join(folder, STATE_FILE)
    return _read_json(path) if os.path.exists(path) else None


def commit(folder, step, config, conversation, events_path, seed_message, inject_plan):
    """第 step 步已完整跑完:存快照,再替换 state.json(提交点),最后删旧快照。"""
    snaps = os.path.join(folder, SNAP_DIR)
    name = "step-{:06d}".format(step)
    final = os.path.join(snaps, name)
    tmp = final + ".tmp"
    _rmtree(tmp)
    os.makedirs(tmp)
    _write_json(os.path.join(tmp, "config.json"), config)
    _write_json(os.path.join(tmp, "conversation.json"), conversation)
    storage = os.path.join(folder, "storage")
    if os.path.isdir(storage):
        _copy_tree(storage, os.path.join(tmp, "storage"))
    _rmtree(final)
    os.replace(tmp, final)

    events_bytes = 0
    if os.path.exists(events_path):
        _fsync(events_path)
        events_bytes = os.path.getsize(events_path)
    version, internal, gauss = random.getstate()
    state = {
        "step": step,
        "snapshot": SNAP_DIR + "/" + name,
        "events_bytes": events_bytes,
        "random_state": [version, list(internal), gauss],
        "seed_message": seed_message,
        "inject_plan": {str(k): v for k, v in (inject_plan or {}).items()},
        "committed_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    _write_json(os.path.join(folder, STATE_FILE), state)
    for other in os.listdir(snaps):
        if other != name:
            _rmtree(os.path.join(snaps, other))
    return state


def _complete_events(data):
    """逐行解析;最后一行可能只写了一半(断电),跳过。"""
    events = []
    for line in data.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    return events


def restore(folder, events_path):
    """把运行目录恢复到 state.json 记录的那一步,返回 (state, config)。可重复调用。"""
    state = load_state(folder)
    if state is None:
        raise CannotResume("{} 里没有 {}".format(folder, STATE_FILE))
    if os.path.exists(events_path):
        with open(events_path, "rb") as f:
            data = f.read()
        if any(e.get("type") == "run_end" and not e.get("valid") for e in _complete_events(data)):
            raise CannotResume("这次运行已被判为无效(见 events.jsonl 的 run_end),不能续跑")
        if len(data) < state["events_bytes"]:
            raise CannotResume("events.jsonl 比存档记录的短,文件已损坏")
        with open(events_path, "r+b") as f:
            f.truncate(state["events_bytes"])
            f.flush()
            os.fsync(f.fileno())
    elif state["events_bytes"]:
        raise CannotResume("events.jsonl 不见了")

    snap = os.path.join(folder, state["snapshot"])
    live, staging = os.path.join(folder, "storage"), os.path.join(folder, "storage.restore")
    _rmtree(staging)
    if os.path.isdir(os.path.join(snap, "storage")):
        _copy_tree(os.path.join(snap, "storage"), staging)
    else:
        os.makedirs(staging)
    _rmtree(live)
    os.replace(staging, live)
    _write_json(os.path.join(folder, "conversation.json"), _read_json(os.path.join(snap, "conversation.json")))
    keep = os.path.basename(state["snapshot"])
    for other in os.listdir(os.path.join(folder, SNAP_DIR)):
        if other != keep:
            _rmtree(os.path.join(folder, SNAP_DIR, other))
    return state, _read_json(os.path.join(snap, "config.json"))


def apply_random_state(state):
    version, internal, gauss = state["random_state"]
    random.setstate((version, tuple(internal), gauss))


def inject_plan_of(state):
    return {int(k): v for k, v in state["inject_plan"].items()}


def record_pause(folder, step, reason):
    with open(os.path.join(folder, PAUSE_FILE), "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "resume_from_step": step,
            "reason": reason[:300],
        }, ensure_ascii=False) + "\n")


def run_finished(events_path):
    """事件日志里是否已有 run_end(返回 None / True=有效 / False=无效)。"""
    if not os.path.exists(events_path):
        return None
    with open(events_path, "rb") as f:
        ends = [e for e in _complete_events(f.read()) if e.get("type") == "run_end"]
    if not ends:
        return None
    return all(e.get("valid") for e in ends)
