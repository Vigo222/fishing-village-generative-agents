"""正式实验跑批:设计文档(docs/design.md)第 3、4 节的全部运行。

- 核心因子表:模型 2 × 摘要长度 3 × 反思 2 × 传播方式 2 × 消息难度 2 = 48 个条件,每个 5 个种子 = 240 次。
- 单因子对照:从基线(Pro、100 字、开反思、自然相遇、困难通知、10 人)出发每次只改一处,4 项 × 5 = 20 次。
- 每个条件的 5 个种子轮流用同类的 3 条消息,顺序 1、2、3、1、2。
- 种子决定 10 人(或 20 人)的顺序:接力链按这个顺序传,自然相遇由排第一的人先听到。
  同一个种子在所有条件下顺序相同,方便配对比较。
- 暂停:任何一次运行因额度到顶/断网等服务故障停下(退出码 75)后,不再开新的运行。
  自然相遇每步都有完整快照,接力链没跑完会整条重跑;关机重启后重跑本脚本即可接着跑。
- 模型调用失败(模型输出的问题)判为无效的运行不会重跑,在清单里标 INVALID。

用法:
    python run_batch.py --tag formal1 --dry-run --steps 12  # 检查正式批次
    python run_batch.py --tag formal1 --steps 12 --keys-file D:/keys.txt
    python run_batch.py --tag formal1 --only "core-flash-*-seed1" --steps 12
密钥文件每行一个 KEY=VALUE(OPENKODO_API_KEY、SILICONFLOW_API_KEY),只传给子进程,不打印、不落盘。
"""

import argparse
import fnmatch
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import datetime

from dotenv import load_dotenv

from modules.measure import run_state

MODELS = {"pro": "deepseek-v4-pro-0813", "flash": "deepseek-v4.1-flash-1017"}
SUMMARY_CHARS = [30, 100, 300]
REFLECT = [True, False]
MODES = ["relay", "natural"]
KINDS = ["easy", "hard"]
SEEDS = [1, 2, 3, 4, 5]
MESSAGE_ROTATION = [1, 2, 3, 1, 2]
TOWNS = {10: "data/town.json", 20: "data/town_20.json"}
SOURCE = "通知员"
SEED_STEP = 1
STRIDE = 10
TEMP = 0
RELAY_START, RELAY_GAP = "20250213-09:00", 60

CKPT = "results/checkpoints"
RELAY_DIR = "results/relay"
BATCH_DIR = "results/batch"
EXIT_PAUSED = 75
PAUSED = threading.Event()


@dataclass(frozen=True)
class Run:
    name: str
    group: str
    model: str
    summary_mode: str
    summary_max_chars: int
    reflect: bool
    consolidate: bool
    mode: str
    kind: str
    message_id: str
    seed: int
    agents: int


def _core_name(r):
    return "core-{}-s{}-r{}-{}-{}-seed{}".format(
        r.model, r.summary_max_chars, "on" if r.reflect else "off", r.mode, r.kind, r.seed)


def _message_id(kind, seed):
    return "{}_{}".format(kind, MESSAGE_ROTATION[SEEDS.index(seed)])


def plan_runs():
    runs = []
    for model in MODELS:
        for chars in SUMMARY_CHARS:
            for reflect in REFLECT:
                for mode in MODES:
                    for kind in KINDS:
                        for seed in SEEDS:
                            r = Run("", "core", model, "summary", chars, reflect, True, mode, kind,
                                    _message_id(kind, seed), seed, 10)
                            runs.append(replace(r, name=_core_name(r)))
    controls = {
        "verbatim": {"summary_mode": "verbatim"},
        "no-consolidate": {"consolidate": False},
        "agents20": {"agents": 20},
        "gossip": {"kind": "gossip"},
    }
    for label, change in controls.items():
        for seed in SEEDS:
            base = Run("", "control", "pro", "summary", 100, True, True, "natural", "hard", "", seed, 10)
            r = replace(base, **change)
            runs.append(replace(r, name="ctl-{}-seed{}".format(label, seed), message_id=_message_id(r.kind, seed)))
    return runs


def roster(agents):
    with open(TOWNS[agents], "r", encoding="utf-8") as f:
        return json.load(f)["personas"]


def order_for(seed, agents):
    # 先打乱 10 人基线名单,再把多出来的人打乱后接在后面:20 人对照和 10 人基线
    # 在同一个种子下第一个听到消息的人相同,两者只差在人数上
    core = roster(10)
    rng = random.Random(seed)
    names = list(core)
    rng.shuffle(names)
    extra = [n for n in roster(agents) if n not in core]
    rng.shuffle(extra)
    return names + extra


def message_text(message_id):
    with open("data/experiments/messages/messages.json", "r", encoding="utf-8") as f:
        return {m["id"]: m["text"] for m in json.load(f)["messages"]}[message_id]


def experiment_params(run):
    with open("data/config.json", "r", encoding="utf-8") as f:
        params = json.load(f)["agent"]["experiment"]
    params.update(summary_mode=run.summary_mode, summary_max_chars=run.summary_max_chars,
                  reflect=run.reflect, consolidate=run.consolidate)
    return params


def persona(name):
    path = os.path.join("frontend/static/assets/village/agents", name, "agent.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"currently": data["currently"], "scratch": data["scratch"]}


def relay_spec(run):
    chain = order_for(run.seed, run.agents)
    return {"start": RELAY_START, "gap_minutes": RELAY_GAP, "chain": chain, "source": SOURCE,
            "message": message_text(run.message_id), "agents": {n: persona(n) for n in chain}}


def seed_message(run):
    return {"step": SEED_STEP, "source": SOURCE, "listener": order_for(run.seed, run.agents)[0],
            "message": message_text(run.message_id)}


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def write_inputs(run, batch_dir):
    folder = os.path.join(batch_dir, "inputs", run.name)
    files = {"params": _write(os.path.join(folder, "params.json"), experiment_params(run))}
    if run.mode == "relay":
        files["spec"] = _write(os.path.join(folder, "relay.json"), relay_spec(run))
    else:
        files["message"] = _write(os.path.join(folder, "message.json"), seed_message(run))
    return files


def progress(run):
    """(状态, 已完成步数)。状态: done / invalid / resume / fresh。"""
    if run.mode == "relay":
        finished = run_state.run_finished(os.path.join(RELAY_DIR, run.name, "events.jsonl"))
        return {True: "done", False: "invalid", None: "fresh"}[finished], 0
    folder = os.path.join(CKPT, run.name)
    finished = run_state.run_finished(os.path.join(folder, "events.jsonl"))
    if finished is False:
        return "invalid", 0
    state = run_state.load_state(folder)
    step = state["step"] if state else 0
    if finished:
        return "done", step
    if state is not None:
        return "resume", step
    return "fresh", 0


def command(run, steps, status, done, files):
    py = sys.executable
    if run.mode == "relay":
        return [py, "relay.py", "--name", run.name, "--spec", files["spec"], "--experiment", files["params"],
                "--model", MODELS[run.model], "--temp", str(TEMP), "--verbose", "warn"]
    if status == "resume":
        # 模型、参数、播种、随机数状态都从快照恢复;剩 0 步时只补写结尾
        return [py, "start.py", "--name", run.name, "--resume", "--step", str(max(steps - done, 0)),
                "--stride", str(STRIDE), "--verbose", "warn", "--log", "run.log"]
    return [py, "start.py", "--name", run.name, "--agents", ",".join(roster(run.agents)),
            "--step", str(steps), "--stride", str(STRIDE), "--seed", str(run.seed), "--temp", str(TEMP),
            "--experiment", files["params"], "--message", files["message"], "--model", MODELS[run.model],
            "--verbose", "warn", "--log", "run.log"]


def run_one(run, steps, env, dry, batch_dir):
    status, done = progress(run)
    row = {"name": run.name, "mode": run.mode, "last_step": done}
    if status == "done" and (run.mode == "relay" or done >= steps):
        return dict(row, status="skip-done")
    if status == "invalid":
        return dict(row, status="INVALID")
    if PAUSED.is_set():
        return dict(row, status="not-started")
    if status == "done":
        status = "resume"  # 已跑完但这次 --steps 更大:接着往下跑
    if dry:
        return dict(row, status="dry-" + status)
    if run.mode == "natural" and status == "fresh" and os.path.isdir(os.path.join(CKPT, run.name)):
        # 第 0 步快照都没存下就停了(刚启动就关机):没有任何进度,清掉重来
        shutil.rmtree(os.path.join(CKPT, run.name))
    files = write_inputs(run, batch_dir)
    cmd = command(run, steps, status, done, files)
    log_dir = os.path.join(batch_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    print(">>> {} {}{} {:%H:%M:%S}".format(
        run.name, status, " from step {}".format(done) if status == "resume" else "", datetime.now()), flush=True)
    with open(os.path.join(log_dir, run.name + ".log"), "a", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    after, step = progress(run)
    row.update(last_step=step, returncode=rc)
    if rc == EXIT_PAUSED:
        PAUSED.set()
        print("||| {} 服务暂不可用(额度到顶/断网等),已暂停;不再开新的运行。".format(run.name), flush=True)
        return dict(row, status="PAUSED")
    if after == "done" and rc == 0:
        return dict(row, status="done")
    if after == "invalid":
        return dict(row, status="INVALID")
    return dict(row, status="FAILED")


def load_keys(path):
    keys = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if v.strip():
                    keys[k.strip()] = v.strip()
    return keys


def select(runs, patterns, tag=None):
    if not patterns:
        return runs
    pats = [p.strip() for p in patterns.split(",") if p.strip()]
    return [r for r in runs if any(fnmatch.fnmatchcase(r.name, p) or
                                    (tag and fnmatch.fnmatchcase(f"{tag}-{r.name}", p))
                                    for p in pats)]


def batch_tag(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", value):
        raise argparse.ArgumentTypeError("批次标签用小写英文字母或数字开头，只能含小写字母、数字、- 和 _")
    if re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]", value):
        raise argparse.ArgumentTypeError("批次标签不能使用 Windows 保留设备名")
    return value


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(".env")
    ap = argparse.ArgumentParser(description="48 个条件 × 5 个种子 + 20 次对照")
    ap.add_argument("--steps", type=int, default=None, help="自然相遇每次运行的步数(每步 10 分钟);试跑后再定")
    ap.add_argument("--only", type=str, default="", help="只跑名字匹配的运行,逗号分隔的通配符")
    ap.add_argument("--keys-file", type=str, default="", help="KEY=VALUE 格式的密钥文件")
    ap.add_argument("--concurrency", type=int, default=1, help="同时跑几次运行(各自独立进程)")
    ap.add_argument("--tag", type=batch_tag, help="正式批次标签，例如 formal1；正式运行必须提供")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run and not args.tag:
        ap.error("正式运行必须指定 --tag，例如 --tag formal1")
    runs = select(plan_runs(), args.only, args.tag)
    if not runs:
        raise SystemExit("--only 没有匹配到任何运行")
    batch_dir = BATCH_DIR
    if args.tag:
        batch_dir = os.path.join(BATCH_DIR, args.tag)
        runs = [replace(r, name=f"{args.tag}-{r.name}") for r in runs]
    if any(r.mode == "natural" for r in runs) and not args.steps:
        raise SystemExit("自然相遇的仿真时长还没定,用 --steps 指定步数(每步 10 分钟)")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if args.keys_file:
        env.update(load_keys(args.keys_file))
    if not args.dry_run:
        missing = [k for k in ("OPENKODO_API_KEY", "SILICONFLOW_API_KEY") if not env.get(k)]
        if missing:
            raise SystemExit("缺少密钥: {}(用 --keys-file 或环境变量提供)".format(", ".join(missing)))

    steps = args.steps or 0
    if args.concurrency > 1 and not args.dry_run:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            results = list(ex.map(lambda r: run_one(r, steps, env, False, batch_dir), runs))
    else:
        results = [run_one(r, steps, env, args.dry_run, batch_dir) for r in runs]

    if args.tag:
        _write(os.path.join(batch_dir, "manifest.json"),
               {"time": datetime.now().isoformat(timespec="seconds"), "steps": args.steps,
                "runs": [dict(asdict(r), **res) for r, res in zip(runs, results)]})
    counts = {}
    for res in results:
        counts[res["status"]] = counts.get(res["status"], 0) + 1
    print("\n==== 共 {} 次运行 ====".format(len(runs)))
    for status, n in sorted(counts.items()):
        print("  {}: {}".format(status, n))
    if PAUSED.is_set():
        print("本批因服务故障暂停。进度已存盘,恢复后(关机重启也行)重跑同一条命令即可继续。")
        sys.exit(EXIT_PAUSED)


if __name__ == "__main__":
    main()
