"""主实验跑批驱动:A/B(反思开/关)× 5 seed,带单轮崩溃隔离 + 同 seed 补跑。

设计(对应实验设计文档 + 2026-06-13 裁决):
- 配对:同 seed 给两臂相同随机初始态;两臂因反思分叉=被测信号;5 轮聚合消化 LLM 噪声。
- temp=0:压低 LLM 随机(实验求可复现/可归因;演示另用 0.5)。
- 崩溃隔离:每轮以子进程跑 start.py,一轮挂不拖垮整批;记录崩在哪个 seed/哪一步。
- 幂等补跑:已完成(达 target_step)跳过;部分完成用 --resume 续(resume 位置已修,不漂移);
  未开始则全新跑。次日重跑本脚本即自动补齐未完成轮次。
- 暂停:某轮因额度到顶/断网等服务故障停下(退出码 75)时,整批停止、不再开新轮;
  每轮每步都有完整快照,关机重启后重跑本脚本即从各轮最后一个完整的步接着跑。
用法:python run_experiment.py            # 跑全部未完成轮次
      python run_experiment.py --dry-run  # 只看计划与调用量估算,不实际跑
"""
import os
import sys
import json
import glob
import shutil
import argparse
import threading
import subprocess
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

from modules.measure import run_state

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv(".env")  # 显式路径(cwd=generative_agents),避开 Py3.14 find_dotenv 的栈帧问题

# 双 key:按 seed 分配(每个 seed 的 A/B 两臂用同一把,不在配对内引入 key 差异);
# 两把 key 实测为独立配额,跨轮并行时分摊到两个吞吐池≈翻倍。仅一把则全用它。
KEY1 = os.environ.get("OPENAI_API_KEY", "")
KEY2 = os.environ.get("OPENAI_API_KEY_2", "")


def key_for_seed(seed):
    # 偶数 seed 走 key2(若有),奇数走 key1;两臂同 seed→同 key
    if KEY2 and seed % 2 == 0:
        return KEY2
    return KEY1

ARMS = ["off", "on"]          # 反思关组先跑(更快),再跑反思开组
SEEDS = [1, 2, 3, 4, 5]
TARGET_STEP = 12
STRIDE = 30
INJECT = "用户分身@2"
TEMP = 0
CKPT = "results/checkpoints"
MANIFEST = "results/experiment_manifest.json"
N_AGENTS = 5 + 1              # 5 居民 + 注入分身(注入后)
EXIT_PAUSED = 75              # 与 start.py 一致
PAUSED = threading.Event()    # 有一轮暂停后不再开新轮


def last_step(name):
    state = run_state.load_state(f"{CKPT}/{name}")
    if state is not None:
        return state["step"]
    files = glob.glob(f"{CKPT}/{name}/simulate-*.json")
    steps = []
    for f in files:
        try:
            steps.append(json.load(open(f, encoding="utf-8"))["step"])
        except Exception:
            pass
    return max(steps) if steps else 0


def estimate_calls(arm):
    # 粗估:每 agent 每步 感知/计划/动作 ~6-10 次;反思开再 +~5 次;对话另计。仅供知情。
    per = 12 if arm == "on" else 7
    return N_AGENTS * TARGET_STEP * per


def run_one(arm, seed, dry):
    name = f"exp-{arm}-s{seed}"
    folder = f"{CKPT}/{name}"
    if PAUSED.is_set():
        return {"arm": arm, "seed": seed, "name": name, "status": "not-started", "last_step": last_step(name)}
    finished = run_state.run_finished(f"{folder}/events.jsonl")
    if finished is False:
        return {"arm": arm, "seed": seed, "name": name, "status": "INVALID", "last_step": last_step(name)}
    done = last_step(name)
    if done >= TARGET_STEP and finished:
        return {"arm": arm, "seed": seed, "name": name, "status": "skip-done", "last_step": done}
    has_state = run_state.load_state(folder) is not None
    if os.path.isdir(folder) and not has_state and done == 0 and not dry:
        # 第 0 步快照都没存下就停了(刚启动就关机):没有任何进度,清掉重来
        shutil.rmtree(folder)
    base = [sys.executable, "start.py", "--name", name, "--reflect", arm,
            "--temp", str(TEMP), "--stride", str(STRIDE), "--verbose", "warn", "--log", "run.log"]
    if done == 0 and not has_state:
        cmd = base + ["--inject", INJECT, "--seed", str(seed), "--step", str(TARGET_STEP)]
        mode = "fresh"
    else:
        # 注入计划、随机数状态都从快照恢复;剩 0 步时只补写结尾
        cmd = base + ["--resume", "--step", str(max(TARGET_STEP - done, 0))]
        mode = f"resume-from-{done}"
    est = estimate_calls(arm)
    key = key_for_seed(seed)
    ktag = "key2" if (KEY2 and key == KEY2) else "key1"
    print(f">>> [{arm} seed{seed}] 启动 {mode}({ktag});预估调用 ~{est};{datetime.now():%H:%M:%S}", flush=True)
    if dry:
        return {"arm": arm, "seed": seed, "name": name, "status": "dry", "mode": mode, "est_calls": est, "key": ktag}
    # 该轮子进程用分配到的 key(覆盖环境变量,start.py 经 ${OPENAI_API_KEY} 读取)
    env = {**os.environ, "OPENAI_API_KEY": key}
    # stdout 落到独立日志目录(切勿预建 checkpoint 目录,否则 start.py 误判"名字已存在"
    # 去 input() 要新名字→子进程无 stdin→EOFError 崩溃)。fresh 轮要求 checkpoint 目录不存在。
    os.makedirs("results/batch_logs", exist_ok=True)
    with open(f"results/batch_logs/{name}.log", "a", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    now = last_step(name)
    if rc == EXIT_PAUSED:
        PAUSED.set()
        print(f"||| [{arm} seed{seed}] 服务暂不可用(额度到顶/断网等),停在 step {now}/{TARGET_STEP}。"
              f"整批暂停;恢复后(关机重启也行)重跑本脚本即从 step {now} 接着跑。")
        return {"arm": arm, "seed": seed, "name": name, "status": "PAUSED",
                "last_step": now, "returncode": rc, "mode": mode, "est_calls": est}
    status = "done" if now >= TARGET_STEP and rc == 0 else "FAILED"
    if status == "FAILED":
        print(f"!!! [{arm} seed{seed}] 崩溃/未完成:止步 step {now}/{TARGET_STEP},returncode={rc}。"
              f"已隔离,继续下一轮;次日重跑本脚本将从 step {now} 用 resume 补跑。")
    return {"arm": arm, "seed": seed, "name": name, "status": status,
            "last_step": now, "returncode": rc, "mode": mode, "est_calls": est}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="跨轮并行数(各轮独立进程/各自seed,对复现性零影响;旗舰吞吐~并发6饱和,建议5-6)")
    args = ap.parse_args()

    jobs = [(arm, seed) for arm in ARMS for seed in SEEDS]
    results = []
    if args.concurrency > 1 and not args.dry_run:
        print(f"跨轮并行跑批,concurrency={args.concurrency}(各轮独立进程,不影响复现)")
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(run_one, arm, seed, False): (arm, seed) for arm, seed in jobs}
            for fut in as_completed(futs):
                results.append(fut.result())
    else:
        for arm, seed in jobs:
            results.append(run_one(arm, seed, args.dry_run))

    os.makedirs(CKPT, exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump({"time": datetime.now().isoformat(), "runs": results}, f,
                  ensure_ascii=False, indent=2)

    print("\n==== 跑批汇总 ====")
    for r in results:
        print(f"  {r['name']}: {r['status']}" +
              (f" (step {r.get('last_step')}, {r.get('key','')})" if "last_step" in r else ""))
    if PAUSED.is_set():
        print("\n|||  本批因服务故障暂停。各轮进度已存盘,恢复后重跑本脚本即可继续。")
    failed = [r for r in results if r["status"] == "FAILED"]
    print(f"\n完成 {sum(r['status']=='done' for r in results)} / 跳过 {sum(r['status']=='skip-done' for r in results)}"
          f" / 失败 {len(failed)}。manifest: {MANIFEST}")
    if failed:
        print("失败轮次(次日重跑本脚本自动 resume 补跑):", [r["name"] for r in failed])
    total_est = sum(r.get("est_calls", 0) for r in results if r["status"] in ("fresh", "done", "FAILED", "dry"))
    print(f"本批预估总调用量(粗) ~{sum(estimate_calls(r['arm']) for r in results)} 次(实际见各 run.log 的 llm summary)")


if __name__ == "__main__":
    main()
