"""离线统计每步结束时的相遇机会、居民对话及通知触达。

用法：python count_encounters.py CHECKPOINT --steps 36 --coded reviewed.json
--coded 接收逐句复核文件，按 conversations[*].utterances 中的 topic 匹配
原始事件。未复核的居民话语会使相应组的触达人数显示为 null。
"""
import argparse
from collections import Counter
from datetime import datetime, timedelta
from itertools import chain, combinations
import json
from math import comb
from pathlib import Path


TIME_FORMAT = "%Y%m%d-%H:%M"
VISION_RADIUS = 8
SLEEP_ACTIONS = {("is", "sleeping"), ("正在", "睡觉")}
BASELINE_ROSTER = Path(__file__).resolve().parent / "data" / "town.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_committed(checkpoint: Path) -> tuple[dict, list[dict], bool]:
    state = read_json(checkpoint / "state.json")
    content = (checkpoint / "events.jsonl").read_bytes()
    boundary = state["events_bytes"]
    if not 0 < boundary <= len(content) or content[boundary - 1:boundary] != b"\n":
        raise ValueError("事件日志与断点的字节边界不一致")
    events = [json.loads(line) for line in content[:boundary].splitlines()]
    if (events[0]["type"] != "run_start" or events[0]["mode"] != "natural"
            or any(row["seq"] != i for i, row in enumerate(events))):
        raise ValueError("事件日志不是具有完整顺序的自然相遇记录")
    # run_end 在最后一步提交之后追加。仍在进行的运行可能有半行事件。
    trailing = content[boundary:].split(b"\n")[:-1]
    endings = [row for row in events if row["type"] == "run_end"]
    endings.extend(row for line in trailing if (row := json.loads(line))["type"] == "run_end")
    if any(row["run"] != events[0]["run"] or row["valid"] is not True for row in endings):
        raise ValueError("这条自然相遇轨迹已判无效或结尾与开头的运行名不一致")
    return state, events, bool(endings)


def read_snapshots(checkpoint: Path, start: datetime, steps: int):
    """逐步读模拟结果，避开断点之后可能留在磁盘上的未提交文件。"""
    time = start
    stride = None
    for step in range(1, steps + 1):
        name = f"simulate-{time:%Y%m%d-%H%M}.json"
        snap = read_json(checkpoint / name)
        if snap["step"] != step or snap["time"] != time.strftime(TIME_FORMAT):
            raise ValueError(f"{name} 与预期的第 {step} 步时间不一致")
        if stride is None:
            stride = snap["stride"]
        if type(stride) is not int or stride <= 0 or snap["stride"] != stride:
            raise ValueError(f"{name} 的步长不一致或不是正整数")
        percept = snap["agent_base"]["percept"]
        if percept["mode"] != "box" or percept["vision_r"] != VISION_RADIUS:
            raise ValueError(f"{name} 的小镇感知配置不是横纵各 {VISION_RADIUS} 格的方框")
        yield snap
        time += timedelta(minutes=stride)


def is_awake(name: str, resident: dict) -> bool:
    # 与 Agent.is_awake 的结构化判定一致，避免从自然语言动作猜测。
    action = resident["action"]
    if action is None:
        return True
    event = action["event"]
    return event["subject"] != name or (event["predicate"], event["object"]) not in SLEEP_ACTIONS


def count_encounters(snapshots, population: set[str]) -> tuple[Counter, list[dict]]:
    pair_steps = Counter()
    episodes = []
    active = {}
    for snap in snapshots:
        if set(snap["agents"]) != population:
            raise ValueError(f"第 {snap['step']} 步的居民名单发生变化")
        awake = {}
        for name, resident in snap["agents"].items():
            coord = resident["coord"]
            if len(coord) != 2 or any(type(value) is not int for value in coord):
                raise ValueError(f"第 {snap['step']} 步 {name} 的坐标不是两个整数")
            if is_awake(name, resident):
                awake[name] = coord

        current = {}
        for pair in combinations(sorted(awake), 2):
            a, b = pair
            gap = [abs(left - right) for left, right in zip(awake[a], awake[b])]
            if max(gap) > VISION_RADIUS:
                continue
            pair_steps[pair] += 1
            episode = active.get(pair)
            if episode is None:
                episode = {
                    "pair": pair, "first_step": snap["step"], "first_time": snap["time"],
                    "start_coords": {a: awake[a], b: awake[b]}, "start_axis_gaps": gap,
                }
                episodes.append(episode)
            episode["last_step"] = snap["step"]
            current[pair] = episode
        active = current
    return pair_steps, episodes


def heard_annotations(coded: dict | None, run: str, utterances: list[dict]) -> dict[int, bool]:
    if coded is None:
        return {}
    if coded["run"] != run:
        raise ValueError("通知复核文件与运行名不一致")
    by_seq = {row["seq"]: row for row in utterances}
    labels = {}
    seen = set()
    for conversation in coded["conversations"]:
        for annotation in conversation["utterances"]:
            seq = annotation["seq"]
            event = by_seq.get(seq)
            if (seq in seen or event is None or event["conversation_id"] != conversation["conversation_id"]
                    or any(annotation.get(key) != event[key] for key in
                           ("speaker", "listener", "text", "sim_time", "turn", "source"))):
                raise ValueError(f"第 {seq} 条复核记录重复或与原始话语不匹配")
            seen.add(seq)
            topic = annotation["topic"]
            if topic is not None:
                if type(topic) is not bool:
                    raise ValueError(f"第 {seq} 条复核记录的 topic 必须是布尔值或 null")
                labels[seq] = topic
    return labels


def summarize(cohort: set[str], steps: int, pair_steps: Counter,
              episodes: list[dict], utterances: list[dict], labels: dict[int, bool],
              seed: dict | None) -> dict:
    residents = [row for row in utterances if row["source"] == "agent"]
    relevant = [row for row in residents if row["listener"] in cohort]
    missing = [row["seq"] for row in relevant if row["seq"] not in labels]
    heard = {row["listener"] for row in relevant if labels.get(row["seq"]) is True}
    if seed is not None and seed["listener"] in cohort:
        heard.add(seed["listener"])
    pairs = comb(len(cohort), 2)
    return {
        "residents": len(cohort),
        "possible_pairs": pairs,
        "possible_pair_steps": pairs * steps,
        "encounter_episodes": sum(cohort.issuperset(row["pair"]) for row in episodes),
        "co_present_pair_steps": sum(n for pair, n in pair_steps.items() if cohort.issuperset(pair)),
        "resident_conversations": len({row["conversation_id"] for row in relevant if row["speaker"] in cohort}),
        "distinct_notice_listeners": len(heard) if seed is not None and not missing else None,
        "notice_listener_names": sorted(heard) if seed is not None and not missing else None,
        "unreviewed_utterance_seqs": missing,
    }


def measure(checkpoint: Path, baseline: set[str], steps: int | None = None,
            coded: dict | None = None) -> dict:
    state, events, ended = read_committed(checkpoint)
    committed = state["step"]
    steps = committed if steps is None else steps
    if not 0 < steps <= committed:
        raise ValueError(f"请求观察 {steps} 步，但已提交 {committed} 步")
    start = datetime.strptime(events[0]["sim_time"], TIME_FORMAT + ":%S")
    snapshots = read_snapshots(checkpoint, start, steps)
    first = next(snapshots)
    population = set(first["agents"])
    if not baseline or not population.issuperset(baseline):
        raise ValueError("运行名单缺少原 10 人名单中的居民")
    pair_steps, episodes = count_encounters(chain([first], snapshots), population)

    utterances = [row for row in events if row["type"] == "utterance"]
    labels = heard_annotations(coded, events[0]["run"], utterances)
    cutoff = start + timedelta(minutes=steps * first["stride"])
    window = [row for row in utterances if row["sim_time"] < cutoff.strftime(TIME_FORMAT + ":%S")]
    if any(row["listener"] not in population or row["source"] not in {"agent", "scripted"}
           or (row["source"] == "agent" and row["speaker"] not in population) for row in window):
        raise ValueError("话语日志里存在不支持的来源或名单之外的居民")

    seed = state["seed_message"]
    scripted = [row for row in window if row["source"] == "scripted"]
    if seed is None or seed["step"] > steps:
        seed = None
    expected_time = start + timedelta(minutes=(seed["step"] - 1) * first["stride"]) if seed else None
    if (len(scripted) != (1 if seed else 0)
            or (seed and (scripted[0]["speaker"] != seed["source"] or scripted[0]["listener"] != seed["listener"]
                          or scripted[0]["text"] != seed["message"]
                          or scripted[0]["sim_time"] != expected_time.strftime(TIME_FORMAT + ":%S")))):
        raise ValueError("播种事件与断点保存的通知配置不一致")

    sample = sorted({0, len(episodes) // 2, len(episodes) - 1}) if episodes else []
    return {
        "run": events[0]["run"], "committed_steps": committed, "steps": steps,
        "valid_end_observed": ended, "vision_radius": VISION_RADIUS,
        "baseline": summarize(baseline, steps, pair_steps, episodes, window, labels, seed),
        "all_residents": summarize(population, steps, pair_steps, episodes, window, labels, seed),
        "coordinate_audit": [episodes[i] for i in sample],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="含 state.json、events.jsonl 和逐步存档的目录")
    parser.add_argument("--steps", type=int, help="只计算前 N 个已提交的步，默认全部已提交步")
    parser.add_argument("--roster", type=Path, default=BASELINE_ROSTER, help="原 10 人名单 JSON")
    parser.add_argument("--coded", type=Path, help="人工复核的话语 JSON（用于统计通知触达）")
    parser.add_argument("--out", type=Path, help="统计 JSON 的输出路径")
    args = parser.parse_args()
    try:
        result = measure(args.checkpoint, set(read_json(args.roster)["personas"]), args.steps,
                         read_json(args.coded) if args.coded else None)
        payload = json.dumps(result, indent=2, ensure_ascii=False)
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
