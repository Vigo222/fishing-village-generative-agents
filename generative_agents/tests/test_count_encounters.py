from datetime import datetime, timedelta
import json

import pytest

from count_encounters import measure


START = datetime(2024, 2, 13, 9, 30)
BASELINE = {"甲", "乙"}
AWAKE = ("此时", "散步")
SLEEPING = ("正在", "睡觉")


def resident(name, coord, action=AWAKE):
    return {
        "coord": coord,
        "action": {"event": {"subject": name, "predicate": action[0], "object": action[1]}},
    }


def snapshot(folder, step, agents):
    time = START + timedelta(minutes=(step - 1) * 10)
    row = {
        "step": step, "time": time.strftime("%Y%m%d-%H:%M"), "stride": 10,
        "agent_base": {"percept": {"mode": "box", "vision_r": 8}}, "agents": agents,
    }
    path = folder / f"simulate-{time:%Y%m%d-%H%M}.json"
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return path


def utterance(seq, step, conversation, speaker, listener, source="agent"):
    time = START + timedelta(minutes=(step - 1) * 10)
    return {
        "type": "utterance", "seq": seq, "sim_time": time.strftime("%Y%m%d-%H:%M:%S"),
        "conversation_id": conversation, "turn": 0, "source": source,
        "speaker": speaker, "listener": listener, "text": "通知",
    }


def run_log(folder, committed_steps, *utterances, trailing=()):
    opening = {"type": "run_start", "seq": 0, "sim_time": "20240213-09:30:00", "run": "pilot", "mode": "natural"}
    rows = [opening, *utterances]
    prefix = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    suffix = b"".join(json.dumps(row).encode("utf-8") + b"\n" for row in trailing)
    (folder / "events.jsonl").write_bytes(prefix + suffix)
    state = {
        "step": committed_steps, "events_bytes": len(prefix),
        "seed_message": {"source": "通知员", "step": 1, "listener": "甲", "message": "通知"},
    }
    (folder / "state.json").write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def test_box_edges_consecutive_steps_reentry_and_sleep(tmp_path):
    for step, coord, action in [
        (1, [8, 8], AWAKE), (2, [8, 8], AWAKE), (3, [9, 8], AWAKE),
        (4, [0, 0], AWAKE), (5, [0, 0], SLEEPING),
        (6, [0, 0], ("is", "sleeping")), (7, [0, 8], AWAKE),
    ]:
        snapshot(tmp_path, step, {"甲": resident("甲", [0, 0]), "乙": resident("乙", coord, action)})
    seed = utterance(1, 1, "seed", "通知员", "甲", "scripted")
    run_log(tmp_path, 7, seed)
    result = measure(tmp_path, BASELINE)

    assert result["baseline"]["encounter_episodes"] == 3
    assert result["baseline"]["co_present_pair_steps"] == 4
    assert result["baseline"]["possible_pair_steps"] == 7
    assert result["baseline"]["distinct_notice_listeners"] == 1
    assert [row["first_step"] for row in result["coordinate_audit"]] == [1, 4, 7]
    assert result["coordinate_audit"][0]["last_step"] == 2
    assert result["coordinate_audit"][0]["start_axis_gaps"] == [8, 8]
    assert result["all_residents"] == result["baseline"]


def test_cohort_denominators_deduplicate_conversations_and_ignore_uncommitted_data(tmp_path):
    for step in range(1, 4):
        snapshot(tmp_path, step, {"甲": resident("甲", [0, 0]), "乙": resident("乙", [2, 2]), "丙": resident("丙", [4, 4])})
    announced = utterance(1, 1, "seed", "通知员", "甲", "scripted")
    core = utterance(2, 1, "core", "甲", "乙")
    outside = utterance(3, 1, "mixed", "甲", "丙")
    reply = utterance(4, 2, "mixed", "丙", "乙")
    orphan = utterance(5, 3, "incomplete", "乙", "丙")
    run_log(tmp_path, 2, announced, core, outside, reply, trailing=[orphan])
    reviewed = {"run": "pilot", "conversations": [
        {"conversation_id": "core", "utterances": [{**core, "topic": False}]},
        {"conversation_id": "mixed", "utterances": [{**outside, "topic": True}, {**reply, "topic": True}]},
    ]}
    result = measure(tmp_path, BASELINE, coded=reviewed)

    assert result["steps"] == 2
    assert result["baseline"]["residents"] == 2
    assert result["baseline"]["encounter_episodes"] == 1
    assert result["baseline"]["co_present_pair_steps"] == 2
    assert result["baseline"]["resident_conversations"] == 1
    assert result["baseline"]["distinct_notice_listeners"] == 2
    assert result["all_residents"]["residents"] == 3
    assert result["all_residents"]["encounter_episodes"] == 3
    assert result["all_residents"]["co_present_pair_steps"] == 6
    assert result["all_residents"]["resident_conversations"] == 2
    assert result["all_residents"]["distinct_notice_listeners"] == 3
    assert measure(tmp_path, BASELINE, steps=1, coded=reviewed)["baseline"]["distinct_notice_listeners"] == 1
    assert measure(tmp_path, BASELINE)["baseline"]["distinct_notice_listeners"] is None
    assert measure(tmp_path, BASELINE)["all_residents"]["unreviewed_utterance_seqs"] == [2, 3, 4]
    with pytest.raises(ValueError, match="已提交 2 步"):
        measure(tmp_path, BASELINE, steps=3, coded=reviewed)
    reviewed["conversations"][0]["utterances"][0]["text"] = "另一条消息"
    with pytest.raises(ValueError, match="与原始话语不匹配"):
        measure(tmp_path, BASELINE, coded=reviewed)


def test_finished_run_and_corrupt_snapshot(tmp_path):
    path = snapshot(tmp_path, 1, {"甲": resident("甲", [0, 0]), "乙": resident("乙", [2, 2])})
    seed = utterance(1, 1, "seed", "通知员", "甲", "scripted")
    end = {"type": "run_end", "seq": 2, "run": "pilot", "valid": True}
    run_log(tmp_path, 1, seed, trailing=[end])
    assert measure(tmp_path, BASELINE)["valid_end_observed"]

    data = json.loads(path.read_text(encoding="utf-8"))
    data["time"] = "20240213-09:20"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="预期的第 1 步时间不一致"):
        measure(tmp_path, BASELINE)

    run_log(tmp_path, 1, seed, trailing=[{**end, "valid": False}])
    with pytest.raises(ValueError, match="已判无效"):
        measure(tmp_path, BASELINE)
