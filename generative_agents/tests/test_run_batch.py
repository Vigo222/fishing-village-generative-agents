"""跑批计划的测试:不联网、不跑仿真。"""

import json
import os
from collections import Counter

import relay
import run_batch
from modules.measure import ExperimentParams, load_seed_message


def test_plan_matches_the_design():
    runs = run_batch.plan_runs()
    assert len(runs) == 260 and len({r.name for r in runs}) == 260
    core = [r for r in runs if r.group == "core"]
    assert len(core) == 240
    cells = Counter((r.model, r.summary_max_chars, r.reflect, r.mode, r.kind) for r in core)
    assert len(cells) == 48 and set(cells.values()) == {5}
    assert all(r.summary_mode == "summary" and r.consolidate and r.agents == 10 for r in core)


def test_messages_rotate_1_2_3_1_2():
    runs = run_batch.plan_runs()
    for r in runs:
        assert r.message_id == "{}_{}".format(r.kind, [1, 2, 3, 1, 2][r.seed - 1])
    with open("data/experiments/messages/messages.json", encoding="utf-8") as f:
        ids = {m["id"] for m in json.load(f)["messages"]}
    assert {r.message_id for r in runs} <= ids


def test_each_control_changes_exactly_one_setting_from_baseline():
    baseline = dict(model="pro", summary_mode="summary", summary_max_chars=100, reflect=True,
                    consolidate=True, mode="natural", kind="hard", agents=10)
    expected = {"verbatim": "summary_mode", "no-consolidate": "consolidate", "agents20": "agents", "gossip": "kind"}
    controls = [r for r in run_batch.plan_runs() if r.group == "control"]
    assert len(controls) == 20
    for r in controls:
        label = r.name[len("ctl-"):r.name.rindex("-seed")]
        diff = [k for k, v in baseline.items() if getattr(r, k) != v]
        assert diff == [expected[label]]


def test_order_is_shuffled_by_seed_and_shared_across_conditions():
    orders = {seed: run_batch.order_for(seed, 10) for seed in run_batch.SEEDS}
    assert all(sorted(o) == sorted(run_batch.roster(10)) for o in orders.values())
    assert len({tuple(o) for o in orders.values()}) == 5
    assert run_batch.order_for(3, 10) == orders[3]
    runs = [r for r in run_batch.plan_runs() if r.seed == 2 and r.group == "core"]
    relay_chain = run_batch.relay_spec(next(r for r in runs if r.mode == "relay"))["chain"]
    natural_first = run_batch.seed_message(next(r for r in runs if r.mode == "natural"))["listener"]
    assert relay_chain == orders[2] and natural_first == orders[2][0]
    assert len(run_batch.order_for(1, 20)) == 20


def test_agents20_control_differs_from_baseline_only_in_headcount():
    runs = {r.name: r for r in run_batch.plan_runs()}
    for seed in run_batch.SEEDS:
        base = runs["core-pro-s100-ron-natural-hard-seed{}".format(seed)]
        big = runs["ctl-agents20-seed{}".format(seed)]
        assert run_batch.seed_message(big) == run_batch.seed_message(base)
        order20 = run_batch.order_for(seed, 20)
        assert order20[:10] == run_batch.order_for(seed, 10)
        assert sorted(order20) == sorted(run_batch.roster(20))


def test_generated_inputs_pass_the_entry_point_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(run_batch, "BATCH_DIR", str(tmp_path))
    runs = run_batch.plan_runs()
    relay_run = next(r for r in runs if r.mode == "relay")
    natural_run = next(r for r in runs if r.name == "ctl-agents20-seed4")
    files = run_batch.write_inputs(relay_run)
    spec = relay.load_spec(files["spec"])
    assert len(spec["chain"]) == 10 and spec["message"] == run_batch.message_text(relay_run.message_id)
    params = json.load(open(files["params"], encoding="utf-8"))
    ExperimentParams.from_dict(params)
    assert params["summary_max_chars"] == relay_run.summary_max_chars
    files = run_batch.write_inputs(natural_run)
    seed = load_seed_message(files["message"])
    assert seed["listener"] in run_batch.roster(20)


def test_commands_and_resume_decisions(tmp_path, monkeypatch):
    monkeypatch.setattr(run_batch, "CKPT", str(tmp_path / "ckpt"))
    monkeypatch.setattr(run_batch, "RELAY_DIR", str(tmp_path / "relay"))
    run = next(r for r in run_batch.plan_runs() if r.name == "core-flash-s30-roff-natural-easy-seed1")
    assert run_batch.progress(run) == ("fresh", 0)
    fresh = run_batch.command(run, 12, "fresh", 0, {"params": "p", "message": "m"})
    assert fresh[fresh.index("--model") + 1] == "deepseek-v4.1-flash-1017"
    assert fresh[fresh.index("--agents") + 1] == ",".join(run_batch.roster(10))

    folder = tmp_path / "ckpt" / run.name
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps({"step": 5}), encoding="utf-8")
    assert run_batch.progress(run) == ("resume", 5)
    resume = run_batch.command(run, 12, "resume", 5, {})
    assert "--resume" in resume and resume[resume.index("--step") + 1] == "7"
    assert not {"--model", "--seed", "--message", "--experiment"} & set(resume)

    with open(folder / "events.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "run_end", "valid": False}) + "\n")
    assert run_batch.progress(run)[0] == "invalid"
    assert run_batch.run_one(run, 12, {}, dry=True)["status"] == "INVALID"


def test_finished_run_with_snapshot_is_done_not_failed(tmp_path, monkeypatch):
    # 跑完的运行也留着 state.json(最后一步的快照),不能因此被判成 resume/FAILED
    monkeypatch.setattr(run_batch, "CKPT", str(tmp_path / "ckpt"))
    run = next(r for r in run_batch.plan_runs() if r.mode == "natural")
    folder = tmp_path / "ckpt" / run.name
    folder.mkdir(parents=True)
    (folder / "state.json").write_text(json.dumps({"step": 12}), encoding="utf-8")
    (folder / "events.jsonl").write_text(json.dumps({"type": "run_end", "valid": True}) + "\n", encoding="utf-8")
    assert run_batch.progress(run) == ("done", 12)
    assert run_batch.run_one(run, 12, {}, dry=True)["status"] == "skip-done"
    # --steps 调大后:标为 done,由 run_one 转成 resume 接着往下跑
    assert run_batch.run_one(run, 24, {}, dry=True)["status"] == "dry-resume"


def test_keys_file_and_only_filter(tmp_path):
    keys = tmp_path / "k.txt"
    keys.write_text("# c\nOPENKODO_API_KEY=a\nSILICONFLOW_API_KEY=\n", encoding="utf-8")
    assert run_batch.load_keys(str(keys)) == {"OPENKODO_API_KEY": "a"}
    picked = run_batch.select(run_batch.plan_runs(), "core-pro-*-relay-*-seed1,ctl-gossip-seed2")
    assert len(picked) == 13
