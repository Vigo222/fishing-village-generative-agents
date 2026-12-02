import pytest

import score
from modules.measure import EventLog, read_events


def test_score_keeps_partial_changes_and_additions_separate(tmp_path):
    facts = [
        {"id": "time", "statement": "这周六上午九点"},
        {"id": "place", "statement": "小广场"},
        {"id": "event", "statement": "旧书交换"},
        {"id": "limit", "statement": "每人最多五本"},
    ]
    original = "这周六上午九点在小广场旧书交换，每人最多五本。"
    text = "周六九点在镇公所办旧书交换，要提前报名。"
    path = tmp_path / "events.jsonl"
    log = EventLog(str(path))
    log.start_run("test", "relay", {})
    log.log("utterance", conversation_id="0", turn=0, speaker="通知员",
            listener="甲", text=original, source="scripted")
    log.log("utterance", conversation_id="1", turn=0, speaker="甲",
            listener="乙", text=text, source="agent")
    log.end_run("test")

    class FakeJudge:
        def completion(self, prompt, *, return_type, caller, callback):
            assert original in prompt and caller == "score_fact"
            if text in prompt:
                decisions = [
                    ("time", "missing", True),
                    ("place", "changed", False),
                    ("event", "retained", False),
                    ("limit", "missing", False),
                ]
                additions = ["要提前报名"]
            else:
                decisions = [(item["id"], "retained", False) for item in facts]
                additions = []
            result = return_type.model_validate({
                "res": {
                    "facts": [{"fact_id": i, "status": s, "partial": p} for i, s, p in decisions],
                    "additions": additions,
                },
            }).res
            assert callback(result.model_copy(update={"facts": result.facts[:-1]})) is None
            assert callback(result.model_copy(update={"facts": [result.facts[0]] * 4})) is None
            return callback(result)

    result = score.score_events(read_events(path), facts, score.make_llm_judge(FakeJudge()))
    assert [row["status"] for row in result["rows"]] == ["missing", "changed", "retained", "missing"]
    assert [row["partial"] for row in result["rows"]] == [True, False, False, False]
    assert result["summary"] == {
        "said": {"present": 1, "changed": 1, "missing": 2, "partial": 1, "total": 4, "retention": 0.25},
    }
    assert result["originals"][0]["seq"] == 1
    assert result["originals"][0]["text"] == original
    assert [row["status"] for row in result["originals"][0]["facts"]] == ["retained"] * 4
    assert result["additions"] == [{
        "seq": 2, "stage": "said", "agent": "甲", "conversation_id": "1",
        "listener": "乙", "contents": ["要提前报名"],
    }]


def test_score_rejects_wrong_fact_ids(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(str(path))
    log.start_run("test", "relay", {})
    log.log("utterance", conversation_id="0", turn=0, speaker="甲",
            listener="乙", text="消息", source="agent")
    log.end_run("test")
    wrong = score.TextJudgment(
        facts=[score.FactJudgment(fact_id="other", status="retained", partial=False)],
        additions=[],
    )
    with pytest.raises(ValueError, match="expected one judgment per fact id"):
        score.score_events(read_events(path), [{"id": "slot", "statement": "消息"}], lambda *args: wrong)
