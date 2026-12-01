"""暂停与续跑的测试:不联网。"""

import json
import os
import random

import pytest

import relay
from modules.measure import (
    EventLog, LLMCallError, ServiceHTTPError, ServiceUnavailable, read_events, set_event_log,
)
from modules.measure import run_state
from modules.storage import index as index_module
from tests.test_measure_base import SPEC, FakeLLM, _Logger, agent_config  # noqa: F401


class ScriptedLLM(FakeLLM):
    """前 ok_calls 次正常回答,之后一直抛 error。"""

    def __init__(self, ok_calls, error):
        super().__init__()
        self.ok_calls, self.error, self.calls = ok_calls, error, 0

    def _completion(self, prompt, return_type=None, **kwargs):
        self.calls += 1
        if self.calls > self.ok_calls:
            raise self.error
        return super()._completion(prompt, return_type, **kwargs)


X = type("X", (), {"__name__": "X"})


def test_quota_error_stops_at_once():
    llm = ScriptedLLM(0, ServiceHTTPError(429, '{"error":{"code":"model_monthly_limit"}}'))
    with pytest.raises(ServiceUnavailable):
        llm.completion("p", retry=10, return_type=X)
    assert llm.calls == 1


def test_sustained_service_failure_pauses_instead_of_invalidating():
    llm = ScriptedLLM(0, ServiceHTTPError(503, "upstream busy"))
    with pytest.raises(ServiceUnavailable):
        llm.completion("p", retry=4, return_type=X)
    assert llm.calls == 4
    # 请求本身有问题(400)仍按模型调用失败处理,运行作废
    with pytest.raises(LLMCallError):
        ScriptedLLM(0, ServiceHTTPError(400, "bad request")).completion("p", retry=2, return_type=X)


def test_relay_pause_leaves_run_unfinished(tmp_path, agent_config):
    agent_config["experiment"]["reflect"] = False
    out = str(tmp_path / "out")
    llm = ScriptedLLM(3, ServiceHTTPError(429, "insufficient_credits"))
    with pytest.raises(ServiceUnavailable):
        relay.run_relay("t", relay.load_spec(SPEC), agent_config, out, _Logger(), llm, llm)
    events = read_events(out + "/events.jsonl")
    assert not [e for e in events if e["type"] in ("run_end", "llm_failure")]
    assert run_state.run_finished(out + "/events.jsonl") is None


def test_embedding_outage_is_a_service_error(tmp_path, monkeypatch):
    import requests
    from llama_index.core import MockEmbedding

    monkeypatch.setattr(index_module, "OpenAIEmbedding", lambda **kw: MockEmbedding(embed_dim=8))
    monkeypatch.setattr(index_module.index_core, "VectorStoreIndex", _BrokenIndex)
    idx = index_module.LlamaIndex({"provider": "openai", "model": "m", "base_url": "", "api_key": ""})
    _BrokenIndex.error = requests.ConnectionError("no network")
    with pytest.raises(ServiceUnavailable):
        idx.add_node("x", {"create": "", "expire": ""})
    _BrokenIndex.error = ValueError("bug")
    with pytest.raises(RuntimeError) as e:
        idx.add_node("x", {"create": "", "expire": ""})
    assert not isinstance(e.value, ServiceUnavailable)


class _BrokenIndex:
    error = None

    def __init__(self, *a, **kw):
        pass

    def insert_nodes(self, nodes):
        raise self.error


def _make_run(folder):
    os.makedirs(os.path.join(folder, "storage", "甲", "associate"))
    log = set_event_log(EventLog(os.path.join(folder, "events.jsonl")))
    return log


def _write_storage(folder, text):
    with open(os.path.join(folder, "storage", "甲", "associate", "docstore.json"), "w", encoding="utf-8") as f:
        f.write(text)


def _read_storage(folder):
    with open(os.path.join(folder, "storage", "甲", "associate", "docstore.json"), encoding="utf-8") as f:
        return f.read()


def _log_utterance(log, text):
    log.log("utterance", conversation_id="c", turn=0, speaker="a", listener="b", text=text, source="agent")


def test_restore_drops_everything_from_the_unfinished_step(tmp_path):
    folder = str(tmp_path / "run")
    log = _make_run(folder)
    events = log.path
    log.start_run("t", "natural", {})
    _log_utterance(log, "第1步")
    _write_storage(folder, "step1")
    random.seed(7)
    run_state.commit(folder, 1, {"time": "20250213-09:10", "stride": 10, "step": 1}, {"k": 1},
                     events, {"step": 3, "source": "s", "listener": "甲", "message": "m"}, {5: ["乙"]})
    expected_random = [random.random() for _ in range(3)]

    # 第 2 步跑到一半被杀:事件、记忆都已写了一部分,最后一行只写了半截
    _log_utterance(log, "第2步(半截)")
    _write_storage(folder, "step2-partial")
    with open(events, "a", encoding="utf-8") as f:
        f.write('{"schema_version": 1, "seq": 3, "ty')
    # 第 2 步的快照写到一半(state.json 还没换)也不影响
    os.makedirs(os.path.join(folder, "snapshots", "step-000002.tmp"))
    random.random()

    state, config = run_state.restore(folder, events)
    assert state["step"] == 1 and config["step"] == 1
    assert [e["text"] for e in read_events(events) if e["type"] == "utterance"] == ["第1步"]
    assert _read_storage(folder) == "step1"
    assert os.listdir(os.path.join(folder, "snapshots")) == ["step-000001"]
    assert run_state.inject_plan_of(state) == {5: ["乙"]}
    run_state.apply_random_state(state)
    assert [random.random() for _ in range(3)] == expected_random

    # 续写的事件序号接着存档往下排,不重复
    log = set_event_log(EventLog(events))
    _log_utterance(log, "第2步(重跑)")
    log.end_run("t")
    seqs = [e["seq"] for e in read_events(events)]
    assert seqs == list(range(len(seqs)))
    # 恢复可以重复做
    assert run_state.restore(folder, events)[0]["step"] == 1


def test_invalid_run_cannot_be_resumed(tmp_path):
    folder = str(tmp_path / "run")
    log = _make_run(folder)
    log.start_run("t", "natural", {})
    run_state.commit(folder, 0, {"time": {"start": "20250213-09:00"}}, {}, log.path, None, {})
    log.end_run("t", error="LLMCallError: x")
    assert run_state.run_finished(log.path) is False
    with pytest.raises(run_state.CannotResume):
        run_state.restore(folder, log.path)


def test_finished_run_can_be_extended_as_one_segment(tmp_path):
    folder = str(tmp_path / "run")
    log = _make_run(folder)
    log.start_run("t", "natural", {})
    run_state.commit(folder, 2, {"time": "20250213-09:20", "stride": 10}, {}, log.path, None, {})
    log.end_run("t")
    run_state.restore(folder, log.path)
    assert [e["type"] for e in read_events(log.path)] == ["run_start"]
