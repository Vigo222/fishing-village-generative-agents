"""跑后打分:只读结构化事件日志(events.jsonl)和事实槽答案表(facts.json)。

对日志里带文本的事件逐条判断事实保留、改错或缺失，另记额外的消息内容。
实验给定的发言单列作原文基准，智能体实际说的话计入转述环节。
判断由评分模型完成(不做关键词匹配);评分模型调用失败则整次打分报错,不出结果。
事实槽只在这里被读取,仿真和接力链都不接触它。

用法: python score.py --events results/relay/<name>/events.jsonl \\
                      --facts data/experiments/example/facts.json --out scores.json
"""

import json
import argparse
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, model_validator

from modules.measure import read_events, SCHEMA_VERSION

# 事件类型 -> 测量环节
STAGES = {
    "utterance": "said",          # 说出口(对听的人来说就是"听到")
    "memory_write": "stored",     # 存进记忆
    "memory_retrieve": "retrieved",  # 说话前取回
    "reflection": "reflected",    # 反思产物
}


class FactJudgment(BaseModel):
    fact_id: str
    status: Literal["retained", "changed", "missing"]
    partial: bool

    @model_validator(mode="after")
    def check_partial(self):
        if self.partial and self.status != "missing":
            raise ValueError("partial applies only to missing details")
        return self


class TextJudgment(BaseModel):
    facts: list[FactJudgment]
    additions: list[str]

    def has_facts(self, fact_ids: set[str]) -> bool:
        return len(self.facts) == len(fact_ids) and {
            fact.fact_id for fact in self.facts
        } == fact_ids


def event_text(event):
    if event["type"] == "memory_retrieve":
        return "\n".join(event["texts"])
    return event["text"]


def event_agent(event):
    return event["speaker"] if event["type"] == "utterance" else event["agent"]


def check_run(events):
    """无效或没跑完的运行不能打分。"""
    if not events or events[0]["type"] != "run_start":
        raise ValueError("event log does not start with run_start")
    if any(e["schema_version"] != SCHEMA_VERSION for e in events):
        raise ValueError("event log schema_version mismatch")
    ends = [e for e in events if e["type"] == "run_end"]
    starts = [e for e in events if e["type"] == "run_start"]
    if len(ends) != len(starts) or events[-1]["type"] != "run_end":
        raise ValueError("run did not finish (missing run_end)")
    if not all(e["valid"] for e in ends):
        raise ValueError("run is marked invalid; it must not be scored")


def score_events(events, facts, judge, stages=None):
    """judge(facts, text, original_texts) -> TextJudgment。"""
    check_run(events)
    stages = set(STAGES.values() if stages is None else stages)
    fact_ids = {fact["id"] for fact in facts}
    if not facts or len(fact_ids) != len(facts):
        raise ValueError("facts must be nonempty and have unique ids")
    original_texts = [
        event["text"] for event in events
        if event["type"] == "utterance" and event["source"] == "scripted"
    ]
    rows = []
    originals = []
    additions = []
    for e in events:
        stage = STAGES.get(e["type"])
        is_original = stage == "said" and e["source"] == "scripted"
        if stage not in stages and not is_original:
            continue
        if e["type"] == "memory_write" and e["conversation_id"] is None:
            continue  # 与对话无关的记忆(日常事件)不在测量范围
        text = event_text(e)
        if text.strip():
            judgment = judge(facts, text, original_texts)
            if not judgment.has_facts(fact_ids):
                raise ValueError(f"event {e['seq']}: expected one judgment per fact id")
            by_id = {fact.fact_id: fact for fact in judgment.facts}
        else:
            judgment = TextJudgment(facts=[], additions=[])
            by_id = {fact_id: FactJudgment(fact_id=fact_id, status="missing", partial=False)
                     for fact_id in fact_ids}
        metadata = {
            "seq": e["seq"], "stage": stage, "agent": event_agent(e),
            "conversation_id": e.get("conversation_id"),
        }
        if "listener" in e:
            metadata["listener"] = e["listener"]
        if is_original:
            original = {**metadata, "stage": "original", "text": text}
            original["facts"] = [by_id[fact["id"]].model_dump() for fact in facts]
            originals.append(original)
            continue
        for fact in facts:
            verdict = by_id[fact["id"]]
            rows.append({
                **metadata, **verdict.model_dump(),
                "present": verdict.status == "retained",
            })
        if judgment.additions:
            additions.append({**metadata, "contents": judgment.additions})
    summary = {}
    for r in rows:
        s = summary.setdefault(r["stage"], {
            "present": 0, "changed": 0, "missing": 0, "partial": 0, "total": 0,
        })
        s["total"] += 1
        s["present"] += r["present"]
        s["changed"] += r["status"] == "changed"
        s["missing"] += r["status"] == "missing"
        s["partial"] += r["partial"]
    for s in summary.values():
        s["retention"] = s["present"] / s["total"]
    return {"originals": originals, "rows": rows, "additions": additions, "summary": summary}


def make_llm_judge(llm):
    template_path = Path(__file__).parent / "data" / "prompts" / "score_fact.txt"
    template = Template(template_path.read_text(encoding="utf-8"))

    class ScoreFactResponse(BaseModel):
        res: TextJudgment

    def judge(facts, text, originals):
        fact_ids = {fact["id"] for fact in facts}
        return llm.completion(
            template.substitute(
                facts=json.dumps(facts, ensure_ascii=False),
                originals=json.dumps(originals, ensure_ascii=False),
                text=json.dumps(text, ensure_ascii=False),
            ),
            return_type=ScoreFactResponse, caller="score_fact",
            callback=lambda result: (
                result if isinstance(result, TextJudgment) and result.has_facts(fact_ids) else None
            ),
        )

    return judge


if __name__ == "__main__":
    from dotenv import load_dotenv, find_dotenv
    from modules.model.llm_model import create_llm_model

    load_dotenv(find_dotenv())
    parser = argparse.ArgumentParser(description="post-run scoring from the event log")
    parser.add_argument("--events", required=True)
    parser.add_argument("--facts", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.facts, "r", encoding="utf-8") as f:
        facts = json.load(f)["facts"]
    with open("data/config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    # 打分模型必须和被测模型不同,否则是模型给自己打分
    llm_config = config["scoring"]["llm"]
    think = config["agent"]["think"]
    tested = {think[k]["model"] for k in ("llm", "llm_fast") if k in think}
    if llm_config["model"] in tested:
        raise SystemExit("scoring model '{}' is also a model under test".format(llm_config["model"]))
    result = score_events(read_events(args.events), facts, make_llm_judge(create_llm_model(llm_config)))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
