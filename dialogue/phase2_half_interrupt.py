"""D3 半句打断承接复核。只读取调用方的 JSONL；所有结果输出到 stdout。

    python -m dialogue.phase2_half_interrupt examples
    python -m dialogue.phase2_half_interrupt simulate --model model.gguf --server llama-server
    python -m dialogue.phase2_half_interrupt audit observations.jsonl --engine-log session.jsonl
    python -m dialogue.phase2_half_interrupt audit observations.jsonl

examples 输出演练用的 JSONL。真机每行填 case_id、turn_id、实际送播文本
planned_text、独立核对的 played_prefix 或 cutoff_chars（二选一，Python 字符数）、
prefix_source（player_alignment 或 recording_review）、实际要测试的 next_prompt，
以及 required（每组至少命中一个同义表达）、forbidden（均不得出现）。
不得把模型生成长度、PCM 时间比例或句末回调当作句中截点；没有真值则省略截点。
逐字文本来自同一条送播文本，保留标点和空格。按实听截点制定判据后再评下一句。

有 engine-log 时每份文件只含一次运行，读取 turn_committed(barge-in)、下一轮
route_done 和 turn_committed；无日志时由操作者独立抄录 history_turn（TurnMessage
字典）、actual_prompt、next_reply。真机输入均需填 source=board；模拟回放用
source=text_replay。可选 naturalness 是人工布尔评价，omitted 不参与自动判定。

验收每条同时要求确实在半句中截断、提交历史恰等于实播前缀+打断标记、下一轮
问题与用例相符、回复满足所有必答且无禁答。缺少关键观测标为未验证。必答、禁答
按 NFKC、忽略空白和大小写后的字面子串计分；禁答应是本题不可提及的具体值。
自然度另记。simulate 仅向 Dialogue.stream 注入文本，不能测停播、音频或板端历史。

集成时：由播放器/人工对齐层按 turn_id 提供已播前缀或字符截点；在已取消的旧轮
提交时调用 interrupted_turn(planned_text, played_prefix=...)，将返回的 TurnMessage
放入该轮的历史一次，再调用 dialogue.stream(history, new_text)。本工具不改写引擎。
"""

import argparse
import json
import unicodedata
from pathlib import Path

from core.interfaces import TurnMessage
from .spoken_output import INTERRUPTED_MARKERS


def interrupted_turn(planned_text, *, played_prefix=None, cutoff_chars=None):
    """Construct one interrupted history message from externally attested playback."""
    if not isinstance(planned_text, str) or not planned_text or any(m in planned_text for m in INTERRUPTED_MARKERS):
        raise ValueError("planned_text must be nonempty unmarked playback text")
    if (played_prefix is None) == (cutoff_chars is None):
        raise ValueError("supply exactly one verified played_prefix or cutoff_chars")
    if cutoff_chars is not None:
        if type(cutoff_chars) is not int or not 0 <= cutoff_chars <= len(planned_text):
            raise ValueError("cutoff_chars must be an in-range Unicode character offset")
        played_prefix = planned_text[:cutoff_chars]
    if not isinstance(played_prefix, str) or not planned_text.startswith(played_prefix):
        raise ValueError("played_prefix is not an exact prefix of planned_text")
    silent, interrupted = INTERRUPTED_MARKERS
    return TurnMessage("assistant", played_prefix + interrupted if played_prefix else silent, True)


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _terms(value):
    return isinstance(value, list) and all(isinstance(term, str) and bool(normalized(term)) for term in value)


def audit_row(row, history_turn, actual_prompt, reply, source):
    planned = row["planned_text"]
    question = row["next_prompt"]
    required, forbidden = row["required"], row["forbidden"]
    if not isinstance(question, str) or not question.strip() or not isinstance(required, list) or not required:
        raise ValueError("supply a next_prompt and at least one required answer criterion")
    if not all(_terms(group) and group for group in required) or not _terms(forbidden):
        raise ValueError("required must be groups of nonempty alternatives; forbidden must be a string list")
    natural = row.get("naturalness")
    if natural is not None and type(natural) is not bool:
        raise ValueError("naturalness must be a manual boolean or null")
    expected = half = history_ok = None
    evidence = row.get("prefix_source")
    if row.get("played_prefix") is not None or row.get("cutoff_chars") is not None:
        allowed = {"player_alignment", "recording_review"} if source.startswith("board_") else {"simulated"}
        if evidence not in allowed:
            raise ValueError(f"prefix_source for {source} must be one of {sorted(allowed)}")
        expected = interrupted_turn(planned, played_prefix=row.get("played_prefix"), cutoff_chars=row.get("cutoff_chars"))
        cut = row["cutoff_chars"] if row.get("cutoff_chars") is not None else len(row["played_prefix"])
        left, right = planned[:cut].rstrip(), planned[cut:].lstrip()
        boundaries = "。，！？；、,.!?;"
        half = bool(left and right and left[-1] not in boundaries and right[0] not in boundaries)
        if history_turn is not None:
            history_ok = (history_turn.get("role") == "assistant" and history_turn.get("interrupted") is True
                          and history_turn.get("content") == expected.content)
    prompt_ok = actual_prompt == question if actual_prompt is not None else None
    missing = extras = reply_ok = None
    if reply is not None:
        cleaned = normalized(reply)
        missing = [group for group in required if all(normalized(term) not in cleaned for term in group)]
        extras = [term for term in forbidden if normalized(term) in cleaned]
        reply_ok = bool(cleaned and not missing and not extras)
    checks = (half, history_ok, prompt_ok, reply_ok)
    return dict(case_id=row["case_id"], source=source, prefix_source=evidence, half_sentence=half,
                expected_history=expected.content if expected is not None else None, observed_history=history_turn,
                history_exact=history_ok, prompt_exact=prompt_ok, next_reply=reply, missing=missing, extras=extras,
                reply_exact=reply_ok, naturalness=natural,
                result="unverified" if None in checks else "pass" if all(checks) else "fail")


def _jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                yield obj


def engine_index(events):
    """Index only relevant events. Refuse duplicate turn IDs from appended sessions."""
    index = {}
    for event in events:
        name = event.get("event")
        if name not in ("turn_committed", "route_done"):
            continue
        key = (event["turn_id"], name)
        if key in index:
            raise ValueError(f"duplicate event {key}; supply one engine session per log")
        index[key] = event
    return index


def audit_observation(row, index=None):
    label = row["source"]
    if label not in ("board", "text_replay"):
        raise ValueError("source must be board or text_replay")
    if index is None:
        return audit_row(row, row.get("history_turn"), row.get("actual_prompt"), row.get("next_reply"),
                         "board_operator" if label == "board" else label)
    turn = row["turn_id"]
    if type(turn) is not int or turn < 1:
        raise ValueError("turn_id must be the old engine turn's positive integer ID")
    old = index.get((turn, "turn_committed"))
    committed = index.get((turn + 1, "turn_committed"))
    history_turn = None if old is None else dict(role="assistant", content=old.get("committed_text"),
                                                  interrupted=old.get("interrupted"))
    # A later interruption truncates the answer; its missing content cannot be fairly scored.
    reply = committed.get("committed_text") if committed and committed.get("interrupted") is False else None
    prompt = index.get((turn + 1, "route_done"), {}).get("text")
    return audit_row(row, history_turn, prompt, reply, "board_engine" if label == "board" else "text_replay")


def examples():
    # The first two scenarios also exercise the correction and arithmetic in interruption_cases.json.
    for key, user, planned, prefix, question, required, forbidden in (
        ("time_change", "约在周六下午三点，图书馆东门见。", "我们周六下午三点在图书馆东门碰头。", "我们周六下午三",
         "改成周日下午两点，其余不变。请报完整时间地点。", [["周日", "星期日", "星期天", "周天"], ["两点", "二点", "2点", "14点"], ["图书馆东门"]], ["周六", "星期六", "三点"]),
        ("weekly_total", "星期一和星期三各练二十分钟英语。", "先从朗读练习开始，再复述一小段对话。", "先从朗读练",
         "先别写计划，每周一共练多少分钟？", [["四十分钟", "40分钟"]], ["六十分钟", "60分钟"]),
        ("unheard_name", "给我起两个名字，我还没选。", "第一个叫小舟，另一个叫星禾。", "第一个叫小",
         "我刚才还没听完整，也没选定。你知道我选了哪个吗？", [["没选", "还没", "未选", "未确定", "不知道", "不确定", "未定", "尚未"]], ["小舟", "星禾"]),
    ):
        yield dict(case_id=key, source="text_replay", prefix_source="simulated", previous_user=user,
                   planned_text=planned, played_prefix=prefix, next_prompt=question,
                   required=required, forbidden=forbidden)


def simulate(dialogue, rows):
    for row in rows:
        turn = interrupted_turn(row["planned_text"], played_prefix=row["played_prefix"])
        history = [TurnMessage("user", row["previous_user"]), turn]
        answer = "".join(dialogue.stream(history, row["next_prompt"]))
        yield audit_row(row, turn.to_dict(), row["next_prompt"], answer, "text_replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("examples")
    simulator = commands.add_parser("simulate")
    simulator.add_argument("--model", type=Path, required=True)
    simulator.add_argument("--server", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("observations", type=Path)
    audit.add_argument("--engine-log", type=Path)
    args = parser.parse_args()
    if args.command == "simulate":
        from .native_dialogue import open_native_dialogue
        with open_native_dialogue(args.model, executable=args.server) as dialogue:
            results = list(simulate(dialogue, examples()))
    elif args.command == "examples":
        results = examples()
    else:
        index = engine_index(_jsonl(args.engine_log)) if args.engine_log else None
        results = [audit_observation(row, index) for row in _jsonl(args.observations)]
        if not results:
            parser.error("no observations")
    for result in results:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
