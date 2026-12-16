"""可选的日常聊天整理。只处理确定结束的轮次，不从自然语言猜测工具或签名。"""

from dataclasses import dataclass

from astrbot.core.agent.context.round_utils import split_into_rounds


@dataclass
class Report:
    tools: int = 0
    images: int = 0
    thoughts: int = 0
    signatures: int = 0
    protected: int = 0

    def describe(self):
        return (
            f"工具结果 {self.tools} 条 · 工具图片 {self.images} 张 · 思考块 {self.thoughts} 个\n"
            f"签名及加密字段 {self.signatures:,} 字符（不等于 token） · 整轮保护 {self.protected} 轮"
        )


def _has_reply(m):
    if m.get("role") != "assistant" or m.get("tool_calls"):
        return False
    content = m.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    return any(p.get("type") == "text" and (p.get("text") or "").strip() for p in content or [])


def _tool_image(p):
    return (
        p.get("type") == "image_url"
        and (p.get("image_url") or {}).get("tool_result_index") is not None
    )


def _signature_size(obj):
    if isinstance(obj, list):
        return sum(_signature_size(x) for x in obj)
    if isinstance(obj, dict):
        return sum(
            len(v)
            if k in ("thought_signature", "thoughtSignature", "encrypted", "reasoning_signature")
            and isinstance(v, str)
            else _signature_size(v)
            for k, v in obj.items()
        )
    return 0


def _assistant(m, report, strip_thought):
    item = m.copy()
    calls = item.pop("tool_calls", None)
    if calls:
        report.signatures += _signature_size(calls)
    if strip_thought or calls:
        for key in (
            "reasoning_content",
            "reasoning_signature",
            "thought_signature",
            "thoughtSignature",
        ):
            if key in item:
                report.signatures += _signature_size({key: item.pop(key)})
        content = item.get("content")
        if isinstance(content, list):
            report.thoughts += sum(p.get("type") == "think" for p in content)
            report.signatures += _signature_size([p for p in content if p.get("type") == "think"])
            item["content"] = [p for p in content if p.get("type") != "think"]
    if not item.get("content") and (calls or item != m):
        return None
    return item


def unsafe_for_summary(history):
    """保留只发了消息尚未收到回复的轮次，避免将半段工具链写入摘要。"""
    return any(
        (turn[0]["role"] == "user" and turn[0].get("_turn_continuation"))
        or (any(m["role"] != "system" for m in turn) and not _has_reply(turn[-1]))
        for turn in split_into_rounds(history)
    )


def clean(history, scope="全部"):
    """保留真实用户追问。工具调用及其返回整组处理，绝不单独拔掉调用签名。"""
    report = Report()
    out = []
    for turn in split_into_rounds(history):
        has_tool = any(m.get("tool_calls") or m["role"] == "tool" for m in turn)
        if not any(m["role"] in ("assistant", "tool") for m in turn):
            out.extend(turn)
            continue
        if (
            turn[0]["role"] != "user"
            or turn[0].get("_turn_continuation")
            or not _has_reply(turn[-1])
            or (scope == "思考" and has_tool)
        ):
            report.protected += 1
            out.extend(turn)
            continue
        for m in turn:
            if m["role"] == "tool":
                report.tools += 1
                continue
            if m["role"] == "assistant" and (scope != "工具" or m.get("tool_calls")):
                m = _assistant(m, report, scope != "工具")
                if m is None:
                    continue
            elif (
                has_tool
                and m["role"] == "user"
                and m.get("_turn_continuation")
                and isinstance(m.get("content"), list)
            ):
                # 同为续轮的真实追加发言也在这里，只去掉能确定来源的工具图片。
                parts = [p for p in m["content"] if not _tool_image(p)]
                if len(parts) != len(m["content"]):
                    report.images += len(m["content"]) - len(parts)
                    if not parts:
                        continue
                    m = {**m, "content": parts}
            out.append(m)
    return out, report
