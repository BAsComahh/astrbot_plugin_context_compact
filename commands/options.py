"""配置默认值直接取自面板，清空文本框可恢复预设。"""

import json
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = Path(__file__).resolve().parents[1] / "_conf_schema.json"
DEFAULT = {k: v["default"] for k, v in json.loads(_SCHEMA.read_text(encoding="utf-8-sig")).items()}


@dataclass(frozen=True)
class Options:
    mode: str
    scope: str
    clean_recent: bool
    protect: int
    timeout: int
    target: int
    prompt: str

    @classmethod
    def resolve(cls, config, mode, scope):
        def get(key):
            return config.get(key, DEFAULT[key])

        def number(key, lo, hi):
            value = get(key)
            if isinstance(value, bool) or not str(value).isascii() or not str(value).isdecimal():
                raise ValueError(key)
            if not lo <= int(value) <= hi:
                raise ValueError(key)
            return int(value)

        def flag(key):
            value = get(key)
            if not isinstance(value, bool):
                raise TypeError(key)
            return value

        if mode == "默认":
            mode = get("default_mode")
            if mode not in ("标准", "聊天", "工作"):
                raise ValueError("default_mode")
        target = number("target_chars", 0, 2000)
        prompt = ""
        recent = False
        protect = 0
        if mode == "清理":
            scope = scope or get("cleanup_scope")
            if scope not in ("全部", "工具", "思考"):
                raise ValueError("cleanup_scope")
            protect = number("cleanup_keep_rounds", 0, 50)
        elif mode == "聊天":
            tools = flag("chat_remove_tools")
            thoughts = flag("chat_remove_thoughts")
            scope = {
                (True, True): "全部",
                (True, False): "工具",
                (False, True): "思考",
                (False, False): "",
            }[tools, thoughts]
            recent = flag("chat_clean_recent") and bool(scope)
        else:
            scope = ""
        if mode in ("聊天", "工作"):
            key = "chat_instruction" if mode == "聊天" else "work_instruction"
            prompt = str(get(key) or "").strip() or DEFAULT[key]
            if target:
                prompt += f"\n本次篇幅以这条为准，尽量控制在 {target} 字以内，信息少可更短。"
        return cls(
            mode, scope, recent, protect, number("model_timeout_seconds", 15, 600), target, prompt
        )

    @property
    def label(self):
        if self.mode == "清理":
            return f"清理范围 · {self.scope} · 保护最近 {self.protect} 轮"
        text = f"{self.mode}模式"
        if self.mode == "聊天":
            span = "含保留段" if self.clean_recent else "只清旧段"
            text += f" · 清理{self.scope}（{span}）" if self.scope else " · 不清理"
        if self.target and self.prompt:
            text += f" · 目标 {self.target} 字"
        return text


def describe(config):
    active = Options.resolve(config, "默认", "")
    chat = Options.resolve(config, "聊天", "")
    cleanup = Options.resolve(config, "清理", "")
    if config.get("keep_mode", DEFAULT["keep_mode"]) == "rounds":
        keep = f"最近 {config.get('keep_recent_rounds', DEFAULT['keep_recent_rounds'])} 轮"
    else:
        keep = f"最近约 {float(config.get('keep_recent_ratio', DEFAULT['keep_recent_ratio'])):.0%}"
    return (
        f"手动压缩 · 默认{active.mode} · 保留{keep}\n"
        f"{chat.label}\n单独{cleanup.label}\n"
        f"模型超时 {active.timeout} 秒 · compact 预览 查看本次范围\n"
        "compact 帮助 查看命令。仅查看设置，未改历史。"
    )
