"""手动压缩。先确定原文边界，复用核心摘要器，再按读取时的版本提交。"""

import asyncio
import json
import re
from dataclasses import dataclass

from astrbot.api import logger
from astrbot.api.event import MessageEventResult
from astrbot.core.agent.context.compressor import LLMSummaryCompressor
from astrbot.core.agent.context.round_utils import split_into_rounds
from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.message import load_messages
from astrbot.core.db.conversation import ConversationConflictError
from astrbot.core.provider.entities import ProviderType
from astrbot.core.utils.session_lock import session_lock_manager

from .chat import clean, unsafe_for_summary
from .options import Options, describe

HELP = (
    "compact 5  ·  默认模式，保留最近 5 轮\n"
    "compact 聊天 5  ·  按设置清理并写聊天备忘\n"
    "compact 工作 5  ·  任务交接，保留最近 5 轮原文\n"
    "compact 标准 5  ·  沿用标准压缩指令\n"
    "compact 清理  ·  只做本地清理，可指定 全部、工具 或 思考\n"
    "compact 预览 清理  ·  查看可清理的内容\n"
    "compact 预览 5  ·  只看范围，不调用模型\n"
    "compact 设置  ·  查看当前策略。也可用 compress\n"
    "轮数填非负整数，0 表示全部总结（保护末尾待回复的消息）。"
)
SUMMARY = "Our previous history conversation summary: "
ACK = "Acknowledged the summary of our previous conversation history."
CHANGED = "处理过程中会话已变动，已放弃写入。"


def parse_args(args):
    parts = args.lower().split()
    preview = bool(parts and parts[0] in ("预览", "preview"))
    if preview:
        parts.pop(0)
    mode = "默认"
    if parts and parts[0] in ("标准", "聊天", "工作", "清理"):
        mode = parts.pop(0)
    if mode == "清理":
        if parts and parts not in (["全部"], ["工具"], ["思考"], ["签名"]):
            raise ValueError("invalid cleanup scope")
        scope = "" if not parts else "思考" if parts[0] == "签名" else parts[0]
        return preview, None, mode, scope
    if not parts:
        return preview, None, mode, ""
    if len(parts) != 1 or not re.fullmatch(r"[0-9０-９]{1,9}", parts[0]):
        raise ValueError("invalid round count")
    return preview, int(parts[0]), mode, ""


def summary_pair(items):
    """仅识别宿主生成的摘要对，避免把旧摘要算成一次真人发言。"""
    return (
        len(items) >= 2
        and items[0].role == "user"
        and isinstance(items[0].content, str)
        and items[0].content.startswith(SUMMARY)
        and items[1].role == "assistant"
        and items[1].content == ACK
    )


@dataclass(frozen=True)
class Plan:
    total: int
    keep: int
    prefix: int
    cut: int
    strategy: str

    @property
    def detail(self):
        return f"共 {self.total} 轮 · 总结 {self.total - self.keep} 轮 · 原文保留 {self.keep} 轮\n{self.strategy}"


class PlannedCompressor(LLMSummaryCompressor):
    """本地预览与实际压缩使用同一分界，摘要内容和多模态处理仍由宿主生成。"""

    def plan(self, messages, before, count, strategy):
        rounds = split_into_rounds(messages)
        prefix = next((i for i, m in enumerate(messages) if m.role != "system"), len(messages))
        starts = [
            i for i, r in enumerate(rounds) if r[0].role == "user" and not r[0]._turn_continuation
        ]
        if starts and summary_pair(rounds[starts[0]]) and len(rounds[starts[0]]) == 2:
            starts.pop(0)
        total = len(starts)
        if count is None:
            old, _ = super()._split_recent_rounds_by_token_ratio(rounds, before)
            count = sum(i >= len(old) for i in starts)
        if messages[-1].role == "user":
            count = max(count, 1)
        keep = min(count, total)
        self.boundary = starts[-keep] if keep else len(rounds)
        cut = sum(len(r) for r in rounds[: self.boundary])
        return Plan(total, keep, prefix, cut, strategy)

    def _split_recent_rounds_by_token_ratio(self, rounds, total_tokens):
        return rounds[: self.boundary], rounds[self.boundary :]


class SummaryProvider:
    """宿主只看文本是否非空。若提供商明确报告截断，不把半截摘要写回。"""

    def __init__(self, provider):
        self.provider = provider
        self.provider_config = provider.provider_config
        self.incomplete = False

    async def text_chat(self, **kwargs):
        response = await self.provider.text_chat(**kwargs)
        raw = getattr(response, "raw_completion", None)

        def field(obj, name):
            return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)

        choices = field(raw, "choices") or field(raw, "candidates") or [None]
        reason = (
            field(choices[0], "finish_reason")
            or field(choices[0], "finishReason")
            or field(raw, "stop_reason")
            or field(raw, "status")
        )
        self.incomplete = (
            str(getattr(reason, "name", reason)).lower()
            in {"length", "max_tokens", "incomplete", "content_filter", "safety", "failed"}
            or bool(getattr(response, "tools_call_name", None))
            or response.role == "tool"
        )
        return response


class CompressCommands:
    def __init__(self, context, plugin_config):
        self.context = context
        self.config = plugin_config
        self.running = set()

    async def compress(self, event, args=""):
        def reply(text):
            event.set_result(MessageEventResult().message(text))

        umo = event.unified_msg_origin
        try:
            cfg = self.context.get_config(umo=umo)
            if (
                event.get_group_id()
                and event.role != "admin"
                and (cfg.get("platform_settings", {}).get("unique_session") is not True)
            ):
                return reply("共享群会话仅限管理员压缩或预览。")
        except Exception:  # noqa: BLE001 - 宿主或平台出错时拒绝操作
            return reply("无法核实会话权限，已取消。")
        if args.strip().lower() in ("设置", "status"):
            try:
                return reply(describe(self.config))
            except (ValueError, TypeError):
                return reply("压缩配置无效，请检查面板中的选项和数值。")
        try:
            preview, count, mode, scope = parse_args(args)
        except ValueError:
            return reply(HELP)
        try:
            options = Options.resolve(self.config, mode, scope)
        except (ValueError, TypeError):
            return reply("压缩配置无效，请检查面板中的选项和数值。未改历史。")
        if umo in self.running:
            return reply("这个会话正在压缩，请稍等，不用重复发送。")
        self.running.add(umo)
        try:
            reply(await self._run(umo, cfg, preview, count, options))
        except ConversationConflictError:
            reply(CHANGED)
        except TimeoutError:
            reply("等待会话或生成摘要超时，已取消压缩。")
        except Exception as exc:  # noqa: BLE001 - 不把提供商异常和会话内容回显到聊天
            logger.error("[ManualCompress] 压缩中止 (%s)", type(exc).__name__)
            reply("压缩未完成，请用 compact 预览 检查范围，或查看插件日志。")
        finally:
            self.running.discard(umo)

    async def _provider(self, umo, pid):
        mgr = self.context.provider_manager
        if pid:
            # 指定模型失效时不把历史悄悄交给另一个模型。
            return await mgr.get_provider_by_id(pid)
        return await mgr.get_using_provider_async(ProviderType.CHAT_COMPLETION, umo=umo)

    async def _run(self, umo, cfg, preview, count, options):
        mode, scope = options.mode, options.scope
        manager = self.context.conversation_manager
        cid = await manager.get_curr_conversation_id(umo)
        if not cid:
            return "当前还没有会话。"
        async with asyncio.timeout(15), session_lock_manager.acquire_lock(umo):
            if await manager.get_curr_conversation_id(umo) != cid:
                return CHANGED
            conv = await manager.get_conversation(umo, cid)
        if not conv or conv.user_id != umo or conv.cid != cid:
            return "找不到当前会话，已取消。"
        try:
            history = json.loads(conv.history or "[]")
            if not isinstance(history, list):
                raise TypeError
            messages = load_messages(history)
        except (ValueError, TypeError, AttributeError):
            return "历史消息格式异常，已中止，未跳过任何消息。"
        if not messages:
            return "当前会话历史为空。"

        counter = EstimateTokenCounter()
        original = counter.count_tokens(messages)
        extra = ""
        if mode == "清理" or options.clean_recent:
            # 复用摘要分轮逻辑，旧摘要和续轮消息都不独占保留名额。
            cut = len(history)
            if options.protect:
                cut = (
                    PlannedCompressor(provider=None)
                    .plan(messages, original, options.protect, "")
                    .cut
                )
            cleaned, report = clean(history[:cut], scope)
            cleaned.extend(history[cut:])
            changed = cleaned != history
            history = cleaned
            messages = load_messages(history)
            extra = "\n" + report.describe()
            if mode == "清理":
                after = counter.count_tokens(messages)
                if not changed:
                    return f"没有可清理的内容，历史不变。未调用模型。\n{options.label}" + extra
                if not preview:
                    await self._save(umo, conv, history, after)
                heading = "清理预览 · 未改历史" if preview else "本地清理完成"
                return (
                    f"{heading} · 未调用模型\n{options.label}\n"
                    f"历史估算 {original:,} → {after:,} tokens" + extra
                )

        defaults = cfg.get("agent", {}).get("config", {}).get("compression") or {}

        def setting(local, key, fallback=None):
            value = self.config.get(local)
            if value is not None and value != "":
                return value
            return defaults.get(key, cfg.get("llm_compress_" + key, fallback))

        if count is not None:
            strategy = f"本次指定最近 {count} 轮，默认设置不变"
        elif setting("keep_mode", "keep_mode", "ratio") == "rounds":
            count = max(0, int(setting("keep_recent_rounds", "keep_recent_rounds", 2)))
            strategy = f"默认保留最近 {count} 轮"
        else:
            strategy = "默认按比例保留"
        ratio = (
            float(setting("keep_recent_ratio", "keep_recent_ratio", 0.15)) if count is None else 0.0
        )
        before = counter.count_tokens(messages)
        instruction = options.prompt or setting("compress_instruction", "instruction")
        strategy = options.label + " · " + strategy
        compressor = PlannedCompressor(
            provider=None,
            keep_recent_ratio=ratio,
            instruction_text=instruction,
            token_counter=counter,
        )
        if options.prompt:
            # 聊天和工作有各自完整的指令，不叠加宿主的项目交接要求。
            compressor.TASK_CONTINUATION_INSTRUCTION = ""
        if count is None:
            strategy += f" {compressor.keep_recent_ratio:.0%}"
        plan = compressor.plan(messages, before, count, strategy)
        if plan.total <= plan.keep:
            tip = "\n若只想去掉工具和思考，可用 compact 清理。" if mode == "聊天" else ""
            return f"当前共 {plan.total} 轮，没有需要总结的旧对话。未调用模型，历史不变。\n{strategy}{tip}"
        if unsafe_for_summary(history[: plan.cut]):
            return "待总结段含未完成或边界不明的轮次，已停止。请增加保留轮数，或使用 compact 预览 清理。"
        if mode == "聊天" and scope and not options.clean_recent:
            # 先按原始历史确定边界。清理后消息条数会改变，重新定位同一组轮次。
            old, report = clean(history[: plan.cut], scope)
            history = old + history[plan.cut :]
            messages = load_messages(history)
            before = counter.count_tokens(messages)
            plan = compressor.plan(messages, before, plan.keep, strategy)
            extra = "\n仅待总结段 · " + report.describe()
        detail = plan.detail
        if options.clean_recent:
            detail = detail.replace("原文保留", "保留正文")
        if preview:
            tail = counter.count_tokens(messages[plan.cut :])
            return (
                f"压缩预览 · 未调用模型，未改历史\n{detail}\n"
                f"当前历史约 {original:,} tokens · 保留轮次约 {tail:,} tokens\n"
                f"待总结历史约 {counter.count_tokens(messages[: plan.cut]):,} tokens，不含摘要指令。\n"
                "实际结果还包括新摘要和开头的系统消息。" + extra
            )
        pid = str(setting("compress_provider_id", "provider_id") or "").strip()
        async with asyncio.timeout(options.timeout):
            provider = await self._provider(umo, pid)
            if not callable(getattr(provider, "text_chat", None)):
                return "压缩模型不可用，请检查模型配置。历史未修改。"
            compressor.provider = SummaryProvider(provider)
            result = await compressor(messages)
            if compressor.provider.incomplete:
                return "模型返回的摘要可能被截断或未完成，原历史已保留。"

        # 核心失败会原样返回输入。只接收由一个有效摘要对和完整原文尾部组成的结果。
        pair = result[plan.prefix : plan.prefix + 2]
        if (
            result is messages
            or not summary_pair(pair)
            or not pair[0].content[len(SUMMARY) :].strip()
            or result[plan.prefix + 2 :] != messages[plan.cut :]
        ):
            return "未获得有效摘要，原历史已保留。"
        # 不用 model_dump 重建保留段，避免丢失工具签名、扩展字段和续轮标记。
        new = history[: plan.prefix] + [m.model_dump() for m in pair] + history[plan.cut :]
        after = counter.count_tokens(load_messages(new))
        if after >= before:
            return f"摘要没有更短（约 {before:,} → {after:,} tokens），原历史已保留。"

        await self._save(umo, conv, new, after)
        return (
            f"🧹 压缩完成 · 估算节省 {(original - after) / original:.1%}\n"
            f"历史约 {original:,} → {after:,} tokens\n{detail}" + extra
        )

    async def _save(self, umo, conv, new, after):
        manager = self.context.conversation_manager
        cid = conv.cid
        # 不在模型调用期间占用聊天锁。即使其他插件不使用会话锁，存储层也会核对版本。
        async with asyncio.timeout(15) as deadline:
            async with session_lock_manager.acquire_lock(umo):
                if await manager.get_curr_conversation_id(umo) != cid:
                    raise ConversationConflictError(CHANGED)
                # 超时仅限等待锁与选择校验，提交过程不做超时取消。
                deadline.reschedule(None)
                revision = conv.revision
                if revision is None:
                    raise ConversationConflictError(CHANGED)
                # 由会话管理器核验所有者及历史版本。暂存时标记为压缩，便于 /ctx
                # 识别。save_history 将暂存的历史和 token 统计一起提交并再校验版本。
                writer = await manager.create_event_writer(
                    conversation_id=cid,
                    unified_msg_origin=umo,
                    expected_revision=revision,
                )
                if writer.head_seq != revision.head_seq:
                    raise ConversationConflictError(CHANGED)
                writer.stage_history(new, reason="compaction", origin="plugin")
                await writer.save_history(new, token_usage=after, origin="plugin")
