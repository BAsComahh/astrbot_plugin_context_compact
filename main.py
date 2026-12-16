"""手动压缩上下文。"""

from astrbot.api import AstrBotConfig, star
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.core.star.filter.command import GreedyStr

from .commands import CompressCommands


class Main(star.Star):
    def __init__(self, context: star.Context, config: AstrBotConfig | None = None) -> None:
        super().__init__(context)
        self.compress_c = CompressCommands(context, config if config is not None else {})

    @filter.command("compress", alias={"compact"})
    async def compress(self, event: AstrMessageEvent, args: GreedyStr) -> None:
        """compact 5 保留五轮。支持 标准、聊天、工作、清理、预览、设置、帮助。"""
        await self.compress_c.compress(event, args)
