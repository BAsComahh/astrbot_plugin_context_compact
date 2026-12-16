"""Run with python -m unittest discover -s tests in an AstrBot environment."""

import unittest
from copy import deepcopy

from commands.chat import clean, unsafe_for_summary
from commands.compress import parse_args
from commands.options import Options


class CompactTest(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"role": "user", "content": "查一下"},
            {"role": "assistant", "tool_calls": [{"id": "demo", "thought_signature": "sig"}]},
            {"role": "tool", "tool_call_id": "demo", "content": "result"},
            {
                "role": "user",
                "_turn_continuation": True,
                "content": [
                    {"type": "image_url", "image_url": {"tool_result_index": 0}},
                    {"type": "text", "text": "追问"},
                ],
            },
            {"role": "assistant", "content": "查完了"},
        ]

    def test_commands(self):
        self.assertEqual(parse_args("预览 聊天 ５"), (True, 5, "聊天", ""))
        self.assertEqual(parse_args("清理 签名"), (False, None, "清理", "思考"))
        for bad in ("-1", "2.5", "清理 5", "5 5", "聊天 5 错字"):
            with self.assertRaises(ValueError):
                parse_args(bad)

    def test_local_cleanup(self):
        old = deepcopy(self.history)
        kept, stats = clean(self.history)
        self.assertEqual(self.history, old)
        self.assertEqual((stats.tools, stats.images, stats.signatures), (1, 1, 3))
        self.assertEqual(kept[1]["content"], [{"type": "text", "text": "追问"}])
        self.assertEqual(clean(kept)[0], kept)

    def test_protection(self):
        for edge in (self.history[:-1], self.history[:3]):
            self.assertTrue(unsafe_for_summary(edge))
            self.assertEqual(clean(edge)[0], edge)
        self.assertEqual(clean(self.history, "思考")[0], self.history)

    def test_defaults_and_overrides(self):
        self.assertEqual(Options.resolve({}, "默认", "").mode, "标准")
        self.assertEqual(Options.resolve({"default_mode": "工作"}, "聊天", "").mode, "聊天")
        self.assertFalse(Options.resolve({"chat_clean_recent": False}, "聊天", "").clean_recent)
        with self.assertRaises(ValueError):
            Options.resolve({"default_mode": "清理"}, "默认", "")
