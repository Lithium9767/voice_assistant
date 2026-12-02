import unittest
from unittest.mock import patch

from core.interfaces import TurnMessage
from . import local_llm
from .test_local_llm import FakeLlama
from .turn_guidance import remaining_ingredient_request


class RecipeRequestTests(unittest.TestCase):
    def setUp(self):
        self.history = [TurnMessage("user", "我想做一份午饭，手头有南瓜、豌豆和蘑菇。"),
                        TurnMessage("assistant", "可以试试蘑菇汤。"),
                        TurnMessage("user", "说说这道菜的步骤。"),
                        TurnMessage("assistant", "先洗净蘑菇。【被用户打断】", True)]
        self.edit = "我不想放蘑菇，还是只用剩下的两样，给个简短做法。"

    def test_filtered_pantry_is_the_only_food_source_in_the_model_prompt(self):
        hint = remaining_ingredient_request(self.history, self.edit)
        self.assertIn("南瓜、豌豆", hint)
        self.assertIn("午饭", hint)
        self.assertIn("从动手讲到做好", hint)
        self.assertNotIn("蘑菇", hint)
        self.assertNotIn("洗净", hint)

    def test_can_exclude_multiple_ingredients(self):
        h = [TurnMessage("user", "食材是豆腐、冬笋、玉米和胡萝卜。")]
        hint = remaining_ingredient_request(h, "不用冬笋和玉米，剩下的怎么做？")
        self.assertIn("豆腐、胡萝卜", hint)
        self.assertNotIn("玉米", hint)

    def test_ambiguous_or_revised_inventory_and_extra_requirements_delegate(self):
        for h in [[TurnMessage("assistant", "家里有南瓜、豌豆和蘑菇。")],
                  [TurnMessage("user", "手头有南瓜、豌豆或蘑菇。")],
                  [TurnMessage("user", "手头有南瓜、豌豆和蘑菇，限时五分钟。")],
                  [self.history[0], TurnMessage("user", "刚才说错了，手头只有豆角和蘑菇。")],
                  [self.history[0], TurnMessage("user", "要做清淡的，不能放盐。")]]:
            self.assertIsNone(remaining_ingredient_request(h, self.edit))
        for edit in ["我不用豆角，剩下的怎么做？", "不用蘑菇，剩下的三样怎么做？",
                     "不用南瓜，只用剩下的两样，先说下过敏风险再给个做法。",
                     "不是不用蘑菇，剩下的怎么做？", "不用蘑菇，翻译这份菜谱。"]:
            self.assertIsNone(remaining_ingredient_request(self.history, edit), edit)
        self.assertIsNone(remaining_ingredient_request(
            [TurnMessage("user", "手边有相机、镜头和脚架。")], "不用脚架，只用剩下的两样，给个简短做法。"))
        self.assertIsNone(remaining_ingredient_request(
            [TurnMessage("user", "食材是花生、花生酱和莴笋。")], "不用花生，只用剩下的两样，给个简短做法。"))

    def test_normal_stream_calls_model_and_only_rewrites_light_qwen(self):
        for name, rewrite in [("qwen2.5-0.5b-instruct", True), ("qwen2.5-1.5b-instruct", False), ("", False)]:
            fake = FakeLlama([["模型生成的步骤。"]])
            fake.metadata = {"general.name": name, "general.architecture": "qwen2"}
            with patch.object(local_llm, "Llama", return_value=fake):
                backend = local_llm.LocalLlamaDialogue("unused", warmup=False)
            self.assertEqual("".join(backend.stream(self.history, self.edit)), "模型生成的步骤。")
            messages = fake.calls[0]["messages"]
            with self.subTest(model_name=name):
                self.assertEqual(len(messages) == 2, rewrite)
                self.assertEqual("蘑菇" not in messages[-1]["content"], rewrite)
