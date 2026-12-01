import random
import unittest

from core.interfaces import TurnMessage
from .attribute_choice import attribute_choice_reply


def user(text):
    return TurnMessage("user", text)


def assistant(text):
    return TurnMessage("assistant", text)


class AttributeChoiceTests(unittest.TestCase):
    def test_joint_properties_from_compact_descriptions(self):
        data = [user("三种卡片如下：岩川是金边横排，星川是银边竖排，石榆是金边竖排。"),
                assistant("岩川也许是竖排。"), user("我原来要横排那款，帮我指一下。"),
                assistant("可能是星川。")]
        self.assertEqual(attribute_choice_reply(data, "现在我要金边的，还得竖排。两个条件都满足的是哪一项？"), "石榆。")
        self.assertEqual(attribute_choice_reply(data, "我要金边，不要横排，只说名字。"), "石榆。")

    def test_named_keys_and_missing_fact(self):
        data = [user("候选：岩川：口味=清淡/包装=玻璃；星川：口味=浓郁/包装=纸；石榆：口味=清淡/包装=纸。")]
        self.assertEqual(attribute_choice_reply(data, "我要口味=清淡，还要包装=纸。"), "石榆。")
        self.assertEqual(attribute_choice_reply(data, "我要口味=清淡，不要包装=玻璃，只说名称。"), "石榆。")
        incomplete = [user("甲：口味=清淡/包装=玻璃；乙：口味=清淡/重量=小。")]
        self.assertIsNone(attribute_choice_reply(incomplete, "我要口味=清淡，不要包装=玻璃。"))
        self.assertIsNone(attribute_choice_reply(incomplete, "我要口味=清淡，还要包装=玻璃。"))

    def test_closed_tag_inventory_supports_arbitrary_terms_and_exclusions(self):
        h = [user("青牙的标签是回绕、缓冲；水棱的标签是回绕、折返；暗石的标签是折返、缓冲。")]
        self.assertEqual(attribute_choice_reply(h, "我要折返的且要缓冲的，只要名字。"), "暗石。")
        self.assertEqual(attribute_choice_reply(h, "我要回绕，不要折返。"), "青牙。")
        self.assertEqual(attribute_choice_reply(h, "我要回绕且缓冲且折返。"), "没有一项同时满足这些条件。")
        self.assertEqual(attribute_choice_reply(h, "我要折返。"), "水棱、暗石都符合条件。请再给一个筛选条件。")
        self.assertIsNone(attribute_choice_reply(h, "我要折返的，请用英文回答。"))
        # A generic description is not an exhaustive list of omitted properties.
        self.assertIsNone(attribute_choice_reply([user("青牙是回绕；水棱是折返。")], "不要缓冲。"))

    def test_negation_has_evidence_and_exact_name_filter(self):
        data = [user("松络是有盖、圆形；溪西是无盖、圆形；青浪是无盖、方形。")]
        self.assertEqual(attribute_choice_reply(data, "我要圆形，不要有盖。"), "溪西。")
        self.assertEqual(attribute_choice_reply(data, "不要松络，还要圆形。"), "溪西。")
        self.assertIsNone(attribute_choice_reply(data, "我要圆形，不要带拉链。"))
        self.assertIsNone(attribute_choice_reply([user("丹庭是双色、圆形；长溪是蓝色、圆形。")], "我要圆形，不要蓝色。"))

    def test_additive_followup_and_explicit_correction(self):
        data = [user("候选：青团：色调=暖/材质=纸；深林：色调=冷/材质=纸；平湖：色调=冷/材质=陶。"),
                user("我要色调=暖，还要材质=纸。"), assistant("我猜你喜欢陶。")]
        self.assertEqual(attribute_choice_reply(data, "改成色调=冷，其他条件不变。"), "深林。")
        narrowed = data[:1] + [user("我要色调=冷。")]
        self.assertEqual(attribute_choice_reply(narrowed, "还要材质=陶。"), "平湖。")
        self.assertIsNone(attribute_choice_reply(narrowed, "改成材质=陶，其余不变。"))
        self.assertIsNone(attribute_choice_reply(data[:1], "还要材质=陶。"))

    def test_catalog_must_come_from_user_and_recent_topic(self):
        source = "冬隅：材质=铝/结构=方形；禾浦：材质=钢/结构=圆形。"
        q = "我要材质=钢，还要结构=圆形。"
        self.assertIsNone(attribute_choice_reply([assistant(source)], q))
        self.assertIsNone(attribute_choice_reply([user(source), user("先说说海边的天气。")], q))
        new = "溪谷：材质=铝/结构=圆形；林台：材质=钢/结构=圆形。"
        self.assertEqual(attribute_choice_reply([user(source), user(new)], q), "林台。")
        self.assertEqual(attribute_choice_reply([], new + q), "林台。")

    def test_fact_revisions_require_explicit_user_reliable_source_and_known_field(self):
        data = [user("两个印章：长风：墨色:黑,材质:陶；梨枝：墨色:金,材质:陶。")]
        query = "我要金的，还要陶的。"
        self.assertEqual(attribute_choice_reply(data + [assistant("长风的墨色改为金。")], query), "梨枝。")
        changed = data + [user("更正一下：长风的墨色改成金。")]
        self.assertEqual(attribute_choice_reply(changed, query), "长风、梨枝都符合条件。请再给一个筛选条件。")
        self.assertEqual(attribute_choice_reply(data, "更正：梨枝的墨色应为黑。我要墨色=金。"), "没有一项同时满足这些条件。")
        for uncertain in ("长风的墨色可能改成金。", "东庭的墨色改成金。", "长风的重量改成金。"):
            self.assertIsNone(attribute_choice_reply(data + [user(uncertain)], query))

    def test_ambiguous_unrelated_and_extra_requirements(self):
        data = [user("甲：质地=软/外形=圆；乙：质地=软/外形=方。")]
        self.assertEqual(attribute_choice_reply(data, "我要质地=硬。"), "没有一项同时满足这些条件。")
        self.assertEqual(attribute_choice_reply(data, "我要质地=软。"), "甲、乙都符合条件。请再给一个筛选条件。")
        self.assertEqual(attribute_choice_reply(data, "我要外形=圆，还要外形=方。"), "没有一项同时满足这些条件。")
        for question in ("我要外形=方那款防水的。", "我要质地=软，哪个易清洗？", "我要外形=方，哪个有香味？",
                         "我要质地=硬，还要完全防尘。", "我要质地=软，或者外形=方。",
                         "我要质地=软，还要外形=方，解释你的理由。", "换个话题，我要外形=方。",
                         "我要比较甲和乙。", "引用“我要质地=软”。", "我要质地=软，还要更轻的。"):
            with self.subTest(question=question):
                self.assertIsNone(attribute_choice_reply(data, question))
        self.assertIsNone(attribute_choice_reply([user("甲也许是红色，乙是蓝色。")], "我要蓝色。"))
        self.assertIsNone(attribute_choice_reply([user("甲是红色，甲是蓝色。")], "我要蓝色。"))


    def test_randomly_renamed_and_reordered_positive_negative_rosters(self):
        rng = random.Random(7291)
        names = ["潮门", "苇塘", "近泉", "A7", "北街-3", "柳叶", "西塔", "东岗"]
        for _ in range(64):
            rows = [(name, rng.choice((0, 1)), rng.choice((0, 1))) for name in rng.sample(names, 4)]
            rng.shuffle(rows)
            descriptions = [name + ("可悬挂" if hanging else "不可悬挂") + rng.choice(("但", "且", "又"))
                            + ("支持翻页" if paged else "不支持翻页") for name, hanging, paged in rows]
            source = "，".join(descriptions) + "。"
            q = "我需要能够悬挂的，还要翻页。符合的都报出来。"
            matches = [name for name, hanging, paged in rows if hanging and paged]
            self.assertEqual(attribute_choice_reply([user(source), assistant("我猜刚才没说清。")], q),
                             "、".join(matches) + "。" if matches else "没有一项同时满足这些条件。", source)

    def test_feature_time_alias_and_negation(self):
        h = [user("冬崖今天可借但不可摸；桥原明天可借且能摸；青台今日可借且可摸。")]
        self.assertIn("还缺少桥原的", attribute_choice_reply(h, "我要今日能借又可触碰。"))
        supplied = [user("冬崖今天可借但不可摸；桥原今日不可借但能摸；青台今日可借且可摸。")]
        self.assertEqual(attribute_choice_reply(supplied, "我要今日能借又可触碰。"), "青台。")
        h = [user("东枝可折叠但不能上锁；垄坡能够上锁且不可折叠；南井可折叠且可上锁。")]
        self.assertEqual(attribute_choice_reply(h, "我需要能折的，又能锁住。"), "南井。")
        correction = "南井的锁刚失灵了，其他两个不变。现在要能折又能锁住，结论呢？"
        self.assertEqual(attribute_choice_reply(h, correction), "没有一项同时满足这些条件。")
        self.assertIsNone(attribute_choice_reply(h, "南井的扣子刚坏了。现在要能折又能锁住。"))

    def test_shared_owners_and_equivalent_exclusive_query(self):
        h = [user("露台和谷安当晚出场同时支持灯光和解说；青津当晚出场但只做灯光；锦楼两项都做但不出场。")]
        self.assertEqual(attribute_choice_reply(h, "排除不出场的，我需要有解说又有灯光。符合的都报出来。"), "露台、谷安。")
        h = [user("玖川有丝带和水纹，园南只有丝带，汉津两样都没有，岳北只有水纹。")]
        self.assertEqual(attribute_choice_reply(h, "我要在水纹和丝带中恰好占一项。哪些符合？"), "园南、岳北。")

    def test_intersect_inclusive_and_exclusive_measured_ranges(self):
        rng = random.Random(506)
        for _ in range(28):
            named = list(zip(("丹湾", "夏岗", "北平"), rng.sample(range(8, 89), 3)))
            rng.shuffle(named)
            low, high = rng.sample(range(7, 90), 2)
            source = "，".join(f"{name}文件{count} KB" for name,count in named) + "。"
            q = f"新要求是文件大于 {low} KB，同时上传上限 {high} KB。按两个都成立有哪份？"
            matches = [name for name,count in named if low < count <= high]
            got = attribute_choice_reply([user(source)], q)
            self.assertEqual(got, "、".join(matches) + "。" if matches else
                             ("没有一项能同时满足这两个范围要求。" if low >= high else "没有一项满足这些范围要求。"))
        data = [user("圆仓文件大于三十 KB，义岸五十 KB。")]
        self.assertIn("具体大小", attribute_choice_reply(data, "文件大于31 KB，同时上传上限50 KB。有哪份？"))
        self.assertIsNone(attribute_choice_reply(data, "文件大于2 MB，同时上传上限50 KB。有哪份？"))
        self.assertIsNone(attribute_choice_reply(data, "文件大于三百五 KB，同时上传上限50 KB。有哪份？"))

    def test_unreported_feature_and_unconfirmed_rule(self):
        h = [user("千碧可收纳且有盖；北巷能收纳且有提环。")]
        self.assertIn("还缺少北巷", attribute_choice_reply(h, "我要可收纳且有盖的。"))
        self.assertIsNone(attribute_choice_reply(h, "换个话题，帮我挑个能收纳的。"))
        h = [user("红峰有纹理且轻，江芒有纹理但重，缘岭无纹理但轻。"), assistant("轻的优先。"),
             user("原来哪项优先？"), assistant("我猜是红峰。")]
        q = "红峰撤下，其他两项不变。沿用原规则，现在选哪项？"
        self.assertIn("确认", attribute_choice_reply(h, q))
        confirmed = [h[0], user("必须轻。有纹理优先。"), user("原来哪项优先？")]
        self.assertEqual(attribute_choice_reply(confirmed, q), "缘岭。")
        check = [user("林白可外借且透光；鹿瓶可外借且透光且磨砂。")]
        self.assertIn("还缺少鹿瓶的", attribute_choice_reply(check, "我要能看到里面的且可借用。"))

    def test_measured_catalog_uses_compatible_dimensions_and_exact_units(self):
        for data, question, expected in (
            ("灯笼长度30厘米，钟摆长度1米，风铃长度29厘米。", "长度大于290毫米，同时长度至多1米。哪些符合？", "灯笼、钟摆。"),
            ("岭北时长60分钟，南溪时长61分钟。", "时长不超过1小时。哪些符合？", "岭北。"),
            ("深泉重量0.5千克，云纹重量510克。", "重量高于500克。哪些符合？", "云纹。"),
            ("云舟容量1升，溪舟容量800毫升。", "容量低于900毫升。哪些符合？", "溪舟。"),
            ("林桥重量1千克，谷间重量2千克。", "时长至多2千克。哪些符合？", None),
            ("林桥时长2分钟，谷间长度2米。", "时长至多3分钟。哪些符合？", None),
        ):
            with self.subTest(question=question):
                self.assertEqual(attribute_choice_reply([user(data)], question), expected)

    def test_unknown_is_open_even_when_field_name_is_known(self):
        rows = "湖心：电源=电池/外壳=木；堂西：电源=待查/外壳=木；南岛：电源=外接/外壳=木。"
        question = "我要电源=电池，还要外壳=木，分别报出已确认的和待核实的。"
        self.assertEqual(attribute_choice_reply([user(rows)], question), "湖心已确认符合。还缺少堂西的条件信息。")
        self.assertEqual(attribute_choice_reply([user(rows.replace("电源=待查", "电源=电池"))], question),
                         "湖心、堂西。")


if __name__ == "__main__":
    unittest.main()
