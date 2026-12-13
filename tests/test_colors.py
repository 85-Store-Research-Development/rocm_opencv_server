from app import colors


def answers(color=("navy", 0.9), second=("none", 0.9), pattern=("solid", 0.9)):
    return {
        key: {"choice": choice, "confidence": confidence}
        for key, (choice, confidence) in {
            "color": color,
            "second": second,
            "pattern": pattern,
        }.items()
    }


def test_solid_color_only():
    assert colors.compose(answers())["colors"] == ["ネイビーブルー"]


def test_second_color_and_pattern():
    out = colors.compose(answers(second=("white", 0.8), pattern=("check", 0.85)))
    assert out["colors"] == ["ネイビーブルー", "ホワイト", "チェック柄"]


def test_unsure_second_and_pattern_are_left_out():
    out = colors.compose(answers(second=("white", 0.6), pattern=("stripe", 0.5)))
    assert out["colors"] == ["ネイビーブルー"]
    # 2 色目が地の色と同じなら足さない
    assert colors.compose(answers(second=("navy", 0.95)))["colors"] == ["ネイビーブルー"]


def test_nothing_when_main_color_is_unsure():
    out = colors.compose(answers(color=("gray", 0.4), pattern=("check", 0.9)))
    assert out["colors"] == [] and out["reason"]
    assert colors.compose({})["colors"] == []


def test_names_are_cms_options():
    # 85store-cms の src/shopify/taxonomy.ts の COLOR_PATTERNS にある名前だけを返す
    options = set(
        "ブラック ホワイト グレー シルバー ベージュ ブラウン レッド ピンク "
        "ローズゴールド オレンジ イエロー グリーン ターコイズ ブルー ネイビーブルー "
        "パープル ストライプ チェック柄 プレード ドット フローラル ジオメトリック "
        "カモフラージュ 動物".split()
    )
    assert set(colors.COLOR_NAMES.values()) | set(colors.PATTERN_NAMES.values()) <= options
    assert set(colors.COLOR_NAMES) == set(colors.QUESTIONS["color"]["criteria"])
    assert set(colors.PATTERN_NAMES) | {"solid"} == set(colors.QUESTIONS["pattern"]["criteria"])


def test_pick_images_prefers_whole_views():
    images = [{"label": "タグのアップ"}, {"label": "着用"}, {"label": "背面"}, {"label": "正面"}]
    assert [i["label"] for i in colors.pick_images(images)] == ["正面", "背面"]
    assert colors.pick_images([{"label": None, "n": 1}, {"label": None, "n": 2}]) == [
        {"label": None, "n": 1}
    ]
    assert colors.pick_images([]) == []
