"""商品の写真から「カラー・柄」（Shopify の shopify.color-pattern）を Clef で決める。

CMS の「カラー・柄」が空の商品を無くすためのもの。答えは CMS の選択肢の名前
（ブラック・チェック柄 など。85store-cms の src/shopify/taxonomy.ts の COLOR_PATTERNS）で返す。
- 地の色を 1 つ。はっきりした 2 色目があれば足す。柄（チェック・ストライプなど）があれば足す
- 確からしさが足りない答えは入れない（地の色が決まらなければ、何も入れない）
- 色の質問は app/product_attributes.py と同じ選択肢（販売中の 293 点で 85% が入力済みの値と一致）
"""

from app import product_attributes

# 質問や線引きを変えたら上げる
VERSION = 1
STATE = (
    "古着屋のオンラインストアの商品写真から、商品（服・小物）そのものの色と柄を見る。"
    "背景の壁・床・ハンガー、着ている人のほかの服は見ない"
)
_COLORS = product_attributes.QUESTIONS["color"]["criteria"]
QUESTIONS = {
    "color": {
        "type": "choice",
        "instructions": "いちばん広い面積を占める色（地の色）",
        "criteria": _COLORS,
    },
    "second": {
        "type": "choice",
        "instructions": (
            "地の色の次に広い面積を占める色（柄や切り替えの色）。"
            "小さなロゴ・ボタン・ステッチは数えない"
        ),
        "criteria": {"none": "2 色目は無い（ほぼ 1 色）", **_COLORS},
    },
    "pattern": {
        "type": "choice",
        "instructions": "柄",
        "criteria": {
            "solid": "無地（小さなロゴ・プリント・刺繍だけのものも無地）",
            "check": "チェック・格子柄",
            "stripe": "ストライプ・ボーダー",
            "dot": "ドット・水玉",
            "floral": "花柄",
            "geometric": "幾何学柄・ペイズリー・総柄",
            "camo": "迷彩",
            "animal": "動物の柄（ヒョウ柄など）・動物の絵の総柄",
        },
    },
}
# Clef の選択肢 → CMS の名前
COLOR_NAMES = {
    "black": "ブラック",
    "white": "ホワイト",
    "gray": "グレー",
    "navy": "ネイビーブルー",
    "blue": "ブルー",
    "green": "グリーン",
    "beige": "ベージュ",
    "brown": "ブラウン",
    "red": "レッド",
    "pink": "ピンク",
    "orange": "オレンジ",
    "yellow": "イエロー",
    "purple": "パープル",
}
PATTERN_NAMES = {
    "check": "チェック柄",
    "stripe": "ストライプ",
    "dot": "ドット",
    "floral": "フローラル",
    "geometric": "ジオメトリック",
    "camo": "カモフラージュ",
    "animal": "動物",
}
# これ以上の確からしさの答えだけを使う（2 色目と柄は、無いものを足さないように高めにする）
COLOR_CONFIDENCE = 0.6
SECOND_CONFIDENCE = 0.75
PATTERN_CONFIDENCE = 0.7
# 色を見る写真（区分の優先の順）。アップは地の色を見誤るので使わない
VIEW_ORDER = ["正面", "全体", "背面", "着用", "着用・背面"]
MAX_IMAGES = 2


def pick_images(images: list[dict]) -> list[dict]:
    """色を見る写真を選ぶ（images は [{ label, … }]）。区分が無ければ先頭の 1 枚。"""
    picked = []
    for view in VIEW_ORDER:
        picked += [i for i in images if i.get("label") == view]
    return picked[:MAX_IMAGES] or images[:1]


def compose(answers: dict) -> dict:
    """Clef の答えを、CMS のカラー・柄の名前にする。→ { colors, probs }"""

    def pick(key: str) -> tuple[str | None, float]:
        answer = answers.get(key) or {}
        return answer.get("choice"), float(answer.get("confidence", 0))

    color, color_conf = pick("color")
    second, second_conf = pick("second")
    pattern, pattern_conf = pick("pattern")
    probs = {
        "color": round(color_conf, 3),
        "second": round(second_conf, 3),
        "pattern": round(pattern_conf, 3),
    }
    if color not in COLOR_NAMES or color_conf < COLOR_CONFIDENCE:
        return {"colors": [], "probs": probs, "reason": "地の色が決まりません"}
    colors = [COLOR_NAMES[color]]
    if second in COLOR_NAMES and second != color and second_conf >= SECOND_CONFIDENCE:
        colors.append(COLOR_NAMES[second])
    if pattern in PATTERN_NAMES and pattern_conf >= PATTERN_CONFIDENCE:
        colors.append(PATTERN_NAMES[pattern])
    return {"colors": colors, "probs": probs}


def judge(model, images: list[tuple[bytes, str]]) -> dict:
    """写真（1〜2 枚をまとめて）から、カラー・柄を決める。"""
    return compose(model.ask(STATE, QUESTIONS, images))
