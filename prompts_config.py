# prompts_config.py

# =========================================================
# 1. 衣類らしさ判定（OODゲート）用プロンプト定義
# ※ ハンガー掛け・平置き・画面いっぱいのアップ構図でも
#    「非衣類（0.1%）」と誤認されるのを防ぐための定義
# =========================================================
CLOTHING_GATE_PROMPTS = {
    "positive": [
        "a photo of a single piece of clothing garment",
        "a photo of clothes hanging on a hanger",
        "a flat lay photo of a folded or spread out garment",
        "a photo of wearable fashion apparel such as a shirt, sweater, jacket, pants, or dress",
        "a close-up photo of clothing fabric, collar, sleeves, or buttons",
    ],
    "negative": [
        "a photo of window curtains, bedsheets, sofa, or room interior furniture",
        "a photo of food, drink, dishes, or a meal",
        "a photo of a text document, chart, book, or computer screen",
        "a photo of an animal, pet, landscape, or outdoor scenery",
        "a photo of electronics, tools, or random household clutter",
    ],
}

# =========================================================
# 2. カテゴリー9グループ専用プロンプト定義（全グループ5文で均等化）
# ※ hypothesis_template="a photo of a {}" と組み合わせるため、
#    "a photo of" を含めない純粋な名詞句で記述
# =========================================================
CATEGORY_9_GROUP_PROMPTS = {
    "Tシャツ・カットソー": [
        "short-sleeve cotton t-shirt",
        "long-sleeve t-shirt or athletic jersey top",
        "crewneck or v-neck casual tee shirt",
        "sleeveless tank top or camisole shirt",
        "casual cotton t-shirt hanging on a hanger or flat lay",
    ],
    "シャツ・ブラウス": [
        "collared button-up shirt",
        "plaid flannel button-down collared shirt",
        "formal dress shirt with collar and buttons",
        "women's woven blouse or tunic shirt",
        "collared button-front shirt hanging on a hanger",
    ],
    "スウェット・ニット": [
        "crewneck pullover sweatshirt",
        "knitted wool or cotton sweater",
        "fleece hoodie or half-zip pullover sweatshirt",
        "buttoned knit cardigan sweater",
        "long-sleeve sweatshirt or knit pullover hanging on a hanger",
    ],
    "ジャケット・アウター": [
        "tailored blazer or suit jacket",
        "zip-up outerwear jacket or windbreaker",
        "winter coat, trench coat, or padded down jacket",
        "denim jacket or leather jacket",
        "heavy outer jacket or coat hanging on a hanger",
    ],
    "パンツ・ボトムス": [
        "pair of full-length trousers or slacks",
        "pair of blue or black denim jeans",
        "pair of chino pants or cargo pants",
        "pair of sweatpants or leggings pants",
        "long pants garment laid flat or hanging",
    ],
    "ショートパンツ": [
        "pair of knee-length cargo or chino shorts",
        "pair of athletic gym shorts",
        "pair of denim short pants",
        "pair of casual summer shorts",
        "short pants garment laid flat",
    ],
    "スカート": [
        "women's pleated skirt",
        "women's flared midi or maxi skirt",
        "women's denim or pencil mini skirt",
        "long or knee-length fabric skirt garment",
        "skirt hanging on a hanger or laid flat",
    ],
    "ワンピース・セットアップ": [
        "women's one-piece dress",
        "sleeveless sundress or evening gown",
        "matching two-piece clothing set or jumpsuit",
        "long tunic dress or shirt dress",
        "one-piece dress hanging on a hanger",
    ],
    "シューズ・バッグ・小物": [
        "pair of sneakers, dress shoes, or sandals",
        "leather handbag, tote bag, or backpack",
        "wristwatch, leather belt, or baseball cap",
        "pair of boots or flip flops",
        "fashion accessory, wallet, scarf, or headwear",
    ],
}

# =========================================================
# 3. 色グループ統合マッピング定義（日本語10グループ）
# ※ ボルドー・ワインレッド・モカ・テラコッタ等の中間色も網羅
# =========================================================
COLOR_GROUP_MAP = {
    # ブラック系
    "black": "ブラック系", "charcoal": "ブラック系", "darkslategray": "ブラック系", "dimgray": "ブラック系",
    "jet black": "ブラック系", "off black": "ブラック系",
    "ブラック": "ブラック系", "黒": "ブラック系", "チャコール": "ブラック系", "スミクロ": "ブラック系",

    # ホワイト系
    "white": "ホワイト系", "aliceblue": "ホワイト系", "antiquewhite": "ホワイト系", "linen": "ホワイト系",
    "seashell": "ホワイト系", "ivory": "ホワイト系", "cream": "ホワイト系", "snow": "ホワイト系", "whitesmoke": "ホワイト系",
    "ホワイト": "ホワイト系", "白": "ホワイト系", "オフホワイト": "ホワイト系", "アイボリー": "ホワイト系", "クリーム": "ホワイト系",

    # グレー系
    "gray": "グレー系", "grey": "グレー系", "darkgray": "グレー系", "lightgray": "グレー系",
    "silver": "グレー系", "gainsboro": "グレー系", "slategray": "グレー系", "lightslategray": "グレー系",
    "ash": "グレー系", "heather gray": "グレー系",
    "グレー": "グレー系", "シルバー": "グレー系", "杢グレー": "グレー系", "ライトグレー": "グレー系",

    # ネイビー系
    "navy blue": "ネイビー系", "navy": "ネイビー系", "midnightblue": "ネイビー系", "darkslateblue": "ネイビー系",
    "indigo": "ネイビー系", "dark blue": "ネイビー系",
    "ネイビー": "ネイビー系", "紺": "ネイビー系", "濃紺": "ネイビー系", "インディゴ": "ネイビー系",

    # ブルー系
    "blue": "ブルー系", "steelblue": "ブルー系", "lightsteelblue": "ブルー系", "deepskyblue": "ブルー系",
    "dodgerblue": "ブルー系", "powderblue": "ブルー系", "lightblue": "ブルー系", "cadetblue": "ブルー系",
    "skyblue": "ブルー系", "royalblue": "ブルー系", "turquoise": "ブルー系", "cyan": "ブルー系",
    "ブルー": "ブルー系", "青": "ブルー系", "水色": "ブルー系", "サックスブルー": "ブルー系",

    # ブラウン・ベージュ系
    "brown": "ブラウン・ベージュ系", "sienna": "ブラウン・ベージュ系", "beige": "ブラウン・ベージュ系",
    "khaki": "ブラウン・ベージュ系", "darkkhaki": "ブラウン・ベージュ系", "wheat": "ブラウン・ベージュ系",
    "burlywood": "ブラウン・ベージュ系", "palegoldenrod": "ブラウン・ベージュ系", "sandybrown": "ブラウン・ベージュ系",
    "navajowhite": "ブラウン・ベージュ系", "rosybrown": "ブラウン・ベージュ系", "tan": "ブラウン・ベージュ系",
    "chocolate": "ブラウン・ベージュ系", "saddlebrown": "ブラウン・ベージュ系", "peru": "ブラウン・ベージュ系",
    "mocha": "ブラウン・ベージュ系", "camel": "ブラウン・ベージュ系", "taupe": "ブラウン・ベージュ系",
    "ブラウン": "ブラウン・ベージュ系", "茶": "ブラウン・ベージュ系", "ベージュ": "ブラウン・ベージュ系",
    "カーキ": "ブラウン・ベージュ系", "キャメル": "ブラウン・ベージュ系", "モカ": "ブラウン・ベージュ系",

    # グリーン系
    "green": "グリーン系", "darkseagreen": "グリーン系", "seagreen": "グリーン系", "darkolivegreen": "グリーン系",
    "mediumaquamarine": "グリーン系", "yellowgreen": "グリーン系", "darkcyan": "グリーン系",
    "olive": "グリーン系", "forestgreen": "グリーン系", "limegreen": "グリーン系", "mint": "グリーン系", "sage": "グリーン系",
    "グリーン": "グリーン系", "緑": "グリーン系", "オリーブ": "グリーン系", "ミント": "グリーン系", "セージ": "グリーン系",

    # レッド・ピンク系（えんじ・ボルドー・ワインレッド含む）
    "red": "レッド・ピンク系", "crimson": "レッド・ピンク系", "firebrick": "レッド・ピンク系",
    "indianred": "レッド・ピンク系", "tomato": "レッド・ピンク系", "orangered": "レッド・ピンク系",
    "hotpink": "レッド・ピンク系", "mistyrose": "レッド・ピンク系", "pink": "レッド・ピンク系",
    "maroon": "レッド・ピンク系", "burgundy": "レッド・ピンク系", "wine": "レッド・ピンク系",
    "darkred": "レッド・ピンク系", "coral": "レッド・ピンク系", "salmon": "レッド・ピンク系",
    "レッド": "レッド・ピンク系", "赤": "レッド・ピンク系", "ピンク": "レッド・ピンク系",
    "ボルドー": "レッド・ピンク系", "ワインレッド": "レッド・ピンク系", "えんじ": "レッド・ピンク系",

    # イエロー・オレンジ系
    "yellow": "イエロー・オレンジ系", "goldenrod": "イエロー・オレンジ系", "orange": "イエロー・オレンジ系",
    "gold": "イエロー・オレンジ系", "mustard": "イエロー・オレンジ系", "amber": "イエロー・オレンジ系",
    "terracotta": "イエロー・オレンジ系", "peach": "イエロー・オレンジ系",
    "イエロー": "イエロー・オレンジ系", "黄": "イエロー・オレンジ系", "オレンジ": "イエロー・オレンジ系",
    "マスタード": "イエロー・オレンジ系", "テラコッタ": "イエロー・オレンジ系",

    # パープル系
    "purple": "パープル系", "mediumpurple": "パープル系", "mediumorchid": "パープル系",
    "plum": "パープル系", "slateblue": "パープル系", "violet": "パープル系", "lavender": "パープル系",
    "magenta": "パープル系", "rebeccapurple": "パープル系",
    "パープル": "パープル系", "紫": "パープル系", "ラベンダー": "パープル系",
}