from fastapi import FastAPI, File, Form, UploadFile, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, List, Optional
from collections import Counter
from datetime import datetime
import io
import os
import re
import json
import uuid
import hashlib
import secrets
import numpy as np
import cv2
import torch
from PIL import Image, ImageOps
from rembg import remove, new_session
from transformers import pipeline

from scorer import DeclutterScorer
from prompts_config import (
    CLOTHING_GATE_PROMPTS,
    CATEGORY_9_GROUP_PROMPTS,
    COLOR_GROUP_MAP,
)


app = FastAPI()

# static/tutorial/step1.png を /static/tutorial/step1.png で配信できるようにする
os.makedirs("static/tutorial", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================================
# ユーザー別データ保存ディレクトリ＆認証ファイルの定義
# =========================================================
USERS_DATA_DIR = "users_data"
AUTH_FILE = "users_auth.json"
PALETTE_FILE = "color_palette.json"

os.makedirs(USERS_DATA_DIR, exist_ok=True)


# =========================================================
# 認証・ユーザー管理ヘルパー（ソルト付きSHA-256＋トークン認証）
# =========================================================
def validate_user_id(user_id: str) -> bool:
    return bool(re.match(r"^[a-zA-Z0-9_-]{3,32}$", user_id))


def load_auth_db() -> dict:
    if not os.path.exists(AUTH_FILE):
        return {}
    try:
        with open(AUTH_FILE, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return json.loads(content) if content else {}
    except json.JSONDecodeError:
        return {}


def save_auth_db(db: dict) -> None:
    with open(AUTH_FILE, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)


def hash_password(password: str, salt: str) -> str:
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def get_user_paths(user_id: str) -> dict:
    if not validate_user_id(user_id):
        raise HTTPException(status_code=400, detail="不正なユーザーID形式です。")
    base_dir = os.path.join(USERS_DATA_DIR, user_id)
    images_dir = os.path.join(base_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    return {
        "base_dir": base_dir,
        "images_dir": images_dir,
        "wardrobe_file": os.path.join(base_dir, "wardrobe.json"),
        "survey_file": os.path.join(base_dir, "experiment_surveys.json"),
    }


def verify_token_and_get_user(authorization: Optional[str]) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="認証が必要です。ログインしてください。")

    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="認証トークンが空です。")

    db = load_auth_db()
    for user_id, info in db.items():
        if token in info.get("tokens", []):
            return user_id

    raise HTTPException(status_code=401, detail="セッションが無効です。再度ログインしてください。")


def verify_user_token_direct(user_id: str, token: str) -> bool:
    if not validate_user_id(user_id) or not token:
        return False
    db = load_auth_db()
    user_info = db.get(user_id)
    if not user_info:
        return False
    return token in user_info.get("tokens", [])


def map_to_color_group(raw_color: str) -> str:
    if not raw_color or raw_color == "不明":
        return "その他・不明"
    if raw_color.endswith("系") or raw_color == "その他・不明":
        return raw_color
    key = raw_color.strip().lower()
    if key in COLOR_GROUP_MAP:
        return COLOR_GROUP_MAP[key]
    for k, group in COLOR_GROUP_MAP.items():
        if k in key:
            return group
    return "その他・不明"


# =========================================================
# 2. 非衣類ゲート判定＆9グループ＆着用シーズンプロンプト構築
# =========================================================
ALL_GATE_PROMPTS = CLOTHING_GATE_PROMPTS["positive"] + CLOTHING_GATE_PROMPTS["negative"]
CLOTHING_SCORE_THRESHOLD = 0.45

ACCESSORY_PENALTY_WEIGHT = 0.72

ALL_CATEGORY_PROMPTS = []
PROMPT_TO_CATEGORY_GROUP = {}
for group_name, prompts in CATEGORY_9_GROUP_PROMPTS.items():
    for p in prompts:
        ALL_CATEGORY_PROMPTS.append(p)
        PROMPT_TO_CATEGORY_GROUP[p] = group_name

# 案2：着用シーズン推定用プロンプト
SEASON_PROMPTS = {
    "春夏": [
        "lightweight summer short-sleeve clothing or sleeveless top",
        "thin breathable spring and summer shorts or sundress",
        "light linen or thin cotton summer apparel",
    ],
    "秋冬": [
        "thick warm winter coat, down jacket, or wool outerwear",
        "heavy knitted wool sweater, fleece hoodie, or winter cardigan",
        "warm autumn and winter long-sleeve heavy garment",
    ],
    "オールシーズン": [
        "year-round denim jeans, chino trousers, or standard long pants",
        "all-season standard collared shirt, bag, shoes, or everyday accessory",
        "medium-weight versatile clothing worn throughout all seasons",
    ],
}

ALL_SEASON_PROMPTS = []
PROMPT_TO_SEASON = {}
for season_label, prompts in SEASON_PROMPTS.items():
    for p in prompts:
        ALL_SEASON_PROMPTS.append(p)
        PROMPT_TO_SEASON[p] = season_label


def load_color_palette() -> dict:
    if not os.path.exists(PALETTE_FILE):
        print(f"⚠️ 警告: {PALETTE_FILE} が見つかりません。デフォルト値を使用します。")
        return {
            "ホワイト": [245, 245, 245],
            "ブラック": [20, 20, 20],
            "グレー": [128, 128, 128],
            "ネイビー": [120, 50, 20],
            "ブルー": [200, 100, 40],
            "水色": [230, 210, 150],
            "レッド": [40, 40, 200],
            "グリーン": [40, 160, 60],
            "オリーブ": [45, 95, 95],
            "ブラウン": [35, 65, 115],
        }

    with open(PALETTE_FILE, "r", encoding="utf-8") as f:
        palette_data = json.load(f)

    palette_dict = {}
    for color_key, val in palette_data.items():
        display_name = val.get("label_jp", color_key)
        palette_dict[display_name] = val["bgr"]

    return palette_dict


COLOR_PALETTE = load_color_palette()
print("🎨 カラーパレット読み込み完了")
print("👕 外部プロンプト設定ファイル (prompts_config.py) 読み込み完了")

print("⏳ 背景削除モデル (u2net) を読み込み中...")
u2net_session = new_session("u2net")
print("✨ 汎用背景削除モデル (u2net) のロードが完了しました！")

PRIMARY_MODEL_NAME = "google/siglip-base-patch16-224"
FALLBACK_MODEL_NAME = "openai/clip-vit-large-patch14"

print(f"⏳ 高精度画像分類モデル ({PRIMARY_MODEL_NAME}) を読み込み中...")
try:
    clip_classifier = pipeline(
        "zero-shot-image-classification",
        model=PRIMARY_MODEL_NAME,
    )
    print(f"✨ {PRIMARY_MODEL_NAME} のロードが完了しました！")
except Exception as e:
    print(f"⚠️ {PRIMARY_MODEL_NAME} のロードに失敗しました ({e})。{FALLBACK_MODEL_NAME} に切り替えます...")
    clip_classifier = pipeline(
        "zero-shot-image-classification",
        model=FALLBACK_MODEL_NAME,
    )
    print(f"✨ {FALLBACK_MODEL_NAME} のロードが完了しました！")


# =========================================================
# ユーザー別クローゼットデータ（wardrobe.json）読み書きヘルパー
# =========================================================
def load_user_wardrobe(user_id: str) -> list:
    paths = get_user_paths(user_id)
    wardrobe_file = paths["wardrobe_file"]
    if not os.path.exists(wardrobe_file):
        return []
    try:
        with open(wardrobe_file, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return []
            items = json.loads(content)
    except json.JSONDecodeError:
        return []

    for item in items:
        item["color"] = map_to_color_group(item.get("color", "その他・不明"))
        if item.get("season") not in DeclutterScorer.VALID_SEASONS:
            item["season"] = "オールシーズン"
    return items


def save_user_wardrobe(user_id: str, items: list) -> None:
    paths = get_user_paths(user_id)
    with open(paths["wardrobe_file"], "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


# =========================================================
# 画像前処理・解析関数
# =========================================================
def add_padding_for_ai(pil_img: Image.Image, pad_ratio: float = 0.15) -> Image.Image:
    """
    画面いっぱいに写った服のアップ画像でもAIが全体像を認識しやすいよう、
    推論用の一時画像にのみ周囲15%の白い余白を追加する
    """
    w, h = pil_img.size
    pad_w = int(w * pad_ratio)
    pad_h = int(h * pad_ratio)
    return ImageOps.expand(pil_img, border=(pad_w, pad_h, pad_w, pad_h), fill=(255, 255, 255))


def check_is_clothing(img_rgb: Image.Image) -> dict:
    try:
        # 画面いっぱいの構図による誤判定を防ぐため白余白を付与して判定
        padded_img = add_padding_for_ai(img_rgb, pad_ratio=0.15)

        # prompts_config.py の CLOTHING_GATE_PROMPTS は完全な英文フレーズのため
        # hypothesis_template="{}" でそのままモデルに渡す
        preds = clip_classifier(
            padded_img,
            candidate_labels=ALL_GATE_PROMPTS,
            hypothesis_template="{}",
        )
        if not preds:
            return {"is_clothing": True, "clothing_score": 1.0}

        pos_set = set(CLOTHING_GATE_PROMPTS["positive"])
        neg_set = set(CLOTHING_GATE_PROMPTS["negative"])

        pos_scores = [float(p["score"]) for p in preds if p["label"] in pos_set]
        neg_scores = [float(p["score"]) for p in preds if p["label"] in neg_set]

        max_pos = max(pos_scores) if pos_scores else 0.0
        max_neg = max(neg_scores) if neg_scores else 0.0
        total = max_pos + max_neg

        clothing_score = (max_pos / total) if total > 0 else 1.0
        return {
            "is_clothing": clothing_score >= CLOTHING_SCORE_THRESHOLD,
            "clothing_score": round(clothing_score, 4),
        }
    except Exception as e:
        print(f"非衣類ゲート判定エラー: {e}")
        return {"is_clothing": True, "clothing_score": 1.0}


def process_clothing_image(input_image: Image.Image, skip_bg_removal: bool = False) -> Image.Image:
    if skip_bg_removal:
        side = max(input_image.width, input_image.height)
        square_bg = Image.new("RGB", (side, side), (255, 255, 255))
        offset_x = (side - input_image.width) // 2
        offset_y = (side - input_image.height) // 2
        square_bg.paste(input_image, (offset_x, offset_y))
        return square_bg

    rgba_img = remove(input_image, session=u2net_session)
    alpha_np = np.array(rgba_img.split()[3])

    ys, xs = np.where(alpha_np > 10)
    if len(xs) > 0 and len(ys) > 0:
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())

        obj_w = max_x - min_x + 1
        obj_h = max_y - min_y + 1

        pad_x = max(12, int(obj_w * 0.10))
        pad_y = max(12, int(obj_h * 0.10))

        crop_left = max(0, min_x - pad_x)
        crop_top = max(0, min_y - pad_y)
        crop_right = min(rgba_img.width, max_x + pad_x + 1)
        crop_bottom = min(rgba_img.height, max_y + pad_y + 1)

        trimmed_rgba = rgba_img.crop((crop_left, crop_top, crop_right, crop_bottom))
    else:
        trimmed_rgba = rgba_img

    side = max(trimmed_rgba.width, trimmed_rgba.height)
    square_bg = Image.new("RGB", (side, side), (255, 255, 255))
    offset_x = (side - trimmed_rgba.width) // 2
    offset_y = (side - trimmed_rgba.height) // 2
    square_bg.paste(trimmed_rgba, (offset_x, offset_y), mask=trimmed_rgba.split()[3])

    return square_bg


def analyze_clothing_color(img_rgb: Image.Image) -> str:
    np_img = np.array(img_rgb)
    bgr_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)

    mask = ~((bgr_img[:, :, 0] > 245) & (bgr_img[:, :, 1] > 245) & (bgr_img[:, :, 2] > 245))
    valid_pixels = bgr_img[mask]
    if len(valid_pixels) == 0:
        return "ホワイト系"

    valid_hsv = cv2.cvtColor(valid_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    valid_labs = cv2.cvtColor(valid_pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(float)

    group_votes = Counter()

    s_vals = valid_hsv[:, 1]
    v_vals = valid_hsv[:, 2]
    achromatic_mask = s_vals < 35

    if np.any(achromatic_mask):
        ach_v = v_vals[achromatic_mask]
        group_votes["ホワイト系"] += int(np.sum(ach_v >= 175))
        group_votes["ブラック系"] += int(np.sum(ach_v <= 65))
        group_votes["グレー系"] += int(np.sum((ach_v > 65) & (ach_v < 175)))

    chromatic_mask = ~achromatic_mask
    if np.any(chromatic_mask):
        chr_labs = valid_labs[chromatic_mask]
        all_names = list(COLOR_PALETTE.keys())
        palette_labs = np.array([
            cv2.cvtColor(np.array([[COLOR_PALETTE[name]]], dtype=np.uint8), cv2.COLOR_BGR2Lab)[0][0].astype(float)
            for name in all_names
        ])

        chunk_size = 50000
        for start in range(0, len(chr_labs), chunk_size):
            chunk = chr_labs[start:start + chunk_size]
            distances = np.linalg.norm(chunk[:, np.newaxis, :] - palette_labs[np.newaxis, :, :], axis=2)
            min_indices = np.argmin(distances, axis=1)
            counts = np.bincount(min_indices, minlength=len(all_names))
            for idx, cnt in enumerate(counts):
                if cnt > 0:
                    grp = map_to_color_group(all_names[idx])
                    group_votes[grp] += int(cnt)

    if not group_votes:
        return "その他・不明"

    return group_votes.most_common(1)[0][0]


def predict_best_category(img_rgb: Image.Image) -> dict:
    try:
        predictions = clip_classifier(
            img_rgb,
            candidate_labels=ALL_CATEGORY_PROMPTS,
            hypothesis_template="a photo of a {}",
        )
        if not predictions:
            return {"category": "Tシャツ・カットソー", "score": 0.0}

        group_scores = {group_name: 0.0 for group_name in CATEGORY_9_GROUP_PROMPTS.keys()}
        for pred in predictions:
            group_name = PROMPT_TO_CATEGORY_GROUP.get(pred["label"])
            if group_name:
                group_scores[group_name] += float(pred["score"])

        group_scores["シューズ・バッグ・小物"] *= ACCESSORY_PENALTY_WEIGHT

        best_group = max(group_scores, key=group_scores.get)
        best_score = round(group_scores[best_group], 4)

        return {
            "category": best_group,
            "score": best_score,
        }
    except Exception as e:
        print(f"画像分類推論エラー: {e}")
        return {"category": "Tシャツ・カットソー", "score": 0.0}


def predict_best_season(img_rgb: Image.Image, detected_category: str) -> str:
    """
    案2：SigLIP/CLIPのゼロショット分類＋カテゴリー整合性から着用シーズン（春夏 / 秋冬 / オールシーズン）を推定する
    """
    try:
        predictions = clip_classifier(
            img_rgb,
            candidate_labels=ALL_SEASON_PROMPTS,
            hypothesis_template="a photo of a {}",
        )
        if not predictions:
            return "オールシーズン"

        season_scores = {"春夏": 0.0, "秋冬": 0.0, "オールシーズン": 0.0}
        for pred in predictions:
            s_label = PROMPT_TO_SEASON.get(pred["label"])
            if s_label:
                season_scores[s_label] += float(pred["score"])

        # カテゴリーに応じた緩やかな事前バイアス補正
        if detected_category == "ショートパンツ":
            season_scores["春夏"] *= 1.25
        elif detected_category in ["ジャケット・アウター", "スウェット・ニット"]:
            season_scores["秋冬"] *= 1.20
        elif detected_category in ["パンツ・ボトムス", "シューズ・バッグ・小物"]:
            season_scores["オールシーズン"] *= 1.15

        return max(season_scores, key=season_scores.get)
    except Exception as e:
        print(f"着用シーズン推論エラー: {e}")
        return "オールシーズン"


def extract_image_embedding(img_rgb: Image.Image) -> List[float]:
    try:
        inputs = clip_classifier.image_processor(images=img_rgb, return_tensors="pt")
        with torch.no_grad():
            features = clip_classifier.model.get_image_features(**inputs)
            if not isinstance(features, torch.Tensor):
                if hasattr(features, "pooler_output") and features.pooler_output is not None:
                    features = features.pooler_output
                elif hasattr(features, "last_hidden_state"):
                    features = features.last_hidden_state[:, 0, :]
            features = features / features.norm(dim=-1, keepdim=True)
        return features[0].cpu().numpy().tolist()
    except Exception as e:
        print(f"特徴ベクトル抽出エラー: {e}")
        return []


def find_most_similar_item(embedding: List[float], wardrobe: List[dict]) -> Optional[dict]:
    if not embedding or not wardrobe:
        return None

    target_vec = np.array(embedding, dtype=np.float32)
    best_sim = -1.0
    best_item = None
    best_index = -1

    for idx, item in enumerate(wardrobe):
        item_emb = item.get("embedding")
        if not item_emb:
            continue
        cand_vec = np.array(item_emb, dtype=np.float32)
        if target_vec.shape != cand_vec.shape:
            continue

        sim = float(np.dot(target_vec, cand_vec))
        if sim > best_sim:
            best_sim = sim
            best_item = item
            best_index = idx + 1

    if best_item is not None and best_sim >= 0.85:
        return {
            "item_id": best_item["id"],
            "index": best_index,
            "image_url": best_item["image_url"],
            "category": best_item["category"],
            "color": best_item["color"],
            "similarity": round(best_sim, 4),
            "similarity_percent": round(best_sim * 100, 1),
            "is_likely_identical": best_sim >= 0.93,
        }
    return None


# =========================================================
# 認証 API エンドポイント
# =========================================================
class AuthRequest(BaseModel):
    user_id: str
    password: str


@app.post("/auth/register")
async def register_account(req: AuthRequest):
    user_id = req.user_id.strip()
    password = req.password

    if not validate_user_id(user_id):
        return {
            "status": "error",
            "message": "ユーザーIDは3〜32文字の半角英数字・ハイフン(-)・アンダースコア(_)で入力してください。",
        }
    if len(password) < 4:
        return {
            "status": "error",
            "message": "パスワードは4文字以上で設定してください。",
        }

    db = load_auth_db()
    if user_id in db:
        return {
            "status": "error",
            "message": "このユーザーIDはすでに登録されています。別のIDを指定するかログインしてください。",
        }

    salt = secrets.token_hex(16)
    pw_hash = hash_password(password, salt)
    token = secrets.token_urlsafe(32)

    db[user_id] = {
        "salt": salt,
        "password_hash": pw_hash,
        "tokens": [token],
        "created_at": datetime.now().isoformat(),
    }
    save_auth_db(db)
    get_user_paths(user_id)

    return {
        "status": "success",
        "user_id": user_id,
        "token": token,
    }


@app.post("/auth/login")
async def login_account(req: AuthRequest):
    user_id = req.user_id.strip()
    password = req.password

    db = load_auth_db()
    user_info = db.get(user_id)
    if not user_info:
        return {
            "status": "error",
            "message": "ユーザーIDまたはパスワードが正しくありません。",
        }

    expected_hash = hash_password(password, user_info["salt"])
    if not secrets.compare_digest(expected_hash, user_info["password_hash"]):
        return {
            "status": "error",
            "message": "ユーザーIDまたはパスワードが正しくありません。",
        }

    token = secrets.token_urlsafe(32)
    tokens = user_info.get("tokens", [])
    tokens.append(token)
    user_info["tokens"] = tokens[-5:]
    db[user_id] = user_info
    save_auth_db(db)

    return {
        "status": "success",
        "user_id": user_id,
        "token": token,
    }


@app.get("/auth/me")
async def verify_auto_login(authorization: Optional[str] = Header(None)):
    user_id = verify_token_and_get_user(authorization)
    return {
        "status": "success",
        "user_id": user_id,
    }


@app.post("/auth/logout")
async def logout_account(authorization: Optional[str] = Header(None)):
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1].strip()
        db = load_auth_db()
        for user_id, info in db.items():
            if token in info.get("tokens", []):
                info["tokens"] = [t for t in info["tokens"] if t != token]
                save_auth_db(db)
                break
    return {"status": "success"}


# =========================================================
# フロントエンド配信＆保護された画像配信エンドポイント
# =========================================================
@app.get("/")
async def serve_frontend():
    return FileResponse("index.html")


@app.get("/user-images/{user_id}/{filename}")
async def get_user_image(user_id: str, filename: str, token: str = Query("")):
    if not verify_user_token_direct(user_id, token):
        raise HTTPException(status_code=403, detail="この画像へのアクセス権限がありません。")

    safe_filename = os.path.basename(filename)
    paths = get_user_paths(user_id)
    file_path = os.path.join(paths["images_dir"], safe_filename)

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="画像が見つかりません。")

    return FileResponse(file_path)


# =========================================================
# クローゼット操作 API エンドポイント
# =========================================================
class RegisterItemRequest(BaseModel):
    item_id: str
    image_url: str
    color: str
    category: str
    season: str = "オールシーズン"
    answers: Dict[str, str]
    embedding: List[float] = []
    has_similar_candidate: bool = False
    is_same_item: bool = False
    same_as_item_id: Optional[str] = None


@app.post("/analyze-image")
async def analyze_image(
    file: UploadFile = File(...),
    skip_bg_removal: bool = Form(False),
    authorization: Optional[str] = Header(None),
):
    user_id = verify_token_and_get_user(authorization)
    paths = get_user_paths(user_id)

    try:
        contents = await file.read()
        input_image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 1. 非衣類ゲート判定（背景切り抜き前の元画像＋白余白パディングで判定）
        gate_res = check_is_clothing(input_image)
        if not gate_res["is_clothing"]:
            return {
                "status": "not_clothing",
                "clothing_score": gate_res["clothing_score"],
                "message": "衣類・ファッションアイテムが検出されませんでした（衣類判定スコア: "
                           f"{round(gate_res['clothing_score'] * 100, 1)}%）。服が写った画像を選択してください。",
            }

        # 2. 緩やかな背景切り抜き（またはスキップして枠内をそのまま配置）
        processed_bg = process_clothing_image(input_image, skip_bg_removal=skip_bg_removal)

        item_id = f"item_{uuid.uuid4().hex[:8]}"
        filename = f"{item_id}.jpg"
        save_path = os.path.join(paths["images_dir"], filename)
        processed_bg.save(save_path, "JPEG")

        # 3. 色・カテゴリー・着用シーズン・特徴ベクトル抽出
        detected_color = analyze_clothing_color(processed_bg)
        cat_result = predict_best_category(processed_bg)
        detected_category = cat_result["category"]
        detected_season = predict_best_season(processed_bg, detected_category)
        season_status = DeclutterScorer.check_off_season(detected_season)
        embedding = extract_image_embedding(processed_bg)

        current_wardrobe = load_user_wardrobe(user_id)
        similar_item = find_most_similar_item(embedding, current_wardrobe)

        active_items = [it for it in current_wardrobe if not it.get("is_same_item", False)]
        color_counts = dict(Counter(it["color"] for it in active_items))
        category_counts = dict(Counter(it["category"] for it in active_items))

        virtual_wardrobe_diff = current_wardrobe + [{
            "color": detected_color,
            "category": detected_category,
            "season": detected_season,
            "is_same_item": False,
        }]
        scorer_diff = DeclutterScorer(virtual_wardrobe_diff)
        dup_status_if_different = scorer_diff.check_duplicates(
            detected_color, detected_category, is_same_item=False
        )

        dup_status_if_same = {
            "has_duplicate_color": False,
            "has_duplicate_category": False,
        }

        return {
            "status": "success",
            "item_id": item_id,
            "image_url": f"/user-images/{user_id}/{filename}",
            "color": detected_color,
            "category": detected_category,
            "season": detected_season,
            "season_status": season_status,
            "current_season_period": season_status["current_period"],
            "confidence": cat_result["score"],
            "clothing_score": gate_res["clothing_score"],
            "embedding": embedding,
            "similar_item": similar_item,
            "color_counts": color_counts,
            "category_counts": category_counts,
            "dup_status": dup_status_if_different,
            "dup_status_if_different": dup_status_if_different,
            "dup_status_if_same": dup_status_if_same,
        }
    except Exception as e:
        print(f"[{user_id}] 画像解析エラー: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.post("/register-item")
async def register_item(
    req: RegisterItemRequest,
    authorization: Optional[str] = Header(None),
):
    user_id = verify_token_and_get_user(authorization)

    try:
        wardrobe = load_user_wardrobe(user_id)

        normalized_season = (
            req.season
            if req.season in DeclutterScorer.VALID_SEASONS
            else "オールシーズン"
        )

        new_item = {
            "id": req.item_id,
            "image_url": req.image_url,
            "color": map_to_color_group(req.color),
            "category": req.category,
            "season": normalized_season,
            "answers": req.answers,
            "embedding": req.embedding,
            "has_similar_candidate": req.has_similar_candidate,
            "is_same_item": req.is_same_item,
            "same_as_item_id": req.same_as_item_id,
        }
        wardrobe.append(new_item)

        updated_wardrobe = DeclutterScorer.recalculate_all(wardrobe)
        save_user_wardrobe(user_id, updated_wardrobe)

        registered_item = next(item for item in updated_wardrobe if item["id"] == req.item_id)
        clean_registered = {k: v for k, v in registered_item.items() if k != "embedding"}
        summary = DeclutterScorer.summarize_wardrobe(updated_wardrobe)

        return {
            "status": "success",
            "item": clean_registered,
            "summary": summary,
        }
    except Exception as e:
        print(f"[{user_id}] 登録エラー: {str(e)}")
        return {"status": "error", "message": str(e)}


@app.delete("/closet/{item_id}")
async def delete_closet_item(
    item_id: str,
    authorization: Optional[str] = Header(None),
):
    user_id = verify_token_and_get_user(authorization)
    paths = get_user_paths(user_id)

    wardrobe = load_user_wardrobe(user_id)
    target_item = next((item for item in wardrobe if item.get("id") == item_id), None)

    if target_item is None:
        raise HTTPException(status_code=404, detail="指定されたアイテムが見つかりません。")

    image_url = target_item.get("image_url", "")
    if image_url:
        safe_filename = os.path.basename(image_url)
        img_path = os.path.join(paths["images_dir"], safe_filename)
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
            except OSError as e:
                print(f"[{user_id}] 画像ファイル削除警告: {e}")

    remaining_wardrobe = []
    for item in wardrobe:
        if item.get("id") == item_id:
            continue
        if item.get("same_as_item_id") == item_id:
            item["is_same_item"] = False
            item["same_as_item_id"] = None
        remaining_wardrobe.append(item)

    updated_wardrobe = DeclutterScorer.recalculate_all(remaining_wardrobe)
    save_user_wardrobe(user_id, updated_wardrobe)

    clean_items = [
        {k: v for k, v in item.items() if k != "embedding"}
        for item in updated_wardrobe
    ]
    summary = DeclutterScorer.summarize_wardrobe(updated_wardrobe)

    return {
        "status": "success",
        "deleted_id": item_id,
        "total_count": len(clean_items),
        "closet_items": clean_items,
        "summary": summary,
    }


@app.get("/diagnose")
async def diagnose_wardrobe(authorization: Optional[str] = Header(None)):
    user_id = verify_token_and_get_user(authorization)

    wardrobe = load_user_wardrobe(user_id)
    updated_wardrobe = DeclutterScorer.recalculate_all(wardrobe)
    save_user_wardrobe(user_id, updated_wardrobe)

    summary = DeclutterScorer.summarize_wardrobe(updated_wardrobe)
    return {
        "status": "success",
        "summary": summary,
    }


@app.get("/closet")
async def get_closet(authorization: Optional[str] = Header(None)):
    user_id = verify_token_and_get_user(authorization)

    wardrobe = load_user_wardrobe(user_id)
    updated_wardrobe = DeclutterScorer.recalculate_all(wardrobe)
    save_user_wardrobe(user_id, updated_wardrobe)

    clean_items = [
        {k: v for k, v in item.items() if k != "embedding"}
        for item in updated_wardrobe
    ]

    return {
        "status": "success",
        "total_count": len(clean_items),
        "closet_items": clean_items,
    }

class ExperimentSurveyRequest(BaseModel):
    milestone: int            # 5, 10 など
    satisfaction_score: int   # 1〜5


def load_user_surveys(user_id: str) -> list:
    paths = get_user_paths(user_id)
    survey_file = paths["survey_file"]
    if not os.path.exists(survey_file):
        return []
    try:
        with open(survey_file, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return json.loads(content) if content else []
    except json.JSONDecodeError:
        return []


def save_user_surveys(user_id: str, surveys: list) -> None:
    paths = get_user_paths(user_id)
    with open(paths["survey_file"], "w", encoding="utf-8") as f:
        json.dump(surveys, f, ensure_ascii=False, indent=2)


@app.get("/experiment/status")
async def get_experiment_status(authorization: Optional[str] = Header(None)):
    """回答済みのマイルストーン一覧を返す（重複表示防止）"""
    user_id = verify_token_and_get_user(authorization)
    surveys = load_user_surveys(user_id)
    answered_milestones = sorted(list({s.get("milestone") for s in surveys if isinstance(s.get("milestone"), int)}))
    return {
        "status": "success",
        "answered_milestones": answered_milestones,
        "surveys": surveys,
    }


@app.post("/experiment/survey")
async def submit_experiment_survey(
    req: ExperimentSurveyRequest,
    authorization: Optional[str] = Header(None),
):
    """5着・10着時点の納得度アンケートと、その瞬間のクローゼット集計スナップショットを保存"""
    user_id = verify_token_and_get_user(authorization)

    if req.satisfaction_score < 1 or req.satisfaction_score > 5:
        raise HTTPException(status_code=400, detail="satisfaction_scoreは1〜5で指定してください。")

    wardrobe = load_user_wardrobe(user_id)
    updated_wardrobe = DeclutterScorer.recalculate_all(wardrobe)
    summary = DeclutterScorer.summarize_wardrobe(updated_wardrobe)

    surveys = load_user_surveys(user_id)
    record = {
        "milestone": req.milestone,
        "satisfaction_score": req.satisfaction_score,
        "timestamp": datetime.now().isoformat(),
        "snapshot": {
            "total_count": summary.get("total_count", len(updated_wardrobe)),
            "average_score": summary.get("average_score", 0),
            "counts": summary.get("counts", {}),
        },
    }
    surveys.append(record)
    save_user_surveys(user_id, surveys)

    answered_milestones = sorted(list({s.get("milestone") for s in surveys if isinstance(s.get("milestone"), int)}))
    return {
        "status": "success",
        "record": record,
        "answered_milestones": answered_milestones,
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)