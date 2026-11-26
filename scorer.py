from collections import Counter
from datetime import datetime
from typing import Dict, Any, List, Optional


class DeclutterScorer:
    """
    断捨離支援AI ルールベース・スコア算出クラス
    （動的正規化 ＋ 同一服重複除外 ＋ 視覚的類似加算 ＋ 着用シーズンオフ補正対応）
    """

    VALID_SEASONS = ["春夏", "秋冬", "オールシーズン"]

    def __init__(
        self,
        wardrobe_items: List[Dict[str, Any]],
        reference_date: Optional[datetime] = None,
    ):
        """
        クローゼット全体の衣類データを受け取り、重複判定用の所持数を集計する
        ※「同じ服（is_same_item=True）」として登録された着用記録は重複カウントから除外する
        """
        self.reference_date = reference_date or datetime.now()
        active_items = [
            item for item in wardrobe_items if not item.get("is_same_item", False)
        ]
        self.color_counts = Counter(item["color"] for item in active_items)
        self.category_counts = Counter(item["category"] for item in active_items)

    @staticmethod
    def get_current_season_period(ref_date: Optional[datetime] = None) -> str:
        """
        基準日から現在の気候シーズン区分を返す
        - 4月〜9月 : 春夏
        - 10月〜3月: 秋冬
        """
        dt = ref_date or datetime.now()
        return "春夏" if 4 <= dt.month <= 9 else "秋冬"

    @classmethod
    def check_off_season(
        cls, item_season: str, ref_date: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        衣類の着用シーズンと現在の季節を照合し、シーズンオフ状態かを判定する
        """
        normalized_season = (
            item_season if item_season in cls.VALID_SEASONS else "オールシーズン"
        )
        current_period = cls.get_current_season_period(ref_date)

        is_off_season = (
            (normalized_season == "春夏" and current_period == "秋冬")
            or (normalized_season == "秋冬" and current_period == "春夏")
        )

        return {
            "item_season": normalized_season,
            "current_period": current_period,
            "is_off_season": is_off_season,
        }

    def check_duplicates(
        self, color: str, category: str, is_same_item: bool = False
    ) -> Dict[str, bool]:
        """
        Q2: 自動取得データから同じ色・カテゴリーが3着以上あるかを判定
        """
        if is_same_item:
            return {
                "has_duplicate_color": False,
                "has_duplicate_category": False,
            }
        return {
            "has_duplicate_color": self.color_counts[color] >= 3,
            "has_duplicate_category": self.category_counts[category] >= 3,
        }

    def get_required_questions(
        self, q1_answer: str, dup_status: Dict[str, bool]
    ) -> List[str]:
        """
        条件分岐に基づき、ユーザーに追加で出題すべき質問（Q3, Q4）を判定する
        """
        questions = ["Q1", "Q5"]

        if q1_answer in ["1年以内", "覚えていない"]:
            questions.append("Q3")

        is_dup = (
            dup_status["has_duplicate_color"] or dup_status["has_duplicate_category"]
        )
        is_long_unused = q1_answer in ["半年以内", "1年以内", "覚えていない"]
        if is_dup or is_long_unused:
            questions.append("Q4")

        return sorted(questions)

    @staticmethod
    def get_judgment_label(score_percent: float) -> str:
        """
        最終スコア（%）から3段階の判定ラベルを返す
        """
        if score_percent >= 70.0:
            return "断捨離推奨"
        elif score_percent >= 50.0:
            return "要検討"
        else:
            return "キープ"

    def calculate_score(
        self, item_info: Dict[str, Any], answers: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        最終スコア（%）、判定ラベル、内訳を算出する（案2：シーズンオフ時間軸補正付き）
        """
        total_score = 0
        max_possible_score = 0
        breakdown = {}

        # ---------------------------------------------------------
        # 1. 一年使っていない（時間軸＋シーズンオフ補正）【必須】
        # ---------------------------------------------------------
        q1_weights = {
            "1週間以内": 0,
            "1か月以内": 10,
            "半年以内": 20,
            "1年以内": 30,
            "覚えていない": 50,
        }
        q1_ans = answers["Q1"]
        raw_q1_pt = q1_weights[q1_ans]

        season_status = self.check_off_season(
            item_info.get("season", "オールシーズン"), self.reference_date
        )
        is_off_season = season_status["is_off_season"]

        # シーズンオフ中の衣類は、着られない期間によるブランクを緩和（-10点、下限0点）
        # ※「覚えていない」は過去シーズンでも未着用のため50点を維持
        if is_off_season and q1_ans in ["1か月以内", "半年以内", "1年以内"]:
            q1_pt = max(0, raw_q1_pt - 10)
            q1_note = f"{q1_ans}・{season_status['item_season']}物オフシーズン補正 -10点"
        else:
            q1_pt = raw_q1_pt
            q1_note = f"{q1_ans}・{season_status['item_season']}"

        total_score += q1_pt
        max_possible_score += 50
        breakdown["Q1_時間軸"] = f"{q1_pt}/50点 ({q1_note})"

        # ---------------------------------------------------------
        # 2. 代用品があるか（自動取得＋視覚的類似度）【必須】
        # ---------------------------------------------------------
        is_same_item = bool(item_info.get("is_same_item", False))
        has_similar = bool(item_info.get("has_similar_candidate", False)) and not is_same_item

        dup_status = self.check_duplicates(
            item_info["color"], item_info["category"], is_same_item=is_same_item
        )

        q2_pt = 0
        q2_max = 30
        if dup_status["has_duplicate_color"]:
            q2_pt += 15
        if dup_status["has_duplicate_category"]:
            q2_pt += 15
        if has_similar:
            q2_pt += 15
            q2_max += 15

        total_score += q2_pt
        max_possible_score += q2_max

        if is_same_item:
            breakdown["Q2_重複状況"] = f"0/{q2_max}点 (同一服記録のため重複除外)"
        else:
            sim_str = ", 類似服:あり(+15)" if has_similar else ""
            breakdown["Q2_重複状況"] = (
                f"{q2_pt}/{q2_max}点 (色重複:{'あり' if dup_status['has_duplicate_color'] else 'なし'}, "
                f"カテゴリ重複:{'あり' if dup_status['has_duplicate_category'] else 'なし'}{sim_str})"
            )

        # ---------------------------------------------------------
        # 3. 見て心が動くか（思い出）【条件分岐】
        # ---------------------------------------------------------
        if q1_ans in ["1年以内", "覚えていない"] and "Q3" in answers:
            q3_weights = {
                "はい": 0,
                "なんとなく": 10,
                "思い出せない": 30,
            }
            q3_ans = answers["Q3"]
            q3_pt = q3_weights[q3_ans]
            total_score += q3_pt
            max_possible_score += 30
            breakdown["Q3_思い出"] = f"{q3_pt}/30点 ({q3_ans})"
        else:
            breakdown["Q3_思い出"] = "スキップ"

        # ---------------------------------------------------------
        # 4. 今持っていなかったらもう一度買うか【条件分岐】
        # ---------------------------------------------------------
        is_dup = (
            dup_status["has_duplicate_color"] or dup_status["has_duplicate_category"]
        )
        is_long_unused = q1_ans in ["半年以内", "1年以内", "覚えていない"]

        if (is_dup or is_long_unused) and "Q4" in answers:
            q4_weights = {
                "はい": 0,
                "迷う": 10,
                "いいえ": 30,
            }
            q4_ans = answers["Q4"]
            q4_pt = q4_weights[q4_ans]
            total_score += q4_pt
            max_possible_score += 30
            breakdown["Q4_再購入意欲"] = f"{q4_pt}/30点 ({q4_ans})"
        else:
            breakdown["Q4_再購入意欲"] = "スキップ"

        # ---------------------------------------------------------
        # 5. この服を着ている自分を想像できるか【必須】
        # ---------------------------------------------------------
        q5_weights = {
            "何通りか想像できる": 0,
            "いつも決まったパターンで着ている": 0,
            "着用イメージが湧かない": 10,
        }
        q5_ans = answers["Q5"]
        q5_pt = q5_weights[q5_ans]
        total_score += q5_pt
        max_possible_score += 10
        breakdown["Q5_着用イメージ"] = f"{q5_pt}/10点 ({q5_ans})"

        final_percentage = round((total_score / max_possible_score) * 100, 1)
        judgment = self.get_judgment_label(final_percentage)

        return {
            "item_id": item_info["id"],
            "total_score": total_score,
            "max_possible_score": max_possible_score,
            "final_score_percent": final_percentage,
            "judgment": judgment,
            "is_off_season": is_off_season,
            "breakdown": breakdown,
        }

    @classmethod
    def recalculate_all(
        cls,
        wardrobe_items: List[Dict[str, Any]],
        reference_date: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        登録順の優劣をなくし、現在の季節と最新のクローゼット構成で全アイテムのスコアを再計算する
        """
        if not wardrobe_items:
            return []

        ref_dt = reference_date or datetime.now()
        scorer = cls(wardrobe_items, reference_date=ref_dt)
        updated_items = []

        for item in wardrobe_items:
            if item.get("season") not in cls.VALID_SEASONS:
                item["season"] = "オールシーズン"
            score_res = scorer.calculate_score(item, item["answers"])
            item["total_score"] = score_res["total_score"]
            item["max_possible_score"] = score_res["max_possible_score"]
            item["final_score_percent"] = score_res["final_score_percent"]
            item["judgment"] = score_res["judgment"]
            item["is_off_season"] = score_res["is_off_season"]
            item["breakdown"] = score_res["breakdown"]
            updated_items.append(item)

        return updated_items

    @staticmethod
    def summarize_wardrobe(wardrobe_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        クローゼット全体の集計（平均スコア、判定別件数）を算出する
        """
        total_count = len(wardrobe_items)
        if total_count == 0:
            return {
                "total_count": 0,
                "average_score": 0.0,
                "counts": {
                    "断捨離推奨": 0,
                    "要検討": 0,
                    "キープ": 0,
                },
            }

        scores = [item["final_score_percent"] for item in wardrobe_items]
        avg_score = round(sum(scores) / total_count, 1)

        counts = {
            "断捨離推奨": sum(
                1 for item in wardrobe_items if item["judgment"] == "断捨離推奨"
            ),
            "要検討": sum(
                1 for item in wardrobe_items if item["judgment"] == "要検討"
            ),
            "キープ": sum(
                1 for item in wardrobe_items if item["judgment"] == "キープ"
            ),
        }

        return {
            "total_count": total_count,
            "average_score": avg_score,
            "counts": counts,
        }