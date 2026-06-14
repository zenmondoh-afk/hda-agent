"""Brain B Step 2: 評価エージェント（部長視点）。

Brain B Step 1 (brain_b.py) が生成したイシューツリーを、特定の部長プロファイル視点で
評価する独立スクリプト。Egg #27（面白さ = 補完が起きる量）を判定基準として使う。

フロー:
  ① ConcernCaseGenerator      : 部長プロファイル → 悩みケース 3 個
  ② IssueTreeMatcher          : 各悩みケースを ①〜④ ツリーに当てはめ、関連ノードを抽出
  ③ CompletionSimulator       : 部長視点で何が補完されるか／されないかをシミュレート
  ④ CompletionQualityJudger   : 3 ケース分を一括判定、quality と target_case を出す

実行例:
    py brain_b_step2.py outputs/brain_b_output_xxx.json --profile profiles/sample_manager.json

出力: outputs/brain_b_step2_output_<timestamp>_eggs_<all|none>.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# Windows コンソールの cp932 対策
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except (AttributeError, OSError):
    pass

# 共通機構を借りる（既存ファイルは触らない）
from minimal_brushup import (
    BASE_DIR,
    KNOWLEDGE_DIR,
    KNOWLEDGE_FILES,
    OUTPUT_DIR,
    load_text,
    # 意味チェッカー（卵 #37 + #38）関連
    MEANING_CHECK_ENABLED,
    MEANING_CHECK_MAX_RETRIES,
    _set_meaning_check_log_path,
)
from brain_b import (
    _BrainBAgent,
    _build_brain_b_user_text,
)

# Brain B Step 2 用の定数
BRAIN_B_STEP2_VERSION = "0.2"
BRAIN_B_STEP2_PROMPTS_DIR = BASE_DIR / "prompts"
BRAIN_B_STEP2_PROMPT_FILES = {
    "concern": "brain_b_concern_case_generator.md",
    "matcher": "brain_b_issue_tree_matcher.md",
    "simulator": "brain_b_completion_simulator.md",
    "judger": "brain_b_completion_quality_judger.md",
}


# ────────────────────────────────────────
# 観測用ユーティリティ
# ────────────────────────────────────────

def _clamp_score(value, lo: int = 0, hi: int = 100) -> int:
    """LLM 出力の transition_score を [lo, hi] にクランプして int で返す。

    変換不能（None、文字列など）の場合は 0 を返す。
    判定ロジックには使わない観測用フィールドなので、防御的に潰す。
    """
    try:
        n = int(value)
    except (TypeError, ValueError):
        try:
            n = int(float(value))  # "75.0" のような文字列も拾う
        except (TypeError, ValueError):
            return lo
    if n < lo:
        return lo
    if n > hi:
        return hi
    return n


def _default_transition_record(note: str = "") -> dict:
    """transition_record の安全なデフォルト値（_parse_error / 欠落時に使う）。"""
    return {
        "transition_detected": False,
        "transition_score": 0,
        "transition_note": note,
    }


# ────────────────────────────────────────
# Step 2 エージェント群
# ────────────────────────────────────────

class ConcernCaseGenerator(_BrainBAgent):
    """Step 2/3 ①: プロファイル → 悩みケース（主 3 個 + 類似例 0 or 2x3 個）。

    viewpoint_mode による分岐:
      - "self_concerns": プロファイル本人の悩み（部長視点）
      - "client_concerns": プロファイル本人が見るクライアントの悩み（上司視点）

    similarity_check による分岐:
      - false: similar_cases は空配列で返す
      - true: 各主ケースに similar_cases を 2 個生成（業界・状況は変えるが構造同じ）
    """

    LABEL = "ConcernCaseGenerator"
    AGENT_KIND = "concern_case_generator"
    UPGRADABLE_TO_EGG = True
    EGG_HINT = None

    _PRIORITY_ENUM = ("high", "medium", "low")

    def generate(
        self, profile: dict,
        topic: str | None = None,
        good_question: str | None = None,
    ) -> dict:
        """戻り値スキーマ:
            {"main_cases": list[dict], "error": str|None, "raw": str}

        各 main_case には similar_cases フィールドが含まれる（similarity_check=true なら
        2 個、false なら空配列）。Coordinator が後段で main_case ごとに match + simulate
        を回し、similar_cases にも同じ処理を実行する。

        topic / good_question が渡された場合、プロンプト側の「題材との関連性（最優先）」
        セクションが発動し、題材内の『ツリー未カバーの角度』に絞った悩みを生成する。
        指定なしの場合は従来通りプロファイル単体から生成（後方互換）。
        """
        sections: list[tuple[str, str]] = [
            ("profile（プロファイル）",
             json.dumps(profile, ensure_ascii=False, indent=2)),
        ]
        if topic:
            sections.append(("topic（元の題材）", topic))
        if good_question:
            sections.append(
                ("good_question（Brain B ① が生成した良質な題材）", good_question),
            )

        base_text = _build_brain_b_user_text(
            sections=sections,
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "main_cases は必ず 3 個。case_id は C1, C2, C3。"
                "viewpoint_mode と similarity_check の値に従って分岐すること。"
                + (
                    " topic / good_question が渡されているので、必ず題材内の"
                    "『ツリー未カバーの角度』に絞ること。"
                    if topic or good_question else ""
                )
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)

            # パターン 1: _parse_error（LLM 応答が JSON 解釈不能）
            if parsed.get("_parse_error"):
                return {
                    "main_cases": [],
                    "error": f"_parse_error: {parsed.get('reason', '(unknown)')}",
                    "raw": str(parsed.get("raw", ""))[:2000],
                    "_parse_error": True,
                }

            # パターン 2: main_cases フィールドの欠落 or 非 list
            raw = parsed.get("main_cases")
            if not isinstance(raw, list):
                return {
                    "main_cases": [],
                    "error": "main_cases フィールドが list 形式ではない",
                    "raw": json.dumps(parsed, ensure_ascii=False)[:2000],
                }

            # パターン 3: 空配列
            if len(raw) == 0:
                return {
                    "main_cases": [],
                    "error": "main_cases が空配列で返ってきた",
                    "raw": json.dumps(parsed, ensure_ascii=False)[:2000],
                }

            # 正規化
            cases: list[dict] = []
            for i, c in enumerate(raw, start=1):
                if not isinstance(c, dict):
                    continue
                case_id = str(c.get("case_id", f"C{i}")).strip() or f"C{i}"
                prio = str(c.get("priority", "medium")).strip().lower()
                if prio not in self._PRIORITY_ENUM:
                    prio = "medium"
                # 類似例の正規化
                raw_sims = c.get("similar_cases") or []
                similars: list[dict] = []
                if isinstance(raw_sims, list):
                    for j, s in enumerate(raw_sims, start=1):
                        if not isinstance(s, dict):
                            continue
                        sid = str(s.get("case_id", f"{case_id}-V{j}")).strip() \
                            or f"{case_id}-V{j}"
                        similars.append({
                            "case_id": sid,
                            "case_text": str(s.get("case_text", "")).strip(),
                            "pattern_relation": str(
                                s.get("pattern_relation", "")
                            ).strip(),
                        })
                cases.append({
                    "case_id": case_id,
                    "case_text": str(c.get("case_text", "")).strip(),
                    "priority": prio,
                    "similar_cases": similars,
                })

            # パターン 4: 要素が全部 dict 以外で空になった
            if not cases:
                return {
                    "main_cases": [],
                    "error": "main_cases の全要素が dict 以外、または無効",
                    "raw": json.dumps(parsed, ensure_ascii=False)[:2000],
                }

            return {"main_cases": cases, "error": None, "raw": ""}

        return self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(profile, ensure_ascii=False)[:1500],
                "preceding_flow": (
                    (f"topic: {topic}\n" if topic else "")
                    + (f"good_question: {good_question}" if good_question else "")
                ),
            },
            item_label="generate",
        )


class IssueTreeMatcher(_BrainBAgent):
    """Step 2 ②: 悩みケース × ツリー → matched_nodes。"""

    LABEL = "IssueTreeMatcher"
    AGENT_KIND = "issue_tree_matcher"
    UPGRADABLE_TO_EGG = True
    EGG_HINT = None

    def match(self, concern_case: dict, issue_tree: dict) -> dict:
        """戻り値: {matched_nodes: [...], no_match_reason: str}"""
        base_text = _build_brain_b_user_text(
            sections=[
                ("concern_case（1 つの悩みケース）",
                 json.dumps(concern_case, ensure_ascii=False, indent=2)),
                ("issue_tree（Brain B Step 1 の出力ツリー全体）",
                 json.dumps(issue_tree, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "matched_nodes が 0 個の場合は no_match_reason に理由を 1 行で。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "matched_nodes": [],
                    "no_match_reason": parsed.get("reason", ""),
                    "_parse_error": True,
                }
            raw_nodes = parsed.get("matched_nodes") or []
            nodes: list[dict] = []
            if isinstance(raw_nodes, list):
                for n in raw_nodes:
                    if not isinstance(n, dict):
                        continue
                    nodes.append({
                        "node_id": str(n.get("node_id", "")).strip(),
                        "node_text": str(n.get("node_text", "")).strip(),
                        "match_reason": str(n.get("match_reason", "")).strip(),
                    })
            return {
                "matched_nodes": nodes,
                "no_match_reason": str(parsed.get("no_match_reason", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(concern_case, ensure_ascii=False)[:500],
            },
            item_label="match",
        )


class CompletionSimulator(_BrainBAgent):
    """Step 2 ③: Egg #27 ベースの補完シミュレーション。"""

    LABEL = "CompletionSimulator"
    AGENT_KIND = "completion_simulator"
    UPGRADABLE_TO_EGG = False  # Egg #27 を既に使っている
    EGG_HINT = "Egg #27: 面白さ = 受け手の補完。補完 = ネガティブ→ポジティブの転換"

    _CONFIDENCE_ENUM = ("high", "medium", "low")

    def simulate(
        self,
        manager_profile: dict,
        concern_case: dict,
        matched_nodes: list[dict],
    ) -> dict:
        """戻り値: {completed_items, missing_items, interestingness_signal}"""
        base_text = _build_brain_b_user_text(
            sections=[
                ("manager_profile（部長プロファイル、なりきる対象）",
                 json.dumps(manager_profile, ensure_ascii=False, indent=2)),
                ("concern_case（部長が抱える悩みケース）",
                 json.dumps(concern_case, ensure_ascii=False, indent=2)),
                ("matched_nodes（悩みケースに関連するツリーノード）",
                 json.dumps(matched_nodes, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "Egg #27 に基づき、部長視点で補完が起きるか／起きないかを観察。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "completed_items": [],
                    "missing_items": [{
                        "item": "シミュレーション取得失敗",
                        "why_missing": parsed.get("reason", ""),
                    }],
                    "interestingness_signal": "(取得失敗)",
                    "transition_record": _default_transition_record(
                        note="(取得失敗)",
                    ),
                    "_parse_error": True,
                }
            # completed_items の正規化
            raw_completed = parsed.get("completed_items") or []
            completed: list[dict] = []
            if isinstance(raw_completed, list):
                for c in raw_completed:
                    if not isinstance(c, dict):
                        continue
                    conf = str(c.get("confidence", "medium")).strip().lower()
                    if conf not in self._CONFIDENCE_ENUM:
                        conf = "medium"
                    completed.append({
                        "item": str(c.get("item", "")).strip(),
                        "completed_by": str(c.get("completed_by", "")).strip(),
                        "confidence": conf,
                    })
            # missing_items の正規化
            raw_missing = parsed.get("missing_items") or []
            missing: list[dict] = []
            if isinstance(raw_missing, list):
                for m in raw_missing:
                    if not isinstance(m, dict):
                        continue
                    missing.append({
                        "item": str(m.get("item", "")).strip(),
                        "why_missing": str(m.get("why_missing", "")).strip(),
                    })
            # 転換記録の正規化（観測用フィールド、判定ロジックには使わない）
            raw_transition = parsed.get("transition_record") or {}
            if not isinstance(raw_transition, dict):
                raw_transition = {}
            transition_record = {
                "transition_detected": bool(
                    raw_transition.get("transition_detected", False),
                ),
                "transition_score": _clamp_score(
                    raw_transition.get("transition_score", 0),
                ),
                "transition_note": str(
                    raw_transition.get("transition_note", "")
                ).strip(),
            }
            return {
                "completed_items": completed,
                "missing_items": missing,
                "interestingness_signal": str(
                    parsed.get("interestingness_signal", "")
                ).strip(),
                "transition_record": transition_record,
            }

        return self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(concern_case, ensure_ascii=False)[:500],
                "preceding_flow": (
                    f"matched_nodes 数: {len(matched_nodes)}"
                ),
            },
            item_label="simulate",
        )


class CompletionQualityJudger(_BrainBAgent):
    """Step 2/3 ④: 3 主ケース分を一括判定し、quality / robustness / target_case を出す。

    similarity_check=true の場合、各主ケースに付随する類似例の simulation も入力に含み、
    robustness を判定する (robust / fragile / not_applicable)。
    """

    LABEL = "CompletionQualityJudger"
    AGENT_KIND = "completion_quality_judger"
    UPGRADABLE_TO_EGG = True
    EGG_HINT = None

    _QUALITY_ENUM = ("high", "medium", "low", "warning")
    _OVERALL_QUALITY_ENUM = ("high", "medium", "low")
    _ROBUSTNESS_ENUM = ("robust", "fragile", "not_applicable", "not_evaluated")

    def judge(
        self,
        manager_profile: dict,
        good_question: str,
        simulations: list[dict],
        similarity_check: bool = False,
    ) -> dict:
        base_text = _build_brain_b_user_text(
            sections=[
                ("manager_profile（プロファイル）",
                 json.dumps(manager_profile, ensure_ascii=False, indent=2)),
                ("good_question（Brain B Step 1 の良質な題材、参考用）",
                 good_question),
                ("similarity_check（類似例エラーチェックが有効か）",
                 "true" if similarity_check else "false"),
                ("simulations（3 主ケース分のシミュレーション結果。"
                 "similarity_check=true の場合は各主ケースに similar_simulations を含む）",
                 json.dumps(simulations, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "3 主ケース全部について per_case_judgment を返すこと。"
                "similarity_check=true の場合は robustness も判定すること。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "per_case_judgment": [],
                    "overall_completion_quality": "low",
                    "overall_summary": parsed.get("reason", "(取得失敗)"),
                    "target_cases_for_brain_a": [],
                    "_parse_error": True,
                }
            # per_case_judgment の正規化（robustness を含む）
            raw_judgments = parsed.get("per_case_judgment") or []
            judgments: list[dict] = []
            if isinstance(raw_judgments, list):
                for j in raw_judgments:
                    if not isinstance(j, dict):
                        continue
                    q = str(j.get("completion_quality", "medium")).strip().lower()
                    if q not in self._QUALITY_ENUM:
                        q = "medium"
                    # robustness の正規化
                    raw_robust = j.get("robustness")
                    if raw_robust is None:
                        robust = "not_evaluated" if similarity_check else None
                    else:
                        rs = str(raw_robust).strip().lower()
                        if rs in self._ROBUSTNESS_ENUM:
                            robust = rs
                        else:
                            robust = "not_evaluated" if similarity_check else None
                    # similarity_check=False のときは強制 None
                    if not similarity_check:
                        robust = None
                    tc_raw = j.get("target_case")
                    if isinstance(tc_raw, dict):
                        target_case = {
                            "case_name": str(tc_raw.get("case_name", "")).strip(),
                            "reason": str(tc_raw.get("reason", "")).strip(),
                            "missing": str(tc_raw.get("missing", "")).strip(),
                        }
                    else:
                        target_case = None
                    # quality=high なのに target_case が non-null なら強制 None
                    if q == "high":
                        target_case = None
                    judgments.append({
                        "case_id": str(j.get("case_id", "")).strip(),
                        "completion_quality": q,
                        "robustness": robust,
                        "judgment_reason": str(j.get("judgment_reason", "")).strip(),
                        "target_case": target_case,
                    })
            # overall_completion_quality の正規化（warning は overall 側には流さず medium 扱い）
            overall_q_raw = str(
                parsed.get("overall_completion_quality", "medium")
            ).strip().lower()
            if overall_q_raw not in self._OVERALL_QUALITY_ENUM:
                overall_q_raw = "medium"
            # target_cases_for_brain_a の正規化
            raw_tc4a = parsed.get("target_cases_for_brain_a") or []
            tc_for_brain_a: list[dict] = []
            if isinstance(raw_tc4a, list):
                for t in raw_tc4a:
                    if not isinstance(t, dict):
                        continue
                    inner_tc = t.get("target_case")
                    if not isinstance(inner_tc, dict):
                        continue
                    tc_for_brain_a.append({
                        "case_id": str(t.get("case_id", "")).strip(),
                        "target_case": {
                            "case_name": str(inner_tc.get("case_name", "")).strip(),
                            "reason": str(inner_tc.get("reason", "")).strip(),
                            "missing": str(inner_tc.get("missing", "")).strip(),
                        },
                    })
            return {
                "per_case_judgment": judgments,
                "overall_completion_quality": overall_q_raw,
                "overall_summary": str(parsed.get("overall_summary", "")).strip(),
                "target_cases_for_brain_a": tc_for_brain_a,
            }

        return self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": f"simulations 数: {len(simulations)}",
                "preceding_flow": (
                    f"good_question: {good_question[:200]}"
                ),
            },
            item_label="judge",
        )


# ────────────────────────────────────────
# BrainBStep2Coordinator
# ────────────────────────────────────────

class BrainBStep2Coordinator:
    """Brain B Step 2 全体オーケストレーション。

    入力: Brain B Step 1 の出力 JSON + 部長プロファイル
    出力: 評価結果 JSON（per-case quality / target_cases_for_brain_a 含む）
    """

    def __init__(
        self, api_key: str, prompts: dict[str, str], knowledge: str,
    ) -> None:
        self.api_key = api_key
        self.prompts = prompts
        self.knowledge = knowledge
        # Step 2 は基本的に knowledge は使わない（部長視点に集中させる）
        # ただし将来的に Simulator が卵を発動する可能性に備えて注入可能にしてある
        self.concern_agent = ConcernCaseGenerator(
            api_key, prompts["concern"], knowledge="",
        )
        self.matcher = IssueTreeMatcher(
            api_key, prompts["matcher"], knowledge="",
        )
        self.simulator = CompletionSimulator(
            api_key, prompts["simulator"], knowledge="",
        )
        self.judger = CompletionQualityJudger(
            api_key, prompts["judger"], knowledge="",
        )

    @staticmethod
    def _aggregate_transition(evaluations: list[dict]) -> dict:
        """各 evaluation の completion_simulation.transition_record を集計。

        観測用フィールド。judger の判定ロジックには影響しない。
        similar_simulations は対象外（主ケースのみ集計）。
        """
        scores: list[int] = []
        per_case_scores: dict[str, int] = {}
        cases_with_transition = 0
        for ev in evaluations:
            sim = ev.get("completion_simulation") or {}
            tr = sim.get("transition_record") or {}
            cid = str(ev.get("case_id", "")).strip() or "?"
            score = _clamp_score(tr.get("transition_score", 0))
            detected = bool(tr.get("transition_detected", False))
            scores.append(score)
            per_case_scores[cid] = score
            if detected:
                cases_with_transition += 1
        avg = round(sum(scores) / len(scores), 1) if scores else 0
        return {
            "cases_with_transition": cases_with_transition,
            "average_transition_score": avg,
            "per_case_scores": per_case_scores,
        }

    def run(
        self, brain_b_output_path: Path, manager_profile: dict,
        fixed_cases: list[dict] | None = None,
    ) -> dict:
        """fixed_cases が指定された場合、ConcernCaseGenerator をスキップして
        固定の悩みケースを使う。Brain B Step 4 から複数 Round の評価対象を
        揃えるために使う（Round 1 で生成 → Round 2+ で固定）。
        """
        with brain_b_output_path.open(encoding="utf-8") as f:
            issue_tree = json.load(f)

        topic = str(issue_tree.get("topic", "")).strip()
        good_question = str(issue_tree.get("good_question", "")).strip()

        # viewpoint_mode と similarity_check をプロファイルから読む
        viewpoint_mode = str(
            manager_profile.get("viewpoint_mode", "self_concerns")
        ).strip().lower()
        if viewpoint_mode not in ("self_concerns", "client_concerns"):
            viewpoint_mode = "self_concerns"
        similarity_check = bool(manager_profile.get("similarity_check", False))

        print(f"\n{'=' * 60}")
        print(f"Brain B Step 2 v{BRAIN_B_STEP2_VERSION}")
        print(f"{'=' * 60}")
        print(f"\n入力ツリー: {brain_b_output_path.name}")
        print(f"題材: {topic[:100]}")
        print(f"good_question: {good_question[:100]}")
        print(f"プロファイル: {manager_profile.get('name', '?')} "
              f"({manager_profile.get('title') or manager_profile.get('role', '?')})")
        print(f"視点モード: {viewpoint_mode}")
        print(f"類似例エラーチェック: {'有効' if similarity_check else '無効'}")
        if fixed_cases is not None:
            print(f"固定悩みケース: {len(fixed_cases)} 個（ConcernCaseGenerator スキップ）")

        # ① 悩みケース取得: fixed_cases があればスキップ、なければ生成
        if fixed_cases is not None:
            print(
                f"\n[Brain B Step 2 ①] 固定悩みケース {len(fixed_cases)} 個を使用"
                "（生成スキップ、Brain B Step 4 の Round 2+ などで評価対象を固定するモード）"
            )
            main_cases = list(fixed_cases)  # 防御コピー
            concern_result = {"main_cases": main_cases, "error": None, "raw": ""}
        else:
            print(
                f"\n[Brain B Step 2 ①] ConcernCaseGenerator: 悩みケース 3 個を生成中..."
                f"（mode={viewpoint_mode}, similarity_check={similarity_check}）"
            )
            # 題材内に絞るため topic / good_question も渡す（プロンプト側で発動）
            concern_result = self.concern_agent.generate(
                manager_profile,
                topic=topic or None,
                good_question=good_question or None,
            )
            main_cases = concern_result.get("main_cases", [])

        # 早期 abort: 主ケースを 1 つも生成できなかった
        if not main_cases:
            error_msg = concern_result.get("error", "(unknown)")
            raw_preview = concern_result.get("raw", "")
            print("\n[ERROR] ConcernCaseGenerator が主ケースを 1 つも生成できませんでした。")
            print(f"  reason: {error_msg}")
            if raw_preview:
                print("  raw (先頭 500 字):")
                print(f"    {raw_preview[:500]}")
            print("\n後段（matcher / simulator / judger）をスキップして終了します。")
            return {
                "source_input": brain_b_output_path.name,
                "topic": topic,
                "good_question": good_question,
                "manager_profile": manager_profile,
                "viewpoint_mode": viewpoint_mode,
                "similarity_check": similarity_check,
                "main_cases": [],
                "evaluations": [],
                "summary": {
                    "overall_completion_quality": "error",
                    "overall_summary": (
                        f"ConcernCaseGenerator が失敗したため評価を中断: {error_msg}"
                    ),
                    "target_cases_for_brain_a": [],
                },
                "_error": {
                    "stage": "concern_case_generator",
                    "reason": error_msg,
                    "raw": raw_preview,
                },
                "metadata": {
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "brain_b_step2_version": BRAIN_B_STEP2_VERSION,
                    "aborted_at": "concern_case_generator",
                },
            }

        print(f"  → 主ケース {len(main_cases)} 個")
        for c in main_cases:
            sims = c.get("similar_cases") or []
            extra = f" + similar {len(sims)} 個" if sims else ""
            print(f"    {c['case_id']} ({c['priority']}){extra}: "
                  f"{c['case_text'][:80]}")

        # ②③ 各ケース（主 + 類似）について Matcher + Simulator を回す
        def _process_case(case: dict) -> dict:
            """1 ケース分の match + simulate を実行し、結果 dict を返す。"""
            cid = case.get("case_id", "?")
            print(f"\n[Brain B Step 2 ②] IssueTreeMatcher for {cid}...")
            match_result = self.matcher.match(case, issue_tree)
            matched_nodes = match_result.get("matched_nodes", [])
            print(f"  → matched_nodes: {len(matched_nodes)} 個")
            if not matched_nodes:
                print(f"    no_match_reason: "
                      f"{match_result.get('no_match_reason', '')[:80]}")

            print(f"[Brain B Step 2 ③] CompletionSimulator for {cid}...")
            simulation = self.simulator.simulate(
                manager_profile, case, matched_nodes,
            )
            print(f"  → completed: {len(simulation.get('completed_items', []))} 個, "
                  f"missing: {len(simulation.get('missing_items', []))} 個")
            print(f"  → signal: "
                  f"{simulation.get('interestingness_signal', '')[:80]}")
            # 観測用: 転換記録（判定には影響しない）
            tr = simulation.get("transition_record") or {}
            print(f"  → transition: "
                  f"detected={tr.get('transition_detected', False)}, "
                  f"score={tr.get('transition_score', 0)}")
            return {
                "case_id": cid,
                "concern_case": case,
                "matched_nodes": matched_nodes,
                "no_match_reason": match_result.get("no_match_reason", ""),
                "completion_simulation": simulation,
            }

        evaluations: list[dict] = []
        for mc in main_cases:
            main_eval = _process_case(mc)
            # 類似例も処理（similarity_check=True かつ similar_cases が空でないとき）
            similar_evals: list[dict] = []
            if similarity_check:
                for sc in mc.get("similar_cases") or []:
                    similar_evals.append(_process_case(sc))
            main_eval["similar_simulations"] = similar_evals
            evaluations.append(main_eval)

        # ④ Judger（similarity_check フラグを渡す）
        print(
            f"\n[Brain B Step 2 ④] CompletionQualityJudger: "
            f"主 {len(evaluations)} ケース"
            + (
                f" + 類似 "
                f"{sum(len(e.get('similar_simulations') or []) for e in evaluations)} ケース"
                if similarity_check else ""
            )
            + " を一括判定中..."
        )
        judger_result = self.judger.judge(
            manager_profile, good_question, evaluations,
            similarity_check=similarity_check,
        )
        print(f"  → overall_completion_quality: "
              f"{judger_result.get('overall_completion_quality', '?')}")
        print(f"  → target_cases_for_brain_a: "
              f"{len(judger_result.get('target_cases_for_brain_a', []))} 個")
        for pj in judger_result.get("per_case_judgment", []):
            extra = ""
            if similarity_check and pj.get("robustness"):
                extra = f", robustness={pj['robustness']}"
            print(f"    {pj['case_id']}: quality={pj['completion_quality']}"
                  f"{extra}, "
                  f"target_case={'あり' if pj.get('target_case') else 'なし'}")

        # 評価結果を各 case に統合
        judgment_by_id = {
            pj["case_id"]: pj for pj in judger_result.get("per_case_judgment", [])
        }
        for ev in evaluations:
            pj = judgment_by_id.get(ev["case_id"], {})
            ev["completion_quality"] = pj.get("completion_quality", "medium")
            ev["robustness"] = pj.get("robustness")
            ev["judgment_reason"] = pj.get("judgment_reason", "")
            ev["target_case"] = pj.get("target_case")

        # 観測用: 転換スコアの集計（判定ロジックには影響しない）
        # 主 evaluation のみを集計対象とする（similar_simulations は対象外）。
        transition_summary = self._aggregate_transition(evaluations)
        print(f"  → transition_summary: "
              f"cases_with_transition={transition_summary['cases_with_transition']}, "
              f"avg_score={transition_summary['average_transition_score']}")

        return {
            "source_input": brain_b_output_path.name,
            "topic": topic,
            "good_question": good_question,
            "manager_profile": manager_profile,
            "viewpoint_mode": viewpoint_mode,
            "similarity_check": similarity_check,
            "fixed_cases_used": fixed_cases is not None,
            "main_cases": main_cases,
            "evaluations": evaluations,
            "summary": {
                "overall_completion_quality":
                    judger_result.get("overall_completion_quality", "medium"),
                "overall_summary": judger_result.get("overall_summary", ""),
                "target_cases_for_brain_a":
                    judger_result.get("target_cases_for_brain_a", []),
                "transition_summary": transition_summary,
            },
            "metadata": {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "brain_b_step2_version": BRAIN_B_STEP2_VERSION,
                "agent_kinds": {
                    "concern_case_generator": {
                        "upgradable_to_egg":
                            ConcernCaseGenerator.UPGRADABLE_TO_EGG,
                        "egg_hint": ConcernCaseGenerator.EGG_HINT,
                    },
                    "issue_tree_matcher": {
                        "upgradable_to_egg":
                            IssueTreeMatcher.UPGRADABLE_TO_EGG,
                        "egg_hint": IssueTreeMatcher.EGG_HINT,
                    },
                    "completion_simulator": {
                        "upgradable_to_egg":
                            CompletionSimulator.UPGRADABLE_TO_EGG,
                        "egg_hint": CompletionSimulator.EGG_HINT,
                    },
                    "completion_quality_judger": {
                        "upgradable_to_egg":
                            CompletionQualityJudger.UPGRADABLE_TO_EGG,
                        "egg_hint": CompletionQualityJudger.EGG_HINT,
                    },
                },
            },
        }


# ────────────────────────────────────────
# main / argparse
# ────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Brain B Step 2 v{BRAIN_B_STEP2_VERSION}: "
            "Brain B Step 1 のイシューツリーを部長視点で評価する。"
            " Egg #27（補完が起きる量）を判定基準として使う。"
        ),
    )
    parser.add_argument(
        "input_json",
        help="Brain B Step 1 の出力 JSON へのパス "
             "(例: outputs/brain_b_output_*.json)",
    )
    parser.add_argument(
        "--profile",
        required=True,
        help="部長プロファイル JSON へのパス "
             "(例: profiles/sample_manager.json)",
    )
    parser.add_argument(
        "--eggs",
        choices=list(KNOWLEDGE_FILES.keys()),
        default="all",
        help="卵カタログのバージョン（メタ情報の保存用）",
    )
    parser.add_argument(
        "--fixed-cases-json",
        default=None,
        help=(
            "悩みケースを生成せず、JSON 文字列で渡された固定ケースを使う。"
            "Brain B Step 4 が Round 2 以降で評価対象を固定するために使う。"
            "形式: [{case_id, case_text, priority, similar_cases?}, ...]"
        ),
    )
    from minimal_brushup import MODEL_PROFILES as _MP, TEST_MODES as _TM
    parser.add_argument(
        "--model-profile",
        choices=sorted(_MP.keys()),
        default=None,
        help="モデルプロファイル切替。test/light/full（既定: 未指定 = full）。",
    )
    parser.add_argument(
        "--test-mode",
        choices=sorted(_TM),
        default="prod",
        help=(
            "テストモード（動作軸、--model-profile とは独立）。"
            "smoke=最軽量、意味チェッカー off。structure=意味チェッカー off。"
            "prod=既存挙動（既定）。"
        ),
    )
    parser.add_argument(
        "--meaning-check-max-retries",
        type=int,
        default=None,
        help=(
            "意味チェッカー不合格時の再生成回数を上書き（既定: minimal_brushup 側 = 1）。"
            "0 で再生成なし、2 で旧既定（生成計 3 回）。"
        ),
    )
    _lc_g = parser.add_mutually_exclusive_group()
    _lc_g.add_argument(
        "--lower-check",
        dest="lower_check",
        action="store_true",
        default=None,
        help="LowerEggChecker (#38) を有効化（既定: OFF）。",
    )
    _lc_g.add_argument(
        "--no-lower-check",
        dest="lower_check",
        action="store_false",
        default=None,
        help="LowerEggChecker をスキップ（既定動作と同じ、明示用）。",
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()

    # test-mode を先に適用（smoke は MEANING_CHECK_ENABLED を書換し、
    # model-profile 未指定なら test も連動適用する）
    test_mode = getattr(args, "test_mode", "prod") or "prod"
    if test_mode != "prod":
        from minimal_brushup import _apply_test_mode
        applied = _apply_test_mode(
            test_mode,
            model_profile_explicit=getattr(args, "model_profile", None) is not None,
        )
        print(
            f"[情報] test-mode: {test_mode} "
            f"(meaning_check={applied['meaning_check_enabled']}, "
            f"model_overridden={applied['model_overridden']})",
            file=sys.stderr,
        )

    # --meaning-check-max-retries で再生成回数を上書き
    _mc_retries = getattr(args, "meaning_check_max_retries", None)
    if _mc_retries is not None and _mc_retries >= 0:
        import minimal_brushup as _mb
        if _mc_retries != _mb.MEANING_CHECK_MAX_RETRIES:
            print(
                f"[情報] MEANING_CHECK_MAX_RETRIES を {_mb.MEANING_CHECK_MAX_RETRIES} "
                f"→ {_mc_retries} に変更（生成計 {_mc_retries + 1} 回）",
                file=sys.stderr,
            )
        _mb.MEANING_CHECK_MAX_RETRIES = _mc_retries
        import sys as _sys
        _self = _sys.modules.get(__name__)
        if _self is not None and hasattr(_self, "MEANING_CHECK_MAX_RETRIES"):
            _self.MEANING_CHECK_MAX_RETRIES = _mc_retries

    # --lower-check / --no-lower-check で LowerEggChecker のスキップを上書き
    _lc = getattr(args, "lower_check", None)
    if _lc is True:
        from minimal_brushup import _set_meaning_check_skip_lower_all
        _set_meaning_check_skip_lower_all(False)
        print("[情報] LowerEggChecker (#38) を有効化 (--lower-check)", file=sys.stderr)
    elif _lc is False:
        from minimal_brushup import _set_meaning_check_skip_lower_all
        _set_meaning_check_skip_lower_all(True)
        print("[情報] LowerEggChecker (#38) をスキップ (--no-lower-check)", file=sys.stderr)

    # モデルプロファイル切替
    if getattr(args, "model_profile", None):
        from minimal_brushup import _apply_model_profile
        new_model = _apply_model_profile(args.model_profile)
        print(f"[情報] model profile: {args.model_profile} → {new_model}",
              file=sys.stderr)

    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("エラー: .env に ANTHROPIC_API_KEY が設定されていません。",
              file=sys.stderr)
        return 1

    # 入力 JSON のパス確認を前倒し（ログファイル名に topic を入れるため）
    input_path = Path(args.input_json)
    if not input_path.is_file():
        print(f"エラー: 入力ファイルが見つかりません: {input_path}",
              file=sys.stderr)
        return 1

    # 入力 JSON から topic を読み出す（ファイル名に題材スニペットを入れるため）
    from minimal_brushup import topic_slug
    _topic_for_filename = ""
    try:
        with input_path.open(encoding="utf-8") as _f:
            _topic_for_filename = str(json.load(_f).get("topic", "")).strip()
    except (OSError, json.JSONDecodeError):
        pass
    _topic_slug = topic_slug(_topic_for_filename)
    _test_mode = getattr(args, "test_mode", "prod") or "prod"

    # トークン使用量計測ログのパス設定（test_mode と題材スニペットを組み込む）
    try:
        from instrumentation import auto_set_log_path_if_needed
        _tok_log = auto_set_log_path_if_needed(
            prefix="token_usage_log_brain_b_step2",
            topic=_topic_for_filename, test_mode=_test_mode,
        )
        if _tok_log is not None:
            print(f"[情報] トークン使用量ログ: {_tok_log}", file=sys.stderr)
    except ImportError:
        pass

    # 意味チェッカー（卵 #37 + #38）のコスト警告 + 詳細ログ設定
    if MEANING_CHECK_ENABLED:
        print(
            "[コスト警告] 意味チェッカー (卵 #37 + #38) が Brain B Step 2 でも有効です。"
            f"不合格時は最大 {MEANING_CHECK_MAX_RETRIES} 回まで再生成します。"
            "オフにするには環境変数 MEANING_CHECK_DISABLED=1。",
            file=sys.stderr,
        )
        OUTPUT_DIR.mkdir(exist_ok=True)
        _log_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        _log_path = (
            OUTPUT_DIR
            / f"meaning_check_log_brain_b_step2_{_log_ts}_{_test_mode}_{_topic_slug}.jsonl"
        )
        _set_meaning_check_log_path(_log_path)
        print(f"[情報] 意味チェッカー詳細ログ: {_log_path}", file=sys.stderr)
    else:
        print("[情報] 意味チェッカー無効 (MEANING_CHECK_DISABLED=1)",
              file=sys.stderr)

    profile_path = Path(args.profile)
    if not profile_path.is_file():
        print(f"エラー: 部長プロファイルが見つかりません: {profile_path}",
              file=sys.stderr)
        return 1

    try:
        with profile_path.open(encoding="utf-8") as f:
            manager_profile = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"エラー: 部長プロファイル読込失敗: {e}", file=sys.stderr)
        return 1

    # knowledge をロード（メタ情報保存用、エージェントには注入しない）
    knowledge_filename = KNOWLEDGE_FILES[args.eggs]
    knowledge_path = KNOWLEDGE_DIR / knowledge_filename

    try:
        knowledge = load_text(knowledge_path)
    except (FileNotFoundError, OSError) as e:
        print(f"警告: knowledge 読込失敗（メタ情報のみ影響）: {e}",
              file=sys.stderr)
        knowledge = ""

    # Brain B Step 2 プロンプト 4 個をロード
    prompts: dict[str, str] = {}
    try:
        for key, filename in BRAIN_B_STEP2_PROMPT_FILES.items():
            prompts[key] = load_text(BRAIN_B_STEP2_PROMPTS_DIR / filename)
        print(f"Brain B Step 2 プロンプト: {len(prompts)} ファイル読込")
    except (FileNotFoundError, OSError) as e:
        print(f"エラー: プロンプト読込失敗: {e}", file=sys.stderr)
        return 1

    # 固定悩みケース (Brain B Step 4 から Round 2+ で渡される)
    fixed_cases: list[dict] | None = None
    if args.fixed_cases_json:
        try:
            parsed_fixed = json.loads(args.fixed_cases_json)
            if not isinstance(parsed_fixed, list):
                print("エラー: --fixed-cases-json は list である必要があります",
                      file=sys.stderr)
                return 1
            fixed_cases = parsed_fixed
            print(f"固定悩みケース: {len(fixed_cases)} 個を CLI から受領")
        except json.JSONDecodeError as e:
            print(f"エラー: --fixed-cases-json のパース失敗: {e}",
                  file=sys.stderr)
            return 1

    coordinator = BrainBStep2Coordinator(api_key, prompts, knowledge)

    result: dict = {}
    try:
        result = coordinator.run(input_path, manager_profile, fixed_cases=fixed_cases)
    except KeyboardInterrupt:
        print("\n中断されました。", file=sys.stderr)
        return 1

    # メタ情報
    result.setdefault("metadata", {})
    result["metadata"]["eggs_version"] = args.eggs
    result["metadata"]["knowledge_file"] = knowledge_filename
    result["metadata"]["profile_file"] = profile_path.name

    # 出力ファイル名: viewpoint_mode を short tag に反映
    # self_concerns → "self"、client_concerns → "client"
    vp_raw = str(manager_profile.get("viewpoint_mode", "self_concerns")).strip().lower()
    vp_tag = "client" if vp_raw == "client_concerns" else "self"

    try:
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            OUTPUT_DIR
            / f"brain_b_step2_output_{timestamp}_{_test_mode}_{vp_tag}_eggs_{args.eggs}_{_topic_slug}.json"
        )
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n{'=' * 60}")
        print("Brain B Step 2 完了")
        print(f"{'=' * 60}")
        print(f"\n結果を保存しました:")
        print(f"  {output_path.resolve()}")
    except OSError as e:
        print(f"エラー: 出力ファイルの書き込みに失敗: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
