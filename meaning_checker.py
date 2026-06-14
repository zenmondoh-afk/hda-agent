"""意味チェッカー（Meaning Checker）: 卵 #37・#38 をパイプライン検査として実装。

Stage A の武器 CE37/CE38 がユーザー対話中の『ぼそぼそ』指摘なのに対し、
この checker はエージェントのパイプライン内部で、次工程に渡すデータの意味と
論点としての成立性を判定する自動検査。武器 CE37/CE38（Stage A プロンプト）
には触らず、両立する独立モジュール。

設計:
  - UpperEggChecker (Egg #37): 任意の生成物について、意味の変換
    （ネガ → ポジ）が起きているかを判定
  - LowerEggChecker (Egg #38): 対象が論点なら、視点・レンズによる
    インプット → アウトプットの変換が成立しているかを判定。論点でなければ
    自動スキップ
  - run_checkers(): 上位 → 下位の順に走らせ、最初の不合格を返す

エージェント側の使用想定:
  produce() メソッドの戻り値直前に run_checkers() を挟み、不合格時は最大 2 回
  再生成する。2 回失敗したら None を返して該当項目を伝達しない。

参照元:
  - 卵 #37・#38: knowledge/knowledge_v10_6.md (109-110 行)
  - 判定の内部処理: prompts/gpt_stage_a_interactive_v1_5.md (998, 1015 行)

安全方針:
  - API キー不在・API 失敗・JSON パース失敗 → passed=True を返してパイプライン
    を止めない（checker_error=True を併記して呼び出し側でログ可能）
  - 判定そのもので不合格 → passed=False を返す（呼び出し側で再生成 or 削除）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from anthropic import Anthropic, APIError
from dotenv import load_dotenv

# minimal_brushup の MODEL 定数を借りる（Opus 4.7 で揃える）
from minimal_brushup import MODEL

# トークン計測ラッパ（instrumentation.py 経由）。fail-safe で素の create にフォールバック。
try:
    from instrumentation import wrap_messages_create as _wrap_create_for_checker
except ImportError:
    _wrap_create_for_checker = None  # type: ignore[assignment]


def _create_with_usage_checker(client, *, agent_label, item_label, **kwargs):
    """meaning_checker 内部用の薄ラッパ。instrumentation が無ければ素の create。"""
    if _wrap_create_for_checker is not None:
        return _wrap_create_for_checker(
            client,
            agent_label=agent_label, item_label=item_label, attempt=1,
            **kwargs,
        )
    return client.messages.create(**kwargs)

# ────────────────────────────────────────
# バージョン管理
# ────────────────────────────────────────
# meaning_checker.py は UpperEggChecker / LowerEggChecker の SYS (プロンプト) を
# 持つため、minimal_brushup.py 等と同じ「プロンプト保持ファイルは版管理必須」の
# ルール対象。過去に塞ぎ損ねていた穴を遡及的に閉じる。
#
# 履歴:
#   "0.1"                       baseline。Upper #37 + Lower #38 のチェッカー一式
#                               (版管理導入前に存在、遡及記録)。
#   "0.2-schema-symbols-allowed"
#                               UpperEggChecker の jargon_words フィルタに CRF
#                               スキーマ記号 (CRF/XX/YY/ZZ/AA) の false positive
#                               除去を追加。記法は定義済み記号なので造語ではない、
#                               has_jargon を残りの語から再計算。
MEANING_CHECKER_VERSION = "0.2-schema-symbols-allowed"


CHECKER_MAX_TOKENS = 1024
# 注: claude-opus-4-7 では temperature パラメータが deprecated のため渡さない。
# モデル既定（不確定 deterministic 動作）に任せる。

# 強度判定の enum（UpperEggChecker の conversion_strength と
# LowerEggChecker の transformation_strength で共通）
STRENGTH_ENUM = ("強", "中", "弱")


# ────────────────────────────────────────
# 共通ユーティリティ
# ────────────────────────────────────────

def _ensure_api_key(explicit: str | None = None) -> str:
    """引数 → 環境変数の順で API キーを取り出す。無ければ空文字列。"""
    if explicit:
        return explicit
    load_dotenv()
    return os.environ.get("ANTHROPIC_API_KEY", "")


def _to_text(data: Any) -> str:
    """任意の入力データを LLM 投入用テキストに整形。"""
    if isinstance(data, str):
        return data
    try:
        return json.dumps(data, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        return str(data)


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_safely(raw: str) -> dict:
    """LLM 応答を {} 部分だけに切り出して JSON parse。失敗時は {} を返す。"""
    if not raw:
        return {}
    m = _JSON_OBJECT_RE.search(raw)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _gracefully_pass(reason: str, stage: str = "") -> dict:
    """API/パース失敗時の安全側返却。パイプラインを止めない。

    呼び出し側は checker_error=True を見て『判定そのものが走らなかった』
    ケースを『判定が通った』ケースと区別できる。
    """
    return {
        "passed": True,
        "reason": f"checker-skip: {reason}",
        "checker_error": True,
        "stage": stage,
    }


def _extract_text(resp_content: Any) -> str:
    """Anthropic Messages API レスポンスから text を結合して取り出す。"""
    out: list[str] = []
    for block in (resp_content or []):
        if getattr(block, "type", "") == "text":
            out.append(getattr(block, "text", ""))
    return "".join(out)


# ────────────────────────────────────────
# 上位チェッカー（Egg #37）
# ────────────────────────────────────────

class UpperEggChecker:
    """卵 #37: 意味の変換（ネガ → ポジ）が起きているかを判定。

    判定の内部処理（gpt_stage_a_interactive_v1_5.md 998 行を出発点に、
    複雑化チェック・強度判定・造語チェックで強化）:
      ① ネガ：その文（中核フレーズ）が書かれていなかったら何が困るか一文で
      ② ポジ：その文が書かれたことで何が解消されるか一文で
      ③ ② が ① を受けているか（変換の強度を 強/中/弱 で判定）
      ④ 複雑化チェック：ネガが前段の具体的ケースに遡れるか
      ⑤ 造語チェック：その場で作られた複合語を弾く

    合格条件（Python 側で強制、LLM の passed は最終判定の参考のみ）:
      - negative と positive が言える（非空）
      - conversion_strength が「弱」でない
      - has_jargon が false
      - negative_traces_to_case が true
    """

    SYS = """\
あなたは Egg #37（意味の変換チェック）を担当する判定者です。

判定対象の文・データについて、以下を内部処理で確認し、JSON で返してください。
ぼそぼそ系の演出は不要。判定者であり、結果のみを返す。

【判定の内部処理（必須）】

① ネガ：その文（またはその中核フレーズ）が書かれていなかったら何が困るかを
   一文で言える
② ポジ：その文が書かれたことで何が解消されるかを一文で言える
③ ② が ① を受けているか

【追加判定 (a) 複雑化チェック（必須）】
判定対象に含まれる詳しい情報・要素が、それぞれ「前段で発生した具体的なケース」
に遡れるか確認する。context の preceding_flow / occurred_cases を参照する。
- 遡れる → 詳細化（必要な詳しさ）：許容
- 遡れない → 複雑化（不要な詳しさ・装飾）：不合格

特に **ネガ** が context 内の具体的ケースに遡れるかを判定。
遡れる → negative_traces_to_case=true、case_traced にそのケースを一文。
遡れない → negative_traces_to_case=false（不合格になる）。

【追加判定 (b) 変換の強度】
ネガ→ポジ変換の強度を「強/中/弱」で判定し、strength_basis に根拠を一文で。
- 強：ネガとポジが明確に対応、変換が成立
- 中：変換は成立するが一部に飛躍・弱さ
- 弱：変換が成立しない、こじつけ、因果が証明されていない

「弱」と判定したら不合格。

【追加判定 (c) 造語チェック】
- その場で作られた複合語（例：「一語派」「並立」「三層資料」など）→ 造語、検出
- 一般的なビジネス用語（例：「論点」「補完」「視点」など）→ 許容
- 「らしき」「めいた」を含む説明文や、引用符で囲まれた未定義語も造語扱い

検出した造語を jargon_words に列挙、has_jargon=true。
造語が 1 つでもあれば不合格。

【合格条件（全て満たすとき passed=true）】
- negative と positive が言える
- conversion_strength が「弱」でない
- has_jargon が false
- negative_traces_to_case が true

【サボり禁止】
合格・不合格どちらの場合も reason に判定の要点を書く。
「全て満たす」や「OK」のような空疎な reason は禁止。
具体的に「ネガ X は前段ケース Y に遡れ、ポジ Z で変換成立」のように書く。

【出力スキーマ】
JSON オブジェクトのみ。コードブロック・前置き・後置き、いずれも禁止。
応答の最初の文字は `{`、最後の文字は `}`。

{
  "negative": "ネガを一文で",
  "negative_traces_to_case": true | false,
  "case_traced": "ネガが遡れる具体的ケース（一文、遡れなければ空文字）",
  "positive": "ポジを一文で",
  "conversion_strength": "強" | "中" | "弱",
  "strength_basis": "その強度と判定した根拠（一文）",
  "has_jargon": true | false,
  "jargon_words": ["検出した造語のリスト（無ければ空配列）"],
  "passed": true | false,
  "reason": "判定理由（合格・不合格どちらも必ず書く、空疎禁止）"
}
"""

    LABEL = "UpperEggChecker"

    def __init__(
        self, api_key: str | None = None, model: str | None = None,
    ) -> None:
        self.api_key = _ensure_api_key(api_key)
        # model=None なら instantiation 時に最新の MODEL を lookup（lazy binding）。
        # これで minimal_brushup._apply_model_profile() による切替が後から効く。
        self.model = model if model is not None else MODEL
        self._client: Anthropic | None = None

    def _get_client(self) -> Anthropic | None:
        if not self.api_key:
            return None
        if self._client is None:
            self._client = Anthropic(api_key=self.api_key, max_retries=3)
        return self._client

    _STRENGTH_ENUM = STRENGTH_ENUM

    def check(self, data: Any, context: dict | None = None) -> dict:
        """戻り値: {passed, reason, negative, case_traced, positive,
                  conversion_strength, strength_basis,
                  has_jargon, jargon_words, stage}

        API キー不在・API/パース失敗時は安全側で passed=True を返す。
        その場合 checker_error=True を併記するので、呼び出し側でログ可能。

        合格条件は LLM の passed フィールドに頼らず Python 側で再計算する
        （LLM のサボり対策）：
          - negative と positive が非空
          - conversion_strength != 「弱」
          - has_jargon == False
          - negative_traces_to_case == True
        """
        client = self._get_client()
        if client is None:
            return _gracefully_pass("no API key", stage="upper")

        target_text = _to_text(data)
        user_parts = [f"# 判定対象\n{target_text}"]
        if context:
            user_parts.append(f"# 文脈（参考）\n{_to_text(context)}")
        user_text = "\n\n".join(user_parts)

        try:
            # system は cache_control 付きの list 形式で渡す（固定文字列なので
            # 2 回目以降のチェッカーコールで cache_read として読まれる、コスト削減）。
            resp = _create_with_usage_checker(
                client,
                agent_label="UpperEggChecker",
                item_label="check",
                model=self.model,
                max_tokens=CHECKER_MAX_TOKENS,
                system=[{
                    "type": "text",
                    "text": self.SYS,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user_text}],
            )
        except APIError as e:
            return _gracefully_pass(f"API error: {e}", stage="upper")
        except Exception as e:  # noqa: BLE001 — fail-safe
            return _gracefully_pass(f"unexpected: {e}", stage="upper")

        raw = _extract_text(resp.content)
        parsed = _parse_json_safely(raw)
        if not parsed:
            preview = raw[:120].replace("\n", " ")
            return _gracefully_pass(
                f"parse failed (raw[:120]={preview!r})", stage="upper",
            )

        # 各フィールド正規化
        negative = str(parsed.get("negative", "")).strip()
        positive = str(parsed.get("positive", "")).strip()
        case_traced = str(parsed.get("case_traced", "")).strip()
        strength_raw = str(parsed.get("conversion_strength", "")).strip()
        conversion_strength = (
            strength_raw if strength_raw in self._STRENGTH_ENUM else "弱"
        )
        strength_basis = str(parsed.get("strength_basis", "")).strip()
        negative_traces_to_case = bool(
            parsed.get("negative_traces_to_case", False),
        )
        has_jargon = bool(parsed.get("has_jargon", False))
        raw_jargon = parsed.get("jargon_words") or []
        jargon_words = [
            str(w).strip() for w in raw_jargon
            if isinstance(w, str) and str(w).strip()
        ] if isinstance(raw_jargon, list) else []
        # CRF スキーマ記法は定義済みの記号であり造語ではない。
        # 造語チェッカーが記法を誤検出する false positive を除去し、
        # has_jargon を残りの語から再計算する。
        _SCHEMA_SYMBOLS = {"CRF", "XX", "YY", "ZZ", "AA"}
        jargon_words = [
            w for w in jargon_words if w.upper() not in _SCHEMA_SYMBOLS
        ]
        has_jargon = bool(jargon_words)
        llm_reason = str(parsed.get("reason", "")).strip()

        # Python 側で合格条件を再計算（LLM の passed は無視）
        failure_reasons: list[str] = []
        if not negative:
            failure_reasons.append("negative が空")
        if not positive:
            failure_reasons.append("positive が空")
        if conversion_strength == "弱":
            failure_reasons.append(
                f"conversion_strength=弱（{strength_basis or '根拠未記述'}）"
            )
        if has_jargon:
            failure_reasons.append(
                f"造語検出: {', '.join(jargon_words) if jargon_words else '(語未記述)'}"
            )
        if not negative_traces_to_case:
            failure_reasons.append("ネガが具体的ケースに遡れない（複雑化）")

        python_passed = not failure_reasons

        # reason: Python 判定での不合格理由を優先、合格時は LLM の reason を使う
        if python_passed:
            final_reason = llm_reason or (
                f"合格（強度={conversion_strength}）"
            )
        else:
            llm_part = f" / LLM理由: {llm_reason}" if llm_reason else ""
            final_reason = (
                f"Python判定不合格: {', '.join(failure_reasons)}{llm_part}"
            )

        return {
            "passed": python_passed,
            "reason": final_reason,
            "negative": negative,
            "negative_traces_to_case": negative_traces_to_case,
            "case_traced": case_traced,
            "positive": positive,
            "conversion_strength": conversion_strength,
            "strength_basis": strength_basis,
            "has_jargon": has_jargon,
            "jargon_words": jargon_words,
            "llm_passed": bool(parsed.get("passed", False)),
            "stage": "upper",
        }


# ────────────────────────────────────────
# 下位チェッカー（Egg #38）
# ────────────────────────────────────────

class LowerEggChecker:
    """卵 #38: 対象が論点なら、視点 → インプット×論点 → アウトプットの
    変換が成立しているかを判定。論点でなければスキップ。

    判定の内部処理（gpt_stage_a_interactive_v1_5.md 1015 行より）:
      0. 対象が「論点（解くべき問い）」か（is_issue 判定）
         論点でなければスキップして合格扱い
      ① 視点・レンズが流れから導かれているか（急な出現・生成は NG）
      ② 論点が How / What / When / Where の問いの形か（Why は不可）
      ③ インプット × 論点 ＝ アウトプットの変換になっているか、
         論点に関わらない部分で変更していないか
         ※ ③ は「正しい読み替え」を一度生成し、実際と差分を取る
    """

    SYS = """\
あなたは Egg #38（視点による問題変換の示唆）を担当する判定者です。
ぼそぼそ系の演出は不要。判定者であり、結果のみを返す。

【最初の判定】
- is_issue: 対象が論点（How/What/When/Where のいずれかの問いの形をした、
  解くべきもの）か。
  論点でなければ skipped=true, passed=true で終了する。
  （論点でない対象には Egg #38 の判定基準が適用できないため、合格扱い）

【論点だった場合の判定の内部処理（必須）】

① 視点・レンズが流れから導かれているか
   （急に出てきた視点・LLM が独自に生成した視点は NG。
    weapon B と同じ系譜で、文脈から取り出されている必要がある）

② 論点が How / What / When / Where の問いの形になっているか
   （Why は使わない。Why は原因論に陥り、変換にならない）

③ インプット × 論点 ＝ アウトプットの変換の **強度** を 強/中/弱 で判定し、
   strength_basis に根拠を一文で書く。
   - 強：インプットが論点で正しく変換、論点外の改変なし
   - 中：変換は成立するが一部に弱さ
   - 弱：変換が成立しない、論点外の改変がある、こじつけ、因果が不明
   ※ 自分で「正しい読み替え」(expected_output) を一度生成し、実際の出力と
   差分を取って判定する。論点と無関係な部分（主体・時制など）の改変が
   あれば「弱」に倒す。

文脈に input / expected_output / preceding_flow / occurred_cases が含まれて
いれば、それを判定の材料に使う。文脈が薄い場合は、論点本文と一般常識から
最大限復元する。

【合格条件（論点の場合、全て満たすとき passed=true）】
- lens_from_flow が true
- is_proper_question_form が true
- transformation_strength が「弱」でない

【サボり禁止】
合格・不合格どちらの場合も reason に判定の要点を書く。
「全て満たす」のような空疎な reason は禁止。
具体的に「視点 X は前段で出ており、論点は How 形、インプット A が
アウトプット B に変換成立」のように書く。

【出力スキーマ】
JSON オブジェクトのみ。コードブロック・前置き・後置きは禁止。
応答の最初の文字は `{`、最後の文字は `}`。

論点でない場合:
{
  "is_issue": false,
  "skipped": true,
  "passed": true,
  "reason": "対象は論点ではないためスキップ"
}

論点の場合:
{
  "is_issue": true,
  "skipped": false,
  "lens_from_flow": true | false,
  "is_proper_question_form": true | false,
  "transformation_strength": "強" | "中" | "弱",
  "strength_basis": "その強度と判定した根拠（一文）",
  "expected_output": "正しい読み替え（強度判定の根拠）",
  "passed": true | false,
  "reason": "判定理由（合格・不合格どちらも必ず書く、空疎禁止）"
}
"""

    LABEL = "LowerEggChecker"
    _STRENGTH_ENUM = STRENGTH_ENUM

    def __init__(
        self, api_key: str | None = None, model: str | None = None,
    ) -> None:
        self.api_key = _ensure_api_key(api_key)
        # model=None なら instantiation 時に最新の MODEL を lookup（lazy binding）。
        # これで minimal_brushup._apply_model_profile() による切替が後から効く。
        self.model = model if model is not None else MODEL
        self._client: Anthropic | None = None

    def _get_client(self) -> Anthropic | None:
        if not self.api_key:
            return None
        if self._client is None:
            self._client = Anthropic(api_key=self.api_key, max_retries=3)
        return self._client

    def check(self, data: Any, context: dict | None = None) -> dict:
        """戻り値: {passed, reason, skipped, is_issue, ...}

        API キー不在・API/パース失敗時は安全側で passed=True を返す
        （checker_error=True 併記）。
        """
        client = self._get_client()
        if client is None:
            return _gracefully_pass("no API key", stage="lower")

        target_text = _to_text(data)
        user_parts = [f"# 判定対象\n{target_text}"]
        if context:
            user_parts.append(f"# 文脈\n{_to_text(context)}")
        user_text = "\n\n".join(user_parts)

        try:
            # system は cache_control 付きの list 形式で渡す（固定文字列なので
            # 2 回目以降のチェッカーコールで cache_read として読まれる、コスト削減）。
            resp = _create_with_usage_checker(
                client,
                agent_label="LowerEggChecker",
                item_label="check",
                model=self.model,
                max_tokens=CHECKER_MAX_TOKENS,
                system=[{
                    "type": "text",
                    "text": self.SYS,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user_text}],
            )
        except APIError as e:
            return _gracefully_pass(f"API error: {e}", stage="lower")
        except Exception as e:  # noqa: BLE001 — fail-safe
            return _gracefully_pass(f"unexpected: {e}", stage="lower")

        raw = _extract_text(resp.content)
        parsed = _parse_json_safely(raw)
        if not parsed:
            preview = raw[:120].replace("\n", " ")
            return _gracefully_pass(
                f"parse failed (raw[:120]={preview!r})", stage="lower",
            )

        is_issue = bool(parsed.get("is_issue", False))
        # 論点でなければスキップ扱いで合格
        if not is_issue or bool(parsed.get("skipped", False)):
            return {
                "passed": True,
                "skipped": True,
                "is_issue": is_issue,
                "reason": str(
                    parsed.get("reason", "対象は論点ではない")
                ).strip(),
                "stage": "lower",
            }

        # 論点の場合：各フィールド正規化
        lens_from_flow = bool(parsed.get("lens_from_flow", False))
        is_proper_question_form = bool(
            parsed.get("is_proper_question_form", False),
        )
        strength_raw = str(parsed.get("transformation_strength", "")).strip()
        transformation_strength = (
            strength_raw if strength_raw in self._STRENGTH_ENUM else "弱"
        )
        strength_basis = str(parsed.get("strength_basis", "")).strip()
        expected_output = str(parsed.get("expected_output", "")).strip()
        llm_reason = str(parsed.get("reason", "")).strip()

        # Python 側で合格条件を再計算（LLM の passed は無視）
        failure_reasons: list[str] = []
        if not lens_from_flow:
            failure_reasons.append("lens_from_flow=false（視点が流れから導かれていない）")
        if not is_proper_question_form:
            failure_reasons.append("is_proper_question_form=false（How/What/When/Where 形でない）")
        if transformation_strength == "弱":
            failure_reasons.append(
                f"transformation_strength=弱（{strength_basis or '根拠未記述'}）"
            )

        python_passed = not failure_reasons

        if python_passed:
            final_reason = llm_reason or (
                f"合格（変換強度={transformation_strength}）"
            )
        else:
            llm_part = f" / LLM理由: {llm_reason}" if llm_reason else ""
            final_reason = (
                f"Python判定不合格: {', '.join(failure_reasons)}{llm_part}"
            )

        return {
            "passed": python_passed,
            "skipped": False,
            "is_issue": True,
            "reason": final_reason,
            "lens_from_flow": lens_from_flow,
            "is_proper_question_form": is_proper_question_form,
            "transformation_strength": transformation_strength,
            "strength_basis": strength_basis,
            "expected_output": expected_output,
            "llm_passed": bool(parsed.get("passed", False)),
            "stage": "lower",
        }


# ────────────────────────────────────────
# Pipeline 統合 API
# ────────────────────────────────────────

def run_checkers(
    data: Any,
    context: dict | None = None,
    api_key: str | None = None,
    upper: UpperEggChecker | None = None,
    lower: LowerEggChecker | None = None,
    skip_lower: bool = False,
) -> dict:
    """Upper / Lower を並列実行し、不合格があれば返す（skip_lower=True 時は Upper のみ）。

    候補4 並列化: 旧来は Upper → 合格時のみ Lower の順次だったが、両方を並列実行
    することで「Upper 合格時の総時間」を半減（Upper 不合格でも Lower の結果は捨てる
    ──「Upper 不合格時の Lower スキップ」というショートカットを失う代わりに、Upper
    合格時の典型ケースで時間半減）。skip_lower=True なら Lower は呼ばない (既存挙動)。

    upper / lower にインスタンスを渡せばクライアントを使い回せる。未指定なら都度生成。
    並列実行時は両 instance 独立なので race condition なし。

    skip_lower=True なら下位（#38）チェッカーを強制スキップする。
    CRF を出力するエージェントが、CRF の zz/aa が含む「問いかけ」「聞き直す」
    等の質問語を LowerEggChecker が論点と誤認するのを防ぐ用途。

    戻り値:
      合格: {passed: True, upper: {...}, lower: {...}}
      不合格: {passed: False, reason: str, stage: "upper"|"lower",
              detail: 詳細 dict}
    """
    u = upper or UpperEggChecker(api_key=api_key)

    # skip_lower のときは Upper のみ実行（並列化対象外）
    if skip_lower:
        upper_r = u.check(data, context=context)
        if not upper_r.get("passed", True):
            return {
                "passed": False,
                "reason": upper_r.get("reason", ""),
                "stage": "upper",
                "detail": upper_r,
            }
        return {
            "passed": True,
            "upper": upper_r,
            "lower": {
                "passed": True,
                "skipped": True,
                "is_issue": False,
                "reason": "skip_lower=True（CRF 出力等で lower を強制スキップ）",
                "stage": "lower",
            },
        }

    # 両方並列実行（候補4）
    lo = lower or LowerEggChecker(api_key=api_key)
    with ThreadPoolExecutor(max_workers=2) as ex:
        fut_upper = ex.submit(u.check, data, context=context)
        fut_lower = ex.submit(lo.check, data, context=context)
        upper_r = fut_upper.result()
        lower_r = fut_lower.result()

    # Upper 不合格 → Lower 結果は捨てて upper の不合格を返す
    if not upper_r.get("passed", True):
        return {
            "passed": False,
            "reason": upper_r.get("reason", ""),
            "stage": "upper",
            "detail": upper_r,
        }

    if not lower_r.get("passed", True):
        return {
            "passed": False,
            "reason": lower_r.get("reason", ""),
            "stage": "lower",
            "detail": lower_r,
        }

    return {
        "passed": True,
        "upper": upper_r,
        "lower": lower_r,
    }


# ────────────────────────────────────────
# テストサンプル（--test モード用）
# ────────────────────────────────────────

# 修正 A・B のスキーマで判定できるべき固定サンプル。
# expect は「明確に判定できる結果」のみ持たせる。グレーケースは
# expect={} にして観察のみ（PASS/FAIL 判定しない）。
# 実データの抜粋元: outputs/output_20260521_235816_eggs_all.json
TEST_SAMPLES: list[dict] = [
    # ── #37（UpperEggChecker）用 ──
    {
        "label": "#37 造語あり（一語派・行動派…）",
        "data": (
            "各リーダー（一語派・行動派・理念派・全部に入れたい派・"
            "どこにも入らない派）と、その振り分け対象となる現場担当者"
        ),
        "context": {
            "agent_label": "test_upper_jargon",
            "preceding_flow": (
                "[ある部署のバリュー案]を各グループが提出。方向性も粒度もバラバラ。"
            ),
            "occurred_cases": [{
                "source": "test",
                "description": "20 個以上のバリュー案が方向性も粒度もバラバラに提出された",
            }],
        },
        "expect": {"passed": False, "has_jargon": True},
    },
    {
        "label": "#37 正常な相手（複数グループ + リーダー層）",
        "data": (
            "複数のグループ（グループA・グループB・その他）と"
            "部のリーダー層"
        ),
        "context": {
            "agent_label": "test_upper_normal",
            "preceding_flow": (
                "[ある部署のバリュー案]を、各グループ（グループA、グループB、その他）"
                "が独自に出し、部のリーダー層がそれを受け取る構図。"
            ),
            "occurred_cases": [{
                "source": "test",
                "description": "20 個以上のバリュー案が方向性も粒度もバラバラに提出された",
            }],
        },
        "expect": {"passed": True},
    },
    {
        "label": "#37 こじつけ（弱い変換）",
        "data": (
            "声の大きいグループに案が流れる問題は、各案の粒度が"
            "揃っていないからだと診断できる。"
        ),
        "context": {
            "agent_label": "test_upper_weak",
            "preceding_flow": (
                "バリュー案の取りまとめで、特定のグループの主張だけが採用される傾向がある。"
            ),
            "occurred_cases": [{
                "source": "test",
                "description": "声の大きいグループに案が偏って採用される事象",
            }],
        },
        "expect": {"passed": False, "conversion_strength": "弱"},
    },
    {
        "label": "#37 複雑化（ケースに紐づかない装飾）",
        "data": (
            "若手の前職比較メモと匿名で書いた違和感、進行担当による"
            "発言ラベル付け、部門長が設置した匿名意見箱"
        ),
        "context": {
            "agent_label": "test_upper_complication",
            "preceding_flow": (
                "終売間近の旧型ポンプの在庫が倉庫に積み上がっており、"
                "生産管理と営業で責任の押し付け合いになっている。"
            ),
            "occurred_cases": [{
                "source": "test",
                "case_name": "終売在庫の責任押し付け",
                "description": "在庫処分の責任者が決まらず判断が止まる",
            }],
        },
        "expect": {"passed": False, "negative_traces_to_case": False},
    },
    {
        "label": "#37 yy が『場』（グレー、観察のみ）",
        "data": (
            "比較表を運用する場そのもの（バリュー案が現場で機能し続けているかを"
            "継続観測する枠）"
        ),
        "context": {
            "agent_label": "test_upper_grey_place",
            "preceding_flow": (
                "週次のバリュー案レビューで、比較表が形骸化していないかを"
                "別部門が確認する仕組みが必要だと議論された。"
            ),
            "occurred_cases": [{
                "source": "test",
                "description": "比較表の運用が止まり、現場との乖離が広がる事象",
            }],
        },
        "expect": {},  # YY が「場」だが #37 観点でグレー、観察のみ
    },
    # ── #38（LowerEggChecker）用 ──
    {
        "label": "#38 論点でないテキスト（自動スキップ）",
        # 「現場担当者が業務で迷った場面を書きとめた記録」型の宣言文。
        # 場面の記録なので問い（How/What/When/Where）の形ではなく、
        # かつネガ→ポジ変換は明確（迷う場面が共有されない → 記録で共有可能）。
        # upper を通過し lower で is_issue=false → skipped=True になることを確認。
        "data": (
            "営業1課の現場担当者が、自部署のバリュー案を文章に起こす段で"
            "『これは行動規範レベルで書くべきか、心構えレベルで書くべきか』"
            "と判断に迷い、いったん手を止めた場面を、議事担当が記録した。"
        ),
        "context": {
            "agent_label": "test_lower_non_issue",
            "preceding_flow": (
                "現場担当者がバリュー案を文章に起こすときに、粒度のレベル分け"
                "（行動規範 vs 心構え）で判断に迷う場面が頻発している。"
            ),
            "occurred_cases": [{
                "source": "test",
                "description": (
                    "20 個以上のバリュー案が、行動規範レベルと心構えレベルが"
                    "混在した粒度で提出され、書き手が粒度判断で手を止める"
                ),
            }],
        },
        "expect": {"skipped": True, "passed": True},
    },
    {
        "label": "#38 正しい論点（How 形 + 流れから導かれた視点）",
        "data": (
            "How: 案の粒度が揃わずまとめが止まるとき、行動規範レベルと心構えレベルを"
            "分けて並べ直すには、どの順序でリーダーに提示すれば良いか？"
        ),
        "context": {
            "agent_label": "test_lower_proper",
            "preceding_flow": (
                "バリュー案が方向性も粒度もバラバラ。粒度に行動規範レベルと"
                "心構えレベルが混在している、という視点が議論で立ち上がった。"
            ),
            "input": (
                "バラバラなバリュー案を、各リーダーが納得する形で並べる手順が決まらない"
            ),
            "occurred_cases": [{
                "source": "test",
                "case_name": "粒度のバラつき",
                "description": "案が行動規範レベルと心構えレベルに混在",
            }],
        },
        "expect": {
            "passed": True,
            "lens_from_flow": True,
            "is_proper_question_form": True,
        },
    },
    {
        "label": "#38 Why の論点（問いの形が不適格）",
        "data": (
            "Why: なぜ各グループの粒度がバラバラなのか？"
        ),
        "context": {
            "agent_label": "test_lower_why",
            "preceding_flow": (
                "バリュー案が方向性も粒度もバラバラ。各グループの背景が違うことが"
                "原因として議論で出ている。"
            ),
            "input": (
                "バラバラなバリュー案をまとめる手順が決まらない"
            ),
            "occurred_cases": [{
                "source": "test",
                "case_name": "粒度のバラつき",
                "description": "案が行動規範レベルと心構えレベルに混在",
            }],
        },
        "expect": {"passed": False, "is_proper_question_form": False},
    },
    {
        "label": "#38 視点が急に出た論点（上位 or 下位どちらかで不合格）",
        "data": (
            "How: 戦国時代の合戦戦略の視点から、バリュー案の粒度問題を"
            "どう並べ直すか？"
        ),
        "context": {
            "agent_label": "test_lower_sudden_lens",
            "preceding_flow": (
                "バリュー案が方向性も粒度もバラバラ。粒度の違いをどう扱うかが議論されている。"
                "戦国時代・合戦・兵法は議論で一度も出ていない。"
            ),
            "input": (
                "バラバラなバリュー案をまとめる手順が決まらない"
            ),
            "occurred_cases": [{
                "source": "test",
                "case_name": "粒度のバラつき",
                "description": "案が行動規範レベルと心構えレベルに混在",
            }],
        },
        # 急に出た視点は上位（conversion_strength=弱）でも下位（lens_from_flow=false）
        # でも捕まる。passed=False だけを確認する（どちらの stage でも OK）
        "expect": {"passed": False},
    },
]


def _get_nested_value(result: dict, key: str):
    """run_checkers の戻り値から key の値を探す。

    探索順: トップレベル → result['upper'] → result['lower'] → result['detail']
    （合格時は upper/lower、不合格時は stage に応じた detail に詳細が入る）。
    見つからなければ None。
    """
    if not isinstance(result, dict):
        return None
    if key in result:
        return result[key]
    for nest_key in ("upper", "lower", "detail"):
        nest = result.get(nest_key)
        if isinstance(nest, dict) and key in nest:
            return nest[key]
    return None


def _run_test_mode() -> int:
    """TEST_SAMPLES を順に run_checkers に通し、expect と照合して結果を表示。

    戻り値はプロセス終了コード。FAIL が 1 つでもあれば 1。
    """
    api_key = _ensure_api_key()
    if not api_key:
        print("[警告] ANTHROPIC_API_KEY 未設定。checker は passed=True を返すので",
              file=sys.stderr)
        print("       テストの判定が全部合格に見えます。.env を確認してください。",
              file=sys.stderr)

    # チェッカーインスタンスは使い回す（クライアントキャッシュ）
    upper = UpperEggChecker(api_key=api_key)
    lower = LowerEggChecker(api_key=api_key)

    n_total = len(TEST_SAMPLES)
    n_pass = 0
    n_fail = 0
    n_observe = 0

    print(f"=== meaning_checker --test ({n_total} sample) ===")
    for i, sample in enumerate(TEST_SAMPLES, 1):
        label = sample.get("label", f"sample {i}")
        data = sample.get("data", "")
        context = sample.get("context") or {}
        expect = sample.get("expect") or {}

        result = run_checkers(
            data, context=context, upper=upper, lower=lower,
        )

        print(f"\n[{i}/{n_total}] {label}")
        # 主要フィールドを表示
        actual_passed = result.get("passed")
        stage = result.get("stage", "")
        reason = result.get("reason", "")
        if not reason:
            # 合格時、reason がトップにない場合 upper/lower から拾う
            for k in ("upper", "lower"):
                nested = result.get(k) or {}
                if nested.get("reason"):
                    reason = nested.get("reason")
                    break
        print(f"   passed={actual_passed}, stage={stage or '(top)'}")
        if reason:
            print(f"   reason: {str(reason)[:200]}")

        # 期待値が空 → 観察のみ
        if not expect:
            print("   [OBSERVE] expect 空、観察のみ")
            n_observe += 1
            continue

        # 期待値の各キーを照合
        mismatches: list[tuple[str, object, object]] = []
        for k, v in expect.items():
            actual = _get_nested_value(result, k)
            if actual != v:
                mismatches.append((k, v, actual))

        if not mismatches:
            print("   [PASS]")
            n_pass += 1
        else:
            print("   [FAIL]")
            for k, exp_v, act_v in mismatches:
                print(f"     {k}: expected={exp_v!r}, actual={act_v!r}")
            n_fail += 1

    print()
    print("=" * 60)
    judged = n_pass + n_fail
    print(f"{n_pass}/{judged} passed"
          + (f" ({n_observe} observation only)" if n_observe else ""))
    print("=" * 60)
    return 0 if n_fail == 0 else 1


# ────────────────────────────────────────
# CLI（手動スモークテスト用）
# ────────────────────────────────────────

def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "意味チェッカー（卵 #37 + #38）の手動実行。"
            " 標準入力 / 引数で対象テキスト or JSON を渡し、判定結果を JSON で返す。"
        ),
    )
    p.add_argument(
        "text",
        nargs="?",
        default=None,
        help="判定対象テキスト or JSON 文字列（未指定なら標準入力から）",
    )
    p.add_argument(
        "--context",
        default=None,
        help="文脈 JSON 文字列（任意）",
    )
    p.add_argument(
        "--only",
        choices=["upper", "lower", "both"],
        default="both",
        help="どのチェッカーを走らせるか（既定: both）",
    )
    p.add_argument(
        "--test",
        action="store_true",
        help=(
            "TEST_SAMPLES（固定サンプル）を順に判定し、各サンプルに PASS/FAIL を"
            "表示、最後に N/M passed のサマリを出す。Brain A フル実行不要で"
            "意味チェッカーの判定ロジックを数十秒で検証できる。"
        ),
    )
    return p


def _cli_main(argv: list[str]) -> int:
    args = _build_cli_parser().parse_args(argv)

    # --test モード: TEST_SAMPLES を一括判定して終了
    if args.test:
        return _run_test_mode()

    raw_text = args.text if args.text is not None else sys.stdin.read()
    if not raw_text.strip():
        print("エラー: 判定対象が空です。", file=sys.stderr)
        return 1

    context: dict | None = None
    if args.context:
        try:
            context = json.loads(args.context)
            if not isinstance(context, dict):
                print("--context は JSON オブジェクトである必要があります。",
                      file=sys.stderr)
                return 1
        except json.JSONDecodeError as e:
            print(f"--context の JSON パース失敗: {e}", file=sys.stderr)
            return 1

    # 入力が JSON 解釈できるなら dict にする（structured 判定）
    data: Any = raw_text
    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError):
        pass

    if args.only == "upper":
        result = UpperEggChecker().check(data, context=context)
    elif args.only == "lower":
        result = LowerEggChecker().check(data, context=context)
    else:
        result = run_checkers(data, context=context)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(_cli_main(sys.argv[1:]))
