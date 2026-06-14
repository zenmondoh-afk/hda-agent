"""Brain B: CRF からイシューツリーを生成する装置（Step 1: 最小実装）。

Brain A（minimal_brushup.py の HDA）が生成した最終 CRF と視点セットを入力とし、
以下の 4 ステップでイシューツリーを生成して JSON で出力する：

  ① QuestionGeneratorAgent  : 良質な題材（問い）を 1 つ生成
  ② IssueConverterAgent      : 視点を How/What/Where/When の論点に変換
  ③ SubIssueGeneratorAgent   : 各論点に対し、卵カタログから動的選択した卵で
                                サブ論点を生成（誰かの視点で）
  ④ WorkPlanGeneratorAgent   : 各サブ論点に対し、ワーク（成果物 + depends_on）を列挙
     WorkPlanCheckerAgent    : ワーク間の整合性をチェック

実行例:
    py brain_b.py outputs/output_20260520_114753_eggs_all.json

既存の minimal_brushup.py は一切変更しない。
共通ヘルパー（_AnalyzerAgent / _cached / _parse_json_dict / load_text / MODEL）は
minimal_brushup から import する。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from anthropic import Anthropic, APIError
from dotenv import load_dotenv

# Windows コンソールの cp932 対策
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except (AttributeError, OSError):
    pass

# minimal_brushup から共通機構を借りる（既存ファイルは一切変更しない）
from minimal_brushup import (
    MODEL,
    BASE_DIR,
    KNOWLEDGE_DIR,
    KNOWLEDGE_FILES,
    OUTPUT_DIR,
    _AnalyzerAgent,
    _cached,
    _parse_json_dict,
    load_text,
    # 意味チェッカー（卵 #37 + #38）関連の定数・ヘルパー
    MEANING_CHECK_ENABLED,
    MEANING_CHECK_MAX_RETRIES,
    MEANING_CHECK_PROHIBITION_TEXT,
    _set_meaning_check_log_path,
    # トークン計測ラッパ
    _create_with_usage,
)

# Brain B 用の定数
# 指示文 H: synthesize 廃止 (3-5 厳守の反転)。Converger は group/name/order のみ。
# F の削除テストと G-b の severity は issue_converter に移設。
# dedup を独立段 (IssueDedupAgent) として新設。新スキーマ: issue_groups が主出力。
# G-a (Brain A の前提失敗) は無変更。
# 履歴:
#   "0.1"   版管理導入時点 (Brain B coordinator 初期)
#   "0.2"   指示文 F: IssueConverger に削除テスト規律
#   "0.3"   指示文 F + G-b: 削除テスト + 並び順 (stakes/時系列)
#   "0.4"   指示文 H: synthesize 廃止、issue_converter に stakes/severity/削除テスト
#           移設、dedup 独立段新設、Converger を group+name+order に痩せる
#   "0.5"   指示文 H-fix: (A) サイレントロスのカバレッジ点検 (catch-all 回収 +
#           coverage_log)、(B) issue_converter を per-issue step 化 (stakes 先 →
#           問い後 → 削除テスト)、stakes 4 要素必須、deletion_test_applied 非対称
#           フラグ (false 一方向トリガー)。(i) dedup-split は保留 (まず (ii) で
#           効果を見る)。
#   "0.5.1" 候補3 並列化: QuestionGenerator と IssueConverter を 2 並列実行。
#           プロンプト無変更、per-thread に local instance を作って race 回避。
#   "0.6-week-aligned-viewpoints"
#           指示文 I: viewpoints の読み出しを weeks[-1] 機械決め打ちから、
#           final_crf と同じ週を選ぶ方式に変更。優先順位:
#           (a) final_crf_source.week_index (Brain A 0.5+ の明示タグ)
#           (b) CRF 突き合わせで週特定 (旧 Brain A 出力後方互換)
#           (c) weeks[-1] フォールバック + 警告
#           論点が final_crf と別問題を答える correctness 問題を修正。
#           プロンプト変更なし、入力 viewpoints の選択ロジック変更のみ。
#   "0.7-established-open-split"
#           指示文 J: Brain A の sub_issues / workplan_elements を読んで、
#           論点 (established_issues, 橋付き) と 残論点 (open_issues, abandoned
#           + viewpoint 由来) に分解して出力に上げる。
#           established_issues は workplan_elements の established_case と
#           phase6_established_crf から組む。橋 CRF (phase6_established_crf) は
#           source_sub_issue_id で元 sub_issue とリンクし、bridge_crf フィールドに
#           xx/yy/zz/aa を載せる。
#           open_issues は abandoned sub_issues を case_name で dedup (w1 優先、
#           w2 retry は merged_sub_issue_ids に統合) + 旧 issue_groups を
#           kind=viewpoint_question で wholesale 追加。
#           既存 issue_groups / issues / raw_issues は後方互換のため残す。
#           プロンプト変更なし、出力組み立ての追加のみ。
#   "0.8-principle-lens"
#           lens を軸から原理へ (連動・三エージェント) の Brain B 側適用:
#           - IssueConverter / Dedup / Converger を bypass (軸が消えたので
#             素材論点の合成は意味を失う、コード自体は残置で dead path)。
#             IssueConverterAgent.VERSION → 0.6-bypassed。
#           - _build_established_and_open_issues 改修:
#             ・open_issues = abandoned_case のみ (viewpoint_question 経路削除)。
#             ・established_issue に principle (final_viewpoints から) と
#               解いた CRF (bridge_crf) を載せる。
#             ・split-leak 解消: bridged の case_name を open から除外。
#           - 連動: minimal_brushup の ViewpointEnumerator 0.2-principle、
#             CRFRewriter 0.2-principle-zz と同時に land する (部分 merge 不可)。
#   "0.9-surface-principle-issue"
#           目的語の論点を surface (最小)。原理→行動 が含意する「行動の目的語を
#           問う『…は何か』」を明示する。rewriter-emits 方式: CRFRewriter
#           0.3-bridge-issue が行動の目的語を開いた bridge_issue を各週に persist
#           済み、Brain B はそれを読むだけ (LLM 不要)。
#           - _build_established_and_open_issues に kind=principle_issue を週ごとに
#             追加。question=week.bridge_issue、principle=その週の原理、
#             advances_cases=その週の case_robust ケース (week_id で紐づけ)。
#           - case_robust / phase6_bridged / open_issues は従来通り (追加であって
#             置換でない)。issues: [] 維持、established と open に case_name 重複なし。
#           - 連動: minimal_brushup 0.7-bridge-issue (CRFRewriter 0.3-bridge-issue)。
#   "0.11-egg-propagation"  v0.5.1 binder 結果 (viewpoints.egg) を Brain B 出力に
#           伝播 (option 1: 「成果物に出ない層」の解消・第一歩)。case_robust /
#           phase6_bridged は final_viewpoints.egg、principle_issue は各週の
#           viewpoints.egg、abandoned_case は originating week の viewpoints.egg を
#           貼る。HTML export 側の表示拡張は別タスク (option 3)、本変更は伝播のみ。
#           _build_established_and_open_issues に _egg_for_week_id helper 追加。
#   "0.10-egg-cluster-convergence"  build フェーズ ③: egg_cluster_convergence v0.1 を
#           Brain B の収束パスとして統合。①(egg-binding) と ②(provenance_order) を
#           consume し、問題のフォーク構造 (egg cluster = forks、orderling = provenance)
#           を提示する。中核命題:「収束 = クラスタリング、1つに混ぜることでない」
#           「収束は flow 数を減らさない」「順序は ② から、LLM 再推定なし」
#           「候補 merge は ① 独立基準継承・保守倒し (false-merge > false-split)」
#           「foundation_echo は論点フォークと分離」。pipeline 既存出力は無改変、
#           "egg_cluster_convergence" フィールドを純粋追加。新 agent
#           CandidateEggMerger 0.1-question-identity (egg_cluster_convergence.py 内、
#           module standalone 性維持)。
BRAIN_B_VERSION = "0.11-egg-propagation"
BRAIN_B_PROMPTS_DIR = BASE_DIR / "prompts"
BRAIN_B_PROMPT_FILES = {
    "question": "brain_b_question_generator.md",
    "issue": "brain_b_issue_converter.md",
    "subissue": "brain_b_subissue_generator.md",
    "workplan": "brain_b_workplan_generator.md",
    "workplan_check": "brain_b_workplan_checker.md",
}


# ────────────────────────────────────────
# 指示文 I: viewpoints を final_crf と同じ週から読むヘルパー
# ────────────────────────────────────────

def _select_viewpoints_for_final_crf(
    weeks: list[dict],
    final_crf: dict,
    final_crf_source: dict | None,
) -> tuple[dict, str]:
    """final_crf と同じ週の viewpoints を選ぶ。

    指示文 I: Brain A の final_crf がどの週から来たかに合わせて Brain B が
    viewpoints を読む。旧来は weeks[-1] を機械的に読んでいたため、Week 2 で
    drift した viewpoints から論点を作っていた問題を修正。

    優先順位:
      (a) final_crf_source.kind == "week" で week_index 妥当 → その週
      (b) final_crf_source なし or 妥当でない場合は CRF 突き合わせで週を特定
      (c) どの週とも一致しない場合は weeks[-1] フォールバック (警告)

    戻り値: (viewpoints_dict, source_info_str)
    """
    if not weeks:
        return {}, "no_weeks"

    # (a) 明示タグ
    if isinstance(final_crf_source, dict):
        kind = final_crf_source.get("kind")
        idx = final_crf_source.get("week_index")
        if kind == "week" and isinstance(idx, int) and 0 <= idx < len(weeks):
            vp = weeks[idx].get("viewpoints") or {}
            return vp, f"week[{idx}] (explicit tag from Brain A)"

    # (b) CRF 突き合わせ
    if final_crf and isinstance(final_crf, dict):
        for idx, w in enumerate(weeks):
            rewritten = w.get("rewritten_crf") or {}
            if (
                isinstance(rewritten, dict)
                and rewritten.get("xx", "") == final_crf.get("xx", "")
                and rewritten.get("yy", "") == final_crf.get("yy", "")
                and rewritten.get("zz", "") == final_crf.get("zz", "")
                and rewritten.get("aa", "") == final_crf.get("aa", "")
            ):
                vp = weeks[idx].get("viewpoints") or {}
                return vp, f"week[{idx}] (matched by CRF compare)"

    # (c) フォールバック: weeks[-1] + 警告
    print(
        "[警告] 指示文 I: final_crf がどの週の rewritten_crf とも一致せず、"
        "weeks[-1] にフォールバック (Phase6 で new_crf に化けた可能性 or initial のまま)",
        file=sys.stderr,
    )
    vp = weeks[-1].get("viewpoints") or {}
    return vp, f"week[-1] (fallback, len(weeks)={len(weeks)})"


# ────────────────────────────────────────
# 指示文 J: 論点/残論点の分解ヘルパー
# ────────────────────────────────────────

def _build_established_and_open_issues(
    input_data: dict,
    viewpoint_groups: list[dict],
    final_viewpoints: dict | None = None,
) -> tuple[list[dict], list[dict], list[dict]]:
    """指示文 J + lens を軸から原理へ + surface-principle-issue:
       Brain A の sub_issues / workplan_elements から、論点 (established) と
       残論点 (open) を組む。lens=軸→原理 で viewpoint_question 経路を削除し、
       open_issues は abandoned_case のみに。established_issue には principle と
       解いた CRF を載せる (final_viewpoints.principle を引く)。

    surface-principle-issue: 各週の bridge_issue (rewriter が行動の目的語を
       「…は何か」に開いた問い) を kind=principle_issue として established に追加する。
       case ベース (case_robust / phase6_bridged) だけでは読者が論点を自分で読み取る
       必要があった穴を埋める。principle_issue は追加であって case の置換ではない。

    論点 = 解けた問い + 橋 (established_case + phase6_established_crf)
           + 目的語の論点 (principle_issue、週ごと)
    残論点 = 解けなかった問い (abandoned sub_issues、case_name で dedup)
            ※ viewpoint_question は削除 (軸が消えたので)

    split-leak 解消: bridged は established のみ、abandoned は open のみ。
    同 case_name が両方に出ないよう、open は workplan_elements に含まれる
    case_name (= 解けた) を除外する。

    戻り値: (established_issues, open_issues, open_issues_dedup_log)

    viewpoint_groups: 後方互換のため引数は残すが、現実装では使わない
                     (軸が消えたので viewpoint_question を作らない)。
    final_viewpoints: final_crf の週の viewpoints。principle を established_issue
                     に載せるために使う。
    """
    sub_issues = input_data.get("sub_issues") or []
    workplan_elements = input_data.get("workplan_elements") or []
    final_viewpoints = final_viewpoints or {}
    principle = str(final_viewpoints.get("principle", "")).strip()
    # v0.10-egg-cluster-convergence 連動: viewpoints.egg を issue へ伝播 (option 1)。
    # binder (v0.5.1-foundation-narrow) の結果を成果物 HTML へ繋ぐ第一歩。
    # final_viewpoints.egg を case_robust/phase6_bridged に、各週の viewpoints.egg を
    # principle_issue に、originating week の viewpoints.egg を abandoned_case に貼る。
    final_egg = final_viewpoints.get("egg") if isinstance(final_viewpoints.get("egg"), dict) else None
    # week_id 文字列 ("w1" / "w2" / "p7_1") からその週の viewpoints.egg を引く helper
    _weeks_for_lookup = input_data.get("weeks") or []

    def _egg_for_week_id(week_id_str: str) -> dict | None:
        if not week_id_str:
            return None
        s = str(week_id_str).strip()
        # "w1" / "w2" → weeks[].week == int で逆引き (最初に一致する週)
        if s.startswith("w") and s[1:].isdigit():
            target_num = int(s[1:])
            for w in _weeks_for_lookup:
                if isinstance(w, dict) and w.get("week") == target_num:
                    vp = w.get("viewpoints") or {}
                    if isinstance(vp, dict) and isinstance(vp.get("egg"), dict):
                        return vp["egg"]
                    return None
            return None
        # 直接マッチ ("p7_1" 等)
        for w in _weeks_for_lookup:
            if isinstance(w, dict) and str(w.get("week", "")) == s:
                vp = w.get("viewpoints") or {}
                if isinstance(vp, dict) and isinstance(vp.get("egg"), dict):
                    return vp["egg"]
                return None
        return None

    # sub_issue_id → sub_issue の引き表
    sub_by_id = {
        str(s.get("sub_issue_id", "")).strip(): s
        for s in sub_issues
        if isinstance(s, dict)
    }

    # ── established_issues を組む ──
    established: list[dict] = []
    # split-leak 対策: established に含まれる case_name を集め、open から除外
    established_case_names: set[str] = set()
    for we in workplan_elements:
        if not isinstance(we, dict):
            continue
        wtype = we.get("type")
        content = we.get("content") or {}
        if not isinstance(content, dict):
            content = {}
        week_id = str(we.get("week_id", "")).strip()

        if wtype == "established_case":
            # CRFCaseVerifier で「成立」と判定されたケース (元 CRF のまま成立、橋なし)
            case_name = str(content.get("case_name", "")).strip()
            if case_name:
                established_case_names.add(case_name)
            established.append({
                "kind": "case_robust",
                "case_name": case_name,
                "judgment": str(content.get("judgment", "")).strip(),
                "context": str(content.get("context", "")).strip(),
                "principle": principle,  # lens=軸→原理: その週の真理を載せる
                "egg": final_egg,  # v0.5.1 binder 結果伝播
                "week_id": week_id,
            })
        elif wtype == "phase6_established_crf":
            # Phase6 が解いた橋 CRF
            src_id = str(we.get("source_sub_issue_id", "")).strip()
            src_si = sub_by_id.get(src_id, {})
            target_case = src_si.get("target_case") or {}
            case_name = (
                str(target_case.get("case_name", "")).strip()
                or str(src_si.get("case_name", "")).strip()
            )
            if case_name:
                established_case_names.add(case_name)
            established.append({
                "kind": "phase6_bridged",
                "source_sub_issue_id": src_id,
                "case_name": case_name,
                "bridge_crf": {
                    "xx": str(content.get("xx", "")).strip(),
                    "yy": str(content.get("yy", "")).strip(),
                    "zz": str(content.get("zz", "")).strip(),
                    "aa": str(content.get("aa", "")).strip(),
                },
                "principle": principle,  # 解いた CRF の根 (原理)
                "egg": final_egg,  # v0.5.1 binder 結果伝播
                "original_reason": str(target_case.get("reason", "")).strip(),
                "original_missing": str(target_case.get("missing", "")).strip(),
                "week_id": week_id,
            })

    # ── principle_issue: 行動の目的語を問う論点を週ごとに surface ──
    # surface-principle-issue: 原理→行動 が良い論点 (行動の目的語を問う「…は何か」)
    # を含意しているのに、出力は case ベース (case_robust / phase6_bridged) だけで
    # その論点が明示されていなかった (前回外部評価の「論点ツリーが無い」穴)。
    # rewriter-emits: CRFRewriter が行動の目的語を「…は何か」に開いた bridge_issue を
    # 各週に persist 済み。Brain B はそれを読むだけ (LLM 不要・事後抽出なし)。
    #   question        = week.bridge_issue (rewriter が開いた問い)
    #   principle       = その週の原理 (なぜこの問いが効くか)
    #   advances_cases  = その週の case_robust ケース (この論点を解けば前進するケース)
    # case_robust / phase6_bridged は従来通り残す ── principle_issue は追加であって置換でない。
    weeks = input_data.get("weeks") or []
    # case_robust の case_name を week_id ごとに集める (advances_cases 用)
    case_robust_by_week: dict[str, list[str]] = {}
    for e in established:
        if e.get("kind") != "case_robust":
            continue
        wid = str(e.get("week_id", "")).strip()
        cname = str(e.get("case_name", "")).strip()
        if not wid or not cname:
            continue
        case_robust_by_week.setdefault(wid, []).append(cname)

    principle_issues: list[dict] = []
    for w in weeks:
        if not isinstance(w, dict):
            continue
        bridge_issue = str(w.get("bridge_issue", "")).strip()
        if not bridge_issue:
            # bridge_issue 未取得 (旧データ or rewrite 失敗) なら論点を起こさない安全弁
            continue
        vp = w.get("viewpoints") or {}
        week_principle = str(vp.get("principle", "")).strip()
        week_egg = vp.get("egg") if isinstance(vp.get("egg"), dict) else None
        # 週インデックス (week フィールド) から week_id を作り、case_robust と紐づける。
        # established_case は _register_established_case(f"w{n}", ...) で week_id を持つ。
        week_num = w.get("week")
        week_id = f"w{week_num}" if week_num not in (None, "") else ""
        advances_cases = list(case_robust_by_week.get(week_id, []))
        principle_issues.append({
            "kind": "principle_issue",
            "question": bridge_issue,          # 「[目的語]は何か」
            "principle": week_principle,        # なぜこの問いが効くか
            "egg": week_egg,                    # v0.5.1 binder 結果伝播 (週ごと)
            "advances_cases": advances_cases,   # 解けば前進する case_robust ケース
            "week_id": week_id,
        })
    # principle_issue は established_issues に追加 (case ベースの後ろに並べる)
    established.extend(principle_issues)

    # ── open_issues = abandoned_case のみ ──
    # lens=軸→原理: viewpoint_question 経路は削除 (軸が消えた)
    # split-leak 対策: established に含まれる case_name は open から除外
    abandoned_by_name: dict[str, dict] = {}
    for s in sub_issues:
        if not isinstance(s, dict):
            continue
        if s.get("established"):
            continue
        tc = s.get("target_case") or {}
        if not isinstance(tc, dict):
            tc = {}
        name = (
            str(tc.get("case_name", "")).strip()
            or str(s.get("case_name", "")).strip()
        )
        if not name:
            continue
        # split-leak 対策: established に同名がある (= 別週で解けた) なら open に出さない
        if name in established_case_names:
            continue
        sid = str(s.get("sub_issue_id", "")).strip()
        wid = str(s.get("week_id", "")).strip()
        if name not in abandoned_by_name:
            abandoned_by_name[name] = {
                "kind": "abandoned_case",
                "source_sub_issue_id": sid,  # 代表 = 最初に登場 (w1 優先)
                "merged_sub_issue_ids": [sid] if sid else [],
                "case_name": name,
                "reason": str(tc.get("reason", "")).strip(),
                "missing": str(tc.get("missing", "")).strip(),
                # v0.5.1 binder 結果伝播: originating week (代表) の viewpoints.egg
                # を貼る。case が起きた文脈の binder 判定を保つ。
                "egg": _egg_for_week_id(wid),
                "week_ids": [wid] if wid else [],
            }
        else:
            entry = abandoned_by_name[name]
            if sid and sid not in entry["merged_sub_issue_ids"]:
                entry["merged_sub_issue_ids"].append(sid)
            if wid and wid not in entry["week_ids"]:
                entry["week_ids"].append(wid)

    open_issues: list[dict] = list(abandoned_by_name.values())

    # dedup_log: merge が発生した case_name だけ記録
    dedup_log: list[dict] = []
    for name, entry in abandoned_by_name.items():
        if len(entry["merged_sub_issue_ids"]) > 1:
            dedup_log.append({
                "case_name": name,
                "merged_sub_issue_ids": list(entry["merged_sub_issue_ids"]),
                "week_ids": list(entry["week_ids"]),
            })

    return established, open_issues, dedup_log


# ────────────────────────────────────────
# Brain B エージェント群
# ────────────────────────────────────────

def _build_brain_b_user_text(
    sections: list[tuple[str, str]],
    output_instruction: str,
) -> str:
    """Brain B 共通の user_text 構築ヘルパー。
    sections: [(見出し, 本文), ...]
    """
    parts: list[str] = []
    for title, body in sections:
        parts.append(f"# {title}")
        parts.append(body)
        parts.append("")
    parts.append("# 出力指示")
    parts.append(output_instruction)
    return "\n".join(parts)


class _BrainBAgent(_AnalyzerAgent):
    """Brain B エージェントの共通基底。

    LLM 推論箇所の可視化:
      - AGENT_KIND: 用途識別子
      - UPGRADABLE_TO_EGG: 「自由生成 → 卵化」できる候補か（後で卵に昇格できるか）
      - EGG_HINT: 既に何らかの卵を使っているならその概要、未卵化なら None

    各サブクラスはこの 3 つを上書きすること。
    """

    AGENT_KIND: str = "base"
    UPGRADABLE_TO_EGG: bool = True
    EGG_HINT: str | None = None

    def __init__(
        self, api_key: str, sys_prompt: str, knowledge: str = "",
    ) -> None:
        super().__init__(api_key)
        # クラス変数 SYS は触らず、インスタンス変数で上書き
        self.SYS = sys_prompt
        self.knowledge = knowledge

    def _call_with_knowledge(self, user_text: str) -> dict:
        """knowledge を _cached で system 先頭に置いて API を呼ぶ。

        knowledge を使わないエージェント（question / issue / workplan 等）は
        self.knowledge="" のままで OK。SYS のみで動作する。
        """
        system_blocks: list[dict] = []
        if self.knowledge:
            system_blocks.append(_cached(f"# 知識ベース\n\n{self.knowledge}"))
        if self.SYS:
            system_blocks.append({"type": "text", "text": self.SYS})
        if not system_blocks:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL} SYS プロンプトが空",
            }
        # 意味チェッカー対応の事前禁止文（造語・複雑化予防）を SYS の後ろに追加
        system_blocks.append(
            {"type": "text", "text": MEANING_CHECK_PROHIBITION_TEXT},
        )

        label = self.LABEL
        try:
            msg = _create_with_usage(
                self.client,
                agent_label=label,
                item_label="_call_with_knowledge",
                attempt=getattr(self, "_current_attempt", 1),
                model=MODEL,
                max_tokens=self.MAX_TOKENS,
                system=system_blocks,
                messages=[{"role": "user", "content": user_text}],
            )
            raw = msg.content[0].text.strip()
        except APIError as e:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{label} APIエラー: {e}",
            }
        except Exception as e:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{label} 予期せぬエラー: {e}",
            }
        return _parse_json_dict(raw, source_label=label)


class QuestionGeneratorAgent(_BrainBAgent):
    """Brain B ①: 良質な題材生成。

    更新 CRF と元題材から、CRF の 4 要素を踏まえた良質な問いを 1 つ生成する。
    """

    LABEL = "QuestionGeneratorAgent"
    AGENT_KIND = "question_generator"
    UPGRADABLE_TO_EGG = True
    EGG_HINT = None  # まだ卵化されていない

    def generate(self, topic: str, updated_crf: dict) -> dict:
        base_text = _build_brain_b_user_text(
            sections=[
                ("topic（元題材）", topic),
                ("updated_crf（Brain A の最終 CRF）",
                 json.dumps(updated_crf, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "good_question": "",
                    "reasoning": parsed.get("reason", "(取得失敗)"),
                    "_parse_error": True,
                }
            return {
                "good_question": str(parsed.get("good_question", "")).strip(),
                "reasoning": str(parsed.get("reasoning", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(updated_crf, ensure_ascii=False),
                "preceding_flow": topic,
                "occurred_cases": [],
            },
            item_label="generate",
        )


class IssueConverterAgent(_BrainBAgent):
    """Brain B ②: 論点変換（視点 → 素材論点 + stakes/severity/削除テスト）。

    指示文 H-1: synthesize 廃止に伴い、素材論点の質の中心をここに移設。
      - 旧フィールド issue_text → question にリネーム
      - 新フィールド: stakes, severity（IssueConverger から移設）
      - 削除テスト規律（F 移設）と 3 ルール（造語/動詞一つ/CRF プレースホルダ展開）
      - 件数 5-15 を維持（水増し禁止）、3-5 厳守は廃止
    視点セットを疑問形の論点に言い換える。新しい内容を加えない。
    """

    LABEL = "IssueConverterAgent"
    AGENT_KIND = "issue_converter"
    UPGRADABLE_TO_EGG = True
    EGG_HINT = "How/What/Where/When 変換 + stakes/severity/削除テスト"
    # H-fix B: per-issue step 化 (stakes 先→問い後→削除テスト)、stakes 4 要素必須、
    #          deletion_test_applied 自己宣告フラグ (false 一方向トリガー)。
    # lens=軸→原理: 軸が消えたので BrainBCoordinator から呼ばれなくなった (bypass)。
    #               コード自体は残置 (実装は不変)、運用上は dead path。
    VERSION = "0.6-bypassed"

    _QUESTION_TYPE_ENUM = ("How", "What", "Where", "When")
    _SEVERITY_ENUM = ("high", "medium", "low")

    def convert(self, viewpoints: dict) -> list[dict]:
        base_text = _build_brain_b_user_text(
            sections=[
                ("viewpoints（Brain A が抽出した視点セット）",
                 json.dumps(viewpoints, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "issue_id は I1, I2, ... 連番。Step 順 (stakes 先 → severity → 問い草案 "
                "→ 削除テスト → 自己 check) を厳守。stakes は 4 要素 (誰が・どんな場面で・"
                "何を・どう失敗するか) 必須。deletion_test_applied は正直に書く "
                "(true をごまかしに使わない)。件数は水増ししない（通常 5-15 個）。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {"issues": [], "_parse_error": True,
                        "reason": parsed.get("reason", "")}
            raw_issues = parsed.get("issues") or []
            if not isinstance(raw_issues, list):
                return {"issues": []}
            issues: list[dict] = []
            for i, raw in enumerate(raw_issues, start=1):
                if not isinstance(raw, dict):
                    continue
                issue_id = str(raw.get("issue_id", f"I{i}")).strip() or f"I{i}"
                qtype = str(raw.get("question_type", "How")).strip()
                if qtype not in self._QUESTION_TYPE_ENUM:
                    qtype = "How"
                # 指示文 H-1: severity を拾う (enum 外は medium)
                sev_raw = str(raw.get("severity", "")).strip().lower()
                severity = sev_raw if sev_raw in self._SEVERITY_ENUM else "medium"
                # 旧 issue_text フィールドが来た場合は question にフォールバック
                question = (
                    str(raw.get("question", "")).strip()
                    or str(raw.get("issue_text", "")).strip()
                )
                # H-fix B: deletion_test_applied を非対称扱いで拾う
                # - false (LLM が「やってない」と自己宣告) → 一方向トリガー、書き直し対象
                # - true (default) → 信用しない、点検は別途出力を読んで行う
                # 未設定は true 扱い（既存 prompt との互換、明示 false でないなら通す）
                dta_raw = raw.get("deletion_test_applied")
                if isinstance(dta_raw, bool):
                    deletion_test_applied = dta_raw
                else:
                    # 文字列 "false" は false 扱い、それ以外は true
                    deletion_test_applied = (
                        str(dta_raw).strip().lower() != "false"
                    )
                issues.append({
                    "issue_id": issue_id,
                    "question": question,
                    "question_type": qtype,
                    "stakes": str(raw.get("stakes", "")).strip(),
                    "severity": severity,
                    "source_viewpoint": str(raw.get("source_viewpoint", "")).strip(),
                    "deletion_test_applied": deletion_test_applied,
                })
            return {"issues": issues}

        # 論点生成エージェント: context 厚
        result = self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(viewpoints, ensure_ascii=False),
                "preceding_flow": (
                    f"viewpoints (players/axes/common_traits): "
                    f"{json.dumps(viewpoints, ensure_ascii=False)[:600]}"
                ),
                "occurred_cases": [],
            },
            item_label="convert",
        )
        return result.get("issues", []) if isinstance(result, dict) else []


class IssueDedupAgent(_BrainBAgent):
    """Brain B ②.5: 素材論点の重複畳み（指示文 H-2 新設）。

    issue_converter 出力 (5-15 件) の中で「近い重複」を畳み、survivor だけを残す。
    書き直さない ── 残す一本の question / stakes / severity を保持。
    落とした双子は dedup_log に「kept/dropped/reason」で記録。

    「近い重複」の判定基準:
      - 同じ視点を別の語で訊いている (双子)
      - stakes が同じ失敗を指している
      - question_type と動詞核がほぼ一致

    残す一本の選び方:
      - 3 ルール (造語なし / 動詞一つ / プレースホルダなし) に従っている
      - stakes が具体的で行動阻害として明確
      - severity が高い

    件数規律: 減らす方向のみ。3 件未満まで減ったら緩める安全弁あり。
    """

    LABEL = "IssueDedupAgent"
    AGENT_KIND = "issue_dedup"
    UPGRADABLE_TO_EGG = False
    EGG_HINT = "素材論点の重複畳み (新規)"
    VERSION = "0.4-introduced"

    SYS = (
        "あなたは Brain B の論点重複畳み込みエージェント、IssueDedup です。\n\n"
        "issue_converter が出した素材論点 (5-15 件) を読み、**近い重複**を畳んでください。\n"
        "書き直しません ── 残す一本の question / stakes / severity をそのまま保持します。\n"
        "落とした双子は dedup_log に kept/dropped/reason で記録します。\n\n"
        "【近い重複の判定基準】\n"
        "- 同じ視点を別の語で訊いている (双子)\n"
        "- stakes が同じ失敗を指している\n"
        "- question_type と動詞核がほぼ一致\n\n"
        "【残す一本の選び方 (重要)】\n"
        "重複群から「一番きれいな一本」を残す。きれいさの基準:\n"
        "1. 3 ルールに従っている (造語なし / 動詞一つ / CRF プレースホルダ XX/YY/ZZ/AA なし)\n"
        "2. stakes が具体的で行動阻害として明確 (「使えない」「動かない」「説明できない」)\n"
        "3. severity が高い (high > medium > low)\n"
        "1-3 を順に見て、上位の基準で同点なら次の基準。複数残せる場合は最初の 1 つを残す。\n\n"
        "【件数規律】\n"
        "- 件数は減らす方向のみ。増やさない、書き直さない。\n"
        "- ただし survivor が 3 件未満まで減りそうな場合は dedup を緩める "
        "(最低件数の安全弁)。\n"
        "- 重複しないユニーク論点はそのまま survivor に残す。\n\n"
        "【厳守事項】\n"
        "1. survivor の question / stakes / severity を変更しない (書き直さない)\n"
        "2. issue_id をそのまま保持\n"
        "3. dedup_log に kept/dropped/reason を必ず書く\n\n"
        "【出力スキーマ】\n"
        "JSON オブジェクトのみ。前置き・後置き禁止。"
        "応答の最初の文字は `{`、最後の文字は `}`。\n"
        "{\n"
        '  "deduped_issue_ids": ["I3", "I7", "I12", "..."],\n'
        '  "dedup_log": [\n'
        "    {\n"
        '      "kept": "I3",\n'
        '      "dropped": ["I1", "I10"],\n'
        '      "reason": "I3 が一番きれい (動詞一つ、プレースホルダなし、stakes が「使えない」で明確)"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "deduped_issue_ids には survivor の issue_id を入力順 (元の I1, I2, ... の順) で並べる。\n"
        "dedup_log には kept の issue_id を必ず deduped_issue_ids に含めること。"
    )

    def dedup(self, raw_issues: list[dict]) -> dict:
        """raw_issues (issue_converter 出力) を畳む。書き直さない。

        戻り値: {"deduped_issues": [...], "dedup_log": [...]}
        deduped_issues は raw_issues の subset (id 順)。
        失敗時は raw_issues 全件を deduped_issues として返す (フォールバック)。
        """
        if not raw_issues:
            return {"deduped_issues": [], "dedup_log": []}

        # LLM に渡す payload (重い詳細は省略、判定に必要なフィールドだけ)
        payload = [
            {
                "issue_id": it.get("issue_id", ""),
                "question": it.get("question", ""),
                "question_type": it.get("question_type", ""),
                "stakes": it.get("stakes", ""),
                "severity": it.get("severity", ""),
                "source_viewpoint": it.get("source_viewpoint", ""),
            }
            for it in raw_issues
        ]
        payload_block = json.dumps(payload, ensure_ascii=False, indent=2)

        base_text = _build_brain_b_user_text(
            sections=[
                ("issues (issue_converter の素材論点、5-15 件)", payload_block),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "deduped_issue_ids は survivor の issue_id (元の順を維持)。"
                "書き直さない、減らす方向のみ。3 件未満になりそうなら dedup を緩める。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "deduped_issue_ids": [],
                    "dedup_log": [],
                    "_parse_error": True,
                    "reason": parsed.get("reason", ""),
                }
            raw_ids = parsed.get("deduped_issue_ids") or []
            raw_log = parsed.get("dedup_log") or []
            if not isinstance(raw_ids, list):
                raw_ids = []
            if not isinstance(raw_log, list):
                raw_log = []
            return {
                "deduped_issue_ids": [str(x).strip() for x in raw_ids if str(x).strip()],
                "dedup_log": [
                    {
                        "kept": str(d.get("kept", "")).strip(),
                        "dropped": [
                            str(x).strip()
                            for x in (d.get("dropped") or [])
                            if str(x).strip()
                        ],
                        "reason": str(d.get("reason", "")).strip(),
                    }
                    for d in raw_log
                    if isinstance(d, dict)
                ],
            }

        result = self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": payload_block[:1000],
                "preceding_flow": f"raw_issues={len(raw_issues)}",
                "occurred_cases": [],
            },
            item_label="dedup",
        )
        if not isinstance(result, dict):
            result = {"deduped_issue_ids": [], "dedup_log": []}

        # id → 素材論点 dict のマップを作成し、deduped_issue_ids から実体を引く
        id_to_issue = {
            str(it.get("issue_id", "")).strip(): it for it in raw_issues
        }
        deduped_ids = result.get("deduped_issue_ids") or []
        deduped_issues: list[dict] = []
        seen = set()
        for iid in deduped_ids:
            if iid in id_to_issue and iid not in seen:
                deduped_issues.append(id_to_issue[iid])
                seen.add(iid)

        # フォールバック: 3 件未満なら raw_issues 全件を survivor に
        if len(deduped_issues) < 3 and len(raw_issues) >= 3:
            print(
                f"  [IssueDedup] survivor {len(deduped_issues)} 件 < 3 件 → "
                "raw_issues 全件にフォールバック (安全弁)",
                file=sys.stderr,
            )
            deduped_issues = list(raw_issues)
        # フォールバック: dedup 結果が空 (LLM 失敗) → raw_issues 全件
        if not deduped_issues:
            deduped_issues = list(raw_issues)

        return {
            "deduped_issues": deduped_issues,
            "dedup_log": result.get("dedup_log", []),
        }


class IssueConvergerAgent(_BrainBAgent):
    """Brain B ②'': 素材論点をグループ化＋名付け＋並び順に痩せたエージェント。

    指示文 H-3 で大幅変更:
      - synthesize 廃止（合成論点 converged_issues を作らない）
      - stakes / severity / 削除テスト は issue_converter に移設済み
      - dedup は IssueDedupAgent に独立、ここに来るのは survivor のみ
      - Converger の仕事は group + name + order の 3 つだけ

    入力: deduped_issues (dedup 後の素材論点) + aa_corrected_sub_issues (参考、グループ
          軸の導出ヒント。素材として論点化はしない)
    出力: issue_groups (順序付きグループ配列、各グループは member_ids のみ持つ。
          素材論点本体は呼び出し側で id 引きで再合成)、sort_method, sort_reasoning

    グルーピング軸は決め打ちしない（素材から導出）。グループ名は端的なカテゴリ語
    （論点文にしない、造語禁止）。
    """

    LABEL = "IssueConvergerAgent"
    AGENT_KIND = "issue_converger"
    UPGRADABLE_TO_EGG = False
    EGG_HINT = "素材論点を group + name + order に整理（指示文 H-3）"
    VERSION = "0.4-group-name-order"  # 指示文 H-3: synthesize 廃止

    _SORT_METHOD_ENUM = ("timeline", "severity_agg")

    SYS = (
        "あなたは Brain B の論点グループ化エージェント、IssueConverger です。\n\n"
        "渡される **deduped_issues** (dedup 後の素材論点) を、カテゴリで束ね、"
        "端的なグループ名を付け、二段の順で並べます。\n"
        "合成論点は作りません。素材論点はそのままグループの member として並びます。\n"
        "stakes / severity / 削除テスト は既に issue_converter で書かれており、"
        "ここで書き換えません。\n\n"
        "【あなたの仕事 (3 つだけ)】\n\n"
        "1. **group** (グループ化):\n"
        "   - deduped_issues をカテゴリで束ねる。グループ軸は素材から導出 ── "
        "カテゴリ名を決め打ちしない (「整合性」「活用しやすさ」等を最初から想定しない)\n"
        "   - 参考: aa_corrected_sub_issues の representative_aa (使う/守る/説明する/"
        "判断に使う) で分かれる場合、軸として利用してよい\n"
        "   - 1 つの素材論点は 1 つのグループに所属する (重複所属禁止)\n"
        "   - グループ数は 2〜4 個 (件数を強制しない、自然な束の数で)\n\n"
        "2. **name** (グループ名付け):\n"
        "   - 各グループに **端的なカテゴリ名** を付ける\n"
        "   - 端的な語 (名詞 1-3 語) で、論点文にしない (疑問形にしない)\n"
        "   - 造語禁止 (議論内造語、勝手な複合語禁止)\n"
        "   - 良い例: 「意見集め」「合意形成」「展開」「振り返り」「整合性」\n"
        "   - 悪い例: 「判断場面の負荷設計」(造語) / 「どう集めるか？」(疑問形) /\n"
        "     「論点 1」(空疎)\n\n"
        "3. **order** (二段並び):\n"
        "   - **グループ間** ── まず時系列判定:\n"
        "     - これらのカテゴリに **自然な手順順** (実務で取り組む順、これ→次これ) "
        "があるか\n"
        "     - 動詞 (集める / 集約する / 明文化する / 浸透させる 等) の時間的前後で判定\n"
        "     - 手順あり → sort_method='timeline'、時系列順\n"
        "     - 手順なし → sort_method='severity_agg'、member severity の集約順\n"
        "       (各グループ内の member severity の max を取り、high > medium > low の"
        "順。同 max なら medium カウントの多い順)\n"
        "   - **グループ内** ── member を severity 強い順 (固定): high → medium → low\n"
        "   - sort_method と sort_reasoning (1-2 行) を出力\n\n"
        "【書かないもの】\n"
        "- 合成論点 (converged_issues / issue_text) を作らない\n"
        "- 各 member の question / stakes / severity を書き換えない (issue_converter "
        "の出力をそのまま使う)\n"
        "- 弱論点フィルタはしない (dedup_log で双子を畳むだけ、severity=low の論点も"
        "そのままグループに入れる)\n\n"
        "【厳守事項】\n"
        "1. グループ名は端的なカテゴリ語 (造語禁止、論点文にしない、疑問形にしない)\n"
        "2. グループ数は 2〜4 (自然な束の数で、件数強制なし)\n"
        "3. 1 つの素材論点は 1 つのグループに所属 (重複所属禁止)\n"
        "4. すべての deduped_issues はいずれかのグループに所属させる (除外禁止、"
        "弱論点も含む)\n"
        "5. グループ間順序: timeline 優先、なければ severity_agg\n"
        "6. グループ内順序: severity 強い順 (high → medium → low) 固定\n\n"
        "【出力スキーマ】\n"
        "JSON オブジェクトのみ。前置き・後置き禁止。"
        "応答の最初の文字は `{`、最後の文字は `}`。\n"
        "{\n"
        '  "issue_groups": [\n'
        "    {\n"
        '      "name": "意見集め",\n'
        '      "rank": 1,\n'
        '      "sort_basis": "timeline",\n'
        '      "member_ids": ["I3", "I7"],\n'
        '      "grouping_reasoning": "なぜこの束にしたか (1-2 行)"\n'
        "    }\n"
        "  ],\n"
        '  "sort_method": "timeline" | "severity_agg",\n'
        '  "sort_reasoning": "なぜこの並び順か (1-2 行)"\n'
        "}\n\n"
        "member_ids には素材論点の issue_id を、グループ内で severity 強い順に並べる。\n"
        "rank は 1 から連番、配列順と一致させること。"
    )

    def group_and_order(
        self,
        deduped_issues: list[dict],
        aa_corrected_sub_issues: list[dict] | None = None,
    ) -> dict:
        """deduped_issues をグループ化＋名付け＋並び順。

        戻り値: {"issue_groups": [...], "sort_method": "...", "sort_reasoning": "..."}
          各 group は {name, rank, sort_basis, member_ids, grouping_reasoning} を持つ
          (実体の member は呼び出し側で id 引きで再合成)。
        失敗時は単一グループにまとめたフォールバックを返す。
        """
        if aa_corrected_sub_issues is None:
            aa_corrected_sub_issues = []
        if not deduped_issues:
            return {
                "issue_groups": [],
                "sort_method": "",
                "sort_reasoning": "",
            }

        deduped_block = json.dumps(
            [
                {
                    "issue_id": it.get("issue_id", ""),
                    "question": it.get("question", ""),
                    "question_type": it.get("question_type", ""),
                    "stakes": it.get("stakes", ""),
                    "severity": it.get("severity", ""),
                    "source_viewpoint": it.get("source_viewpoint", ""),
                }
                for it in deduped_issues
            ],
            ensure_ascii=False, indent=2,
        )
        aa_block = json.dumps(
            [
                {
                    "id": s.get("aa_sub_issue_id", ""),
                    "representative_aa": s.get("representative_aa", ""),
                    "aa_kind": s.get("aa_kind", ""),
                    "missing": s.get("missing", ""),
                }
                for s in aa_corrected_sub_issues
            ],
            ensure_ascii=False, indent=2,
        )
        base_text = _build_brain_b_user_text(
            sections=[
                ("deduped_issues (dedup 後の素材論点、これを groups の member にする)",
                 deduped_block),
                ("aa_corrected_sub_issues (参考、グループ軸の導出ヒント。論点化はしない)",
                 aa_block),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "issue_groups は 2〜4 個、グループ名は端的な語（造語禁止、論点文にしない）。"
                "1 つの素材論点は 1 グループのみ所属。すべての deduped_issues を所属させる。"
                "グループ内 member_ids は severity 強い順、グループ間は sort_method の規則。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "issue_groups": [],
                    "sort_method": "",
                    "sort_reasoning": "",
                    "_parse_error": True,
                    "reason": parsed.get("reason", ""),
                }
            raw_groups = parsed.get("issue_groups") or []
            if not isinstance(raw_groups, list):
                return {
                    "issue_groups": [], "sort_method": "", "sort_reasoning": "",
                }
            groups: list[dict] = []
            for i, raw in enumerate(raw_groups, start=1):
                if not isinstance(raw, dict):
                    continue
                name = str(raw.get("name", "")).strip()
                if not name:
                    continue
                member_ids = [
                    str(x).strip()
                    for x in (raw.get("member_ids") or [])
                    if str(x).strip()
                ]
                sort_basis_raw = str(raw.get("sort_basis", "")).strip().lower()
                sort_basis = (
                    sort_basis_raw
                    if sort_basis_raw in ("timeline", "severity_agg")
                    else ""
                )
                groups.append({
                    "name": name,
                    "rank": int(raw.get("rank", i) or i),
                    "sort_basis": sort_basis,
                    "member_ids": member_ids,
                    "grouping_reasoning":
                        str(raw.get("grouping_reasoning", "")).strip(),
                })
            sort_raw = str(parsed.get("sort_method", "")).strip().lower()
            sort_method = sort_raw if sort_raw in self._SORT_METHOD_ENUM else ""
            sort_reasoning = str(parsed.get("sort_reasoning", "")).strip()
            return {
                "issue_groups": groups,
                "sort_method": sort_method,
                "sort_reasoning": sort_reasoning,
            }

        result = self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": (deduped_block + "\n\n--AA--\n\n" + aa_block)[:1000],
                "preceding_flow": (
                    f"deduped_issues={len(deduped_issues)}, "
                    f"aa_corrected_sub_issues={len(aa_corrected_sub_issues)}"
                ),
                "occurred_cases": [],
            },
            item_label="group_and_order",
        )
        if not isinstance(result, dict):
            return {
                "issue_groups": [], "sort_method": "", "sort_reasoning": "",
            }
        return result


class SubIssueGeneratorAgent(_BrainBAgent):
    """Brain B ③: サブ論点生成（卵カタログから動的選択）。

    論点ごとに、卵カタログから具体化につながる卵を動的に選び、
    その卵を発動して誰かの視点でサブ論点を 2-3 個生成する。
    knowledge は SYS に注入される（_call_with_knowledge 経由）。
    """

    LABEL = "SubIssueGeneratorAgent"
    AGENT_KIND = "subissue_generator"
    UPGRADABLE_TO_EGG = False  # 既に卵カタログから動的選択している
    EGG_HINT = "卵カタログから動的選択（具体化につながる卵）"

    def generate(self, issue: dict) -> list[dict]:
        base_text = _build_brain_b_user_text(
            sections=[
                ("issue（親論点、この論点に対してサブ論点を生成する）",
                 json.dumps(issue, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "sub_issue_id は親 issue_id + 'S' + 連番（例: 親が I1 なら I1-S1）。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {"sub_issues": [], "_parse_error": True,
                        "reason": parsed.get("reason", "")}
            raw_subs = parsed.get("sub_issues") or []
            if not isinstance(raw_subs, list):
                return {"sub_issues": []}

            parent_id = str(issue.get("issue_id", "I?")).strip() or "I?"
            sub_issues: list[dict] = []
            for i, raw in enumerate(raw_subs, start=1):
                if not isinstance(raw, dict):
                    continue
                sub_id_raw = str(raw.get("sub_issue_id", "")).strip()
                sub_id = sub_id_raw or f"{parent_id}-S{i}"
                egg_raw = raw.get("egg_used") or {}
                if isinstance(egg_raw, dict):
                    egg = {
                        "id": str(egg_raw.get("id", "")).strip(),
                        "name": str(egg_raw.get("name", "")).strip(),
                        "essence": str(egg_raw.get("essence", "")).strip(),
                    }
                else:
                    egg = {"id": "", "name": "", "essence": ""}
                sub_issues.append({
                    "sub_issue_id": sub_id,
                    "sub_issue_text": str(raw.get("sub_issue_text", "")).strip(),
                    "egg_used": egg,
                    "perspective": str(raw.get("perspective", "")).strip(),
                    "reasoning": str(raw.get("reasoning", "")).strip(),
                })
            return {"sub_issues": sub_issues}

        # 論点生成エージェント: context 厚
        result = self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(issue, ensure_ascii=False),
                "preceding_flow": (
                    f"parent issue (issue_id={issue.get('issue_id', '?')}): "
                    f"{str(issue.get('issue_text', ''))[:300]}"
                ),
                "occurred_cases": [],
            },
            item_label="generate",
        )
        return result.get("sub_issues", []) if isinstance(result, dict) else []


class WorkPlanGeneratorAgent(_BrainBAgent):
    """Brain B ④: ワークプラン生成（フェーズ 1-B: 仮説検証ベース）。

    渡されたノード（issue または sub_issue）の背後にある前提仮説を抽出し、
    それを検証する単一のワークを 1 つ生成する。調査・ヒアリング系は生成しない。

    フェーズ 1-B コスト削減: 意味チェッカーは完全バイパス。WorkPlan は
    構造的な作業計画であり、複雑化チェックが context 薄で false positive を
    起こしやすく、リトライ・非キャッシュコストが膨らむため。
    """

    LABEL = "WorkPlanGeneratorAgent"
    AGENT_KIND = "workplan_generator"
    UPGRADABLE_TO_EGG = True
    EGG_HINT = "仮説検証ベース（調査ではない）"
    SKIP_MEANING_CHECK = True  # 1-B コスト削減: チェッカー完全バイパス

    def generate_single(
        self,
        issue: dict | None = None,
        sub_issue: dict | None = None,
    ) -> dict:
        """単一ワークを生成する。issue と sub_issue のどちらか一方を指定する。

        サブ論点が渡されればサブ論点を解くワーク、論点が渡されれば論点を直接解くワーク。
        戻り値: {work_text, output, depends_on_outputs, reasoning}
        """
        if sub_issue is not None:
            section_title = "sub_issue（このサブ論点を解くためのワークを 1 つ生成する）"
            payload = sub_issue
        elif issue is not None:
            section_title = "issue（この論点を解くためのワークを 1 つ生成する）"
            payload = issue
        else:
            return {
                "work_text": "",
                "output": "",
                "depends_on_outputs": [],
                "reasoning": "(入力なし)",
                "_parse_error": True,
            }

        base_text = _build_brain_b_user_text(
            sections=[
                (section_title,
                 json.dumps(payload, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "単一ワークを 1 つだけ生成すること。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "work_text": "",
                    "output": "",
                    "depends_on_outputs": [],
                    "reasoning": parsed.get("reason", "(取得失敗)"),
                    "_parse_error": True,
                }
            deps_raw = parsed.get("depends_on_outputs") or []
            if isinstance(deps_raw, list):
                deps = [str(d).strip() for d in deps_raw if str(d).strip()]
            else:
                deps = []
            return {
                "work_text": str(parsed.get("work_text", "")).strip(),
                "output": str(parsed.get("output", "")).strip(),
                "depends_on_outputs": deps,
                "reasoning": str(parsed.get("reasoning", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL},
            item_label="generate_single",
        )


class WorkPlanCheckerAgent(_BrainBAgent):
    """Brain B ④': ワーク間整合性チェック（全ノード横断版）。

    全ノード（論点 or サブ論点）の work を入力に、5 観点で全体整合性を検証する。
    観点: flow_gap / duplicate / missing_input / order_issue / goal_mismatch
    """

    LABEL = "WorkPlanCheckerAgent"
    AGENT_KIND = "workplan_checker_overall"
    SKIP_MEANING_CHECK = True  # 1-B コスト削減: チェッカー完全バイパス（横断チェックは構造分析）
    UPGRADABLE_TO_EGG = True
    EGG_HINT = "ワーク間整合性チェック（フロー、重複、抜け、順序、全体整合）"

    _CONSISTENCY_ENUM = ("ok", "warning", "error")
    _ISSUE_TYPE_ENUM = (
        "flow_gap", "duplicate", "missing_input", "order_issue", "goal_mismatch",
    )

    def check_all(self, all_works: list[dict]) -> dict:
        """全ノードの work 一覧を入力に、全体の整合性をチェックする。

        入力スキーマ: [{node_id, node_text, work}, ...]
        戻り値: {consistency, issues, summary, suggested_order}
        """
        base_text = _build_brain_b_user_text(
            sections=[
                ("all_works（全ノードの work 一覧、全体整合性を検証する）",
                 json.dumps(all_works, ensure_ascii=False, indent=2)),
            ],
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "consistency は 'ok' / 'warning' / 'error' のいずれか。"
                "suggested_order に全ノードの推奨実施順序を node_id の配列で示してください。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_knowledge(user_text)
            if parsed.get("_parse_error"):
                return {
                    "consistency": "warning",
                    "issues": [{
                        "type": "goal_mismatch",
                        "involved_nodes": [],
                        "description": parsed.get("reason", "整合性チェック取得失敗"),
                    }],
                    "summary": "整合性チェックの取得に失敗しました",
                    "suggested_order": [w.get("node_id", "?") for w in all_works],
                    "_parse_error": True,
                }
            consistency_raw = str(parsed.get("consistency", "ok")).strip().lower()
            if consistency_raw not in self._CONSISTENCY_ENUM:
                consistency_raw = "warning"

            raw_issues = parsed.get("issues") or []
            issues: list[dict] = []
            if isinstance(raw_issues, list):
                for it in raw_issues:
                    if not isinstance(it, dict):
                        continue
                    t = str(it.get("type", "")).strip().lower()
                    if t not in self._ISSUE_TYPE_ENUM:
                        # enum 外は goal_mismatch にフォールバック
                        t = "goal_mismatch"
                    nodes_raw = it.get("involved_nodes") or []
                    if isinstance(nodes_raw, list):
                        nodes = [str(n).strip() for n in nodes_raw if str(n).strip()]
                    else:
                        nodes = []
                    issues.append({
                        "type": t,
                        "involved_nodes": nodes,
                        "description": str(it.get("description", "")).strip(),
                    })

            order_raw = parsed.get("suggested_order") or []
            if isinstance(order_raw, list):
                suggested_order = [str(n).strip() for n in order_raw if str(n).strip()]
            else:
                suggested_order = []

            return {
                "consistency": consistency_raw,
                "issues": issues,
                "summary": str(parsed.get("summary", "")).strip(),
                "suggested_order": suggested_order,
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL},
            item_label="check_all",
        )


# ────────────────────────────────────────
# BrainBCoordinator
# ────────────────────────────────────────

class BrainBCoordinator:
    """Brain B 全体オーケストレーション（Step 1.1: コール数最適化版）。

    Brain A の出力 JSON を入力し、以下のフローでイシューツリーを構築する：

      ① QuestionGenerator    : 良質な題材を 1 つ生成
      ② IssueConverter        : 論点を生成
      ③ SubIssueGenerator     : 論点数 ≥ SUBISSUE_THRESHOLD なら **スキップ**、
                                 未満なら各論点に 2-3 サブ論点を生成
      ④ WorkPlanGenerator     : 各ノード（サブ論点があれば各サブ論点、
                                 なければ論点）に **単一ワーク** を 1 つ生成
      ④' WorkPlanChecker.check_all : 全ノード横断で **1 回** 整合性チェック
    """

    SUBISSUE_THRESHOLD = 5  # 論点数 ≥ この値なら サブ論点生成をスキップ

    def __init__(
        self, api_key: str, prompts: dict[str, str], knowledge: str,
        workplan_enabled: bool = True,
    ) -> None:
        self.api_key = api_key
        self.prompts = prompts
        self.knowledge = knowledge
        # workplan_enabled=False のとき Phase ④/④' (WorkPlanGenerator/Checker) を
        # 完全スキップ。コスト削減用（実測 5-7% 程度を占める）。
        self.workplan_enabled = workplan_enabled
        # ①②④ は knowledge 不要、③ のみ knowledge 注入
        self.question_agent = QuestionGeneratorAgent(
            api_key, prompts["question"], knowledge="",
        )
        self.issue_agent = IssueConverterAgent(
            api_key, prompts["issue"], knowledge="",
        )
        # 指示文 H-2: dedup 段 (新規、IssueConverter の直後に挟む)
        # 近い重複の素材論点を畳む独立段。SYS は Python 内 (IssueDedupAgent.SYS)。
        self.issue_dedup = IssueDedupAgent(
            api_key, sys_prompt=IssueDedupAgent.SYS, knowledge="",
        )
        # 指示文 H-3: グループ化＋名付け＋並び順エージェント (dedup の直後)。
        # synthesize 廃止に伴い大幅痩身化。SYS は Python 内。
        # knowledge は軸導出のヒントになるため SubIssueGenerator 並みに注入。
        self.issue_converger = IssueConvergerAgent(
            api_key, sys_prompt=IssueConvergerAgent.SYS, knowledge=knowledge,
        )
        self.subissue_agent = SubIssueGeneratorAgent(
            api_key, prompts["subissue"], knowledge=knowledge,
        )
        # WorkPlan 系は workplan_enabled=False ならインスタンス化しない（メモリ・初期化省略）
        if self.workplan_enabled:
            self.workplan_agent = WorkPlanGeneratorAgent(
                api_key, prompts["workplan"], knowledge="",
            )
            self.workplan_checker = WorkPlanCheckerAgent(
                api_key, prompts["workplan_check"], knowledge="",
            )
        else:
            self.workplan_agent = None
            self.workplan_checker = None

    def run(self, input_json_path: Path) -> dict:
        """入力 JSON を読み、最適化フローを実行してイシューツリー dict を返す。"""
        with input_json_path.open(encoding="utf-8") as f:
            input_data = json.load(f)

        topic = str(input_data.get("topic", "")).strip()
        source_crf = input_data.get("final_crf") or {}
        weeks = input_data.get("weeks") or []

        # 指示文 I: viewpoints を「final_crf と同じ週」から読む。
        # 旧コードは weeks[-1] (最後の週) を機械的に読んでおり、Week 2 で drift した
        # viewpoints から論点を作っていたため final_crf と別問題を答えていた。
        viewpoints, viewpoints_source_info = _select_viewpoints_for_final_crf(
            weeks, source_crf, input_data.get("final_crf_source"),
        )

        print(f"\n{'=' * 60}")
        print(f"Brain B v{BRAIN_B_VERSION}")
        print(f"{'=' * 60}")
        print(f"\n入力: {input_json_path.name}")
        print(f"題材: {topic[:100]}")
        print(f"final_crf: XX={source_crf.get('xx','?')[:30]} / "
              f"YY={source_crf.get('yy','?')[:30]}")
        print(f"viewpoints: players={len(viewpoints.get('players') or [])}個、"
              f"source={viewpoints_source_info}")

        # ① QuestionGenerator: good_question 生成 (これは残す)
        # lens=軸→原理: IssueConverter / Dedup / Converger 経路は bypass する。
        # 軸が消えたので素材論点の生成は意味を失う ── 論点は Brain A の sub_issues /
        # workplan_elements (橋付き established / abandoned) から組む。
        print("\n[Brain B ①] QuestionGenerator: good_question 生成中...")
        question_result = self.question_agent.generate(topic, source_crf)
        good_question = question_result.get("good_question", "")
        print(f"  → {good_question[:120]}")

        # ②②'②'' bypass (lens=軸→原理): IssueConverter / Dedup / Converger は呼ばない
        print("\n[Brain B ②-②''] IssueConverter/Dedup/Converger は bypass "
              "(lens=軸→原理、軸が消えたため素材論点の合成は行わない)")
        raw_issues: list[dict] = []
        deduped_issues: list[dict] = []
        dedup_log: list[dict] = []
        issue_groups_meta: list[dict] = []
        sort_method = ""
        sort_reasoning = ""
        # coverage_log は dedup→group 経路の点検用。bypass 経路では常に空。
        assigned_ids: set[str] = set()
        missing_ids: set[str] = set()

        # member_ids → 素材論点本体に再合成（id 引き）
        # IssueConverter / Dedup / Converger bypass に伴い、再合成・サブ論点・
        # WorkPlan は全て空でフィードスルー (後方互換のため形だけ残す)
        issue_groups: list[dict] = []
        issues: list[dict] = []
        all_works: list[dict] = []
        print("\n[Brain B ③④] SubIssueGenerator / WorkPlan も bypass "
              "(論点は Brain A の sub_issues / workplan_elements 由来に集約)")

        # ④' 全ノード横断のワーク整合性チェック（workplan_enabled=False ならスキップ）
        if self.workplan_enabled:
            print(
                f"\n[Brain B ④'] ワーク {len(all_works)} 個の全体整合性をチェック"
            )
            overall_consistency = self.workplan_checker.check_all(all_works)
            print(f"  → consistency: {overall_consistency.get('consistency', '?')}")
            if overall_consistency.get("issues"):
                print(f"  → 検出 issues: {len(overall_consistency['issues'])} 件")
            if overall_consistency.get("summary"):
                print(f"  → {overall_consistency['summary'][:120]}")
        else:
            print("\n[Brain B ④'] WorkPlanChecker スキップ (--no-workplan)")
            overall_consistency = {
                "consistency": "skipped",
                "issues": [],
                "summary": "WorkPlanChecker スキップ (--no-workplan)",
            }

        # ⑤ 指示文 J: Brain A の sub_issues / workplan_elements を読み、
        # established_issues (橋付き論点、principle を載せる) と open_issues
        # (残論点 = abandoned_case のみ) を組み立てる。
        # lens=軸→原理: viewpoint_question 経路は削除。split-leak 対策で
        # bridged の case_name は open から除外。
        print("\n[Brain B ⑤] established_issues / open_issues 分解中"
              " (lens=軸→原理、principle 載せ、viewpoint_question 削除)...")
        established_issues, open_issues, open_dedup_log = (
            _build_established_and_open_issues(
                input_data,
                viewpoint_groups=[],  # 軸が消えたので空 (互換のため引数は残す)
                final_viewpoints=viewpoints,  # principle を引くため
            )
        )
        n_phase6_bridged = sum(
            1 for e in established_issues if e.get("kind") == "phase6_bridged"
        )
        n_case_robust = sum(
            1 for e in established_issues if e.get("kind") == "case_robust"
        )
        n_principle_issue = sum(
            1 for e in established_issues if e.get("kind") == "principle_issue"
        )
        n_abandoned = sum(
            1 for o in open_issues if o.get("kind") == "abandoned_case"
        )
        print(f"  established_issues: {len(established_issues)} 件 "
              f"(phase6_bridged={n_phase6_bridged}, case_robust={n_case_robust}, "
              f"principle_issue={n_principle_issue})")
        print(f"  open_issues: {len(open_issues)} 件 "
              f"(abandoned_case={n_abandoned}, viewpoint_question=0 ── lens=原理化で削除)")
        if open_dedup_log:
            print(f"  open_issues_dedup_log: {len(open_dedup_log)} 件畳んだ")
            for d in open_dedup_log:
                print(f"    - {d.get('case_name', '')[:60]} ← "
                      f"{', '.join(d.get('merged_sub_issue_ids', []))}")

        # ③ egg_cluster_convergence: pure 追加。Brain A run JSON を再度読み、
        # 卵クラスタを構築。失敗しても Brain B 主出力は壊さない (try で囲む)。
        egg_convergence = None
        try:
            import egg_cluster_convergence as ecc
            print("\n[Brain B ③] egg_cluster_convergence 構築中 "
                  "(候補卵 merge は LLM、bound/foundation/順序は決定論)...")
            merger = ecc.CandidateEggMerger(self.api_key)
            egg_convergence = ecc.compute_convergence(input_data, merger)
            n_cl = len(egg_convergence.get("clusters") or [])
            n_fe = len(egg_convergence.get("foundation_echoes") or [])
            n_un = len(egg_convergence.get("unclustered") or [])
            n_promo = sum(1 for c in (egg_convergence.get("clusters") or [])
                          if c.get("is_promotion_candidate"))
            print(f"  → clusters={n_cl} (promotion_candidate={n_promo}), "
                  f"foundation_echoes={n_fe}, unclustered={n_un}")
            for w in (egg_convergence.get("_warnings") or []):
                print(f"  {w}")
        except Exception as e:
            print(f"[Brain B ③] egg_cluster_convergence 失敗 (主出力は影響なし): {e}")
            egg_convergence = {"convergence_version": "0.1", "error": str(e)}

        return {
            "source_input": input_json_path.name,
            "topic": topic,
            "source_crf": source_crf,
            "good_question": good_question,
            "good_question_reasoning": question_result.get("reasoning", ""),
            # 指示文 H 新スキーマ: 順序付きグループ配列が主出力
            "issue_groups": issue_groups,
            "sort_method": sort_method,
            "sort_reasoning": sort_reasoning,
            "dedup_log": dedup_log,
            # H-fix サイレントロス点検の結果（後から追跡可能に）
            "coverage_log": {
                "deduped_total": len(deduped_issues),
                "assigned_to_groups": len(assigned_ids),
                "catchall_recovered": len(missing_ids),
                "missing_ids": sorted(missing_ids),
            },
            # 後方互換: issues (フラット化、html_export 旧経路 / SubIssueGen 入力)
            "issues": issues,
            # 参考用: 素材論点の生 (dedup 前)
            "raw_issues": raw_issues,
            # 指示文 I: どの週の viewpoints から論点を作ったかの記録
            "viewpoints_source": viewpoints_source_info,
            # 指示文 J: 論点(established=橋付き) / 残論点(open) の分解
            "established_issues": established_issues,
            "open_issues": open_issues,
            "open_issues_dedup_log": open_dedup_log,
            # ③ build フェーズ ③ 純粋追加 (既存フィールド一切上書きしない)
            "egg_cluster_convergence": egg_convergence,
            "overall_consistency": overall_consistency,
            "metadata": {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "brain_b_version": BRAIN_B_VERSION,
                # 個別 agent の VERSION 属性も記録（プロンプト変更追跡用）
                "agent_versions": {
                    "IssueConverterAgent": IssueConverterAgent.VERSION,
                    "IssueDedupAgent": IssueDedupAgent.VERSION,
                    "IssueConvergerAgent": IssueConvergerAgent.VERSION,
                    # ③ egg_cluster_convergence v0.1: 候補卵 merge 用 (LLM 1 agent)
                    # lazy import で circular 回避 (egg_cluster_convergence は minimal_brushup
                    # を import するが brain_b は直接 import しない設計)
                    "CandidateEggMerger": __import__(
                        "egg_cluster_convergence"
                    ).CandidateEggMerger.VERSION,
                    "egg_cluster_convergence": __import__(
                        "egg_cluster_convergence"
                    ).CONVERGENCE_VERSION,
                },
                "subissue_threshold": self.SUBISSUE_THRESHOLD,
                "subissue_skipped": len(issues) >= self.SUBISSUE_THRESHOLD,
                "total_works": len(all_works),
                "workplan_enabled": self.workplan_enabled,
                "agent_kinds": {
                    "question_generator": {
                        "upgradable_to_egg": QuestionGeneratorAgent.UPGRADABLE_TO_EGG,
                        "egg_hint": QuestionGeneratorAgent.EGG_HINT,
                    },
                    "issue_converter": {
                        "upgradable_to_egg": IssueConverterAgent.UPGRADABLE_TO_EGG,
                        "egg_hint": IssueConverterAgent.EGG_HINT,
                    },
                    "subissue_generator": {
                        "upgradable_to_egg": SubIssueGeneratorAgent.UPGRADABLE_TO_EGG,
                        "egg_hint": SubIssueGeneratorAgent.EGG_HINT,
                    },
                    "workplan_generator": {
                        "upgradable_to_egg": WorkPlanGeneratorAgent.UPGRADABLE_TO_EGG,
                        "egg_hint": WorkPlanGeneratorAgent.EGG_HINT,
                    },
                    "workplan_checker": {
                        "upgradable_to_egg": WorkPlanCheckerAgent.UPGRADABLE_TO_EGG,
                        "egg_hint": WorkPlanCheckerAgent.EGG_HINT,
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
            f"Brain B v{BRAIN_B_VERSION}: CRF からイシューツリーを生成する装置。"
            " Brain A (minimal_brushup.py) の output_*.json を入力にする。"
        ),
    )
    parser.add_argument(
        "input_json",
        help="Brain A の出力 JSON ファイルへのパス (例: outputs/output_*.json)",
    )
    # WorkPlan 既定 OFF (minimal_brushup.WORKPLAN_ENABLED_DEFAULT=False)。
    # --workplan で復活、--no-workplan は冗長だが後方互換のため残す。
    _wp_g = parser.add_mutually_exclusive_group()
    _wp_g.add_argument(
        "--workplan",
        dest="workplan_enabled",
        action="store_true",
        default=None,
        help=(
            "Phase ④/④' (WorkPlanGenerator / WorkPlanChecker) を有効化（既定: OFF）。"
            "ワークの整合性チェックも込みで品質確保したい場合に指定。"
            "コスト +$2.5/run 程度。"
        ),
    )
    _wp_g.add_argument(
        "--no-workplan",
        dest="workplan_enabled",
        action="store_false",
        default=None,
        help="WorkPlan 系をスキップ（既定動作と同じ、明示用）。",
    )
    parser.add_argument(
        "--eggs",
        choices=list(KNOWLEDGE_FILES.keys()),
        default="all",
        help=(
            "卵カタログのバージョン。all: 通常運用（卵 36 個 + 武器 A-V）、"
            "none: 卵 0 個版（仮説検証実験用）。SubIssueGenerator の SYS に注入。"
        ),
    )
    # minimal_brushup.MODEL_PROFILES / TEST_MODES を import 時に解決
    from minimal_brushup import MODEL_PROFILES as _MP, TEST_MODES as _TM
    parser.add_argument(
        "--model-profile",
        choices=sorted(_MP.keys()),
        default=None,
        help=(
            "モデルプロファイル切替。test/light/full（既定: 未指定 = full）。"
            "minimal_brushup の MODEL_PROFILES を参照。"
        ),
    )
    parser.add_argument(
        "--test-mode",
        choices=sorted(_TM),
        default="prod",
        help=(
            "テストモード（動作軸、--model-profile とは独立）。"
            "smoke=最軽量、意味チェッカー off（日常の動作確認）。"
            "structure=意味チェッカー off（構造検証用）。"
            "prod=既存挙動（既定）。"
            "smoke 指定時、--model-profile 未指定なら test を自動適用。"
        ),
    )
    parser.add_argument(
        "--meaning-check-max-retries",
        type=int,
        default=None,
        help=(
            "意味チェッカー不合格時の再生成回数を上書き（既定: minimal_brushup 側 = 1）。"
            "0 で再生成なし、2 で旧既定（生成計 3 回、コスト 2-3x）。"
        ),
    )
    # Lower checker 既定 OFF。--lower-check で有効化、--no-lower-check は明示用。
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

    load_dotenv()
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

    # --meaning-check-max-retries で再生成回数を上書き（minimal_brushup / brain_b に伝播）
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
        # 自モジュール (brain_b) の値コピーも上書き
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

    # モデルプロファイル切替（指定があれば minimal_brushup 経由で全モジュールに伝播）
    if getattr(args, "model_profile", None):
        from minimal_brushup import _apply_model_profile
        new_model = _apply_model_profile(args.model_profile)
        print(f"[情報] model profile: {args.model_profile} → {new_model}",
              file=sys.stderr)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("エラー: .env に ANTHROPIC_API_KEY が設定されていません。",
              file=sys.stderr)
        return 1

    input_path = Path(args.input_json)
    if not input_path.is_file():
        print(f"エラー: 入力ファイルが見つかりません: {input_path}",
              file=sys.stderr)
        return 1

    # 入力 JSON から topic を読み出す（ファイル名に題材スニペットを入れるため）。
    # 読み取り失敗時は空文字で fallback（topic_slug が "untitled" を返す）。
    from minimal_brushup import topic_slug
    _topic_for_filename = ""
    try:
        with input_path.open(encoding="utf-8") as _f:
            _topic_for_filename = str(json.load(_f).get("topic", "")).strip()
    except (OSError, json.JSONDecodeError):
        pass
    _topic_slug = topic_slug(_topic_for_filename)
    _test_mode = getattr(args, "test_mode", "prod") or "prod"

    # knowledge をロード（SubIssueGenerator の SYS に注入される）
    knowledge_filename = KNOWLEDGE_FILES[args.eggs]
    knowledge_path = KNOWLEDGE_DIR / knowledge_filename
    print(f"卵バージョン: {args.eggs} ({knowledge_filename})")

    # トークン使用量計測ログのパス設定（test_mode と題材スニペットを組み込む）
    try:
        from instrumentation import auto_set_log_path_if_needed
        _tok_log = auto_set_log_path_if_needed(
            prefix="token_usage_log_brain_b",
            topic=_topic_for_filename, test_mode=_test_mode,
        )
        if _tok_log is not None:
            print(f"[情報] トークン使用量ログ: {_tok_log}", file=sys.stderr)
    except ImportError:
        pass

    # 意味チェッカー（卵 #37 + #38）のコスト警告 + 詳細ログ設定
    if MEANING_CHECK_ENABLED:
        print(
            "[コスト警告] 意味チェッカー (卵 #37 + #38) が Brain B でも有効です。"
            "全 LLM 呼び出しに対し追加で 2 個の判定呼び出しが発生し、"
            f"不合格時は最大 {MEANING_CHECK_MAX_RETRIES} 回まで再生成します。"
            "オフにするには環境変数 MEANING_CHECK_DISABLED=1 を設定してください。",
            file=sys.stderr,
        )
        OUTPUT_DIR.mkdir(exist_ok=True)
        _log_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        _log_path = (
            OUTPUT_DIR
            / f"meaning_check_log_brain_b_{_log_ts}_{_test_mode}_{_topic_slug}.jsonl"
        )
        _set_meaning_check_log_path(_log_path)
        print(f"[情報] 意味チェッカー詳細ログ: {_log_path}", file=sys.stderr)
    else:
        print("[情報] 意味チェッカー無効 (MEANING_CHECK_DISABLED=1)",
              file=sys.stderr)

    try:
        knowledge = load_text(knowledge_path)
    except (FileNotFoundError, OSError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    # Brain B プロンプト 5 個をロード
    prompts: dict[str, str] = {}
    try:
        for key, filename in BRAIN_B_PROMPT_FILES.items():
            prompts[key] = load_text(BRAIN_B_PROMPTS_DIR / filename)
        print(f"Brain B プロンプト: {len(prompts)} ファイル読込")
    except (FileNotFoundError, OSError) as e:
        print(f"エラー: Brain B プロンプト読込失敗: {e}", file=sys.stderr)
        return 1

    # workplan_enabled の決定: 明示指定 > minimal_brushup.WORKPLAN_ENABLED_DEFAULT
    _wp = getattr(args, "workplan_enabled", None)
    if _wp is None:
        from minimal_brushup import WORKPLAN_ENABLED_DEFAULT
        workplan_enabled = WORKPLAN_ENABLED_DEFAULT
        if not workplan_enabled:
            print("[情報] WorkPlan 系をスキップ (既定)。"
                  "有効化するには --workplan を指定。", file=sys.stderr)
    else:
        workplan_enabled = _wp
        if workplan_enabled:
            print("[情報] WorkPlanGenerator / WorkPlanChecker を有効化 (--workplan)",
                  file=sys.stderr)
        else:
            print("[情報] WorkPlanGenerator / WorkPlanChecker を無効化 (--no-workplan)",
                  file=sys.stderr)
    coordinator = BrainBCoordinator(
        api_key, prompts, knowledge, workplan_enabled=workplan_enabled,
    )

    result: dict = {}
    try:
        result = coordinator.run(input_path)
    except KeyboardInterrupt:
        print("\n中断されました。", file=sys.stderr)
        return 1

    # eggs 情報を保存
    result.setdefault("metadata", {})
    result["metadata"]["eggs_version"] = args.eggs
    result["metadata"]["knowledge_file"] = knowledge_filename

    # 出力ファイル名: brain_b_output_<timestamp>_<testmode>_eggs_<all|none>_<topic>.json
    try:
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            OUTPUT_DIR
            / f"brain_b_output_{timestamp}_{_test_mode}_eggs_{args.eggs}_{_topic_slug}.json"
        )
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n{'=' * 60}")
        print("Brain B 完了")
        print(f"{'=' * 60}")
        print(f"\n結果を保存しました:")
        print(f"  {output_path.resolve()}")
    except OSError as e:
        print(f"エラー: 出力ファイルの書き込みに失敗: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
