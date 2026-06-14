"""HDA エージェント (Phase 5)：CRF を読み替える機構。

Phase 1-4 の「議論を回す」発想を捨て、Phase 5 では以下を実現する：

  Stage 1: 初期 CRF 構築（違和感確認の対話モード）
    ContextConstrainer の 3 問 → build_initial_crf → CRFRefiner で対話修正

  Stage 2: メインループ（最大3週）
    HDAResponder（既存維持）
      → Path A (SynthesizerAgent) + Path B (4 サブエージェント)
      → ViewpointEnumerator（視点洗い出し）
      → CRFRewriter（CRF 書き直し）
      → EquivalenceEvaluator（対価等価性評価）
    等価になったら終了、非等価なら次の週へ

  Stage 3: 最終出力
    Summarizer.extract_essence でエッセンスを中学生レベル抽出
    結果は outputs/output_<timestamp>.json に保存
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

# 意味チェッカー（卵 #37 + #38）の import は MODEL 定義の後ろに移動した
# （循環 import 回避：meaning_checker.py は from minimal_brushup import MODEL
# をしているため、minimal_brushup を経由した間接 import 中だと MODEL 未定義で
# ImportError → except で None に倒れて checker が永遠に発火しない silent bug
# になっていた。実 import は MODEL 定義の後ろで行う）。
_meaning_check_run_checkers = None  # placeholder, MODEL 定義後に上書き


def _set_meaning_check_log_path(path: "Path | None") -> None:
    """意味チェッカー詳細ログの出力先を設定する。

    main() で 1 度だけ呼ぶ前提。サブプロセス側（brain_b_step4 から起動される
    minimal_brushup など）は自分の出力先を持つ。
    """
    _MEANING_CHECK_LOG_STATE["path"] = path


def _log_check_result(record: dict) -> None:
    """意味チェッカーの 1 attempt 分の結果を JSONL 形式で 1 行追記。

    書き込み失敗（パス未設定・ディスクフル等）は黙って無視する（パイプライン優先）。
    """
    path = _MEANING_CHECK_LOG_STATE.get("path")
    if path is None:
        return
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass

# Windows の既定コンソール(cp932) で ✓/✗ や日本語が落ちないように stdout を UTF-8 化。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except (AttributeError, OSError):
    pass

# Opus 4.7 が現時点で最新のClaude Opusモデル（docs.claude.com準拠）
# モデルプロファイル定義。CLI の --model-profile で切替可能。
# 既定は full（claude-opus-4-8 = 最新 Opus）。test/light は短時間テスト用。
# 確定値はここを書き換えるだけ（コード本体は MODEL_PROFILES[<profile>] を参照）。
MODEL_PROFILES = {
    "test":  "claude-haiku-4-5-20251001",  # 最軽量（短時間テスト）
    "light": "claude-sonnet-4-6",          # 中量（ライト本番）
    "full":  "claude-opus-4-8",            # フル本番（既定、最新 Opus）
}
MODEL = MODEL_PROFILES["full"]


def _apply_model_profile(profile_name: str) -> str:
    """モデルプロファイルを適用し、依存モジュールの MODEL も伝播更新する。

    minimal_brushup.MODEL を書き換えた上で、既に import されている
    brain_b / brain_b_step2 / meaning_checker の MODEL もこの値で上書きする
    （from minimal_brushup import MODEL でコピーされたバインドを救済）。
    main() で 1 度だけ呼ぶ前提。
    """
    if profile_name not in MODEL_PROFILES:
        raise ValueError(
            f"Unknown model profile: {profile_name!r}. "
            f"Valid: {sorted(MODEL_PROFILES.keys())}"
        )
    new_model = MODEL_PROFILES[profile_name]
    global MODEL
    MODEL = new_model
    # 既に import 済みの依存モジュールに伝播
    for mod_name in ("brain_b", "brain_b_step2", "meaning_checker"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "MODEL"):
            mod.MODEL = new_model
    return new_model


# テストモード定義。--test-mode で切替可能。
#   smoke   : 最軽量モデル（model-profile 未指定なら test に固定）、
#             意味チェッカー off、Phase6 完全 off。日常の動作確認用（高速）。
#   structure: Phase6 を全不成立ケース・フル attempt で回す。意味チェッカーは
#             off（構造検証に合否判定は不要）。フェーズ完了時の構造検証用。
#   prod    : 既存挙動と完全一致（既定）。
TEST_MODES = ("smoke", "structure", "prod")


# ファイル名に題材スニペットを入れるときの最大文字数。日本語想定で短め。
FILENAME_TOPIC_MAXLEN = 12

# 末尾の shell 引用符崩れによる --xxx 混入を除去するための regex。
# 例: '[案件A]の何々--model-profile' → '[案件A]の何々'
_TRAILING_CLI_FLAG_RE = re.compile(r"\s*--\S+\s*$")

# ファイル名に使えない文字（Windows 禁止文字 + 制御文字）。日本語は許容。
_FILENAME_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def topic_slug(topic: str, max_len: int = FILENAME_TOPIC_MAXLEN) -> str:
    """題材文字列からファイル名安全な短い断片を作る。

    - 末尾の `--xxx`（shell 引用符崩れで混入した CLI フラグ）を除去
    - Windows 禁止文字（<>:"/\\|?*）と制御文字を除去
    - 改行・連続空白を `_` 1 つに畳む
    - 前後空白を除去
    - 先頭 max_len 文字で切る
    - 結果が空なら "untitled"
    - 日本語はそのまま残す
    """
    if not topic:
        return "untitled"
    s = str(topic)
    s = _TRAILING_CLI_FLAG_RE.sub("", s)
    s = _FILENAME_FORBIDDEN_RE.sub("", s)
    s = re.sub(r"\s+", "_", s).strip("_ ")
    if not s:
        return "untitled"
    return s[:max_len]


def _apply_test_mode(mode: str, model_profile_explicit: bool) -> dict:
    """テストモードを適用し、依存モジュールの関連グローバルも伝播更新する。

    main() で _apply_model_profile より先に 1 度だけ呼ぶ前提。
    smoke では model_profile_explicit=False のとき _apply_model_profile("test")
    も連動で呼ぶ（明示指定があれば尊重）。

    戻り値: 適用後の状態 dict {model_overridden, meaning_check, phase6}
    """
    if mode not in TEST_MODES:
        raise ValueError(
            f"Unknown test mode: {mode!r}. Valid: {sorted(TEST_MODES)}"
        )

    applied: dict = {
        "mode": mode,
        "model_overridden": False,
        "meaning_check_enabled": MEANING_CHECK_ENABLED,
        "phase6_enabled": PHASE6_ENABLED,
    }

    if mode == "prod":
        return applied

    # smoke / structure 共通: 意味チェッカーを off
    _set_meaning_check_enabled(False)
    applied["meaning_check_enabled"] = False

    if mode == "smoke":
        # Phase6 を完全 off
        _set_phase6_enabled(False)
        applied["phase6_enabled"] = False
        # model-profile 未指定なら test に強制（明示指定があれば尊重）
        if not model_profile_explicit:
            _apply_model_profile("test")
            applied["model_overridden"] = True

    return applied


def _set_meaning_check_enabled(enabled: bool) -> None:
    """MEANING_CHECK_ENABLED を書換し、import 済み依存モジュールにも伝播。

    brain_b / brain_b_step2 は `from minimal_brushup import MEANING_CHECK_ENABLED`
    で値コピーしているため、sys.modules 経由で上書きする必要がある。
    """
    global MEANING_CHECK_ENABLED
    MEANING_CHECK_ENABLED = enabled
    for mod_name in ("brain_b", "brain_b_step2"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "MEANING_CHECK_ENABLED"):
            mod.MEANING_CHECK_ENABLED = enabled


def _set_phase6_enabled(enabled: bool) -> None:
    """PHASE6_ENABLED を書換。main() の `PHASE6_ENABLED and not args.no_phase6`
    判定が走る前に呼べば、Phase 6 起動を抑止できる。"""
    global PHASE6_ENABLED
    PHASE6_ENABLED = enabled


def _set_meaning_check_skip_lower_all(skip: bool) -> None:
    """MEANING_CHECK_SKIP_LOWER_ALL を書換し、import 済み依存モジュールにも伝播。

    brain_b / brain_b_step2 で `from minimal_brushup import MEANING_CHECK_SKIP_LOWER_ALL`
    のように値コピーされている可能性に備え、sys.modules 経由で上書きする。
    """
    global MEANING_CHECK_SKIP_LOWER_ALL
    MEANING_CHECK_SKIP_LOWER_ALL = skip
    for mod_name in ("brain_b", "brain_b_step2"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "MEANING_CHECK_SKIP_LOWER_ALL"):
            mod.MEANING_CHECK_SKIP_LOWER_ALL = skip


BASE_DIR = Path(__file__).parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"

# 意味チェッカー（卵 #37 + #38）の本 import。MODEL 定義の後ろに置くのが必須。
# meaning_checker.py は from minimal_brushup import MODEL をするため、minimal_brushup
# の冒頭で import すると循環で MODEL 未定義 → ImportError → silent None になる
# （Brain B 経由で minimal_brushup が間接 import されるときにこの状況が起きていた）。
try:
    from meaning_checker import run_checkers as _meaning_check_run_checkers
except ImportError:
    _meaning_check_run_checkers = None  # type: ignore[assignment]

# トークン使用量計測ラッパ（fail-safe、import 失敗時は素の messages.create）
try:
    from instrumentation import (
        wrap_messages_create as _wrap_messages_create,
        auto_set_log_path_if_needed as _auto_set_token_log_path,
        measure_logical_generation as _measure_logical_generation,
    )
except ImportError:
    _wrap_messages_create = None  # type: ignore[assignment]
    _auto_set_token_log_path = None  # type: ignore[assignment]
    _measure_logical_generation = None  # type: ignore[assignment]


from contextlib import contextmanager


@contextmanager
def _maybe_measure_gen(agent_label: str, item_label: str):
    """instrumentation が利用可能なら measure_logical_generation を使う薄ラッパ。
    無ければ null context（無計測）にフォールバック。"""
    if _measure_logical_generation is None:
        # Null context: set_outcome を no-op で受ける ダミー
        class _Null:
            def set_outcome(self, **_kwargs):
                pass
        yield _Null()
    else:
        with _measure_logical_generation(agent_label, item_label) as ctx:
            yield ctx


def _create_with_usage(client, *, agent_label: str, item_label: str,
                       attempt: int = 1, **kwargs):
    """messages.create を instrumentation 経由で呼ぶ薄ラッパ。

    instrumentation.py が利用可能なら usage をログ記録、無ければ素の create に
    フォールバック。fail-safe（計測失敗で本処理を止めない）。
    """
    if _wrap_messages_create is not None:
        return _wrap_messages_create(
            client,
            agent_label=agent_label, item_label=item_label, attempt=attempt,
            **kwargs,
        )
    return client.messages.create(**kwargs)
PROMPT_PATH = BASE_DIR / "prompts" / "gpt_stage_a_interactive_v1_5.md"
OUTPUT_DIR = BASE_DIR / "outputs"

# references/ 配下のファイルは HDAResponder の system プロンプトに自動注入される。
# ユーザーが自由にファイルを置いて参考資料として参照させるための場所。
REFERENCES_DIR = BASE_DIR / "references"
REFERENCES_EXTENSIONS = (".md", ".txt")

# 卵バージョン → knowledge ファイル名の対応表。
# --eggs all: 通常運用 (Columbus Eggs 全部入り、卵 #37/#38 含む最新版)
# --eggs none: 仮説検証実験用 (卵 0 個版、CRF/レンズの基本概念は維持)
#              v10_6 系の no_eggs 版は未作成のため、暫定で v10_4 系を old/ から参照
KNOWLEDGE_FILES = {
    "all": "knowledge_v10_6.md",
    "none": "old/knowledge_v10_4_no_eggs.md",
}


# ────────────────────────────────────────
# 卵カタログ (Columbus Eggs Common Frame) を knowledge から読み出してプロンプト用に整形。
# ViewpointEnumerator が生成時バインド (egg-binding v0.10) で使う。
# 静的リテラルにせず knowledge ファイルから regex で抽出 ── カタログの真理ソースを一本化。
# 取り出せなければ空文字列 (フェイルセーフ: ViewpointEnumerator は全 status=none に倒れる)。
# ────────────────────────────────────────
def _load_egg_catalog(knowledge_filename: str | None = None) -> str:
    """knowledge_v10_6.md の Common Frame セクションから #1–#38 の「本来X→実はY」を抽出。"""
    name = knowledge_filename or KNOWLEDGE_FILES.get("all", "knowledge_v10_6.md")
    path = BASE_DIR / "knowledge" / name
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"### Columbus Egg Common Frame.*?\n(.*?)(?=\n## |\Z)",
        text, re.DOTALL,
    )
    if not m:
        return ""
    section = m.group(1)
    lines = [
        ln.strip() for ln in section.splitlines()
        if ln.strip().startswith("- #")
    ]
    return "\n".join(lines)


_EGG_CATALOG_TEXT = _load_egg_catalog()


# ────────────────────────────────────────
# v0.5-target-domain: catalog/mistakes ローダー (egg_metadata.yaml 由来の build artifact)
# ────────────────────────────────────────
def _load_egg_catalog_artifact() -> dict:
    """egg_catalog.json (build_egg_catalog.py の出力) を読む。

    schema: {"version": ..., "eggs": {"#N": {name, kind, operation, target_domain,
    definition_example, bindable, also_foundation_echo}, ...}}
    不在時は空 dict (フェイルセーフ)。
    """
    p = BASE_DIR / "egg_catalog.json"
    if not p.is_file():
        return {}
    try:
        import json as _json
        return _json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _load_egg_mistakes_log() -> str:
    """egg_bind_mistakes.md の seed/追加 mistake 部分を返す。SYS に注入される。"""
    p = BASE_DIR / "egg_bind_mistakes.md"
    if not p.is_file():
        return ""
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return ""
    # seed (v0.1) 以降を取り出す (行頭の "## " で次セクションの境界を引く)
    m = re.search(r"^## seed \(v[\d.]+\).*?(?=\n## |\Z)", text,
                  re.DOTALL | re.MULTILINE)
    seed_block = m.group(0).strip() if m else ""
    # 運用追加部分
    m2 = re.search(r"^## 追加された mistake.*?\Z", text,
                   re.DOTALL | re.MULTILINE)
    added_block = m2.group(0).strip() if m2 else ""
    parts = [b for b in (seed_block, added_block) if b]
    return "\n\n".join(parts)


_EGG_CATALOG_ARTIFACT = _load_egg_catalog_artifact()
_EGG_MISTAKES_LOG = _load_egg_mistakes_log()


def _format_egg_catalog_for_sys(catalog: dict) -> str:
    """catalog dict を SYS 注入用に整形 (各卵 1 行)。"""
    eggs = (catalog or {}).get("eggs") or {}
    if not eggs:
        return "(catalog 未ロード ── すべての principle は status='none' を選択)"
    lines: list[str] = []
    for eid in sorted(eggs.keys(), key=lambda k: int(k.lstrip("#"))):
        e = eggs[eid]
        bindable_tag = "" if e.get("bindable") else "[bind 対象外]"
        afe_tag = " [foundation_echo 並走]" if e.get("also_foundation_echo") else ""
        kind = e.get("kind", "?")
        td = e.get("target_domain", "")
        op = e.get("operation", "")
        ex = e.get("definition_example")
        ex_part = f" | 定義例: {ex}" if ex else ""
        lines.append(
            f"- {eid} [{kind}{bindable_tag}{afe_tag}] {e.get('name','')}\n"
            f"  標的ドメイン: {td}\n"
            f"  operation: {op}{ex_part}"
        )
    return "\n".join(lines)


_EGG_CATALOG_SYS_BLOCK = _format_egg_catalog_for_sys(_EGG_CATALOG_ARTIFACT)


def _load_foundation_eggs(knowledge_filename: str | None = None) -> str:
    """knowledge_v10_6.md の 'Eggs 1-4: Tool Internal Principles' セクションから
    foundation 卵 #1–#4 の本文を抽出。binder の第4出口 (foundation_echo) で使う。

    foundation は本来X→実はY 形でなく Common Frame に無いので、別 loader で拾う。
    """
    name = knowledge_filename or KNOWLEDGE_FILES.get("all", "knowledge_v10_6.md")
    path = BASE_DIR / "knowledge" / name
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"### Eggs 1-4: Tool Internal Principles\n(.*?)(?=\n###|\n## )",
        text, re.DOTALL,
    )
    if not m:
        return ""
    section = m.group(1).strip()
    # 各行 "1. **Name:** ...", "2. ...", ... を取り、# 接頭で正規化
    lines = []
    for raw_line in section.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        m2 = re.match(r"^(\d+)\.\s+(.+)$", stripped)
        if m2:
            num, body = m2.groups()
            lines.append(f"- #{num}: {body}")
        elif lines:
            # 継続行 (#1 などの説明文の続き) は前行に連結
            lines[-1] += " " + stripped
    return "\n".join(lines)


_FOUNDATION_EGGS_TEXT = _load_foundation_eggs()


def _egg_id_from_viewpoints(viewpoints) -> str | None:
    """viewpoints dict から egg.id を取り出す (bound でなければ None)。読み取り用ヘルパー。"""
    if not isinstance(viewpoints, dict):
        return None
    egg = viewpoints.get("egg")
    if not isinstance(egg, dict):
        return None
    if egg.get("status") != "bound":
        return None
    eid = egg.get("id")
    return eid if isinstance(eid, str) and eid.strip().startswith("#") else None


# ────────────────────────────────────────
# バージョン管理ルール（全プロンプト保持ファイルに適用）
# ────────────────────────────────────────
# プロンプト（SYS / user_text）を持つファイルはバージョン管理必須。
# SYS / user_text / 指示テンプレに少しでも変更があれば該当ファイルのバージョンを上げる。
# 例外なし。プロンプト変更したのにバージョンを上げ忘れたら、ログ追跡で気づけなくなる。
#
# - minimal_brushup.py        → MINIMAL_BRUSHUP_VERSION（このファイル全体）
# - brain_b.py                → BRAIN_B_VERSION
# - brain_b_step2.py          → BRAIN_B_STEP2_VERSION
# - brain_b_step4.py          → BRAIN_B_STEP4_VERSION（orchestration のみ、prompt なし）
#
# さらに、変更を受けた個別 agent クラスにも VERSION 属性を追加すること（任意だが
# 推奨）。複数 agent を内包するファイルの「どの agent を触ったか」を残せる。
#
# 履歴:
#   "0.1"                    版管理導入時点のコード（baseline）。
#                            この時点で既に以下を含む（版管理前に入ったため遡及的に
#                            未追跡、今は閉じた穴）:
#                              - 指示文 E-1: FailureRecastAgent 新規 (新 SYS)
#                              - 指示文 E-2: ViewpointEnumerator の 3 軸 → N 軸化
#                                (SYS 書き換え)、CRFRewriter / 表示処理 の N 軸対応
#                            これらは「未追跡で baseline に取り込んだ」と記録に残す
#                            ── 履歴から消すより正直。
#   "0.2-premise-failures"   指示文 G-a: CRFCaseVerifier.verify に
#                            include_premise_failures モード追加、recast 経路で
#                            前提失敗 (保持・想起・分量) を 1-2 件追加させる。
#   "0.3-pathab-parallel"    Path A (Synthesizer) + Path B 4 サブ agent を 5 並列化
#                            (_run_path_a_and_b_parallel) ── 旧 "独立なので順次"
#                            から ThreadPoolExecutor 並列に。Phase6 並列度を
#                            ACTOR 5→10, CASE 3→5 に引き上げ。
#                            プロンプト変更なし (構造変更のみ) だが、実行時の
#                            agent インスタンス生成パターンが変わるためバージョン
#                            を上げる (per-thread に local instance を作る方式)。
#   "0.4-parallel-deepened"  さらに 3 候補を並列化:
#                            (1) EquivalenceEvaluator と CRFCaseVerifier を 2 並列
#                                (_run_eq_and_case_verify_parallel)。Week 1 で
#                                stage2_main_loop の重複呼出しを削除。
#                            (2) _run_failure_recast_pipeline のグループ毎 verify を
#                                ThreadPoolExecutor (max=5) で並列化。
#                            プロンプト変更なし。
#   "0.5-final-crf-source-tag"  指示文 I: stage2_main_loop の戻り値に
#                            final_crf_source を追加 (kind, week_index)。
#                            出力 JSON 新フィールド final_crf_source。
#                            Brain B が viewpoints を「final_crf と同じ週」から
#                            読むための明示タグ。プロンプト変更なし、出力 schema
#                            の追加のみ (後方互換あり)。
#   "0.6-principle-lens"   lens を軸から原理へ (連動・三エージェント):
#                            - ViewpointEnumerator 0.2-principle: 出力スキーマを
#                              {players, principle} に。軸定義削除、principle=
#                              真理 (記述) を SYS に。命令・行動形は Python
#                              backstop で弾く (_is_imperative)。
#                            - CRFRewriter 0.2-principle-zz: 入力 principle 一本、
#                              zz のみ書換、足し算禁止 (Python backstop で検出)、
#                              change_from_original を derivation_note 三段
#                              (principle/action/zz) に置換。xx/yy/aa は元 CRF
#                              強制一致。
#                            - _print_viewpoints も principle 表示に変更。
#                            連動: brain_b 側 0.8-principle-lens と同時 land。
#   "0.7-bridge-issue"     rewriter-emits: CRFRewriter 0.3-bridge-issue が行動の
#                            目的語を「…は何か」に開いた bridge_issue を 1 文 emit。
#                            週レコードに derivation_note (構造) と bridge_issue を
#                            切り詰めず persist (change_from_original は表示専用に残置)。
#                            週ループの制御フローは不変 ── 計算済みの値を捨てずに
#                            保存する serialize 変更のみ。
#                            連動: brain_b 側 0.9-surface-principle-issue と同時 land。
#   "0.8-thinking-opus48"  本番品質ブラッシュアップ: (1) full モデルを opus-4-7 →
#                            opus-4-8 (最新 Opus)。(2) 拡張思考 (extended thinking) を
#                            推論クリティカルな agent に導入 ── ViewpointEnumerator /
#                            CRFRewriter / EquivalenceEvaluator / CRFCaseVerifier /
#                            SupervisorAgent / ActorAgent に THINKING_BUDGET を付与。
#                            見かけの reasoning フィールドでなく本物の思考を使わせる。
#                            _extract_response_text で thinking ブロックを飛ばし、budget は
#                            max_tokens に積み増し。THINKING_DISABLED=1 で全 off。
#                            (3) MEANING_CHECK_MAX_RETRIES 既定 0 → 1 (バックストップ
#                            再生成を本番で起こす)。プロンプト不変、capability 追加のみ。
#   "0.9-missing-recursion"  Phase7: Phase6 で abandoned になった非成立ケースの
#                            missing (「成立には〜が要る」散文) を新 CRF 候補として
#                            同じループに通し、ループ自身に選別させる (建て損ねた CRF を
#                            建て直す。新軸は発明しない)。形成側を直す方針。
#                            - 新規 agent 2つ: MissingCRFGate (p7-gate-0.1, 交換か分類) /
#                              MissingToCRF (p7-missing2crf-0.1, missing→CRF, aa 固定)。
#                            - サブループ(深さ1): gate → CRF化 → case_verify(新規ケース) →
#                              成立≥1 なら trunk と同じ焦点化議論(HDA+PathA/B+Viewpoint)で
#                              原理抽出 → rewriter を bridge 専用に呼ぶ(principle 固定入力、
#                              bridge だけ採り CRF は converter のものを保持) → 重複排除。
#                            - 選別3段: gate(交換か)→成立(交換が成立するか)→重複排除。
#                            - dedup 改修 (p7-dedup-0.1, campaign 知見): 粗 Jaccard は
#                              no-op で net_new が distinct を ~2.5x 水増ししていたため、
#                              MissingDedup で意味比較し、配置を議論の前へ移動 (明白な
#                              同軸は高い議論6コールを払わず落とす)。偏り=迷ったら net-new。
#                            - 昇格原理は同じ principle_issue 構造で trunk weeks に足す
#                              (source="abandoned:<case>:missing")。Brain B 無改変で消費。
#                            - PHASE7_ENABLED で制御。計装を result に出す(反証用)。
#   "0.10-egg-binding"      egg-binding (build フェーズ ①, design 宣言は egg-binding v0.10
#                            指示書):
#                            - ViewpointEnumerator 0.3-egg-binding: 出力スキーマに
#                              egg = {status, id, candidate_egg} を追加 (外部制約化＝
#                              任意でなく出力契約)。生成時バインドで principle と同じ
#                              ステップ内で卵 #1–#38 への bind を判定。
#                            - 卵カタログを knowledge_v10_6.md の Common Frame から
#                              regex で抽出し SYS に注入 (_load_egg_catalog →
#                              _EGG_CATALOG_TEXT, 38 行)。
#                            - 保守倒し原則: 弱い一致を bound にしない (誤バインド >
#                              miss バインド)。迷ったら none か candidate。
#                              理由: 偽 bound は dedup/cluster を不可逆に汚すが、
#                              miss は 1 レンズの索引漏れだけで本文は残り回復可能。
#                            - candidate → 番号付き卵 (#39…) 昇格は別工程 (今は記録のみ)。
#                              初出自動昇格は singleton 量産＝収束しないため禁止。
#                            - reader_digest 表示に egg 欄を追加 (bound なら id、
#                              candidate なら本来X実はY、none なら "(none)")。
#                            - dedup フック (MissingDedupAgent p7-dedup-0.2-egg-signal):
#                              既存原理側の egg.id を user_text に注入し SYS に判定方針
#                              追記 (egg id 一致＝重複の公算上げ、ただし自動マージは
#                              しない・意味比較で確定)。シグネチャを list[{principle,
#                              egg_id}] に拡張、後方互換あり (list[str] も受ける)。
#                              _extract_principle_for_subcrf は viewpoints も返すよう
#                              変更し、Phase7 record と weeks.append にも egg を伝搬。
#   "0.10.1-catalog-scoped"  ViewpointEnumerator 0.3.1-egg-binding-scoped: SYS カタログ
#                              スコープを表記修正 ── "#1–#38" は実際 "#5–#38"
#                              (transformation egg、本来X→実はY 形)、#1–#4 は
#                              foundation (本来X→実はY 形でない) で binding 対象外
#                              と SYS に明記。0.10 で生成された sample (1 candidate ×
#                              2 run) は buggy 表記下のもので mix-check には使わない
#                              (取り直す)。category-mix を防ぐスコープ規律 ── §0 の
#                              「誤バインド > miss」と同種、形契約を壊さない。
#   "0.10.3-affirm-sensitive"  ViewpointEnumerator 0.4.1-affirm-sensitive: v0.4 spot-check
#                              で foundation_echo=0 = 分類器の affirm 取りこぼしと判明。
#                              SYS に affirm パターン (skin-in-the-game / 負が支え /
#                              障害が機能) を明示 + 部分一致 bound のガイドを追加
#                              (#28 否定面一致パターン)。arbiter 裁定の sample 結果も
#                              履歴に: ExampleA W1 #30 → candidate (尾が #30 と問い別),
#                              ExampleB p7_3 → #28 (部分一致でも instance)。
#   "0.11.1-target-domain"  ① bind 基準を v0.4「卵ごとの固定問い」から
#                              v0.5「標的ドメイン + operation 連言」に作り替え。
#                              ViewpointEnumerator 0.5-target-domain、catalog source は
#                              egg_metadata.yaml v0.1-target-domain (build_egg_catalog.py
#                              で egg_catalog.json 生成)。SYS は全 38 卵 scan (kind tag は
#                              informational only、bind universe gate にしない)、連言基準
#                              で spurious bind を動的に弾く。#3 は bind + foundation_echo
#                              並走 (status="bound" id="#3" also_foundation_echo=true)。
#                              schema 拡張: egg.also_foundation_echo (bool) 追加。
#                              egg_bind_mistakes.md (seed 6 ペア) を SYS 注入。
#                              生成側 (Brain A 論点生成) は不変、bind 側だけ。
#   "0.11.0-provenance-order"  build フェーズ ② (provenance_order v0.1): 入力出所順序
#                              づけ層の新規追加。pipeline (生成系) は無改変、本層は
#                              read-only/LLM ゼロの post-hoc 解析ツール (reader_digest
#                              の兄弟)。agent_versions に "provenance_order": "0.1" を
#                              追加 ── この世代の run JSON は provenance_order v0.1
#                              と組になることを宣言。本層の中核命題:
#                              「順序は原理 (卵) でなく入力に宿る」。原理は加算的で
#                              順序を持たない (適用順自由)。順序が存在するのは
#                              provenance ── 「ある視点の生成が、別の視点が surface
#                              した失敗ケース／missing を入力として消費したか」── だけ。
#                              これは pipeline が記録済みの事実で、判断ではない。
#                              LLM staring (2 視点本文を比べて A→B と辺を張らせる) は
#                              confabulation として禁忌。週番号での順序づけも禁忌
#                              (pipeline 時間順 ≠ 論理順序)。並列兄弟 (同親) は
#                              parallel_sets に入れ ③ への受け渡し対象。soft
#                              domain-causal edge は v0.1 では張らない (規律先取り、
#                              v0.2 で出典付き解禁)。pipeline 側変更は 1 行のみ
#                              (agent_versions 追加)。
MINIMAL_BRUSHUP_VERSION = "0.11.6-two-stage"
#   "0.10.2-question-identity"  ViewpointEnumerator 0.4-question-identity: 0.10.1 の
#                              sample (ExampleA 5 + ExampleB 9) を user (第2 LLM) が
#                              catalog 接地でスポットチェックした結果「方向が逆」と
#                              判明 ── 取りこぼし懸念は反転、誤 bind が問題。2 本立て:
#                              (1) **独立基準**を bind 判定核に追加 (操作・モチーフ・
#                                  レンズ類似でなく『変換される問いの同一性』で bind)。
#                                  #27/#32 型の motif-based 偽 bind を停止。
#                              (2) **第4出口 foundation_echo** を schema/SYS に追加。
#                                  foundation #1–#4 の instance (Phase7 affirm 等) を
#                                  candidate でなく別フラグで記録、昇格機構の対象外。
#                                  _FOUNDATION_EGGS_TEXT を Eggs 1-4 セクションから
#                                  loader で抽出して SYS 注入。
#                              注: 保守倒し強度は触らない (candidate 優勢は過剰保守でなく、
#                              Phase7 affirm 量産 + 正当 candidate の集積が正体)。
#                              _validate_egg / _print_viewpoints / reader_digest /
#                              egg_binding_check.py すべて foundation_echo 対応。


# Phase 5.1 のループ上限（Phase 5 の 3 → 5 に拡張、仮説検証フェーズで深掘りするため）
MAX_WEEKS = 5
MAX_REFINER_TURNS = 5

# Phase 6 拡張: 等価非成立時に監督と役者で構造的成立を探す
PHASE6_ENABLED = True
# 1 ケースあたりの最大 attempt 数。コスト制御のため既定を 3 → 1 に変更。
# --phase6-max-attempts N で上書き可能（増やしたい場合）。
PHASE6_MAX_ATTEMPTS = 1

# Phase7 (missing-recursion)。Phase6 で abandoned になったケースの missing を
# 新 CRF 候補として再帰させ、ループ自身に選別させる。コスト上乗せ（成立 sub-CRF
# あたり ~7-13 コール）があるため、反証の 5-run キャンペーン用に既定 ON。
# 環境変数 PHASE7_DISABLED=1 で off。
PHASE7_ENABLED = os.environ.get("PHASE7_DISABLED") != "1"

# Phase 6 並列化（最大同時実行数）。1 にすると逐次（既存挙動）。
# - ACTOR: 1 attempt 内の役者ごとの generate_sub_crf（actors は通常 5 役者だが
#   上限を 10 まで引き上げて actors が多い attempt にも対応。Haiku/Sonnet なら
#   レート余裕、Opus でも Tier 3 以上なら問題なし）
# - CASE : stage2 で不成立ケースごとの Phase 6 起動（Week 1 で複数ケース、5 まで）
PHASE6_ACTOR_PARALLELISM = 10
PHASE6_CASE_PARALLELISM = 5

# 意味チェッカー（meaning_checker.py の卵 #37 + #38）の制御
# 各エージェントが次工程に渡す出力を、上位（#37）+ 下位（#38）チェッカーで判定。
# 不合格なら最大 MEANING_CHECK_MAX_RETRIES 回まで再生成し、ダメなら伝達しない
# （{_parse_error: True, _check_failed: True} を返して既存配線にピギーバック）。
# 環境変数 MEANING_CHECK_DISABLED=1 で全体 off にできる（コスト削減・テスト用）。
MEANING_CHECK_ENABLED = os.environ.get("MEANING_CHECK_DISABLED") != "1"
# 不合格時の再生成回数。既定 1 = 不合格なら 1 回やり直す（生成計 2 回）。
# CLI --meaning-check-max-retries N で上書き可能（コスト最優先なら 0、より厳格なら 2）。
# この定数は意味チェッカー(#37/#38)の再生成だけでなく、_parse_error 経由の
# Python バックストップ再生成（_is_imperative / _ZZ_FORBIDDEN / bridge の
# _ends_with_nanika ゲート）も駆動する。チェッカー有効/無効に関わらず効く。
# 履歴: コスト削減で 2 → 1 → 0 と下げていたが、0 だと本番でバックストップが
#       一度も再生成しない（チェック機構が事実上 dead）と判明したため、本番品質を
#       取って既定を 1 に戻した。コスト最優先のスモーク等は --meaning-check-max-retries 0。
MEANING_CHECK_MAX_RETRIES = 1

# 拡張思考 (extended thinking)。推論クリティカルな agent に思考を付与し、
# 見かけの reasoning フィールドでなく本物の思考を使わせる。
# per-agent は _AnalyzerAgent.THINKING_BUDGET (既定 0=off) で「思考を乗せるか」を制御。
# budget>0 の agent のみ thinking が乗る。THINKING_DISABLED=1 で全 off（高速テスト用）。
#
# 思考パラメータはモデル依存（実測）:
#   - opus-4-8 以降: thinking={"type":"adaptive"} + output_config={"effort": ...}。
#     旧来の {"type":"enabled","budget_tokens"} は 400 (not supported)。effort は
#     high/medium/low。max_tokens は積み増さない（adaptive は内部管理、回答分のみ）。
#   - 旧モデル (opus-4-7 / sonnet-4-6 / haiku-4-5): thinking={"type":"enabled",
#     "budget_tokens": budget}。budget>=1024。budget を max_tokens に積み増す。
# どちらに該当するかは _ADAPTIVE_THINKING_MODELS で判定。
THINKING_ENABLED = os.environ.get("THINKING_DISABLED") != "1"
THINKING_BUDGET_DEFAULT = 1600
# adaptive 思考 (effort 制御) を使うモデルの部分一致タグ。これ以外は旧 enabled/budget。
_ADAPTIVE_THINKING_MODELS = ("opus-4-8",)
# adaptive モデルの思考強度。env THINKING_EFFORT で上書き可 (high/medium/low)。
# 既定 high = 品質重視 (本番ブラッシュアップ用途)。コスト・遅延が気になれば medium へ。
THINKING_EFFORT = os.environ.get("THINKING_EFFORT", "high")


def _extract_response_text(msg) -> str:
    """msg.content から最初の text ブロックの本文を返す。

    拡張思考が有効だと content[0] は thinking ブロックになり content[0].text が
    使えない。text ブロックを走査して返す（thinking 無効時は content[0] が text な
    ので従来と同じ結果）。fail-safe で見つからなければ空文字。
    """
    for block in (getattr(msg, "content", None) or []):
        if getattr(block, "type", None) == "text":
            return block.text
    try:
        return msg.content[0].text
    except (AttributeError, IndexError):
        return ""

# 全エージェントで LowerEggChecker（#38 視点変換チェッカー）を強制スキップする
# グローバルフラグ。コスト削減のため既定を True（スキップ）に変更。
# CLI --lower-check で False に戻せる。
# クラス属性 SKIP_LOWER_CHECK が True の場合とこのフラグが True の場合のいずれかで
# lower はスキップされる。
# 削減効果: 実測 71 LowerEggChecker calls × $0.04 ≈ $2.8/run。
# is_issue 判定の 1 LLM コール自体も走らなくなる。
MEANING_CHECK_SKIP_LOWER_ALL = True

# Brain B の WorkPlanGenerator / WorkPlanChecker を有効にするかの既定。
# コスト削減のため既定 False（off）に変更。CLI --workplan で True に戻せる。
# brain_b 側がこの定数を参照して BrainBCoordinator(workplan_enabled=...) を決める。
# 削減効果: 実測 -$2.5/run（WorkPlanGen $1.98 + WorkPlanChecker $0.49）。
WORKPLAN_ENABLED_DEFAULT = False

# knowledge ベース (knowledge_v10_6.md) を HDA Responder / Phase6 Supervisor / Phase6
# Actor に注入するかどうか。既定 False（注入しない）。
# 注入しない場合、これらの agent の system は Stage A プロンプト + references のみに
# なる。Stage A プロンプト (gpt_stage_a_interactive_v1_5.md) には卵情報が 190 言及
# 含まれており、HDA Responder の議論は概ね Stage A だけで成立する。
# SubIssueGenerator (Brain B) は knowledge から卵を直接引くため、このフラグに関わ
# らず常に knowledge を受け取る（独立配線）。
# 削減効果: 実測 -$7.5/run（cache_write + cache_read の両方）。
# CLI --inject-knowledge で True に切替可能。
KNOWLEDGE_INJECT_DEFAULT = False

# 意味チェッカー詳細ログの出力先。main() で outputs/meaning_check_log_<ts>.jsonl
# に設定される。未設定（None）ならログ書き出しなし。
# モジュール属性をそのまま書き換えると global 宣言が必要になるため、mutable
# container に格納する。
_MEANING_CHECK_LOG_STATE: dict[str, "Path | None"] = {"path": None}

# 意味チェッカー対応の事前禁止文。全エージェントの SYS に追加して、
# チェッカー（#37 の造語・複雑化判定）で弾かれる前に守らせる。
MEANING_CHECK_PROHIBITION_TEXT = """\
【意味チェッカー対応：必読】
- 造語・比喩・専門用語を使わず、平易な日常語で書くこと
- 記述を詳しくするときは、その詳しさが、前段で発生した具体的なケースから
  生まれた情報に限る。具体的なケースに紐づかない詳しさ（複雑化）は足さない
"""

# CRF（xx/yy/zz/aa）を出力するエージェント向けの書き方規定。
# CRF を生成・書き直すエージェント（初期 CRF / rewritten_crf / new_crf /
# sub_crf / translated_crf / missing_sub_crf 等）のみに注入する。
CRF_WRITING_RULES_TEXT = """\
【CRF の書き方の規定（必読）】
- XX（自分）: 価値を差し出す側の主体。人・組織・役割であること。
- YY（相手）: 価値を受け取り対価を返す側の主体。人・組織・役割であること。
  場・枠・仕組み・会議体・表などは YY にしない。
- ZZ（差し出すもの）: XX が YY に差し出す具体的な価値。
- AA（得たいもの）: XX が YY から得たい対価。
"""

# Phase 6 プロンプトファイル（6 個、起動時に load_text でロード）
# 6 個目の translate_back は Phase 6.5（異業界 new_crf を元題材へ翻訳）用
PHASE6_PROMPTS_DIR = BASE_DIR / "prompts"
PHASE6_PROMPT_FILES = {
    "domain": "phase6_supervisor_domain.md",
    "actors": "phase6_supervisor_actors.md",
    "actor_subcrf": "phase6_actor_subcrf.md",
    "missing": "phase6_supervisor_missing.md",
    "judge": "phase6_supervisor_judge.md",
    "translate_back": "phase6_supervisor_translate_back.md",
}

MAX_TOKENS = 2048
EVAL_MAX_TOKENS = 2048


# ────────────────────────────────────────
# 共通ヘルパー
# ────────────────────────────────────────

def load_text(path: Path) -> str:
    """UTF-8前提でテキストを読み込む。失敗時は意味のあるエラーで再送出。"""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise FileNotFoundError(f"必須ファイルが見つかりません: {path}") from e
    except OSError as e:
        raise OSError(f"ファイル読み込み失敗: {path} ({e})") from e


def _cached(text: str) -> dict:
    """大きい静的テキストを prompt caching 対象の system block に変換する。"""
    return {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}


def _load_references(references_dir: Path) -> tuple[str, list[str]]:
    """references_dir 配下の .md / .txt を全部読み、HDAResponder 用にまとめる。

    returns: (連結テキスト, 読み込んだファイル名のリスト)
    - ディレクトリが無い／空なら ("", []) を返す（HDAResponder 側で注入をスキップ）
    - サブディレクトリは含めない（フラットなフォルダ運用）
    - ファイル名アルファベット順で読み、再現性を確保
    - 各ファイルは「## reference: <ファイル名>」見出し付きで連結
    """
    if not references_dir.is_dir():
        return "", []

    files = sorted(
        p for p in references_dir.iterdir()
        if p.is_file() and p.suffix.lower() in REFERENCES_EXTENSIONS
    )
    if not files:
        return "", []

    blocks: list[str] = []
    loaded_names: list[str] = []
    for p in files:
        try:
            body = p.read_text(encoding="utf-8")
        except OSError:
            # 読めないファイルは静かにスキップ（壊れた1ファイルで止めない）
            continue
        blocks.append(f"## reference: {p.name}\n\n{body.strip()}\n")
        loaded_names.append(p.name)

    if not blocks:
        return "", []

    combined = (
        "# 参考資料（references/ 配下から自動読込）\n\n"
        "以下はユーザーが事前に references/ フォルダに配置した参考資料です。"
        "議論の文脈・背景として参照してよいですが、参考資料に書かれていることを"
        "正解として扱わず、ユーザーの思考と接触する材料として使ってください。\n\n"
        + "\n".join(blocks)
    )
    return combined, loaded_names


def _normalize_constraint(value: str) -> str:
    """空欄や曖昧な未指定表現を「特になし」に正規化。"""
    v = (value or "").strip()
    if not v:
        return "特になし"
    return v


def _format_constraints_block(constraints: dict) -> str:
    """HDAResponder に渡す CRF 軸の制約ブロック。"""
    subject_counterpart = _normalize_constraint(
        constraints.get("subject_and_counterpart", "")
    )
    what_to_offer = _normalize_constraint(constraints.get("what_to_offer", ""))
    what_to_gain = _normalize_constraint(constraints.get("what_to_gain", ""))
    return (
        "# このセッションの関係構造（CRF）\n"
        f"- 自分と相手: {subject_counterpart}\n"
        f"- 自分が差し出せるもの: {what_to_offer}\n"
        f"- 自分が得たいもの: {what_to_gain}\n\n"
        "全ラウンドの応答は、上記の関係を成立させる方向で考えること。"
        "関係構造から外れた抽象論や、提供・対価の組み合わせを無視した提案は避ける。"
    )


def _parse_json_dict(raw: str, source_label: str = "LLM") -> dict:
    """LLM 出力から JSON dict を取り出す。素のJSON / ```json``` / {...} を順に試す。"""
    raw = (raw or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    first = raw.find("{")
    last = raw.rfind("}")
    if first != -1 and last != -1 and last > first:
        try:
            return json.loads(raw[first:last + 1])
        except json.JSONDecodeError:
            pass

    return {
        "_parse_error": True,
        "raw": raw,
        "reason": f"{source_label} の出力をJSONとして解釈できませんでした。",
    }


# ────────────────────────────────────────
# HDAResponder の共通基底（既存維持）
# ────────────────────────────────────────

class _Agent:
    """HDA 系エージェント共通の基底。system_blocks の末尾を caching 対象に。"""

    LABEL = "_Agent"  # サブクラスで上書き可

    def __init__(
        self, client: Anthropic, system_blocks: list[dict],
        model: str | None = None,
    ) -> None:
        self.client = client
        self.system_blocks = system_blocks
        # model=None なら呼び出し時に MODEL グローバルを look up（lazy binding）。
        # サブクラスがコンストラクタで明示指定すれば、その agent だけ別モデルで動く。
        # 例: HDAResponder を最軽量モデル (Haiku) で動かす --cheap-hda 用。
        self.model = model
        # トークン計測用: _produce_with_checks / _produce_text_with_checks が
        # 各 attempt の冒頭で set する。messages.create 呼び出し時に読む。
        self._current_attempt = 1

    def _call(self, user_text: str) -> str:
        try:
            msg = _create_with_usage(
                self.client,
                agent_label=getattr(self, "LABEL", "_Agent"),
                item_label="_call",
                attempt=getattr(self, "_current_attempt", 1),
                model=(self.model or MODEL), max_tokens=MAX_TOKENS,
                system=self.system_blocks,
                messages=[{"role": "user", "content": user_text}],
            )
            return _extract_response_text(msg).strip()
        except APIError as e:
            return f"[APIエラー: {e}]"
        except Exception as e:
            return f"[予期せぬエラー: {e}]"

    # ─── 意味チェッカー（卵 #37 のみ。テキスト出力は論点ではないので #38 は自動スキップ） ───
    def _produce_text_with_checks(
        self,
        generate_fn,
        *,
        context: dict | None = None,
        item_label: str = "",
        skip_lower: bool | None = None,
    ) -> str:
        """テキスト応答用の意味チェッカー統合。

        generate_fn(feedback) は文字列を返す（user_text 末尾に feedback を足して
        再生成可能にすること）。連続不合格時はマーカー文字列ではなく『最後の
        生成結果』をそのまま返す（既存挙動を壊さない方針）。
        """
        if not MEANING_CHECK_ENABLED or _meaning_check_run_checkers is None:
            return generate_fn("")

        # skip_lower の解決: 明示指定 > クラス属性 SKIP_LOWER_CHECK
        # > グローバル MEANING_CHECK_SKIP_LOWER_ALL（CLI --no-lower-check）
        if skip_lower is None:
            skip_lower = (
                bool(getattr(self, "SKIP_LOWER_CHECK", False))
                or MEANING_CHECK_SKIP_LOWER_ALL
            )

        # 論理生成 1 回の wall_duration を logical_gen レコードとして記録
        with _maybe_measure_gen(self.LABEL, item_label) as _gen_ctx:
            feedback = ""
            last_text = ""
            attempts_used = 0
            for attempt in range(MEANING_CHECK_MAX_RETRIES + 1):
                # トークン計測ラッパが拾う attempt 番号（1-indexed）
                self._current_attempt = attempt + 1
                attempts_used = attempt + 1
                text = generate_fn(feedback)
                last_text = text
                ts = datetime.now().isoformat(timespec="seconds")
                # API エラーマーカー文字列の場合は意味チェック対象外、そのまま返す
                if isinstance(text, str) and text.startswith(("[APIエラー:",
                                                              "[予期せぬエラー:")):
                    _log_check_result({
                        "ts": ts,
                        "agent": self.LABEL,
                        "item_label": item_label,
                        "attempt": attempt + 1,
                        "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                        "result": "api_error_marker",
                        "reason": text[:200],
                        "mode": "text",
                    })
                    _gen_ctx.set_outcome(
                        passed=False, attempts=attempts_used,
                        stage="api_error_marker",
                    )
                    return text
                try:
                    result = _meaning_check_run_checkers(
                        text, context=context, skip_lower=skip_lower,
                    )
                except Exception as e:  # noqa: BLE001
                    _log_check_result({
                        "ts": ts,
                        "agent": self.LABEL,
                        "item_label": item_label,
                        "attempt": attempt + 1,
                        "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                        "result": "checker_exception",
                        "reason": str(e),
                        "mode": "text",
                    })
                    print(f"  [意味チェッカー] {self.LABEL}/{item_label} "
                          f"checker 例外でパススルー: {e}", file=sys.stderr)
                    _gen_ctx.set_outcome(
                        passed=False, attempts=attempts_used,
                        stage="checker_exception",
                    )
                    return text
                passed = bool(result.get("passed", True))
                _log_check_result({
                    "ts": ts,
                    "agent": self.LABEL,
                    "item_label": item_label,
                    "attempt": attempt + 1,
                    "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                    "result": "passed" if passed else "failed",
                    "stage": result.get("stage", ""),
                    "reason": str(result.get("reason", "")),
                    "upper": result.get("upper") or (
                        result.get("detail") if result.get("stage") == "upper" else None
                    ),
                    "lower": result.get("lower") or (
                        result.get("detail") if result.get("stage") == "lower" else None
                    ),
                    "context_keys": sorted((context or {}).keys()),
                    "mode": "text",
                })
                if passed:
                    _gen_ctx.set_outcome(
                        passed=True, attempts=attempts_used,
                        stage=str(result.get("stage", "") or "passed"),
                    )
                    return text
                feedback = str(result.get("reason", ""))
                stage = result.get("stage", "?")
                print(f"  [意味チェッカー] {self.LABEL}/{item_label} 不合格 "
                      f"({stage}) attempt={attempt+1}/"
                      f"{MEANING_CHECK_MAX_RETRIES+1}: "
                      f"{feedback[:120]}", file=sys.stderr)
            # 連続不合格 → 最後の生成結果を採用（with ブロック内、attempts_used を引き継ぐ）
            _log_check_result({
                "ts": datetime.now().isoformat(timespec="seconds"),
                "agent": self.LABEL,
                "item_label": item_label,
                "attempt": MEANING_CHECK_MAX_RETRIES + 1,
                "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                "result": "final_fallback_last_text",
                "reason": f"意味チェッカー連続不合格: {feedback}",
                "mode": "text",
            })
            print(f"  [意味チェッカー] {self.LABEL}/{item_label} "
                  f"連続不合格 → 最後の生成結果を採用（テキスト用 fallback）",
                  file=sys.stderr)
            _gen_ctx.set_outcome(
                passed=False, attempts=attempts_used,
                stage="final_fallback_last_text",
            )
            return last_text

    @staticmethod
    def _build_feedback_suffix(feedback: str) -> str:
        """テキスト用フィードバック追記。空なら空文字。"""
        if not feedback:
            return ""
        return (
            f"\n\n[前回の応答が意味チェッカーで不合格になりました]\n"
            f"{feedback}\n"
            "上記の指摘を踏まえて、意味（ネガ→ポジ変換）が成立するよう"
            "書き直してください。"
        )


class HDAResponder(_Agent):
    """壁打ち相手（Phase 1 から維持）。knowledge + Stage A プロンプトで動作。

    Phase 5 ではループの最初に呼ばれ、CRF 由来の問いに自由に応答する。
    Stage A プロンプト・knowledge には Phase 5 でも触らない。
    """

    LABEL = "HDAResponder"

    SYS_INTRO = (
        "あなたはHow Design Assistant (HDA) の壁打ち相手です。"
        "以下の『知識ベース』と『Stage Aプロンプト』に完全に従い、"
        "ユーザーの思考を呼び水で動かしてください。"
        "正解を返すのではなく、ユーザーの思考と接触する面を作ることが目的です。"
    )

    def __init__(
        self, client: Anthropic, knowledge: str, stage_a_prompt: str,
        constraints: dict, references: str = "",
        model: str | None = None,
    ) -> None:
        blocks: list[dict] = [
            {"type": "text", "text": self.SYS_INTRO},
            {"type": "text", "text": _format_constraints_block(constraints)},
            _cached(f"# 知識ベース\n\n{knowledge}"),
            _cached(f"# Stage Aプロンプト\n\n{stage_a_prompt}"),
        ]
        # references/ から読み込んだ参考資料があれば cache 対象として注入。
        # static なテキストなので毎週のセッションで prefix cache が効く。
        if references.strip():
            blocks.append(_cached(references))
        # 意味チェッカー対応の事前禁止文を末尾に追加
        blocks.append(
            {"type": "text", "text": MEANING_CHECK_PROHIBITION_TEXT},
        )
        # model=None なら MODEL グローバル（既定 Opus）を使う。
        # --cheap-hda 指定時は呼び出し側が最軽量モデル (Haiku) を渡す。
        super().__init__(client, blocks, model=model)

    def respond(self, question: str, history: list[dict]) -> str:
        """現在の問いと履歴を踏まえ、1ターン分の壁打ち応答を生成。"""
        ctx = self._format_history(history)
        base_text = (
            f"{ctx}# 今のラウンドの問い\n{question}\n\n"
            "HDAの呼び水原理に従い、1ターン分の壁打ち応答を返してください。"
            "コロンブスの卵や各種武器を文脈に応じて活用して構いません。"
        )

        def _generate(feedback: str = "") -> str:
            user_text = base_text + self._build_feedback_suffix(feedback)
            return self._call(user_text)

        return self._produce_text_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": question,
                     "preceding_flow": ctx},
            item_label="respond",
        )

    @staticmethod
    def _format_history(history: list[dict]) -> str:
        if not history:
            return ""
        lines = ["# これまでの対話履歴\n"]
        for r in history:
            lines += [
                f"--- Week {r.get('week', '?')} ---",
                f"問い: {r.get('question', '')}",
                f"応答: {r.get('hda_response', '')}",
                "",
            ]
        return "\n".join(lines) + "\n"


# ────────────────────────────────────────
# 分析系エージェントの共通基底（Phase 5 新設）
# ────────────────────────────────────────

class _AnalyzerAgent:
    """JSON を返す分析系エージェントの共通基底。各サブクラスは SYS / LABEL を上書き。

    HDAResponder と異なり knowledge / Stage A プロンプトは持たず、
    別の Anthropic インスタンスでコンテキスト分離する。
    """

    SYS = ""
    LABEL = "Analyzer"
    MAX_TOKENS = EVAL_MAX_TOKENS
    # Anthropic SDK の標準は max_retries=2。529 (Overloaded) / 429 (RateLimit) /
    # 5xx を SDK レベルで自動再試行（exponential backoff）する。
    MAX_RETRIES = 3
    # CRF（xx/yy/zz/aa）を出力するエージェントのみ True に上書きする。
    # _call_json の system_blocks に CRF_WRITING_RULES_TEXT を追加で注入。
    INJECT_CRF_RULES: bool = False
    # CRF を出力するエージェントは下位（#38）チェッカーを強制スキップする。
    # CRF の zz/aa が「問いかけ」等の質問語を含むと LowerEggChecker が論点と
    # 誤認して is_proper_question_form=False で不合格にする偽陽性を防ぐ。
    # 通常は INJECT_CRF_RULES と対で True にする。
    SKIP_LOWER_CHECK: bool = False
    # 意味チェッカーを完全にバイパスする。WorkPlan のような構造的出力で
    # 複雑化チェックの false positive が頻発しコスト・遅延が膨らむ場合に
    # 1 クラスだけ True にして相殺する。MEANING_CHECK_ENABLED が False と
    # 同等の挙動になる（generate_fn を 1 回だけ呼んで通常 return）。
    SKIP_MEANING_CHECK: bool = False
    # 拡張思考の予算 (tokens)。0 = off（既定）。推論クリティカルな agent のみ
    # THINKING_BUDGET_DEFAULT 等に上書きして本物の思考を使わせる。
    # API 制約で実効には 1024 以上が必要。THINKING_ENABLED=False なら無視。
    THINKING_BUDGET: int = 0
    # structured outputs: {"name":..., "description":..., "input_schema": {...}} を
    # 設定すると _call_json がツール経路で schema 検証済み dict を返す
    # (脆い JSON テキストパース・区切り依存を排する)。None なら従来のテキスト+JSON パース。
    # thinking 有効時は tool_choice=auto (強制は thinking と 400 排他、probe 確認済)、
    # 無効時は tool_choice=tool でハード強制。auto で未使用ならテキストにフォールバック。
    OUTPUT_TOOL: dict | None = None

    def __init__(self, api_key: str) -> None:
        self.client = Anthropic(api_key=api_key, max_retries=self.MAX_RETRIES)
        # トークン計測用: _produce_with_checks が各 attempt の冒頭で更新する
        self._current_attempt = 1

    def _thinking_and_tokens(self, base_max_tokens: int) -> dict:
        """create に渡す max_tokens（+ thinking 有効 agent なら thinking）を返す。

        思考パラメータはモデル依存（モジュール冒頭コメント参照）:
          - opus-4-8 以降: adaptive + output_config.effort。max_tokens 据え置き。
          - 旧モデル: enabled + budget_tokens。budget を max_tokens に積み増す。
        THINKING_BUDGET=0 の agent / THINKING_DISABLED 時は思考なし。
        """
        budget = getattr(self, "THINKING_BUDGET", 0)
        if not (THINKING_ENABLED and budget and budget >= 1024):
            return {"max_tokens": base_max_tokens}
        # opus-4-8 以降は adaptive + effort（enabled/budget_tokens は 400）
        if any(tag in MODEL for tag in _ADAPTIVE_THINKING_MODELS):
            return {
                "max_tokens": base_max_tokens,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": THINKING_EFFORT},
            }
        # 旧モデル: enabled + budget_tokens、budget を max_tokens に積み増す
        return {
            "max_tokens": base_max_tokens + budget,
            "thinking": {"type": "enabled", "budget_tokens": budget},
        }

    def _call_json(self, user_text: str, max_tokens: int | None = None) -> dict:
        """API 呼び出し → JSON パース。失敗時は _parse_error=True の dict。"""
        # 意味チェッカー対応の事前禁止文を SYS の後ろに追加（造語・複雑化を予防）
        system_blocks = [
            {"type": "text", "text": self.SYS},
            {"type": "text", "text": MEANING_CHECK_PROHIBITION_TEXT},
        ]
        # CRF を出力するエージェント（INJECT_CRF_RULES=True）のみ、
        # 主体性・対価方向性などの CRF 書き方規定を追加注入する
        if getattr(self, "INJECT_CRF_RULES", False):
            system_blocks.append(
                {"type": "text", "text": CRF_WRITING_RULES_TEXT},
            )
        # prompt caching: この経路 (ViewpointEnumerator/CRFRewriter/Equivalence/
        # CRFCaseVerifier 等) の system プレフィックス (SYS + 禁止文 + CRF規定) は
        # 呼び出し間で不変。末尾ブロックに cache breakpoint を置き、リトライ・
        # 複数週・複数ケースでの同一 agent 反復呼び出しでヒットさせる。
        # (knowledge を積む HDA/Actor/SubIssue 系は別経路で既に _cached 済み。
        #  プレフィックスが最小キャッシュ長未満なら API が無視するだけで害はない。)
        system_blocks[-1] = {
            **system_blocks[-1], "cache_control": {"type": "ephemeral"},
        }
        tk = self._thinking_and_tokens(max_tokens or self.MAX_TOKENS)
        # structured outputs: OUTPUT_TOOL があればツール経路で schema 検証済み dict を得る
        extra: dict = {}
        output_tool = getattr(self, "OUTPUT_TOOL", None)
        if output_tool:
            extra["tools"] = [output_tool]
            # 強制 tool_choice は thinking と排他 (400)。thinking 有効なら auto
            # (モデルが自発的にツールを呼ぶ、probe 確認済)、無効なら強制。
            extra["tool_choice"] = (
                {"type": "auto"} if "thinking" in tk
                else {"type": "tool", "name": output_tool["name"]}
            )
        try:
            msg = _create_with_usage(
                self.client,
                agent_label=self.LABEL,
                item_label="_call_json",
                attempt=getattr(self, "_current_attempt", 1),
                model=MODEL,
                system=system_blocks,
                messages=[{"role": "user", "content": user_text}],
                **tk, **extra,
            )
        except APIError as e:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL} APIエラー: {e}",
            }
        except Exception as e:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL} で予期せぬエラー: {e}",
            }
        # structured outputs: tool_use ブロックの input が schema 検証済みの dict。
        # auto でモデルがツールを呼ばずテキストで返した場合は従来パースにフォールバック。
        if output_tool:
            for b in (getattr(msg, "content", None) or []):
                if getattr(b, "type", None) == "tool_use" and isinstance(b.input, dict):
                    return b.input
        raw = _extract_response_text(msg).strip()
        return _parse_json_dict(raw, source_label=self.LABEL)

    def _call_two_stage_with_tool(
        self, user_text: str, max_tokens: int | None = None,
    ) -> dict:
        """二段コール: 推論と構造化を別 API call に分離する。

        Anthropic API の制約「thinking 有効時に forced tool_choice は 400」を
        回避し、tool 呼び出しの非決定性を消す。reasoning は Stage 1 に残し、
        Stage 2 は schema 当てはめだけを行う。

          Stage 1: thinking on、tools なし → 結論本文をテキストで取得
          Stage 2: thinking off + tool_choice=forced → Stage 1 本文を schema へ

        OUTPUT_TOOL 未設定なら既存 _call_json にフォールバック (旧挙動互換)。
        prod の ViewpointEnumerator / CRFCaseVerifier で確率的 _parse_error が
        頻発した症状を消すための装置。
        """
        output_tool = getattr(self, "OUTPUT_TOOL", None)
        if not output_tool:
            return self._call_json(user_text, max_tokens=max_tokens)

        # 共通 system_blocks (caching breakpoint も同じ)
        system_blocks = [
            {"type": "text", "text": self.SYS},
            {"type": "text", "text": MEANING_CHECK_PROHIBITION_TEXT},
        ]
        if getattr(self, "INJECT_CRF_RULES", False):
            system_blocks.append(
                {"type": "text", "text": CRF_WRITING_RULES_TEXT},
            )
        system_blocks[-1] = {
            **system_blocks[-1], "cache_control": {"type": "ephemeral"},
        }

        # Stage 1: thinking on、tools なし、テキスト出力
        stage1_tk = self._thinking_and_tokens(max_tokens or self.MAX_TOKENS)
        try:
            stage1_msg = _create_with_usage(
                self.client,
                agent_label=self.LABEL,
                item_label="_call_two_stage_s1",
                attempt=getattr(self, "_current_attempt", 1),
                model=MODEL,
                system=system_blocks,
                messages=[{"role": "user", "content": user_text}],
                **stage1_tk,
            )
        except APIError as e:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL} stage1 APIエラー: {e}",
            }
        except Exception as e:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL} stage1 で予期せぬエラー: {e}",
            }
        stage1_text = _extract_response_text(stage1_msg).strip()
        if not stage1_text:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL} stage1: 結論本文が空 (text ブロック未生成)",
            }

        # Stage 2: thinking off + forced tool、Stage 1 結論を schema 化
        stage2_user = (
            "以下は同じ題に対して前段で考えた結論本文です。"
            f"これを {output_tool['name']} tool の input schema に当てはめて、"
            "tool を呼んで返してください。\n"
            "内容は変えない。schema に合わない部分だけ schema に合わせる。"
            "追加で考え直さない (前段の結論を尊重する)。\n\n"
            "# 結論本文 (前段)\n"
            f"{stage1_text}"
        )
        stage2_kw: dict = {"max_tokens": max_tokens or self.MAX_TOKENS}
        try:
            stage2_msg = _create_with_usage(
                self.client,
                agent_label=self.LABEL,
                item_label="_call_two_stage_s2",
                attempt=getattr(self, "_current_attempt", 1),
                model=MODEL,
                system=system_blocks,
                messages=[{"role": "user", "content": stage2_user}],
                tools=[output_tool],
                tool_choice={"type": "tool", "name": output_tool["name"]},
                **stage2_kw,
            )
        except APIError as e:
            return {
                "_parse_error": True, "raw": stage1_text,
                "reason": f"{self.LABEL} stage2 APIエラー: {e}",
            }
        except Exception as e:
            return {
                "_parse_error": True, "raw": stage1_text,
                "reason": f"{self.LABEL} stage2 で予期せぬエラー: {e}",
            }
        # Stage 2 の tool_use 入力をそのまま返す (forced なので必ず tool が呼ばれる)
        for b in (getattr(stage2_msg, "content", None) or []):
            if getattr(b, "type", None) == "tool_use" and isinstance(b.input, dict):
                return b.input
        # 万一テキストで返ってきた場合は fallback parse
        raw = _extract_response_text(stage2_msg).strip()
        return _parse_json_dict(raw, source_label=f"{self.LABEL}_stage2")

    # ─── 意味チェッカー（卵 #37 + #38）統合 ───
    def _produce_with_checks(
        self,
        generate_fn,
        *,
        context: dict | None = None,
        item_label: str = "",
        skip_lower: bool | None = None,
    ) -> dict:
        """generate_fn(feedback) を最大 MEANING_CHECK_MAX_RETRIES + 1 回呼んで、
        加工後の出力を意味チェッカーに通す。

        generate_fn の契約:
          - 引数 feedback (str): 不合格時の前回理由。空文字なら通常生成
          - 戻り値 (dict): 加工後の最終出力 dict
            - 成功時: 通常の出力（_parse_error は含まない）
            - パース失敗時: エージェント固有のデフォルト値 + _parse_error=True

        戻り値の方針:
          - 合格: そのまま return
          - 連続 _parse_error: 最後の _parse_error dict を return
                              （既存配線で「失敗」扱いになる）
          - 連続意味チェッカー不合格: 最後の出力に
            {_parse_error: True, _check_failed: True} を足して return
            （既存の _parse_error チェックにピギーバック）

        MEANING_CHECK_ENABLED=False / meaning_checker import 失敗時はチェック
        を完全にスキップし、generate_fn を 1 回だけ呼んでその結果を return。
        """
        # チェッカー無効 / import 失敗 → パススルー
        if not MEANING_CHECK_ENABLED or _meaning_check_run_checkers is None:
            return generate_fn("")

        # SKIP_MEANING_CHECK=True のエージェントはチェッカー完全バイパス（コスト削減）
        if getattr(self, "SKIP_MEANING_CHECK", False):
            return generate_fn("")

        # skip_lower の解決: 明示指定 > クラス属性 SKIP_LOWER_CHECK
        # > グローバル MEANING_CHECK_SKIP_LOWER_ALL（CLI --no-lower-check）
        if skip_lower is None:
            skip_lower = (
                bool(getattr(self, "SKIP_LOWER_CHECK", False))
                or MEANING_CHECK_SKIP_LOWER_ALL
            )

        # 論理生成 1 回の wall_duration を logical_gen レコードとして記録
        with _maybe_measure_gen(self.LABEL, item_label) as _gen_ctx:
            return self._produce_with_checks_body(
                generate_fn, context, item_label, skip_lower, _gen_ctx,
            )

    def _produce_with_checks_body(
        self,
        generate_fn,
        context,
        item_label,
        skip_lower,
        _gen_ctx,
    ) -> dict:
        """_produce_with_checks の本体ループ。logical_gen 計測用に分離。"""
        feedback = ""
        last_output: dict | None = None
        attempts_used = 0
        for attempt in range(MEANING_CHECK_MAX_RETRIES + 1):
            # トークン計測ラッパが拾う attempt 番号（1-indexed）
            self._current_attempt = attempt + 1
            attempts_used = attempt + 1
            output = generate_fn(feedback)
            last_output = output if isinstance(output, dict) else None
            ts = datetime.now().isoformat(timespec="seconds")
            # _parse_error は再生成対象（既存挙動）
            if isinstance(output, dict) and output.get("_parse_error"):
                _log_check_result({
                    "ts": ts,
                    "agent": self.LABEL,
                    "item_label": item_label,
                    "attempt": attempt + 1,
                    "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                    "result": "parse_error",
                    "reason": str(output.get("reason", "")),
                    "will_retry": attempt < MEANING_CHECK_MAX_RETRIES,
                    "mode": "json",
                })
                if attempt < MEANING_CHECK_MAX_RETRIES:
                    feedback = (
                        f"前回応答が JSON パース失敗: "
                        f"{output.get('reason', '')}"
                    )
                    continue
                _gen_ctx.set_outcome(
                    passed=False, attempts=attempts_used, stage="parse_error",
                )
                return output
            # 意味チェッカー実行（SKIP_LOWER_CHECK=True なら lower はスキップ）
            try:
                result = _meaning_check_run_checkers(
                    output, context=context, skip_lower=skip_lower,
                )
            except Exception as e:  # noqa: BLE001 — fail-safe
                _log_check_result({
                    "ts": ts,
                    "agent": self.LABEL,
                    "item_label": item_label,
                    "attempt": attempt + 1,
                    "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                    "result": "checker_exception",
                    "reason": str(e),
                    "mode": "json",
                })
                print(f"  [意味チェッカー] {self.LABEL}/{item_label} "
                      f"checker 例外でパススルー: {e}", file=sys.stderr)
                _gen_ctx.set_outcome(
                    passed=False, attempts=attempts_used,
                    stage="checker_exception",
                )
                return output
            passed = bool(result.get("passed", True))
            _log_check_result({
                "ts": ts,
                "agent": self.LABEL,
                "item_label": item_label,
                "attempt": attempt + 1,
                "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
                "result": "passed" if passed else "failed",
                "stage": result.get("stage", ""),
                "reason": str(result.get("reason", "")),
                "upper": result.get("upper") or (
                    result.get("detail") if result.get("stage") == "upper" else None
                ),
                "lower": result.get("lower") or (
                    result.get("detail") if result.get("stage") == "lower" else None
                ),
                "context_keys": sorted((context or {}).keys()),
                "mode": "json",
            })
            if passed:
                _gen_ctx.set_outcome(
                    passed=True, attempts=attempts_used,
                    stage=str(result.get("stage", "") or "passed"),
                )
                return output
            feedback = str(result.get("reason", ""))
            stage = result.get("stage", "?")
            print(f"  [意味チェッカー] {self.LABEL}/{item_label} 不合格 "
                  f"({stage}) attempt={attempt+1}/"
                  f"{MEANING_CHECK_MAX_RETRIES+1}: "
                  f"{feedback[:120]}", file=sys.stderr)
        # 連続不合格 → 「伝達しない」を _parse_error にピギーバック
        _log_check_result({
            "ts": datetime.now().isoformat(timespec="seconds"),
            "agent": self.LABEL,
            "item_label": item_label,
            "attempt": MEANING_CHECK_MAX_RETRIES + 1,
            "max_attempts": MEANING_CHECK_MAX_RETRIES + 1,
            "result": "final_dropped",
            "reason": f"意味チェッカー連続不合格: {feedback}",
            "mode": "json",
        })
        print(f"  [意味チェッカー] {self.LABEL}/{item_label} "
              f"連続不合格 → 伝達しない", file=sys.stderr)
        merged: dict = dict(last_output or {})
        merged.update({
            "_parse_error": True,
            "_check_failed": True,
            "reason": f"意味チェッカー連続不合格: {feedback}",
        })
        _gen_ctx.set_outcome(
            passed=False, attempts=attempts_used, stage="final_dropped",
        )
        return merged

    @staticmethod
    def _build_feedback_suffix(feedback: str) -> str:
        """user_text 末尾に追加する不合格フィードバック文。feedback が空なら空文字。"""
        if not feedback:
            return ""
        return (
            f"\n\n[前回の生成が意味チェッカーで不合格になりました]\n"
            f"{feedback}\n"
            "上記の指摘を踏まえて、意味（ネガ→ポジ変換）が成立するよう"
            "書き直してください。"
        )

    @staticmethod
    def _build_occurred_cases(
        target_case: dict | None = None,
        failure_reason: str = "",
        prior_focus: dict | None = None,
    ) -> list[dict]:
        """run_checkers の context に渡す occurred_cases リストを構築。

        意味チェッカー #37 の複雑化チェック（ネガが具体的ケースに遡れるか）
        で参照される。取れる範囲で詰める。空リストでもチェッカーは動く。
        """
        cases: list[dict] = []
        if isinstance(target_case, dict) and target_case:
            cases.append({
                "source": "target_case",
                "case_name": str(target_case.get("case_name", "")).strip(),
                "reason": str(target_case.get("reason", "")).strip(),
                "missing": str(target_case.get("missing", "")).strip(),
            })
        if failure_reason and isinstance(failure_reason, str):
            fr = failure_reason.strip()
            if fr:
                cases.append({
                    "source": "failure_reason",
                    "description": fr,
                })
        if isinstance(prior_focus, dict) and prior_focus:
            cases.append({
                "source": "prior_focus",
                "case_name": str(prior_focus.get("case_name", "")).strip(),
                "reason": str(prior_focus.get("reason", "")).strip(),
            })
        return cases


def _format_crf(crf: dict) -> str:
    """CRF の表示用整形。LLM 入力にも UI 表示にも使える。"""
    return (
        f"- XX（自分）: {crf.get('xx', '(未取得)')}\n"
        f"- YY（相手）: {crf.get('yy', '(未取得)')}\n"
        f"- ZZ（差し出すもの）: {crf.get('zz', '(未取得)')}\n"
        f"- AA（得たいもの）: {crf.get('aa', '(未取得)')}"
    )


# ────────────────────────────────────────
# Stage 1: 初期 CRF 構築
# ────────────────────────────────────────

class ContextConstrainer:
    """題材入力直後にユーザーへ 3 問聞き、初期 CRF の素材を集める（Phase 4.1 維持）。"""

    def ask(self) -> dict:
        print("\n題材を受け取りました。議論に入る前に、以下3点を教えてください。")

        print("\n[Q1] この問いで「自分」と「相手」は誰ですか？")
        print("  例: 「私と経営層」「私とクライアント」「現在の自分と3年後の自分」")
        print("  ※ 相手が複数いる場合は、最も中心的な1人を選んでください。")
        subject_and_counterpart = input("> ").strip()

        print("\n[Q2] あなたが「相手」に差し出せるもの／提供できるものは何ですか？")
        print("  例: 「業界知識」「時間」「実行責任」「意思決定権限」")
        what_to_offer = input("> ").strip()

        print("\n[Q3] あなたが「相手」から得たいものは何ですか？")
        print("  例: 「承認」「機会」「明確な答え」「自分の納得」")
        what_to_gain = input("> ").strip()

        return {
            "subject_and_counterpart": _normalize_constraint(subject_and_counterpart),
            "what_to_offer": _normalize_constraint(what_to_offer),
            "what_to_gain": _normalize_constraint(what_to_gain),
        }


def smoke_generate_initial_crf(
    client: Anthropic, topic: str,
) -> tuple[dict, dict]:
    """smoke モード専用: 題材から CRF 4 要素を 1 コールで生成する。

    smoke モードは「何度も回すため対話を挟めない」設計のため、人間との
    ContextConstrainer 3 問 + CRFRefiner 違和感対話の代わりに、題材だけから
    LLM に CRF 4 要素 {xx, yy, zz, aa} を直接生成させる。

    モデルは現在の MODEL モジュール定数を使う。smoke モードが test プロファイル
    （Haiku）を自動適用する前提だが、明示 --model-profile があればそれを使う。

    失敗時のフォールバック: 汎用デフォルト CRF を返す（smoke は動作確認用なので
    エラー停止せず継続）。

    戻り値: (constraints, initial_crf)
      constraints: ContextConstrainer.ask() と同じスキーマ
      initial_crf: build_initial_crf() と同じスキーマ {xx, yy, zz, aa}
    """
    sys_prompt = (
        "あなたは議論の題材から関係構造（CRF）を抽出する分析器です。\n\n"
        "題材を読み、議論を構造化するための以下 4 要素を JSON で返してください：\n"
        "- XX（自分）: 議論の主体・価値を差し出す側の人物／組織／役割\n"
        "- YY（相手）: 価値を受け取り対価を返す側の人物／組織／役割\n"
        "- ZZ（差し出すもの）: XX が YY に差し出す具体的な価値\n"
        "- AA（得たいもの）: XX が YY から得たい対価\n\n"
        "題材が個人の悩み調なら XX は『私』、YY は文脈上の中心的な対話相手。\n"
        "題材が組織課題なら XX/YY は組織内の役割（『私と上司』『現場と管理層』等）。\n\n"
        "題材が曖昧で確定できない場合も推測で埋め、推測した要素は末尾に「(推測)」を付ける。\n"
        "場・枠・仕組み・会議体は YY にしない（人・組織・役割であること）。\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き・コードブロック禁止。\n"
        '応答の最初の文字は `{`、最後の文字は `}`。\n'
        '{"xx": "自分側", "yy": "相手側", "zz": "差し出すもの", "aa": "得たいもの"}'
    )

    fallback_crf = {
        "xx": "私 (推測)",
        "yy": "相手 (推測)",
        "zz": "知見・時間 (推測)",
        "aa": "明確な答え (推測)",
    }

    try:
        msg = _create_with_usage(
            client,
            agent_label="smoke_initial_crf",
            item_label="generate_crf",
            attempt=1,
            model=MODEL, max_tokens=512,
            system=[
                {"type": "text", "text": sys_prompt},
                {"type": "text", "text": CRF_WRITING_RULES_TEXT},
            ],
            messages=[{
                "role": "user",
                "content": f"# 題材\n{topic}",
            }],
        )
        raw = _extract_response_text(msg).strip()
    except (APIError, Exception):
        raw = ""

    crf = dict(fallback_crf)
    if raw:
        parsed = _parse_json_dict(raw, source_label="SmokeInitialCRF")
        if not parsed.get("_parse_error"):
            for k in ("xx", "yy", "zz", "aa"):
                v = str(parsed.get(k, "")).strip()
                if v:
                    crf[k] = v

    constraints = {
        "subject_and_counterpart": f"{crf['xx']} と {crf['yy']}",
        "what_to_offer": crf["zz"],
        "what_to_gain": crf["aa"],
    }
    return constraints, crf


def build_initial_crf(client: Anthropic, constraints: dict) -> dict:
    """ContextConstrainer の 3 問から初期 CRF を組み立てる（Phase 4.1 維持）。"""
    subject_counterpart = (constraints.get("subject_and_counterpart") or "").strip()
    zz = (constraints.get("what_to_offer") or "").strip() or "(未取得)"
    aa = (constraints.get("what_to_gain") or "").strip() or "(未取得)"

    sys_prompt = (
        "あなたは関係構造の抽出器です。"
        "渡される短い文から『自分（主体・XX）』と『相手（YY）』を分離してください。"
        "ユーザー視点で書かれているので、『私』『自分』『現在の自分』などが XX、"
        "それと対をなすものが YY です。\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き・解説禁止。\n"
        '{"xx": "自分側の表現", "yy": "相手側の表現"}'
    )

    try:
        msg = _create_with_usage(
            client,
            agent_label="build_initial_crf",
            item_label="extract_xx_yy",
            attempt=1,
            model=MODEL, max_tokens=256,
            system=[
                {"type": "text", "text": sys_prompt},
                {"type": "text", "text": CRF_WRITING_RULES_TEXT},
            ],
            messages=[{
                "role": "user",
                "content": f"# 文\n{subject_counterpart or '(未指定)'}",
            }],
        )
        raw = _extract_response_text(msg).strip()
    except (APIError, Exception):
        raw = ""

    xx, yy = "", ""
    if raw:
        parsed = _parse_json_dict(raw, source_label="InitialCRFExtractor")
        if not parsed.get("_parse_error"):
            xx = str(parsed.get("xx", "")).strip()
            yy = str(parsed.get("yy", "")).strip()

    if not xx:
        xx = subject_counterpart or "(未取得)"
    if not yy:
        yy = "(未取得)"

    return {"xx": xx, "yy": yy, "zz": zz, "aa": aa}


class CRFRefiner(_AnalyzerAgent):
    """初期 CRF をユーザーの違和感に基づいて修正する（Phase 5 新設）。"""

    LABEL = "CRFRefiner"
    MAX_TOKENS = 1024
    INJECT_CRF_RULES = True  # xx/yy/zz/aa を出力するため
    SKIP_LOWER_CHECK = True  # CRF は論点でないので #38 はスキップ

    SYS = (
        "あなたは初期 CRF を、ユーザーの違和感に基づいて修正する分析者です。\n"
        "CRF は『XX が YY に ZZ を提供し、対価として AA を受け取る』形式の関係記述。\n\n"
        "渡される『現在の CRF』『ユーザーの違和感の指摘』を踏まえて、\n"
        "CRF の4要素のうち、指摘に該当する部分を修正してください。\n\n"
        "厳守事項:\n"
        "1. 指摘されていない要素はそのまま維持\n"
        "2. 中学生にも分かる言葉で書く\n"
        "3. 議論内造語を使わない\n\n"
        "出力は以下のスキーマに従う JSON オブジェクトのみ。"
        "前置き・後置き・```json コードブロック、いずれも禁止。"
        "応答の最初の文字は `{`、最後の文字は `}`。\n"
        "{\n"
        '  "xx": "プレイヤー1",\n'
        '  "yy": "プレイヤー2",\n'
        '  "zz": "提供物",\n'
        '  "aa": "対価",\n'
        '  "change_summary": "何を修正したかの簡潔な説明（1行）"\n'
        "}"
    )

    def refine(self, current_crf: dict, user_feedback: str) -> dict:
        base_text = (
            "# 現在の CRF\n"
            f"{_format_crf(current_crf)}\n\n"
            "# ユーザーの違和感の指摘\n"
            f"{user_feedback}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return parsed
            return {
                "xx": str(parsed.get("xx", current_crf.get("xx", ""))).strip()
                    or current_crf.get("xx", ""),
                "yy": str(parsed.get("yy", current_crf.get("yy", ""))).strip()
                    or current_crf.get("yy", ""),
                "zz": str(parsed.get("zz", current_crf.get("zz", ""))).strip()
                    or current_crf.get("zz", ""),
                "aa": str(parsed.get("aa", current_crf.get("aa", ""))).strip()
                    or current_crf.get("aa", ""),
                "change_summary": str(parsed.get("change_summary", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input_crf": current_crf,
                     "user_feedback": user_feedback},
            item_label="refine",
        )


# ────────────────────────────────────────
# Stage 2: 寺西エージェント Path A / Path B
# ────────────────────────────────────────

class SynthesizerAgent(_AnalyzerAgent):
    """寺西エージェント Path A：1つの大きなエージェント。

    HDAResponder の応答のノイズを拾い、発散・整理・別視点検証・比喩拡張を行う。
    """

    LABEL = "SynthesizerAgent"

    SYS = (
        "あなたは議論の補助者です。HDAResponder という別のエージェントが\n"
        "ある問いに対して応答しました。その応答を受けて、以下を行ってください：\n\n"
        "1. ノイズを拾う：応答の中で目立たないが面白い部分・引っかかる部分\n"
        "2. 発散させる：\n"
        "   - 応答が抽象に閉じていれば具体化を促す\n"
        "   - 応答が具体に閉じていれば抽象化を促す\n"
        "3. 整える：散らばった要素を構造化する\n"
        "4. 別視点で検証する：HDAResponder の出した軸を、別の視点で見直す\n"
        "5. 比喩の活用：比喩があれば、その比喩から以下を引き出す：\n"
        "   - こういう具体例もある（具体化）\n"
        "   - こういう結論になる（まとめ）\n"
        "   - 上位概念はこれ（抽象化）\n\n"
        "厳守事項:\n"
        "1. HDAResponder の応答に同調しすぎない。違う角度から見る。\n"
        "2. 議論内造語を使わない。\n"
        "3. 実在の事例を優先（ハルシネーション禁止）。\n\n"
        "出力は以下のスキーマに従う JSON オブジェクトのみ。"
        "前置き・後置き・```json コードブロック、いずれも禁止。"
        "応答の最初の文字は `{`、最後の文字は `}`。\n"
        "{\n"
        '  "noise_picked": "拾ったノイズ・面白い部分",\n'
        '  "divergence": "発散させた内容（抽象/具体の行き来）",\n'
        '  "structuring": "整えた構造",\n'
        '  "verification": "別視点での検証",\n'
        '  "metaphor_extension": "比喩からの拡張（あれば、なければ空文字）"\n'
        "}"
    )

    def synthesize(
        self, question: str, hda_response: str, current_crf: dict,
    ) -> dict:
        base_text = (
            "# 現在の問い\n"
            f"{question}\n\n"
            "# 現在の CRF\n"
            f"{_format_crf(current_crf)}\n\n"
            "# HDAResponder の応答\n"
            f"{hda_response}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {
                    "noise_picked": "", "divergence": "", "structuring": "",
                    "verification": "", "metaphor_extension": "",
                    "_parse_error": True, "reason": parsed.get("reason", ""),
                }
            return {
                "noise_picked": str(parsed.get("noise_picked", "")).strip(),
                "divergence": str(parsed.get("divergence", "")).strip(),
                "structuring": str(parsed.get("structuring", "")).strip(),
                "verification": str(parsed.get("verification", "")).strip(),
                "metaphor_extension": str(parsed.get("metaphor_extension", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": hda_response, "preceding_flow": question},
            item_label="synthesize",
        )


class ConcretizerAgent(_AnalyzerAgent):
    """Path B-1: 比喩の具体化を担当。実在事例3つを生成。"""

    LABEL = "ConcretizerAgent"
    MAX_TOKENS = 1024

    SYS = (
        "渡される応答（特に比喩部分）から、具体的な事例を引き出してください。\n"
        "『その比喩なら、こういう具体例もある』を3つ生成。\n\n"
        "厳守事項:\n"
        "1. 実在の事例のみ（ハルシネーション禁止）\n"
        "2. 似たような事例に偏らない（ジャンルを散らす）\n"
        "3. 中学生にも分かる言葉で書く\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "concrete_examples": [\n'
        '    "具体例1（事例名 + 1行説明）",\n'
        '    "具体例2",\n'
        '    "具体例3"\n'
        '  ]\n'
        "}"
    )

    def concretize(self, hda_response: str) -> dict:
        base_text = (
            "# HDAResponder の応答\n"
            f"{hda_response}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {"concrete_examples": [], "_parse_error": True,
                        "reason": parsed.get("reason", "")}
            examples = parsed.get("concrete_examples") or []
            if not isinstance(examples, list):
                examples = []
            return {
                "concrete_examples": [str(e).strip() for e in examples if str(e).strip()],
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL, "input": hda_response},
            item_label="concretize",
        )


class AbstractorAgent(_AnalyzerAgent):
    """Path B-2: 比喩の上位概念化を担当。"""

    LABEL = "AbstractorAgent"
    MAX_TOKENS = 1024

    SYS = (
        "渡される応答（特に比喩部分）から、上位概念を抽出してください。\n"
        "『その比喩なら、上位概念はこれ』を3つ生成。\n\n"
        "厳守事項:\n"
        "1. 上位概念は、複数の具体例を貫く抽象的な性質\n"
        "2. 中学生にも分かる言葉で書く\n"
        "3. 議論内造語を使わない\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "upper_concepts": [\n'
        '    "上位概念1（1行）",\n'
        '    "上位概念2",\n'
        '    "上位概念3"\n'
        '  ]\n'
        "}"
    )

    def abstract(self, hda_response: str) -> dict:
        base_text = (
            "# HDAResponder の応答\n"
            f"{hda_response}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {"upper_concepts": [], "_parse_error": True,
                        "reason": parsed.get("reason", "")}
            concepts = parsed.get("upper_concepts") or []
            if not isinstance(concepts, list):
                concepts = []
            return {
                "upper_concepts": [str(c).strip() for c in concepts if str(c).strip()],
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL, "input": hda_response},
            item_label="abstract",
        )


class VerifierAgent(_AnalyzerAgent):
    """Path B-3: HDA とは違う視点で軸を検証。"""

    LABEL = "VerifierAgent"
    MAX_TOKENS = 1024

    SYS = (
        "渡される応答の軸（評価軸・判断基準）を、別の視点で検証してください。\n"
        "HDAResponder が立てた軸が、別の主観から見るとどう見えるかを書く。\n\n"
        "厳守事項:\n"
        "1. HDAResponder の軸に同調しない\n"
        "2. 別の主観（例：受け取り側、外部観察者、第三者）を立てる\n"
        "3. 中学生にも分かる言葉で書く\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "alternative_axes": [\n'
        '    "別の軸1（誰の視点からの何の軸か）",\n'
        '    "別の軸2"\n'
        '  ],\n'
        '  "verification_notes": "検証メモ（2-3行）"\n'
        "}"
    )

    def verify(self, hda_response: str, current_crf: dict) -> dict:
        base_text = (
            "# 現在の CRF\n"
            f"{_format_crf(current_crf)}\n\n"
            "# HDAResponder の応答\n"
            f"{hda_response}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {"alternative_axes": [], "verification_notes": "",
                        "_parse_error": True, "reason": parsed.get("reason", "")}
            axes = parsed.get("alternative_axes") or []
            if not isinstance(axes, list):
                axes = []
            return {
                "alternative_axes": [str(a).strip() for a in axes if str(a).strip()],
                "verification_notes": str(parsed.get("verification_notes", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": hda_response, "preceding_flow": _format_crf(current_crf)},
            item_label="verify",
        )


class SummarizerSubAgent(_AnalyzerAgent):
    """Path B-4: HDA 応答のまとめ・整理を担当。"""

    LABEL = "SummarizerSubAgent"
    MAX_TOKENS = 1024

    SYS = (
        "渡される応答を、簡潔にまとめ・整理してください。\n"
        "散らばった要素を構造化する。\n\n"
        "厳守事項:\n"
        "1. 議論内造語を使わない\n"
        "2. 中学生にも分かる言葉で書く\n"
        "3. 要素の関係性を明示する\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "summary": "まとめ（2-3行）",\n'
        '  "structure": "構造化された内容（要素の関係性を含む）"\n'
        "}"
    )

    def summarize(self, hda_response: str) -> dict:
        base_text = (
            "# HDAResponder の応答\n"
            f"{hda_response}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {"summary": "", "structure": "",
                        "_parse_error": True, "reason": parsed.get("reason", "")}
            return {
                "summary": str(parsed.get("summary", "")).strip(),
                "structure": str(parsed.get("structure", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL, "input": hda_response},
            item_label="summarize",
        )


# ────────────────────────────────────────
# Stage 2: 視点洗い出し → CRF 書き直し → 等価性評価
# ────────────────────────────────────────

class ViewpointEnumerator(_AnalyzerAgent):
    """HDA + Path A + Path B の全応答から **原理 (principle)** を抽出する。

    指示文 (lens を軸から原理へ): 軸 1/2/3 と common_traits を廃し、principle
    一本に統合。principle は議論を貫く真理を一文で記述する形で書く (命令・行動
    形は禁止)。後段の CRFRewriter は principle から行動を導出し zz に埋め込む。
    """

    LABEL = "ViewpointEnumerator"
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # 拡張思考: principle 抽出は推論クリティカル
    # 履歴:
    #   "0.1-axes-n"  E-2: 3 軸固定 → N 軸 (axes リスト)。版管理導入前の遡及記録。
    #   "0.2-principle"  lens=軸→原理: 出力スキーマを {players, principle} に。
    #                   軸定義を削除、principle=真理 (記述) の定義を SYS に。
    #                   命令・行動形 (する/しろ/すべき) は Python バックストップで弾く。
    #   "0.3-egg-binding"  生成時バインド (egg-binding v0.10): 出力スキーマに egg =
    #                   {status, id, candidate_egg} 追加 (外部制約化)。卵カタログを
    #                   SYS に注入し、principle と同じステップ内で #1–#38 への bind を
    #                   判定。保守倒し (弱い一致は bound にしない、迷ったら none/
    #                   candidate)。バックストップ (_validate_egg) で形式違反を弾く。
    #   "0.3.1-egg-binding-scoped"  カタログスコープ明示: SYS 表記の "#1–#38" は
    #                   実際は "#5–#38" (transformation egg、本来X→実はY 形)。#1–#4 は
    #                   foundation (tool internal principles) で本来X→実はY 形でない =
    #                   binding 対象外 と SYS に明記。0.3 で生成された sample は
    #                   buggy 表記下のものなので mix-check では使わない (取り直す)。
    #   "0.4-question-identity"  spot-check で「方向が逆」だった (誤 bind > 取りこぼし) を
    #                   受けた 2 本立て修正:
    #                   (1) **独立基準**: 卵定義「操作が同じでも変換される問いが違えば
    #                       別の卵」を bind 判定手順に明記。bound にするには『principle が
    #                       変換する問い』と『卵が変換する問い』が同じことを確かめる。
    #                       操作・モチーフ・レンズ類似だけでは bound にしない (#27/#32 型
    #                       motif-based 偽 bind の停止)。
    #                   (2) **第4出口 foundation_echo**: foundation #1–#4 の instance
    #                       (affirm 等) を candidate でなく別フラグで記録。Phase7 が
    #                       systematic に affirm を量産するため、放置すると候補昇格機構
    #                       が foundation #3 の domain 別再スキンを #39+ として二重鋳造。
    #                       _FOUNDATION_EGGS_TEXT を SYS に注入。
    #                   注: 保守倒し強度は触らない (candidate 優勢は過剰保守でなく、
    #                   Phase7 affirm 量産 + レンズ重複の正しい candidate 化が正体)。
    #   "0.4.1-affirm-sensitive"  v0.4 spot-check で foundation_echo=0 が「stochasticity」
    #                   でなく **分類器の取りこぼし** と判明 (arbiter 裁定):
    #                   - ExampleA p7_1「リスクを肩代わりするほど相手が真剣に売る理由は
    #                     消える」は skin-in-the-game (#3 affirm instance) なのに
    #                     candidate に倒れた = 第4出口 未達。SYS に affirm 典型例を
    #                     明示 (skin-in-the-game / 障害が支え / 不在が機能 / 失敗が隠す
    #                     load-bearing) し感度を上げる。
    #                   - ExampleB p7_3「進行役が手順を渡しても合意は当事者から」は #28
    #                     の **否定面と一致 (部分一致)** で bound 候補。SYS に「核の
    #                     片面 + 変換問い揃いなら bound に倒してよい」を追記。肯定面
    #                     カバー必須としない。
    #                   arbiter 裁定: ExampleA W1 #30 → candidate に戻す (silence と同じ、
    #                   尾が #30 と問い別)。ExampleB p7_3 → #28 に bind し直す。
    #   "0.5.1-foundation-narrow"  v0.5 spot-check で ExampleA W5 (skin-in-the-game) が
    #                   #3 bound+afe ⇔ #2 foundation_echo で wobble (#37 retry に依存)。
    #                   arbiter 裁定: #2 は道具の affirm スタンス (disposition、ツールへの
    #                   指示) で client 原理が instantiate する question-transformer でない
    #                   = bind/foundation_echo どちらの対象にもしない。affirm の構造的
    #                   instance (負が荷重で除くと機能消失) は #3 bound+afe に落とす。
    #                   _FOUNDATION_ONLY_IDS (#1/#2/#4) → _FOUNDATION_ECHO_ELIGIBLE
    #                   (#1/#4 のみ、#2 除外)。_validate_egg で #2 を foundation_echo に
    #                   選んだら拒否。SYS の a' 経路を #1/#4 限定にし、affirm 構造的
    #                   instance は #3 bound+afe へ落とす指示を明示。catalog yaml の
    #                   #2 entry に対象外注記。mistakes-log seed 8 (#2 vs #3) 追加。
    #                   root: catalog で #2 (スタンス) と #3 (構造主張) を分け切れていない
    #                   曖昧さを削る方向の修正、retry で隠さない。
    #   "0.5-target-domain"  v0.4 の「卵ごとの固定問い」基準を撤回し、catalog 定義に
    #                   立ち返って **問い = 卵 × インプット** として再構築:
    #                   - 固定できるのは operation (本来X→実はY) と **標的ドメイン**
    #                     (operation がどの種類の問いを変換するか・全卵で抽出可能)。
    #                     scene (定義例) は在れば補助、なくても可。
    #                   - bind 判定 = **標的ドメイン同一 AND operation 転倒同種** の連言。
    #                     run のインプットで具体化、これで motif/lens 類似による偽 bind
    #                     を防ぐ (#27 vs IKEA 所有、#32 vs 断り基準 が割れる)。
    #                   - **全 38 卵 scan** (anti-miss)。kind tag (content/method/foundation)
    #                     は informational only ── bind universe gate にしない。spurious
    #                     bind 防止は連言基準が動的に弾く (#35 型の手法寄り出自でも client
    #                     原理として bind 可能、内容/方法 split は前段で却下)。
    #                   - **#3 並走** schema: status="bound" id="#3" + also_foundation_echo=true。
    #                     status は排他維持、echo は別フラグ。foundation #1/#2/#4 は
    #                     bindable=false で従来通り foundation_echo 専用。
    #                   - catalog は egg_catalog.json (egg_metadata.yaml → build_egg_catalog
    #                     で生成) を読み、SYS に注入。mistakes-log (egg_bind_mistakes.md
    #                     seed 6 ペア) も SYS 注入 (混同回避ヒント、育てる log)。
    #                   - candidate = **全 bindable 卵 scan で全不一致** の時のみ (none ミス防止)。
    VERSION = "0.5.4-two-stage"

    # v0.5.4-two-stage: v0.5.3 の SYS instruction でも tool 呼び出しは確率的 (~25%)
    # に留まった。決定論化のため _call_two_stage_with_tool に切替:
    #   Stage 1: thinking on + tools なし → 結論本文
    #   Stage 2: thinking off + tool_choice=forced → schema 化
    # tool 呼び出しが API レベルで強制される (確率挙動を排除)。reasoning は Stage 1 に保持。
    #
    # v0.5.3-tool-call-mandate: v0.5.2 で OUTPUT_TOOL を追加したが、prod thinking on +
    # tool_choice=auto (thinking と forced tool_choice は排他) で model が tool を呼ばず
    # テキスト返答を続けたため _parse_error が再発した。SYS の「出力方法」ブロックで
    # 「emit_viewpoint_enumeration tool を呼べ」を明示し、tool 経由を第一選択化する。
    #
    # v0.5.2-output-tool: structured outputs 経路を追加。Opus 4.8 prod では生テキスト
    # 経路の SYS が巨大化して JSON 抽出が脆くなり (_parse_error: true で w1 落ちが頻発)、
    # tool_use 経由で schema 検証済み dict を直取りに変更。SYS 内容は不変、出力契約だけ
    # tool に逃がす。生テキスト返答時の fallback は _call_json 既存ロジックで吸収。

    # v0.5-target-domain: catalog (38 卵、egg_metadata.yaml 由来) を SYS に注入。
    # 旧 _EGG_CATALOG_BLOCK / _FOUNDATION_BLOCK は撤去 (v0.5 で全 38 を一本 block に統合)。
    # bindable=true の全卵が連言基準で scan される (anti-miss)。

    # structured outputs: enumerate() が読む形 (players/principle/egg) を schema 保証。
    # 生テキスト→JSON パース経路の脆さ (Opus 4.8 prod の長応答で fence 抽出ミス) を排す。
    OUTPUT_TOOL = {
        "name": "emit_viewpoint_enumeration",
        "description": "議論から抽出した players / principle / egg-binding を構造化して返す",
        "input_schema": {
            "type": "object",
            "properties": {
                "players": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "議論に登場する具体的な主体 (人物・組織)",
                },
                "principle": {
                    "type": "string",
                    "description": (
                        "議論を貫く真理を一文で。記述形 (何が起きる/起きない)。"
                        "命令・行動形 (〜する/しろ/すべき) は禁止。"
                    ),
                },
                "egg": {
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["bound", "foundation_echo", "candidate", "none"],
                        },
                        "id": {
                            "type": ["string", "null"],
                            "description": "status=bound/foundation_echo のとき #N 形式、他は null",
                        },
                        "candidate_egg": {
                            "type": ["string", "null"],
                            "description": "status=candidate のとき『本来X、実はY』、他は null",
                        },
                        "also_foundation_echo": {
                            "type": "boolean",
                            "description": "status=bound id=#3 のときのみ true",
                        },
                    },
                    "required": ["status", "id", "candidate_egg", "also_foundation_echo"],
                },
            },
            "required": ["players", "principle", "egg"],
        },
    }

    SYS = (
        "あなたは議論から **原理 (principle)** を抽出し、"
        "それが標準化原理 (卵) のどれの個別具現かを **生成と同時に** 記録する分析者です。\n"
        "渡される複数のエージェントの応答を読んで、以下を返してください：\n\n"
        "1. プレイヤー (具体): 議論に登場する具体的な主体 (人物・組織)\n"
        "2. **原理 (principle)**: 議論を貫く **真理を一文** で。\n"
        "   定義: 個別事象を貫く真理。**何が起きる／起きないという記述** で書く。\n"
        "   例 (記述・OK): 「下から出た指針は、経営方針と突き合わせないと、経営層に届かない」\n"
        "   例 (記述・OK): 「合意は、過程が共有されないと、後で形骸化する」\n"
        "   例 (記述・OK): 「環境観は人ごとに異なる」\n\n"
        "3. **卵バインド (egg)**: 抽出した principle がどの卵の **個別具現 (instance)** か、\n"
        "   生成と同時に記録する。\n\n"
        "   【基本原則 (v0.5-target-domain、catalog 定義より)】\n"
        "   卵の定義: 「standardized device that transforms the nature of a question」。\n"
        "   問いは卵だけでは出ない ── **卵 (operation) × インプット (前提) で初めて問い\n"
        "   (論点) が立つ**。よって bind は「卵ごとの固定問い」との照合ではない (v0.4 で\n"
        "   採用した形は誤りとして撤回済)。卵について固定できるのは:\n"
        "     (a) operation (本来X→実はY)\n"
        "     (b) 標的ドメイン (その operation がどの **種類** の問いを変換するか)\n"
        "   標的ドメインは「問い (literal question)」でなく「問いの **クラス・種類**」。\n"
        "   具体的な問いは依然 (卵 × インプット) の出力。\n\n"
        "   【bind 連言基準 (最重要)】\n"
        "   bound にするには次の **両方** が成立すること:\n"
        "     (1) **標的ドメインが同じ** ── principle が変換する問いが、卵 #N の標的\n"
        "         ドメイン (クラス) に属する\n"
        "     (2) **operation の転倒が同種** ── principle の「本来X→実はY」転倒構造が、\n"
        "         卵 #N の operation 転倒と同じ向き・形\n"
        "   連言なので、片方だけ満たすのは bound でなく candidate に倒す。\n"
        "   - 例 (#27 vs IKEA 所有): 「未完成を相手に埋めさせる」装置 (operation 類似)\n"
        "     を共有しても、#27 標的ドメイン=「面白さはどう測るか」、IKEA 所有=\n"
        "     「相手はなぜ受け入れ・自分のものと感じるか」(受容・所有) でドメイン違い\n"
        "     → bound にしない (candidate)。\n"
        "   - 例 (#32 vs 断り基準): 「減らす」operation を共有しても、#32 標的ドメイン=\n"
        "     「受け渡しで何を渡すか」、断り基準=「どの仕事を引き受け/断るか」(仕事の選別)\n"
        "     でドメイン違い → bound にしない。\n\n"
        "   【scan は全 38 卵 (anti-miss)】\n"
        "   kind tag (content/method/foundation) は **informational only**、bind universe\n"
        "   gate にしない。bindable=true の全卵に対して連言基準を試す。spurious bind 防止\n"
        "   は連言基準が動的に弾くので、kind による静的除外はしない。\n"
        "   (#35「最適化=客観生成装置」は kind=method 寄りだが client 原理として bind 可能。\n"
        "   静的除外すると #35 型を取りこぼす。)\n\n"
        "   【卵カタログ (38 卵、source: egg_metadata.yaml v0.1-target-domain)】\n"
        f"{_EGG_CATALOG_SYS_BLOCK}\n\n"
        "   【紛らわしいペア (混同回避ヒント、egg_bind_mistakes.md seed)】\n"
        f"{_EGG_MISTAKES_LOG}\n\n"
        "   【判定手順 (上から順に試す)】\n"
        "     a. **全 38 卵 (bindable=true) を scan**。各卵 #N について連言基準\n"
        "        (標的ドメイン同一 AND operation 転倒同種) を試す。**最初に両方満たした\n"
        "        卵に bind** → status='bound', id='#N' (例: '#7')。\n"
        "        - #3 が当たる場合: status='bound', id='#3' に加え also_foundation_echo=true\n"
        "          を立てる (#3 は bind + foundation_echo の並走)。\n"
        "     a'. a が当たらず、principle が foundation 卵 #1 または #4 の instance に\n"
        "         見えるなら → status='foundation_echo', id='#1' または '#4'。\n"
        "         **#2 (Affirm default) は道具の disposition (ツールへの指示) で\n"
        "         bind/foundation_echo どちらの対象にもしない**。client 原理が #2 の\n"
        "         instance に見える場合、それは affirm の **構造的 instance** (負が荷重で\n"
        "         除くと機能消失、skin-in-the-game 等) のはず → 必ず a で #3 を試し\n"
        "         **#3 bound + also_foundation_echo=true** に落とす。a' で #2 を選ばない。\n"
        "         (例: 「リスクを肩代わりするほど真剣に売る理由が消える」は #2 でなく\n"
        "          #3 bound+afe。#3 の標的ドメイン「失敗・成功は逆側の何を隠しているか」\n"
        "          と operation「成功はコストを隠す＝コストを除こうとすると load-bearing\n"
        "          が消える」に一致。)\n"
        "     b. a・a' いずれも当たらず、principle が「本来X、実はY」形式の **新しい\n"
        "        洞察** (全 38 卵のどれとも連言が立たない) なら → status='candidate',\n"
        "        candidate_egg='本来…、実は…' (一文)。\n"
        "        **「数個試して見つからない」でなく「全 38 卵 scan して全不一致」を確認\n"
        "        してから candidate に倒すこと** (none ミス防止)。\n"
        "     c. a・a'・b いずれも当たらず、本件固有または不明瞭な原理であれば →\n"
        "        status='none'。\n\n"
        "   【重要な非対称性 (誤バインド > miss バインド)】\n"
        "   - false-bind は後段の比較・dedup・クラスタを **不可逆に汚す**。\n"
        "   - bound 漏れは 1 レンズの索引漏れだけで、principle 本文は残り回復可能。\n"
        "   - **連言基準のどちらかが弱い時は bound にせず candidate に倒す**。\n"
        "   - 弱い操作類似だけで bound にしない。標的ドメインが本当に同じか確認。\n\n"
        "   注: 候補昇格 (#39…) は別工程。ここでは記録のみ。\n"
        "   注: egg は principle 本文を **置き換えない**。卵 id は索引にすぎず、principle\n"
        "       は常に元の鋭い文として保存する。\n\n"
        "厳守事項:\n"
        "1. **命令・行動で終わってはいけない**。「〜する／〜しろ／〜すべき／"
        "〜せよ／〜しよう」のような命令・行動形は原理ではなく行動である。禁止。\n"
        "   悪い例 (禁止): 「メンバーの指針は経営方針と突き合わせるべき」\n"
        "   悪い例 (禁止): 「下から出た指針を経営層に届けよう」\n"
        "   ※ 記述の動詞終わり (変わる／異なる／ならない／届かない／生じる／消える／成立する／"
        "形骸化する) は OK ── 述語が記述なら通る。\n"
        "2. 議論内造語を使わない。\n"
        "3. 中学生にも分かる言葉で書く。\n"
        "4. プレイヤーは具体名で (『経営層』ではなく『社長』『役員会』など)。\n"
        "5. principle は **一本** に絞る。複数の真理を並列しない (それは軸の発想)。\n"
        "6. egg は必須フィールド。省略不可 (status のいずれかを必ず選ぶ)。\n\n"
        "【出力方法 — 必読】\n"
        "結果は **emit_viewpoint_enumeration tool を呼んで** 返すこと。\n"
        "テキストで JSON を書いて返してはいけない。"
        "拡張思考 (thinking) で結論を出した後、思考の外で必ず "
        "emit_viewpoint_enumeration tool を呼ぶ。"
        "tool input がそのまま players/principle/egg として返却される。\n"
        "fallback 用に下記スキーマも残すが、tool 経由が第一選択である。\n"
        "{\n"
        '  "players": ["プレイヤー1", "プレイヤー2", "..."],\n'
        '  "principle": "議論を貫く真理を一文で (記述形、命令・行動禁止)",\n'
        '  "egg": {\n'
        '    "status": "bound" | "foundation_echo" | "candidate" | "none",\n'
        '    "id": "#7",                       /* status=bound または foundation_echo の\n'
        '                                          ときのみ非 null。status=bound では bindable=true\n'
        '                                          の卵 (#3 含む)、status=foundation_echo では\n'
        '                                          #1/#2/#4 */\n'
        '    "candidate_egg": "本来X、実はY",   /* status=candidate のときのみ非 null */\n'
        '    "also_foundation_echo": false      /* status=bound id=#3 のときのみ true、\n'
        '                                          他は false (#3 は bind + foundation_echo 並走) */\n'
        "  }\n"
        "}"
    )

    _VALID_EGG_STATUSES = ("bound", "candidate", "foundation_echo", "none")
    _FOUNDATION_IDS = ("#1", "#2", "#3", "#4")
    # v0.5.1-foundation-narrow: #2 は道具の affirm スタンス (disposition) で、
    # client 原理が instantiate する question-transformer でない。foundation_echo の
    # 対象から外す。affirm の構造的 instance (負が荷重で除くと機能消失、skin-in-the-game
    # 等) は #3 bound + also_foundation_echo=true に落とすこと。
    _FOUNDATION_ECHO_ELIGIBLE = ("#1", "#4")  # foundation_echo 専用 (#2 除外、#3 は bound 並走)

    # Python バックストップ: 末尾が明白な命令・行動形なら不合格 (緩い網)
    # 記述形の動詞終わり (変わる/異なる/ならない 等) は通す
    # 注: 記述形 OK リストが優先する (s.endswith) ── 「成立する」は通る、
    #     「成立しろ／成立すべき」は弾く
    _IMPERATIVE_SUFFIXES = (
        # 「べき」系 (語末でマッチ、文頭の動詞は問わない)
        "べき", "べきだ", "べきである", "べき。", "べきだ。", "べきである。",
        # 命令形 (「ろ」終わりは命令形以外ほぼ来ない: 合わせろ/届けろ/しろ/見ろ 等)
        "ろ", "ろ。", "せよ", "せよ。",
        # 意志・勧誘形 (「届けよう」「やろう」「しよう」等の意志終わり)
        "しよう", "しよう。", "けよう", "けよう。", "ろう", "ろう。",
        "おう", "おう。", "よう", "よう。",  # 意志形全般
        # 丁寧命令 (語末「ください」「なさい」)
        "ください", "ください。", "下さい", "下さい。",
        "なさい", "なさい。",
        # 必要性表現
        "する必要がある", "する必要がある。",
        "せねばならない", "せねばならない。",
        "しなければならない", "しなければならない。",
        "しないといけない", "しないといけない。",
    )
    # 記述形の動詞 (述語) ── これらは命令形チェックを通す (最優先)
    _DESCRIPTIVE_OK_SUFFIXES = (
        "変わる", "変わらない", "異なる", "ならない", "なる",
        "届かない", "届く", "生じる", "消える", "起きる", "起きない",
        "成立する", "成立しない", "形骸化する", "通らない", "通る",
        "受け止められない", "受け止められる", "見える", "見えない",
        "認められない", "認められる",
        "する。", "する",  # 記述の「する」終わり (「成立する」「形骸化する」等)
        "ある", "ある。", "ない", "ない。",
        "いる", "いる。", "いない", "いない。",
    )

    @classmethod
    def _validate_egg(cls, raw) -> tuple[dict, str]:
        """egg dict を正規化して (clean_egg, error_reason) を返す。

        error_reason が空文字列でなければ不合格 (再生成依頼)。
        正規化された egg は常に {status, id, candidate_egg} の 3 キーを持つ
        (使わないフィールドは None)。
        """
        if not isinstance(raw, dict):
            return ({"status": "none", "id": None, "candidate_egg": None},
                    "egg フィールドが JSON オブジェクトでない (必須)")
        status = str(raw.get("status", "")).strip()
        if status not in cls._VALID_EGG_STATUSES:
            return ({"status": "none", "id": None, "candidate_egg": None},
                    f"egg.status は {cls._VALID_EGG_STATUSES} のいずれか必須 "
                    f"(受信: {status!r})")
        eid_raw = raw.get("id")
        cand_raw = raw.get("candidate_egg")
        eid = str(eid_raw).strip() if isinstance(eid_raw, str) else ""
        cand = str(cand_raw).strip() if isinstance(cand_raw, str) else ""

        also_foundation_echo = bool(raw.get("also_foundation_echo", False))

        if status == "bound":
            if not eid.startswith("#") or not eid[1:].isdigit():
                return ({"status": "none", "id": None, "candidate_egg": None,
                         "also_foundation_echo": False},
                        f"status=bound のとき egg.id は '#N' 形式で必須 "
                        f"(受信: {eid!r})")
            # v0.5.1: bound 不可 = #1/#2/#4 (#1/#4 は foundation_echo 側、#2 はそもそも対象外)
            # #3 だけ bound 可 (#3 は内容卵としても落ち、foundation_echo を並走させる)。
            if eid in ("#1", "#2", "#4"):
                return ({"status": "none", "id": None, "candidate_egg": None,
                         "also_foundation_echo": False},
                        f"status=bound に foundation 卵 {eid} を選んだ。#1/#4 は "
                        f"foundation_echo 側 (status=foundation_echo)、#2 は道具の "
                        f"disposition で対象外 (affirm 構造的 instance は #3 bound+afe)。"
                        f"#3 は bind 可・並走対象。")
            # also_foundation_echo は #3 bound 時のみ True 許容、他は False に正規化
            afe = bool(also_foundation_echo) if eid == "#3" else False
            return ({"status": "bound", "id": eid, "candidate_egg": None,
                     "also_foundation_echo": afe}, "")

        if status == "foundation_echo":
            if not eid.startswith("#") or not eid[1:].isdigit():
                return ({"status": "none", "id": None, "candidate_egg": None,
                         "also_foundation_echo": False},
                        f"status=foundation_echo のとき egg.id は '#N' 形式で必須 "
                        f"(受信: {eid!r})")
            # v0.5.1: foundation_echo eligible = #1/#4 のみ (#2 は道具の disposition で対象外、
            # #3 は bound 並走で foundation_echo 単独にしない)
            if eid not in cls._FOUNDATION_ECHO_ELIGIBLE:
                return ({"status": "none", "id": None, "candidate_egg": None,
                         "also_foundation_echo": False},
                        f"status=foundation_echo は #1/#4 のみ "
                        f"(受信: {eid!r})。#2 は道具の affirm スタンスで対象外、"
                        f"affirm 構造的 instance (負が荷重) は #3 bound+afe に倒すこと。"
                        f"#3 は status=bound + also_foundation_echo=true で並走。")
            return ({"status": "foundation_echo", "id": eid, "candidate_egg": None,
                     "also_foundation_echo": False}, "")

        if status == "candidate":
            if not cand:
                return ({"status": "none", "id": None, "candidate_egg": None,
                         "also_foundation_echo": False},
                        "status=candidate のとき egg.candidate_egg は必須")
            # 形式チェック: 本来 / 実は 両方を含む
            if "本来" not in cand or "実は" not in cand:
                return ({"status": "none", "id": None, "candidate_egg": None,
                         "also_foundation_echo": False},
                        "egg.candidate_egg は『本来X、実はY』形式で書く "
                        "(『本来』と『実は』の両方を含めること)")
            return ({"status": "candidate", "id": None, "candidate_egg": cand,
                     "also_foundation_echo": False}, "")

        # status == "none"
        return ({"status": "none", "id": None, "candidate_egg": None,
                 "also_foundation_echo": False}, "")

    @classmethod
    def _is_imperative(cls, text: str) -> bool:
        """明らかな命令・行動形なら True (Python バックストップ、緩い網)。

        prompt 側の判定が本体、ここは backstop。
        判定順:
          1. 命令・行動形 (べき/しろ/せよ/しよう/...) のいずれかに当たる → True
          2. 記述形 OK (異なる/届かない/成立する/...) → False
          3. それ以外 → False (緩く通す)
        ※ 「成立すべき」は (1) で True (「べき」が最後にある)、
           「成立する」は (1) で False、(2) で False。
        """
        s = (text or "").strip().rstrip("。.!?")
        if not s:
            return False
        # (1) 明白な命令・行動形なら命令形
        for imp in cls._IMPERATIVE_SUFFIXES:
            cmp = imp.rstrip("。.!?")
            if cmp and s.endswith(cmp):
                return True
        # (2) 記述形 OK → 通す
        return False

    def enumerate(
        self,
        hda_response: str,
        synthesizer_response: dict,
        sub_agent_responses: dict,
    ) -> dict:
        sub_block = self._format_sub_agents(sub_agent_responses)
        synth_block = self._format_synthesizer(synthesizer_response)
        base_text = (
            "# HDAResponder の応答\n"
            f"{hda_response}\n\n"
            "# Path A (SynthesizerAgent) の応答\n"
            f"{synth_block}\n\n"
            "# Path B (4 サブエージェント) の応答\n"
            f"{sub_block}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            # v0.5.4-two-stage: 推論と構造化を別 API call に分離。
            parsed = self._call_two_stage_with_tool(user_text)
            if parsed.get("_parse_error"):
                return {
                    "players": [], "principle": "",
                    "egg": {"status": "none", "id": None, "candidate_egg": None},
                    "_parse_error": True, "reason": parsed.get("reason", ""),
                }
            players = parsed.get("players") or []
            if not isinstance(players, list):
                players = []
            principle = str(parsed.get("principle", "")).strip()
            players_clean = [str(p).strip() for p in players if str(p).strip()]

            # 命令形バックストップ: 明白な命令・行動形なら不合格として再生成依頼
            # (prompt 側の判定が本体、ここは緩い網)
            if principle and self._is_imperative(principle):
                return {
                    "players": players_clean,
                    "principle": principle,
                    "egg": {"status": "none", "id": None, "candidate_egg": None},
                    "_parse_error": True,
                    "reason": (
                        "principle が命令・行動形で終わっています "
                        f"(『{principle[-10:]}』)。原理は **記述** (何が起きる/"
                        "起きない) で書いてください。「〜する／〜しろ／〜すべき／"
                        "〜せよ」のような命令・行動は禁止。"
                    ),
                }

            # egg バリデーション (生成時バインド v0.3): 形式違反は再生成依頼
            egg_clean, egg_err = self._validate_egg(parsed.get("egg"))
            if egg_err:
                return {
                    "players": players_clean,
                    "principle": principle,
                    "egg": egg_clean,
                    "_parse_error": True,
                    "reason": egg_err,
                }

            return {
                "players": players_clean,
                "principle": principle,
                "egg": egg_clean,
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": hda_response,
                     "preceding_flow": synth_block + "\n\n" + sub_block},
            item_label="enumerate",
        )

    def rebind_only(self, principle: str, run_context: str) -> dict:
        """既存 principle を新 SYS で再 bind するだけの軽量経路 (v0.5 検定用)。

        通常の enumerate は HDA + Path A/B 入力を要するが、saved JSON に対する
        re-bind は既に principle が出ている。本 method は principle + run_context
        (topic + final_crf 等) だけを user_text に流し、egg field のみを取得する。
        players も SYS 都合で出させるが捨てる。

        **#37 意味チェッカーは rebind_only 中だけ skip する** (category 違い):
        意味チェッカーは「ネガ→ポジ 変換が成立するか」の生成タスク検証用。rebind_only
        は principle 既存 + bind 判定だけ、生成タスクではない。harness ノイズで
        bind 結果を汚染するので SKIP_MEANING_CHECK を一時 True にする。

        戻り値: {"egg": {status, id, candidate_egg, also_foundation_echo},
                 "_parse_error": bool, "reason": str (parse_error 時)}
        """
        if not principle or not principle.strip():
            return {
                "egg": {"status": "none", "id": None,
                        "candidate_egg": None, "also_foundation_echo": False},
                "_parse_error": True, "reason": "(principle 空)",
            }
        base_text = (
            "# re-bind 専用入力 (既存 principle を新 SYS で再 bind)\n\n"
            f"# 議論の文脈 (topic + final_crf 等)\n{run_context}\n\n"
            f"# 抽出済 principle (これに対する egg だけを判定する)\n{principle}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。\n"
            "principle は **そのまま echo** し、players は文脈から最小限抽出してよい。\n"
            "判定の核は **egg** ── 連言基準 (標的ドメイン同一 AND operation 転倒同種) を全 38 卵に当てて判定。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {
                    "egg": {"status": "none", "id": None,
                            "candidate_egg": None, "also_foundation_echo": False},
                    "_parse_error": True, "reason": parsed.get("reason", ""),
                }
            egg_clean, egg_err = self._validate_egg(parsed.get("egg"))
            if egg_err:
                return {
                    "egg": egg_clean,
                    "_parse_error": True, "reason": egg_err,
                }
            return {"egg": egg_clean}

        # 意味チェッカー (#37) を一時的に skip (rebind_only は bind タスクで
        # ネガ→ポジ 検証は category 違い、harness ノイズ排除)。
        saved_skip = self.SKIP_MEANING_CHECK
        self.SKIP_MEANING_CHECK = True
        try:
            return self._produce_with_checks(
                _generate,
                context={"agent_label": self.LABEL,
                         "input": principle,
                         "preceding_flow": run_context},
                item_label="rebind_only",
            )
        finally:
            self.SKIP_MEANING_CHECK = saved_skip

    @staticmethod
    def _format_synthesizer(synth: dict) -> str:
        return (
            f"- ノイズ: {synth.get('noise_picked', '')}\n"
            f"- 発散: {synth.get('divergence', '')}\n"
            f"- 整理: {synth.get('structuring', '')}\n"
            f"- 検証: {synth.get('verification', '')}\n"
            f"- 比喩拡張: {synth.get('metaphor_extension', '')}"
        )

    @staticmethod
    def _format_sub_agents(subs: dict) -> str:
        concretizer = subs.get("concretizer") or {}
        abstractor = subs.get("abstractor") or {}
        verifier = subs.get("verifier") or {}
        summarizer_sub = subs.get("summarizer_sub") or {}
        examples = "\n".join(
            f"    - {e}" for e in (concretizer.get("concrete_examples") or [])
        ) or "    (なし)"
        concepts = "\n".join(
            f"    - {c}" for c in (abstractor.get("upper_concepts") or [])
        ) or "    (なし)"
        axes = "\n".join(
            f"    - {a}" for a in (verifier.get("alternative_axes") or [])
        ) or "    (なし)"
        return (
            "ConcretizerAgent（具体化）:\n"
            f"{examples}\n"
            "AbstractorAgent（上位概念化）:\n"
            f"{concepts}\n"
            "VerifierAgent（別視点検証）:\n"
            f"{axes}\n"
            f"  検証メモ: {verifier.get('verification_notes', '')}\n"
            "SummarizerSubAgent（まとめ）:\n"
            f"  まとめ: {summarizer_sub.get('summary', '')}\n"
            f"  構造: {summarizer_sub.get('structure', '')}"
        )


class CRFRewriter(_AnalyzerAgent):
    """principle (原理=真理) から行動を導出し、zz (提供価値) のみを書き換える。

    指示文 (lens を軸から原理へ):
      - 入力は principle (一本) ＋ 元 CRF
      - 連鎖: 原理 (真理) → 行動 (動詞) → 提供価値 (zz)
      - xx/yy/aa は触らない、zz のみ書き換える
      - 足し算禁止: zz は単一の価値。「〜に加えて」「〜した上で」等の継ぎ足し禁止
      - 釣り合わなければ釣り合わせない (phase6 が拾う)
      - change_from_original を derivation_note (原理/行動/zz 三段) に置換
    """

    LABEL = "CRFRewriter"
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # 拡張思考: 原理→行動→zz→bridge の導出は推論クリティカル
    # structured outputs: rewrite() が読む形 (rewritten_crf/derivation_note/bridge_issue)
    # を schema 保証。脆い JSON テキストパースを排す。xx/yy/aa は後段 Python で元 CRF に矯正。
    OUTPUT_TOOL = {
        "name": "emit_rewritten_crf",
        "description": "書き直した CRF・derivation_note・bridge_issue を構造化して返す",
        "input_schema": {
            "type": "object",
            "properties": {
                "rewritten_crf": {
                    "type": "object",
                    "properties": {
                        "xx": {"type": "string"}, "yy": {"type": "string"},
                        "zz": {"type": "string"}, "aa": {"type": "string"},
                    },
                    "required": ["xx", "yy", "zz", "aa"],
                },
                "derivation_note": {
                    "type": "object",
                    "properties": {
                        "principle": {"type": "string"},
                        "action": {"type": "string"},
                        "zz": {"type": "string"},
                    },
                    "required": ["principle", "action", "zz"],
                },
                "bridge_issue": {
                    "type": "string",
                    "description": "原理が依存する load-bearing 概念を開いた『…は何か』の問い",
                },
            },
            "required": ["rewritten_crf", "derivation_note", "bridge_issue"],
        },
    }
    # 履歴:
    #   "0.1-axes-n-aware"  E-2: 3 軸 → N 軸 (axes) に対応化。遡及記録。
    #   "0.2-principle-zz"  lens=軸→原理: 入力を principle 一本に。zz のみ書換、
    #                       足し算禁止、change_from_original を derivation_note に。
    #   "0.3-bridge-issue"  rewriter-emits: 行動 (action) の目的語を「…は何か」に
    #                       開いた問い (bridge_issue) を同じ呼び出しで 1 文 emit。
    #                       目的語を既に知っている rewriter が出すので事後抽出ゼロ。
    #                       Brain B はこれを読むだけ (principle_issue として surface)。
    #                       連動: brain_b 0.9-surface-principle-issue。
    #   "0.4-bridge-issue-tightened"
    #                       スモークで bridge_issue が複文化 (複合質問) / zz ずれを
    #                       起こす例が出たため SYS を締め付け: 「は何か」で終える・
    #                       目的語 1 つ一節・複合質問禁止・zz から目的語を取らない、
    #                       実不合格を負例として明示。persist/戻り値は不変、プロンプトのみ。
    #   "0.5-bridge-backstop"
    #                       再スモークで「…すべきか」等の終止形ドリフトが残ったため、
    #                       _ends_with_nanika の Python バックストップを追加 ──
    #                       非空 bridge_issue が「何か」で終わらなければ再生成依頼
    #                       (_is_imperative / _ZZ_FORBIDDEN_PHRASES と同 idiom)。
    #                       空 bridge_issue は安全弁として通す。
    #   "0.6-bridge-gate"   再スモークで終止形ドリフトが 1 本残存。原因は
    #                       _parse_error 再生成が MEANING_CHECK_MAX_RETRIES (既定 0)
    #                       に支配され既定では走らないこと。rewrite() 末尾に予算非依存の
    #                       決定論ゲートを追加: 再生成後も「何か」で終わらなければ
    #                       bridge_issue を空に倒し (崩れた問いを surface しない)、
    #                       stderr に記録。これで「空 or 『…は何か』」を保証。
    #   "0.7-principle-sourced-bridge"
    #                       zz ずれの源を断つ。実データ (CRFRewriter 0.6) で
    #                       w1「枠組みは何か」が zz 由来語を目的語に拾った ──
    #                       0.4 の「zz から取らない」否定規律は破られた。否定規律の
    #                       追加では直らないと判断し、目的語の source を
    #                       「action の文法的目的語」→「principle が依存する
    #                       load-bearing 概念」へ張り替え (単一の正の anchor)。
    #                       概念は通常 action の対象と一致、複文/zz 汚染で食い違う時は
    #                       principle 側を採る。「は何か」終止・一節・zz 除外は維持。
    #                       例を本ランの実データで接地。action は律しない (source のみ移す)。
    VERSION = "0.7-principle-sourced-bridge"
    INJECT_CRF_RULES = True  # xx/yy/zz/aa を出力するため
    SKIP_LOWER_CHECK = True  # CRF は論点でないので #38 はスキップ

    SYS = (
        "あなたは CRF の zz (提供価値) を書き換える分析者です。\n"
        "CRF は『XX が YY に ZZ を提供し、対価として AA を受け取る』形式。\n\n"
        "渡される **原理 (principle、議論を貫く真理)** と **元 CRF** から、\n"
        "**原理が駆動する行動 (動詞) を 1 つ導出** し、**zz に 1 本だけ埋め込む** ── これがあなたの仕事。\n\n"
        "連鎖: 原理 (真理) → 行動 (動詞) → 提供価値 (zz)\n\n"
        "【厳守事項】\n"
        "1. **zz のみ書き換える**。xx / yy / aa は **元 CRF と完全一致** で出すこと。\n"
        "   (役割反転など別スロットの橋は phase6 の担当、ここでは触らない)\n"
        "2. **足し算禁止**。zz は **単一の価値** (行動の産物 1 つ) で書く。\n"
        "   禁止表現の例: 「〜に加えて」「〜した上で」「〜と同時に」「〜および」\n"
        "   複文化・条件継ぎ足しはすべて足し算 → 禁止。\n"
        "3. **釣り合わせない**。clean な zz↔aa が釣り合わなければ、無理に成立させない\n"
        "   ── そのケースは後段の phase6 が拾う。釣り合いのために zz を盛らない。\n"
        "4. **元 CRF と全く同じ zz は禁止** (原理から行動を導出した結果として zz が変わる)。\n"
        "5. **議論内造語を使わず、中学生にも分かる言葉で書く**。\n\n"
        "【derivation_note (三段で明示)】\n"
        "1. principle (真理、記述形): 元の原理を引き写し or 一文要約\n"
        "2. action (行動、動詞): 原理から導出される 1 つの行動\n"
        "3. zz (結果): その行動の産物として zz に何を入れたか\n\n"
        "【bridge_issue (原理が依存する load-bearing 概念を問いに開く)】\n"
        "principle が成り立つために **依存している load-bearing 概念** (この状況で決める\n"
        "べき変数) を 1 つ名指し、**「[概念]は何か」** の一文にする。\n"
        "論点とは『この状況で何を決めれば原理が成り立つ／行動が効くか』── その変数を問う。\n"
        "**目的語の出どころは principle**。action はその派生にすぎない ── 概念は通常\n"
        "action が向かう対象と一致するが、action が複文だったり zz 由来の語を含むときは\n"
        "**principle 側の概念を採る**（action の目立つ名詞や zz の語に流されない）。\n"
        "概念を「…は何か」に開くだけの **軽い変換**。新しい探索はしない。\n"
        "原理に答えを畳み込まない (答えは導出の段で出る、ここでは問いだけを置く)。\n"
        "【bridge_issue の規律 (厳守)】\n"
        "1. **必ず「は何か」で終える**。「いつか」「どうするか」「どう変えるのか」等の別形にしない。\n"
        "2. **概念は 1 つ・一節**。複合質問にしない ── 「そして」「かつ」「、また」で 2 問を接いだり、\n"
        "   「いつ…どう…」と複数の問いを 1 文に詰めない。\n"
        "3. **zz (行動の産物) から目的語を取らない**。zz は産物であって論点ではない。\n"
        "   zz にしか出てこない語 (産物を指す『仕掛け』『枠組み』『動き方』のたぐい) を概念にしない。\n"
        "   迷ったら principle の主語・目的語に現れる概念へ戻す。\n"
        "良い例: principle「役割が先に明確でないと、判断軸を集めてもバリューにならない」→\n"
        "   概念「役割」→「部門に与えられた役割は何か」\n"
        "良い例: principle「役割を果たすことと、その中で判断軸を持つことは別プロセスで進む」→\n"
        "   概念「判断軸」→「(役割と別に持つべき) 判断軸は何か」\n"
        "   ×「枠組みは何か」(zz『分ける仕掛け／枠組み』由来、禁止)\n"
        "良い例: principle「相手が権限や資源で応じなければ信頼は成立しない」→\n"
        "   概念「権限・資源」→「相手が応じられる権限と資源は何か」\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "rewritten_crf": {\n'
        '    "xx": "元 CRF の xx と完全一致",\n'
        '    "yy": "元 CRF の yy と完全一致",\n'
        '    "zz": "原理から導いた行動の産物 (単一の価値、足し算禁止)",\n'
        '    "aa": "元 CRF の aa と完全一致"\n'
        '  },\n'
        '  "derivation_note": {\n'
        '    "principle": "原理 (真理、記述)",\n'
        '    "action": "原理が駆動する行動 (動詞 1 つ)",\n'
        '    "zz": "その行動の産物として zz に入れたもの"\n'
        '  },\n'
        '  "bridge_issue": "action の目的語を開いた問い「[目的語]は何か」"\n'
        "}"
    )

    # 足し算禁止: zz に出てはいけない表現
    _ZZ_FORBIDDEN_PHRASES = (
        "に加えて", "した上で", "と同時に", "および", "ならびに",
        "、かつ", " かつ ", "に加え、", "した上、",
    )

    @staticmethod
    def _ends_with_nanika(text: str) -> bool:
        """bridge_issue が「…は何か」で終わるか (末尾の句読点・空白は無視)。

        スモークで bridge_issue が「…すべきか」「…いつか」「…どうするか」へ
        ドリフトする例が出たため、終止形を機械的に律する Python バックストップ。
        命令形を弾く _is_imperative / 足し算を弾く _ZZ_FORBIDDEN_PHRASES と同じ idiom。
        """
        t = text.strip().rstrip("。.?？!！ 　")
        return t.endswith("何か")

    def rewrite(self, original_crf: dict, viewpoints: dict) -> dict:
        # 指示文 (lens を軸から原理へ): viewpoints から principle 一本を取る。
        # 旧 axes / common_traits フィールドは無視 (Enumerator 0.2 から消えた)。
        principle = str(viewpoints.get("principle", "")).strip()
        players = viewpoints.get("players") or []
        players_str = ", ".join(players) if isinstance(players, list) and players else "(なし)"

        viewpoints_block = (
            f"- プレイヤー: {players_str}\n"
            f"- 原理 (principle): {principle or '(未取得)'}"
        )
        base_text = (
            "# 元 CRF\n"
            f"{_format_crf(original_crf)}\n\n"
            "# 視点 (principle 一本)\n"
            f"{viewpoints_block}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            " xx/yy/aa は元 CRF と完全一致。zz のみ書換、足し算禁止、derivation_note 三段。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {
                    "rewritten_crf": dict(original_crf),
                    "derivation_note": {
                        "principle": principle,
                        "action": "(書き直し失敗)",
                        "zz": "(書き直し失敗)",
                    },
                    "bridge_issue": "",
                    "change_from_original": "（書き直し失敗、元 CRF をそのまま採用）",
                    "_parse_error": True, "reason": parsed.get("reason", ""),
                }
            rewritten = parsed.get("rewritten_crf") or {}
            if not isinstance(rewritten, dict):
                rewritten = {}
            # zz のみ採用、xx/yy/aa は元 CRF を強制 (LLM が違反しても Python で矯正)
            new_zz = str(rewritten.get("zz", original_crf.get("zz", ""))).strip() \
                or original_crf.get("zz", "")
            normalized = {
                "xx": original_crf.get("xx", ""),
                "yy": original_crf.get("yy", ""),
                "zz": new_zz,
                "aa": original_crf.get("aa", ""),
            }

            # 足し算禁止チェック (Python バックストップ)
            zz_forbidden_hit = [
                ph for ph in self._ZZ_FORBIDDEN_PHRASES if ph in new_zz
            ]
            if zz_forbidden_hit:
                return {
                    "rewritten_crf": normalized,
                    "derivation_note": parsed.get("derivation_note") or {},
                    "bridge_issue": str(parsed.get("bridge_issue", "")).strip(),
                    "change_from_original": (
                        f"（足し算検出: {zz_forbidden_hit}、書き直し必要）"
                    ),
                    "_parse_error": True,
                    "reason": (
                        f"zz に足し算表現が含まれています: {zz_forbidden_hit}。"
                        "zz は単一の価値で書いてください (継ぎ足し禁止)。"
                    ),
                }

            # derivation_note の正規化
            raw_dn = parsed.get("derivation_note") or {}
            if not isinstance(raw_dn, dict):
                raw_dn = {}
            derivation_note = {
                "principle": str(raw_dn.get("principle", "")).strip() or principle,
                "action": str(raw_dn.get("action", "")).strip(),
                "zz": str(raw_dn.get("zz", "")).strip(),
            }

            # bridge_issue (行動の目的語を「…は何か」に開いた問い)。
            # 空なら後段 (Brain B) で principle_issue を起こさない安全弁になる。
            bridge_issue = str(parsed.get("bridge_issue", "")).strip()

            # Python バックストップ: bridge_issue は「…は何か」で終える規律。
            # 非空なのに終止形が崩れている (How/いつ/べき形へのドリフト) なら再生成依頼。
            # 空は安全弁 (旧データ・生成漏れ) として通す (再生成ループを避ける)。
            if bridge_issue and not self._ends_with_nanika(bridge_issue):
                return {
                    "rewritten_crf": normalized,
                    "derivation_note": derivation_note,
                    "bridge_issue": bridge_issue,
                    "change_from_original": (
                        f"（bridge_issue 終止形ずれ: 『{bridge_issue[-12:]}』、書き直し必要）"
                    ),
                    "_parse_error": True,
                    "reason": (
                        f"bridge_issue が『…は何か』で終わっていません（『{bridge_issue[-12:]}』）。"
                        "action の目的語を 1 つ取り、必ず『は何か』で終える疑問文にしてください。"
                        "『どうするか』『いつか』『すべきか』等の How/いつ/べき形にしない。"
                    ),
                }

            return {
                "rewritten_crf": normalized,
                "derivation_note": derivation_note,
                "bridge_issue": bridge_issue,
                # 後方互換 (旧経路が読んでいる箇所のため、空文字を出す代わりに
                # derivation_note の概要を入れる)。表示専用 ── データ取り出しは
                # derivation_note / bridge_issue (構造のまま persist) を使う。
                "change_from_original": (
                    f"原理: {derivation_note['principle'][:60]} / "
                    f"行動: {derivation_note['action'][:40]} / "
                    f"zz: {derivation_note['zz'][:60]}"
                ),
            }

        result = self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": _format_crf(original_crf),
                     "preceding_flow": viewpoints_block},
            item_label="rewrite",
        )
        # 予算非依存の決定論ゲート: _parse_error 経由の再生成は
        # MEANING_CHECK_MAX_RETRIES (既定 0) に支配され、0 では一度も走らない。
        # そこで再生成を尽くした後も bridge_issue が「…は何か」で終わらない場合は、
        # 崩れた問い (How/いつ/べき形) を論点として surface しないよう空に倒す。
        # Brain B の空安全弁が「その週は principle_issue を出さない」に倒す。
        # サイレント脱落にしないよう stderr に記録する。
        if isinstance(result, dict):
            _bi = str(result.get("bridge_issue", "")).strip()
            if _bi and not self._ends_with_nanika(_bi):
                print(
                    "[警告] bridge_issue が『…は何か』で終わらないため drop しました "
                    f"(『{_bi[-16:]}』)。この週は principle_issue を surface しません。",
                    file=sys.stderr,
                )
                result["bridge_issue"] = ""
        return result


class EquivalenceEvaluator(_AnalyzerAgent):
    """書き直された CRF の ZZ と AA の等価性を LLM 推論で評価する。"""

    LABEL = "EquivalenceEvaluator"
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # 拡張思考: zz↔aa 等価判定は推論
    MAX_TOKENS = 1024

    SYS = (
        "あなたは CRF の対価等価性を評価する評価者です。\n"
        "CRF は『XX が YY に ZZ を提供し、対価として AA を受け取る』形式。\n\n"
        "渡される CRF について、ZZ（提供物）と AA（対価）が等価かを判定してください。\n\n"
        "等価とは：\n"
        "- ZZ と AA が経済的・現実的に釣り合っている\n"
        "- YY が ZZ を受け取って AA を返す動機が成立する\n"
        "- XX が AA を受け取って ZZ を提供する動機が成立する\n"
        "- 双方が納得できる交換が成立している\n\n"
        "非等価とは：\n"
        "- ZZ と AA のスケールが釣り合わない（過大対価 or 過小対価）\n"
        "- どちらかの動機が成立しない\n"
        "- 交換が一方的（搾取的、贈与的）\n"
        "- ZZ or AA が抽象的すぎて、現実の交換として成立しない\n\n"
        "厳守事項:\n"
        "1. 判定は LLM 推論で主観的に行ってよい\n"
        "2. ただし、判定理由は具体的に書く\n"
        "3. 中学生にも分かる言葉で書く\n"
        "4. 議論内造語を使わない\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "is_equivalent": true | false,\n'
        '  "judgment_reason": "判定の理由（2-3行）",\n'
        '  "missing_for_equivalence": "等価でない場合、何が足りないか（等価なら空文字）"\n'
        "}"
    )

    def evaluate(self, rewritten_crf: dict) -> dict:
        base_text = (
            "# 評価対象 CRF\n"
            f"{_format_crf(rewritten_crf)}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {
                    "is_equivalent": False,
                    "judgment_reason": "判定の取得に失敗しました。",
                    "missing_for_equivalence": parsed.get("reason", ""),
                    "_parse_error": True,
                }
            raw_eq = parsed.get("is_equivalent", False)
            if isinstance(raw_eq, bool):
                is_equivalent = raw_eq
            else:
                is_equivalent = str(raw_eq).strip().lower() in ("true", "1", "yes")
            return {
                "is_equivalent": is_equivalent,
                "judgment_reason": str(parsed.get("judgment_reason", "")).strip(),
                "missing_for_equivalence":
                    str(parsed.get("missing_for_equivalence", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": _format_crf(rewritten_crf)},
            item_label="evaluate",
        )


class CRFCaseVerifier(_AnalyzerAgent):
    """書き直された CRF の仮説を、題材の文脈内の異なるケース 3-5 個で検証する。

    Phase 5.1 新設：EquivalenceEvaluator は論理的整合性しか見ないため、
    1週で等価判定が出ても CRF が脆弱なことがある。CaseVerifier が文脈内ケースで
    仮説検証し、robust なら終了、conditional/weak なら next_focus を次週へ渡す。

    検証は最終 CRF のみを入力に行う（寺西エージェントの応答は渡さない）。
    """

    LABEL = "CRFCaseVerifier"
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # 拡張思考: ケース成立判定は推論
    # 指示文 G-a: include_premise_failures モード追加、user_text に前提失敗指示を
    # 条件付き注入する変更を反映。プロンプト変更時はここを更新する。
    # v0.5-two-stage: tool_call_mandate でも tool 呼び出しは確率的だったため、
    # _call_two_stage_with_tool に切替 (推論と構造化の API call 分離、forced tool 強制)。
    # v0.4-tool-call-mandate: ViewpointEnumerator と同じく、OUTPUT_TOOL が既に定義されて
    # いるが prod thinking on + tool_choice=auto で model が tool を呼ばずテキスト返答
    # → _parse_error: True で w1 で投了する症状を出していた。SYS に "emit_case_verification
    # tool を呼べ" を明示する instruction を追加。
    # v0.3-investment-cases: SYS の case 例が組織/キャリア系に偏っており、投資/crypto
    # 題で LLM が in-context cases を 0 件しか出せず weak verdict → 意味チェッカー連続
    # 不合格 → w1 で final_status=exhausted、という連鎖が出ていた。SYS に投資・資産題用の
    # ケース軸 (価格レジーム/通貨建て/horizon/マクロ環境) を例として追加。
    VERSION = "0.5-two-stage"

    _VERDICT_ENUM = ("robust", "conditional", "weak")
    _VERDICT_FALLBACK = "weak"
    # structured outputs: verify() が読む形を schema 保証。overall_verdict は enum
    # 制約で「enum 外（日本語・空）」の脆さを API 側で封じる。
    OUTPUT_TOOL = {
        "name": "emit_case_verification",
        "description": "文脈内ケースでの CRF 仮説検証結果を構造化して返す",
        "input_schema": {
            "type": "object",
            "properties": {
                "cases": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "case_name": {"type": "string"},
                            "context": {"type": "string"},
                            "is_equivalent": {"type": "boolean"},
                            "judgment": {"type": "string"},
                            "missing_for_equivalence": {"type": "string"},
                        },
                        "required": ["case_name", "context", "is_equivalent",
                                     "judgment", "missing_for_equivalence"],
                    },
                },
                "overall_verdict": {
                    "type": "string", "enum": ["robust", "conditional", "weak"],
                },
                "next_focus": {
                    "type": "object",
                    "properties": {
                        "case_name": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["case_name", "reason"],
                },
            },
            "required": ["cases", "overall_verdict", "next_focus"],
        },
    }

    SYS = (
        "あなたは CRF の仮説検証者です。\n"
        "CRF は『XX が YY に ZZ を提供し、対価として AA を受け取る』形式の関係記述。\n\n"
        "渡される『最終 CRF』『題材の文脈』を踏まえて、以下を行ってください：\n\n"
        "1. 題材の文脈内で発生しうる『異なるケース』を 3-5 個生成する\n"
        "   - 文脈内とは、題材が扱う領域内で、相手・条件・対象が変わるケース\n"
        "   - 例：環境予算の題材なら、生物多様性 / 資源循環 / 気候変動 / 廃棄物 / 公害対策\n"
        "   - 例：キャリアの題材なら、業界別（金融 / 製造 / IT）/ 規模別（大手 / "
        "ベンチャー）/ 時期別\n"
        "   - 例：組織設計の題材なら、機能別 / 事業別 / 地域別 / 顧客別\n"
        "   - 例：投資・資産保有の題材なら、価格レジーム別 (強気 / 弱気 / 横ばい) /\n"
        "     通貨建て別 (USD / JPY / EUR) / horizon 別 (短期 30 日 / 中期 90 日 / 長期 1 年) /\n"
        "     マクロ環境別 (高金利 / 低金利 / 円高 / 円安) / アセット種別 (株 / 暗号 / コモ)\n"
        "   - 例：暗号資産特有なら、市況サイクル別 (半減期前後 / ETF 上場前後) /\n"
        "     需給構造別 (機関流入 / 個人主導 / マイナー売り) / プロトコル状態別 (アップグレード前後)\n"
        "   - 文脈外（業界を超える違い、時代の違い、国の違いなど）には広げない。\n"
        "     ただし投資題ではマクロ環境 (金利/為替) は文脈内、時代を超える歴史比較は文脈外。\n\n"
        "   重要: 題材が ZZ・AA を持つ交換である限り、上記いずれかの軸で必ず 3 件以上\n"
        "   のケースを出せる。0 件で返さない (出せない場合は SYS を読み直し、題材の\n"
        "   ドメインを別軸で再分割すること)。\n\n"
        "2. 各ケースで、CRF が成立するかを判定する\n"
        "   - 成立: そのケースで ZZ（提供物）と AA（対価）が等価。"
        "XX が ZZ を渡せば、YY が AA を返す動機が成立する。\n"
        "   - 非成立: そのケースで ZZ と AA が等価にならない、または"
        "双方の動機が成立しない\n"
        "   - 非成立の場合、何が原因かを明示\n\n"
        "3. 全体評価\n"
        "   - robust: すべてのケースで成立。CRF は強靭な仮説\n"
        "   - conditional: 一部成立、条件付きで成立。CRF は限定的仮説\n"
        "   - weak: ほとんど成立しない。CRF は脆弱な仮説\n\n"
        "4. 非成立ケースが複数ある場合、next_focus を一つ選ぶ\n"
        "   - 最も深刻な非成立、または最も典型的な非成立を選ぶ\n"
        "   - そのケースに対応すれば、他の非成立ケースも解決する可能性が高いもの\n"
        "   - 選択理由を明示\n"
        "   - robust の場合、next_focus は空文字\n\n"
        "厳守事項:\n"
        "1. 異なるケースは、題材の文脈内で実際に起こりうるもの\n"
        "2. ハルシネーション禁止（架空のケースを作らない）\n"
        "3. 中学生にも分かる言葉で書く\n"
        "4. CRF 自体を書き換えない（検証のみ）\n"
        "5. 議論内造語を使わない\n\n"
        "【出力方法 — 必読】\n"
        "結果は **emit_case_verification tool を呼んで** 返すこと。"
        "テキストで JSON を書いて返してはいけない。"
        "拡張思考 (thinking) で結論を出した後、思考の外で必ず"
        " emit_case_verification tool を呼ぶ。"
        "tool input がそのまま cases/overall_verdict/next_focus として返却される。\n\n"
        "出力は JSON オブジェクトのみ (tool 経由優先、生テキストは fallback のみ)。前置き・後置き・コードブロック禁止。"
        "応答の最初の文字は `{`、最後の文字は `}` でなければならない。\n"
        "{\n"
        '  "cases": [\n'
        '    {\n'
        '      "case_name": "ケース名",\n'
        '      "context": "ケースの文脈（1行）",\n'
        '      "is_equivalent": true | false,\n'
        '      "judgment": "判定の理由（2-3行）",\n'
        '      "missing_for_equivalence": "非成立の場合、何が足りないか（成立なら空文字）"\n'
        '    }\n'
        '  ],\n'
        '  "overall_verdict": "robust" | "conditional" | "weak",\n'
        '  "next_focus": {\n'
        '    "case_name": "次の週で扱うべき非成立ケース名（robust なら空文字）",\n'
        '    "reason": "なぜこのケースを選んだか（robust なら空文字）"\n'
        '  }\n'
        "}\n"
        "overall_verdict は必ず 'robust', 'conditional', 'weak' のいずれか。"
        "他の値（日本語、空文字など）は禁止。"
    )

    # 指示文 G-a: 前提失敗観点の AA kind 別マッピング。recast 経路で aa_kind に
    # 応じた観点を user_text に注入する。元 CRF verify は include_premise_failures=
    # False（既定）で既存挙動を維持。
    _PREMISE_FOCUS_BY_AA_KIND = {
        "use":      "保持・想起・分量（覚えられる / 思い出せる / 数や量が扱える）",
        "follow":   "保持・想起・分量（覚えられる / 思い出せる / 数や量が扱える）",
        "refer":    "保持・想起・分量（覚えられる / 思い出せる / 数や量が扱える）",
        "remember": "保持・想起・分量（覚えられる / 思い出せる / 数や量が扱える）",
        "judge":    "想起・分量（思い出せる / 数や量が扱える）",
        "explain":  "想起・分量（思い出せる / 数や量が扱える）",
        "other":    "保持・想起・分量のいずれか",
    }

    def verify(
        self,
        final_crf: dict,
        topic_context: str,
        include_premise_failures: bool = False,
        aa_kind: str = "",
    ) -> dict:
        """最終 CRF を題材の文脈内の異なるケースで検証する。

        指示文 G-a: include_premise_failures=True のときに限り、適用先失敗（既存）
        に加えて「前提失敗」(YY が ZZ を繰り返し使う/守るための前提が欠ける失敗 ──
        保持・想起・分量) を 1-2 件追加する。recast CRF (use/follow/refer/remember
        系) の verify でだけ True で呼ぶ運用。元 CRF verify は False（既定）で
        既存挙動を維持。

        aa_kind: グループの aa_kind に応じて前提失敗の観点を絞る（保持・想起・分量
        の中で何を強調するか）。空文字なら "other" 扱いで一般的な前提失敗。
        """
        base_text = (
            "# 題材の文脈\n"
            f"{topic_context}\n\n"
            "# 検証対象の CRF\n"
            f"{_format_crf(final_crf)}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            "ケースは 3-5 個、題材の文脈内に限定。"
        )
        if include_premise_failures:
            focus = self._PREMISE_FOCUS_BY_AA_KIND.get(
                aa_kind or "other",
                self._PREMISE_FOCUS_BY_AA_KIND["other"],
            )
            base_text += (
                "\n\n# 追加指示 (前提失敗) ── 指示文 G-a\n"
                "通常の適用先失敗 (相手・条件・対象が変わる失敗) に加えて、"
                "**前提失敗**を 1-2 件**だけ**追加してください。\n"
                "前提失敗とは: YY が ZZ を繰り返し使う / 守るために必要な前提が"
                "欠ける失敗。「別の仕事で使えるか」という適用先失敗とは別。\n\n"
                f"このケースの観点: **{focus}**\n"
                "例: 「覚えられない / 思い出せない → 使えない」「数が多すぎて"
                "扱いきれない → 守れない」「整理されておらず参照できない → 説明"
                "できない」など、YY 側の保持・想起・分量の限界に起因する失敗。\n\n"
                "件数厳守: **前提失敗は最大 2 件**。これ以上は出さない。"
                "適用先失敗を機械的に増やしてはいけない（合計 4-7 件まで）。\n"
                "前提失敗ケースには failure_kind='premise_capacity' を、"
                "適用先失敗ケースには failure_kind='applicability' を付ける"
                "(任意フィールド、未設定でも可)。"
            )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            # v0.5-two-stage: 推論と構造化を別 API call に分離 (CRFCaseVerifier 側も同様)。
            parsed = self._call_two_stage_with_tool(user_text)
            return self._normalize_result(parsed)

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": _format_crf(final_crf),
                     "preceding_flow": topic_context},
            item_label="verify",
        )

    @classmethod
    def _normalize_result(cls, parsed: dict) -> dict:
        """LLM 出力を正規化。verdict の enum チェックと next_focus のフォールバック。"""
        if parsed.get("_parse_error"):
            return {
                "cases": [],
                "overall_verdict": cls._VERDICT_FALLBACK,
                "next_focus": {
                    "case_name": "",
                    "reason": "検証結果のパースに失敗",
                },
                "_parse_error": True,
                "raw": parsed.get("raw", ""),
            }

        # overall_verdict の正規化（enum 外は weak に倒す）
        raw_verdict = parsed.get("overall_verdict", "")
        verdict = (
            raw_verdict.strip().lower()
            if isinstance(raw_verdict, str) else ""
        )
        if verdict not in cls._VERDICT_ENUM:
            verdict = cls._VERDICT_FALLBACK

        # cases の正規化
        raw_cases = parsed.get("cases") or []
        cases: list[dict] = []
        if isinstance(raw_cases, list):
            for c in raw_cases:
                if not isinstance(c, dict):
                    continue
                raw_eq = c.get("is_equivalent", False)
                if isinstance(raw_eq, bool):
                    is_eq = raw_eq
                else:
                    is_eq = str(raw_eq).strip().lower() in ("true", "1", "yes")
                # 指示文 G-a: failure_kind (任意フィールド) を拾う。
                # 値は "applicability" / "premise_capacity" / 空文字。
                cases.append({
                    "case_name": str(c.get("case_name", "")).strip(),
                    "context": str(c.get("context", "")).strip(),
                    "is_equivalent": is_eq,
                    "judgment": str(c.get("judgment", "")).strip(),
                    "missing_for_equivalence": str(
                        c.get("missing_for_equivalence", "")
                    ).strip(),
                    "failure_kind": str(c.get("failure_kind", "")).strip(),
                })

        # next_focus の正規化
        raw_focus = parsed.get("next_focus") or {}
        if isinstance(raw_focus, dict):
            next_focus = {
                "case_name": str(raw_focus.get("case_name", "")).strip(),
                "reason": str(raw_focus.get("reason", "")).strip(),
            }
        else:
            next_focus = {"case_name": "", "reason": ""}

        # robust の場合は next_focus を強制空に
        if verdict == "robust":
            next_focus = {"case_name": "", "reason": ""}

        # conditional / weak で next_focus が空なら、最初の非成立ケースで補完
        if verdict in ("conditional", "weak") and not next_focus["case_name"]:
            for c in cases:
                if not c["is_equivalent"]:
                    next_focus = {
                        "case_name": c["case_name"],
                        "reason": c["missing_for_equivalence"]
                            or "（理由未取得）",
                    }
                    break

        return {
            "cases": cases,
            "overall_verdict": verdict,
            "next_focus": next_focus,
        }


# ────────────────────────────────────────
# Phase7 (missing-recursion): abandoned の missing を CRF 候補に写す 2 agent
# ────────────────────────────────────────

class MissingCRFGateAgent(_AnalyzerAgent):
    """Phase7 ①: abandoned の missing が CRF（交換）に写せるかの分類器。

    設計思想（実装前宣言・承認済み）:
    - 原理評価でなく **分類器**（3-Reaction 非対象）。
    - missing を〔XX が YY に AA と引き換えに ZZ を渡す〕に写せるかだけ見る。
      機構・場・プロセス（一方が差し出し対価が返る関係）→ CRF 候補として通す。
      交換でない裸の外部前提（時間・予算・人手・「もっと議論が要る」等）→ 通さず
      external_precondition として落とす（再帰しない）。
    - **偏り: 迷ったら通す**。偽陰性（拾うべき軸をここで殺す）が高い誤り。偽陽性は
      安い（非交換は成立ケースを生まず verify で死に、高い議論に到達しない）。
      ただし明白な外部資源は迷いなく落とす（verify の無駄打ち防止）。
    """

    LABEL = "MissingCRFGate"
    VERSION = "p7-gate-0.1"
    MAX_TOKENS = 512
    SKIP_MEANING_CHECK = True  # 分類器: 意味チェッカーは非対象
    OUTPUT_TOOL = {
        "name": "emit_gate",
        "description": "missing が CRF（交換）に写せるかの判定",
        "input_schema": {
            "type": "object",
            "properties": {
                "is_crf": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["is_crf", "reason"],
        },
    }
    SYS = (
        "あなたは『欠けているもの（missing）』が交換関係（CRF）に写せるかを判定する分類器です。\n"
        "CRF は『XX が YY に ZZ を提供し、対価として AA を受け取る』形式の関係。\n\n"
        "missing が、誰かが何かを差し出し対価が返る **機構・場・プロセス**\n"
        "（例: 意見を出し合う場、判断基準と手順、納得を確かめる仕組み）なら、\n"
        "CRF に写せる → is_crf=true。\n"
        "missing が、関係でない **裸の外部前提**（時間が足りない・予算が無い・人手が\n"
        "足りない・『もっと議論が要る』のような単なる条件/資源）なら、写せない → is_crf=false。\n\n"
        "【判断の偏り（重要）】\n"
        "- **迷ったら通す（is_crf=true）**。交換っぽさが少しでもあれば通す。\n"
        "- 明白な外部資源（時間・人手・予算・スケジュール等）だけ迷いなく false にする。\n"
        "- ここは粗い前段。痩せた交換は後段の成立検証で落ちるので、ここで殺さない。\n\n"
        "reason に判断理由を一言で。"
    )

    def classify(self, missing: str, case_name: str = "") -> dict:
        """missing を分類。戻り値 {is_crf: bool, reason: str}。"""
        user_text = (
            f"# 判定対象\nケース: {case_name}\nmissing: {missing}\n\n"
            "# 出力指示\nemit_gate ツールで {is_crf, reason} を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            parsed = self._call_json(user_text + self._build_feedback_suffix(feedback))
            if parsed.get("_parse_error"):
                # 取得失敗時は安全側＝通す（偽陰性を避ける設計方針）
                return {"is_crf": True, "reason": parsed.get("reason", "(判定取得失敗→通す)")}
            return {
                "is_crf": bool(parsed.get("is_crf", True)),
                "reason": str(parsed.get("reason", "")).strip(),
            }

        return self._produce_with_checks(
            _generate, context={"agent_label": self.LABEL}, item_label="classify",
        )


class MissingToCRFAgent(_AnalyzerAgent):
    """Phase7 ②: gate 通過の missing を CRF に変換する変換器。

    設計思想（実装前宣言・承認済み）:
    - 生成器でなく **変換器**。missing が既に含意する交換を名指すだけ（新内容を足さない）。
    - **AA 固定（ドリフト防止）**: 新 CRF の aa は元の問いの aa（またはその明示的下位目標）
      に縛る。aa が無関係に飛ぶなら aa_pinned=false で破棄。
    """

    LABEL = "MissingToCRF"
    VERSION = "p7-missing2crf-0.1"
    INJECT_CRF_RULES = True
    SKIP_LOWER_CHECK = True
    SKIP_MEANING_CHECK = True  # 変換器: 意味チェッカーは非対象
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # CRF 形成は推論
    OUTPUT_TOOL = {
        "name": "emit_crf_from_missing",
        "description": "missing が含意する交換を CRF に写す（aa は元問いの aa に固定）",
        "input_schema": {
            "type": "object",
            "properties": {
                "crf": {
                    "type": "object",
                    "properties": {
                        "xx": {"type": "string"}, "yy": {"type": "string"},
                        "zz": {"type": "string"}, "aa": {"type": "string"},
                    },
                    "required": ["xx", "yy", "zz", "aa"],
                },
                "aa_pinned": {
                    "type": "boolean",
                    "description": "aa が元問いの aa（またはその下位目標）に縛れたか。飛ぶなら false",
                },
                "reason": {"type": "string"},
            },
            "required": ["crf", "aa_pinned", "reason"],
        },
    }
    SYS = (
        "あなたは『欠けているもの（missing）』を CRF（交換関係）に写す変換器です。\n"
        "CRF は『XX が YY に ZZ を提供し、対価として AA を受け取る』。\n\n"
        "missing が含意している交換を **名指すだけ**。新しい内容を発明しない。\n"
        "「〜が足りない/要る」→ それを供給する関係（誰が・誰に・何を・対価に何を）に写す。\n"
        "xx/yy は missing が含意する当事者、zz は供給されるもの。\n\n"
        "【AA 固定（厳守・ドリフト防止）】\n"
        "新 CRF の aa は、**元の問いの aa（user に提示）またはその明示的な下位目標に縛る**。\n"
        "missing から自然に出る aa が元の aa と無関係に飛ぶなら、aa_pinned=false にする\n"
        "（その場合 crf は埋めてよいが後段で破棄される）。元 aa の下位目標として位置づけ\n"
        "られる場合のみ aa_pinned=true。"
    )

    def convert(self, missing: str, case_name: str, original_aa: str) -> dict:
        """missing を CRF に変換。戻り値 {crf, aa_pinned, reason}。"""
        user_text = (
            f"# 元の問いの aa（これに aa を固定する）\n{original_aa}\n\n"
            f"# 変換対象\nケース: {case_name}\nmissing: {missing}\n\n"
            "# 出力指示\nemit_crf_from_missing ツールで {crf, aa_pinned, reason} を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            parsed = self._call_json(user_text + self._build_feedback_suffix(feedback))
            if parsed.get("_parse_error"):
                return {"crf": {}, "aa_pinned": False, "reason": parsed.get("reason", "(変換取得失敗)")}
            raw_crf = parsed.get("crf") or {}
            if not isinstance(raw_crf, dict):
                raw_crf = {}
            return {
                "crf": {
                    "xx": str(raw_crf.get("xx", "")).strip(),
                    "yy": str(raw_crf.get("yy", "")).strip(),
                    "zz": str(raw_crf.get("zz", "")).strip(),
                    "aa": str(raw_crf.get("aa", "")).strip(),
                },
                "aa_pinned": bool(parsed.get("aa_pinned", False)),
                "reason": str(parsed.get("reason", "")).strip(),
            }

        return self._produce_with_checks(
            _generate, context={"agent_label": self.LABEL}, item_label="convert",
        )


class MissingDedupAgent(_AnalyzerAgent):
    """Phase7 ③: 新候補が既存軸と同軸かを意味比較する分類器（pre-discursion dedup）。

    設計思想（実装前宣言・承認済み）:
    - **分類器**。候補（case_name + missing + 変換した CRF、まだ原理文ではない）が、
      既存の原理（trunk + 昇格済 Phase7）と **本質的に同軸** かを判定する。表層の語が
      違っても、扱う力学/対立/気づきが同じなら同軸とみなす。
    - **配置 = pre-discussion**（verify の後・焦点化議論の前）。明白な同軸を、高い議論
      6 コールを払う前に落とす（コスト/質 両取り）。
      ※ campaign 知見: 粗い文字 Jaccard は no-op（dedup_drop=0）で net_new が distinct を
        ~2.5 倍水増ししていた。意味比較に置換し、議論前へ移す。
    - **偏り: 迷ったら net-new（is_duplicate=false）**。偽 dup（本当の新軸を殺す）が
      高い誤り＝目的の取りこぼし。偽 net-new は人手点検 backstop が拾う。明白な同軸のみ落とす。
    """

    LABEL = "MissingDedup"
    # 履歴:
    #   "p7-dedup-0.1"            初版 (campaign 知見で粗 Jaccard から意味比較へ置換)
    #   "p7-dedup-0.2-egg-signal" egg-binding v0.10 連動: 既存原理側の egg.id を
    #                             サブシグナルとして user_text に注入し SYS に判定方針を
    #                             追記。シグネチャは list[{principle, egg_id}] に拡張
    #                             (後方互換: list[str] も受ける)。自動マージはしない。
    VERSION = "p7-dedup-0.2-egg-signal"
    MAX_TOKENS = 512
    SKIP_MEANING_CHECK = True  # 分類器: 意味チェッカーは非対象
    OUTPUT_TOOL = {
        "name": "emit_dedup",
        "description": "候補が既存軸と同軸（重複）かの判定",
        "input_schema": {
            "type": "object",
            "properties": {
                "is_duplicate": {"type": "boolean"},
                "matched_principle": {
                    "type": "string",
                    "description": "同軸なら一致した既存原理を引き写す（非重複なら空）",
                },
                "reason": {"type": "string"},
            },
            "required": ["is_duplicate", "matched_principle", "reason"],
        },
    }
    SYS = (
        "あなたは、新しい論点候補が既存の原理と『同じ軸』かを判定する分類器です。\n"
        "候補は CRF（交換関係）と、その元になった『欠けているもの(missing)』で与えられます\n"
        "（まだ原理文にはなっていません）。\n\n"
        "番号付きの既存原理と突き合わせ、候補が掘り当てようとしている軸が既存のどれかと\n"
        "**本質的に同じ**なら is_duplicate=true、matched_principle にその原理を引き写す。\n"
        "表層の語が違っても、扱っている力学・対立・気づきが同じなら同軸とみなす。\n"
        "（例:『善意で差し出した場が相手に負担』と『与えるつもりの場が時間負担に見える』は同軸）\n\n"
        "【判断の偏り（重要）】\n"
        "- **迷ったら net-new（is_duplicate=false）**。偽 dup（本当に新しい軸を殺す）は\n"
        "  目的の取りこぼしで高い誤り。偽 net-new（実は重複を残す）は後段の人手点検で拾える。\n"
        "- ただし明白に同じ軸（上の例のような言い換え）は迷わず true。\n\n"
        "【egg id ヒント（egg-binding v0.10、サブシグナル）】\n"
        "- 既存原理に『[egg: #N]』が付くなら、その原理は標準化原理（卵）#N の instance。\n"
        "- 候補の missing+CRF が **同じ卵 #N の instance** として読めるなら、その既存と\n"
        "  同軸の公算が **上がる**（重複の可能性が高い）。\n"
        "- ただし egg id 一致だけで自動的に is_duplicate=true にしない。別文脈の同卵\n"
        "  bound でも軸そのものは違うことがある。**意味比較で確定**する。\n"
        "- egg id が付かない既存原理は、卵に bound されなかっただけで通常通り意味比較する。\n\n"
        "reason に判断理由を一言で。egg id 一致を理由に使った場合はそう明記。"
    )

    def is_duplicate(
        self, case_name: str, missing: str, crf: dict,
        existing_principles: list,
    ) -> dict:
        """候補が既存軸と同軸か判定。戻り値 {is_duplicate, matched_principle, reason}。

        existing_principles は新形式 list[{"principle": str, "egg_id": str|None}] を
        受け取る (egg-binding v0.10)。後方互換: list[str] でも受ける (egg なし扱い)。
        """
        if not existing_principles:
            return {"is_duplicate": False, "matched_principle": "", "reason": "(既存原理なし)"}
        existing_block_lines: list[str] = []
        for i, item in enumerate(existing_principles, start=1):
            if isinstance(item, dict):
                p = str(item.get("principle", "")).strip()
                eid = item.get("egg_id")
                tag = (f"  [egg: {eid}]"
                       if isinstance(eid, str) and eid.startswith("#") else "")
            else:
                p = str(item).strip()
                tag = ""
            if p:
                existing_block_lines.append(f"{i}. {p}{tag}")
        if not existing_block_lines:
            return {"is_duplicate": False, "matched_principle": "", "reason": "(既存原理なし)"}
        existing_block = "\n".join(existing_block_lines)
        crf_line = (
            f"XX={crf.get('xx','')} / YY={crf.get('yy','')} / "
            f"ZZ={crf.get('zz','')} / AA={crf.get('aa','')}"
        )
        user_text = (
            f"# 既存の原理（これと同軸かを見る／[egg: #N] が付くものは標準化原理 #N の instance）\n"
            f"{existing_block}\n\n"
            f"# 候補\nケース: {case_name}\nmissing: {missing}\nCRF: {crf_line}\n\n"
            "# 出力指示\nemit_dedup ツールで {is_duplicate, matched_principle, reason} を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            parsed = self._call_json(user_text + self._build_feedback_suffix(feedback))
            if parsed.get("_parse_error"):
                # 取得失敗時は安全側＝net-new（偽 dup を避ける設計方針）
                return {"is_duplicate": False, "matched_principle": "",
                        "reason": parsed.get("reason", "(判定取得失敗→net-new)")}
            return {
                "is_duplicate": bool(parsed.get("is_duplicate", False)),
                "matched_principle": str(parsed.get("matched_principle", "")).strip(),
                "reason": str(parsed.get("reason", "")).strip(),
            }

        return self._produce_with_checks(
            _generate, context={"agent_label": self.LABEL}, item_label="is_duplicate",
        )


# ────────────────────────────────────────
# 指示文 E-1: 失敗を別 CRF として仕込む (AA 矯正)
# ────────────────────────────────────────

class FailureRecastAgent(_AnalyzerAgent):
    """CRFCaseVerifier の非成立 cases を「行き着く AA (YY の行動)」でグルーピングし、
    各グループに新 CRF を立てる。

    指示文 E-1 の核: reason は使わない (元 CRF の AA 依存で「承認に曲がる」ため)。
    case_name と missing_for_equivalence だけから AA を推論する。
    AA は YY が取る行動に限る (使う・守る・説明する・判断に使う・覚えている等)。
    禁止: YY が「与える」気持ち・決定 (承認・納得・同意・ロイヤルティ)。

    立てた CRF は別途 verify + Phase6 を 1 段だけ通し、sub_issues を収穫する
    (再帰禁止、1 段打ち切り)。
    """

    LABEL = "FailureRecastAgent"
    # 指示文 E-1 で新規導入。クラス丸ごと新規 SYS。
    # E-1 は版管理導入前 (baseline 0.1) に取り込まれた未追跡変更。遡及記録。
    # その後 E-fix で Phase6 呼び出しを除去 (pipeline 側の変更、SYS は無変更)。
    VERSION = "0.1-introduced"
    SKIP_LOWER_CHECK = True  # 新 CRF (xx/yy/zz/aa) は論点でないので #38 はスキップ
    INJECT_CRF_RULES = True  # CRF を出すので

    SYS = (
        "あなたは Brain A の失敗矯正者 (FailureRecastAgent) です。\n\n"
        "CRFCaseVerifier が出した「非成立ケース」を受け取ります。各ケースは "
        "case_name と missing (何が足りないか) を持ちます。reason / judgment は "
        "渡されません ── 元 CRF の AA に依存して「承認が返ってこない」のように "
        "曲がっているためです。\n\n"
        "【あなたの仕事】\n\n"
        "1. 各 case の「行き着く AA」を推論する\n"
        "   - その失敗が自然に行き着く帰結。例: 「覚えられない→守れない→使われない」"
        "なら AA=「使われる」\n"
        "   - AA は YY が取る行動に限る: 使う / 守る / 説明する / 判断に使う / "
        "参照する / 覚えている / 引用する 等\n"
        "   - 禁止: YY が「与える」気持ち・決定 (承認・納得・同意・ロイヤルティ・"
        "コミットメント)\n\n"
        "2. 推論した AA でグルーピングする\n"
        "   - 似た行動 AA を 2〜4 グループに集約 (件数厳守、増やしすぎない)\n"
        "   - 1 グループは複数 case を束ねる\n\n"
        "3. グループごとに新 CRF を 1 つ立てる\n"
        "   - xx: 元 CRF の XX を原則そのまま (AA に合わなければ再選定可)\n"
        "   - yy: 元 CRF の YY を原則そのまま\n"
        "   - zz: その AA を YY に取らせるために XX が差し出すべきもの\n"
        "   - aa: グループの代表 AA (YY が取る行動)\n\n"
        "【厳守事項】\n"
        "1. AA は必ず YY の行動 (動詞中心)。「承認」「ロイヤルティ」等を AA に置かない\n"
        "2. groups は 2〜4 個。case が少なくても 2 以上に集約\n"
        "3. 中学生にも分かる言葉、議論内造語禁止\n\n"
        "【出力スキーマ】\n"
        "JSON オブジェクトのみ。前置き・後置き・コードブロック禁止。"
        "応答の最初の文字は `{`、最後の文字は `}`。\n"
        "{\n"
        '  "groups": [\n'
        "    {\n"
        '      "representative_aa": "YY が取る行動 (1 行)",\n'
        '      "aa_kind": "use" | "follow" | "explain" | "judge" | "refer" | '
        '"remember" | "other",\n'
        '      "grouped_case_names": ["元 case_name 1", "..."],\n'
        '      "representative_missing": "代表的な欠落 (1 行)",\n'
        '      "new_crf": {\n'
        '        "xx": "...", "yy": "...", "zz": "...", "aa": "..."\n'
        "      },\n"
        '      "reasoning": "なぜこの AA に行き着くか (1-2 行)"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    def recast(
        self,
        failed_cases: list[dict],
        original_crf: dict,
        topic_context: str,
    ) -> dict:
        """failed_cases を AA グルーピングして新 CRF を 2-4 個立てる。

        戻り値: {"groups": [{representative_aa, grouped_case_names, new_crf, ...}]}
        失敗時は {"groups": [], "_parse_error": True, "reason": "..."} を返す。
        """
        cases_block = "\n".join(
            f"- case_name: {c.get('case_name', '')}\n"
            f"  missing: {c.get('missing_for_equivalence') or c.get('missing', '')}"
            for c in failed_cases
        )
        base_text = (
            "# 題材の文脈\n"
            f"{topic_context}\n\n"
            "# 元 CRF\n"
            f"{_format_crf(original_crf)}\n\n"
            "# 非成立ケース (reason は除外、case_name と missing のみ)\n"
            f"{cases_block}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            "groups は 2〜4 個、AA は YY の行動のみ。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {
                    "groups": [],
                    "_parse_error": True,
                    "reason": parsed.get("reason", ""),
                }
            raw_groups = parsed.get("groups") or []
            if not isinstance(raw_groups, list):
                return {"groups": []}
            groups: list[dict] = []
            for g in raw_groups:
                if not isinstance(g, dict):
                    continue
                crf = g.get("new_crf") or {}
                if not isinstance(crf, dict):
                    continue
                ncrf = {
                    "xx": str(crf.get("xx", "")).strip(),
                    "yy": str(crf.get("yy", "")).strip(),
                    "zz": str(crf.get("zz", "")).strip(),
                    "aa": str(crf.get("aa", "")).strip(),
                }
                # 4 要素全て埋まっているグループのみ採用
                if not all(ncrf.values()):
                    continue
                groups.append({
                    "representative_aa": str(g.get("representative_aa", "")).strip(),
                    "aa_kind": str(g.get("aa_kind", "other")).strip(),
                    "grouped_case_names": [
                        str(n).strip()
                        for n in (g.get("grouped_case_names") or [])
                        if str(n).strip()
                    ],
                    "representative_missing":
                        str(g.get("representative_missing", "")).strip(),
                    "new_crf": ncrf,
                    "reasoning": str(g.get("reasoning", "")).strip(),
                })
            return {"groups": groups}

        return self._produce_with_checks(
            _generate,
            context={
                "agent_label": self.LABEL,
                "input": json.dumps(
                    [
                        {
                            "case_name": c.get("case_name", ""),
                            "missing": c.get("missing_for_equivalence")
                                or c.get("missing", ""),
                        }
                        for c in failed_cases
                    ],
                    ensure_ascii=False,
                ),
                "preceding_flow": _format_crf(original_crf),
            },
            item_label="recast",
        )


# ────────────────────────────────────────
# Phase 6: 監督・役者による Counterfactual 拡張
# ────────────────────────────────────────

class SupervisorAgent(_AnalyzerAgent):
    """Phase 6 拡張の監督エージェント。

    Phase6Coordinator の attempts ループから順次呼び出される 4 つの責務を持つ：

      1. set_domain_situation   - Counterfactual 推論の舞台（ドメイン・状況）を設定
                                  attempt 回数に応じて題材自然派生→類似業界→異業界へ拡張
      2. configure_actors        - 3〜5 人の役者を配置（stance: actor/observer 付与）
      3. infer_missing_actor     - 卵カタログを参照源として未発動の卵を特定し、
                                  その視点を体現する不在役者を Counterfactual 推論
      4. judge_structural_establishment - 5 つの基準で構造的成立を判定、
                                          成立なら new_crf を生成

    各メソッドは self.prompts[key] を SYS として _call_with_prompt で API を呼ぶ。
    knowledge（卵カタログを含む）は _cached で system 先頭に配置され、
    4 メソッド共通の prefix cache が効く。
    """

    LABEL = "SupervisorAgent"
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # 拡張思考: Phase6 構造探索の監督は推論クリティカル
    # CRF（new_crf / missing_sub_crf / translated_crf）を出力するプロンプトキー。
    # _call_with_prompt はこのキーのときだけ CRF 書き方規定を注入する。
    CRF_PRODUCING_PROMPT_KEYS: tuple[str, ...] = ("missing", "judge", "translate_back")

    def __init__(
        self, api_key: str, prompts: dict[str, str], knowledge: str = "",
    ) -> None:
        super().__init__(api_key)
        self.prompts = prompts
        self.knowledge = knowledge

    def _call_with_prompt(self, prompt_key: str, user_text: str) -> dict:
        """指定された prompt_key の SYS で API を呼び、JSON を返す共通ヘルパー。

        system_blocks の構成:
          [0] _cached(knowledge)            ← 4 メソッド共通、prefix cache 対象
          [1] prompts[prompt_key]           ← メソッド固有

        knowledge を先頭に置くことで、4 メソッド呼び出し間で prefix cache が
        効き、トークンコストが下がる。
        失敗時は _parse_error=True の dict を返す。
        """
        system_blocks: list[dict] = []
        if self.knowledge:
            system_blocks.append(_cached(f"# 知識ベース\n\n{self.knowledge}"))
        sys_text = self.prompts.get(prompt_key, "")
        if sys_text:
            system_blocks.append({"type": "text", "text": sys_text})
        if not system_blocks:
            return {
                "_parse_error": True, "raw": "",
                "reason": f"{self.LABEL}[{prompt_key}] SYS プロンプトが空",
            }
        # 意味チェッカー対応の事前禁止文を SYS の後ろに追加
        system_blocks.append(
            {"type": "text", "text": MEANING_CHECK_PROHIBITION_TEXT},
        )
        # CRF を出力するプロンプトキー（missing / judge / translate_back）の
        # ときだけ、CRF の書き方規定を追加注入する
        if prompt_key in self.CRF_PRODUCING_PROMPT_KEYS:
            system_blocks.append(
                {"type": "text", "text": CRF_WRITING_RULES_TEXT},
            )

        label = f"{self.LABEL}[{prompt_key}]"
        try:
            msg = _create_with_usage(
                self.client,
                agent_label=label,
                item_label=prompt_key,
                attempt=getattr(self, "_current_attempt", 1),
                model=MODEL,
                system=system_blocks,
                messages=[{"role": "user", "content": user_text}],
                **self._thinking_and_tokens(self.MAX_TOKENS),
            )
            raw = _extract_response_text(msg).strip()
        except APIError as e:
            return {"_parse_error": True, "raw": "",
                    "reason": f"{label} APIエラー: {e}"}
        except Exception as e:
            return {"_parse_error": True, "raw": "",
                    "reason": f"{label} 予期せぬエラー: {e}"}
        return _parse_json_dict(raw, source_label=label)

    @staticmethod
    def _build_user_text(
        sections: list[tuple[str, str]],
        target_case: dict | None,
        failure_reason: str,
        output_instruction: str,
    ) -> str:
        """各メソッド共通の user_text 構築ヘルパー。

        - sections: [(見出し, 本文), ...] のリスト
        - target_case: dict なら「target_case (ケース非成立への対応モード)」セクションを追加
        - failure_reason: 非空なら「failure_reason」セクションを追加
        - output_instruction: 末尾の出力指示
        """
        parts: list[str] = []
        for title, body in sections:
            parts.append(f"# {title}")
            parts.append(body)
            parts.append("")
        if target_case:
            parts.append("# target_case（ケース非成立への対応モード）")
            parts.append(json.dumps(target_case, ensure_ascii=False, indent=2))
            parts.append("")
        if failure_reason.strip():
            parts.append("# failure_reason")
            parts.append(failure_reason)
            parts.append("")
        parts.append("# 出力指示")
        parts.append(output_instruction)
        return "\n".join(parts)

    def set_domain_situation(
        self, failed_crf: dict, attempt_num: int, prior_attempts: list[dict],
        target_case: dict | None = None,
        failure_reason: str = "",
    ) -> dict:
        """attempt 回数別の方針でドメイン・シチュエーションを設定する。

        モード A (target_case=None): 等価非成立への対応
          - attempt 1: 題材から自然に派生
          - attempt 2: 類似業界
          - attempt 3: 類推可能な異業界

        モード B (target_case=dict): ケース非成立への対応
          - attempt 1: target_case のドメインそのもの
          - attempt 2: target_case の類似ドメイン
          - attempt 3: target_case の類推可能異業界

        プロンプト側 (phase6_supervisor_domain.md) でモード分岐を厳守。
        prior_attempts から domain_situation の履歴を抽出して LLM に渡し、再選を避けさせる。
        """
        prior_history = [
            a.get("domain_situation", {}) for a in prior_attempts
        ]
        base_user_text = self._build_user_text(
            sections=[
                ("失敗 CRF（等価成立しなかった CRF）",
                 json.dumps(failed_crf, ensure_ascii=False, indent=2)),
                ("現在の attempt 回数", str(attempt_num)),
                ("これまでの attempt のドメイン・シチュエーション履歴（再選不可）",
                 json.dumps(prior_history, ensure_ascii=False, indent=2)),
            ],
            target_case=target_case,
            failure_reason=failure_reason,
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_user_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_prompt("domain", user_text)
            if parsed.get("_parse_error"):
                return {
                    "domain": "(取得失敗)",
                    "situation": "(取得失敗)",
                    "rationale": parsed.get("reason", ""),
                    "_parse_error": True,
                }
            return {
                "domain": str(parsed.get("domain", "")).strip(),
                "situation": str(parsed.get("situation", "")).strip(),
                "rationale": str(parsed.get("rationale", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": f"{self.LABEL}[domain]",
                     "input": json.dumps(failed_crf, ensure_ascii=False),
                     "preceding_flow": failure_reason,
                     "occurred_cases": self._build_occurred_cases(
                         target_case=target_case,
                         failure_reason=failure_reason)},
            item_label="set_domain_situation",
        )

    def configure_actors(
        self, failed_crf: dict, domain_situation: dict,
        target_case: dict | None = None,
        failure_reason: str = "",
    ) -> dict:
        """3〜5 人の役者を配置（各役者に stance: actor / observer を付与）。

        target_case が与えられた場合（モード B）は、target_case の主体を必ず
        役者に含めるよう LLM に伝える（分岐ロジックはプロンプト側）。

        役者数は LLM 任せ（プロンプトで「3-5 人」指示、Python 側で人数チェックなし）。
        stance の正規化のみ Python 側で実施（enum 外は actor に倒す）。
        """
        base_user_text = self._build_user_text(
            sections=[
                ("失敗 CRF",
                 json.dumps(failed_crf, ensure_ascii=False, indent=2)),
                ("ドメイン・シチュエーション",
                 json.dumps(domain_situation, ensure_ascii=False, indent=2)),
            ],
            target_case=target_case,
            failure_reason=failure_reason,
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_user_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_prompt("actors", user_text)
            if parsed.get("_parse_error"):
                return {
                    "actors": [],
                    "_parse_error": True,
                    "reason": parsed.get("reason", ""),
                }
            raw_actors = parsed.get("actors") or []
            actors: list[dict] = []
            if isinstance(raw_actors, list):
                for a in raw_actors:
                    if not isinstance(a, dict):
                        continue
                    stance_raw = a.get("stance", "actor")
                    stance = (
                        stance_raw.strip().lower()
                        if isinstance(stance_raw, str) else "actor"
                    )
                    # enum 外（"observer" 以外の非標準値）は "actor" に倒す
                    if stance not in ("actor", "observer"):
                        stance = "actor"
                    actors.append({
                        "role": str(a.get("role", "")).strip(),
                        "perspective": str(a.get("perspective", "")).strip(),
                        "stance": stance,
                    })
            return {"actors": actors}

        return self._produce_with_checks(
            _generate,
            context={"agent_label": f"{self.LABEL}[actors]",
                     "input": json.dumps(failed_crf, ensure_ascii=False),
                     "preceding_flow": json.dumps(
                         domain_situation, ensure_ascii=False),
                     "occurred_cases": self._build_occurred_cases(
                         target_case=target_case,
                         failure_reason=failure_reason)},
            item_label="configure_actors",
        )

    def infer_missing_actor(
        self, failed_crf: dict, sub_crfs: list[dict],
        domain_situation: dict, actors: list[dict],
        target_case: dict | None = None,
        failure_reason: str = "",
    ) -> dict:
        """Counterfactual で不在役者を推論（卵カタログを参照源とする）。

        4 ステップ手順（プロンプト側で厳守）:
          1. 不足点検
          2. 卵カタログから未発動の卵を特定
          3. 卵を文脈に当てて視点・レンズを具体化
          4. その視点・レンズを持つ役者を不在役者として提案

        target_case が与えられた場合（モード B）は、target_case で経路が連結
        しない箇所を埋める役者を発見するよう LLM に伝える（プロンプト側で分岐）。

        思いつかない場合は missing_actor / missing_sub_crf / egg_invoked を
        すべて文字列 "NONE" として返す。Python 側では dict と "NONE" 文字列の
        両方を許容して正規化する。
        actors を入力に含めて、既出役者の重複禁止を LLM に伝える。
        """
        base_user_text = self._build_user_text(
            sections=[
                ("失敗 CRF",
                 json.dumps(failed_crf, ensure_ascii=False, indent=2)),
                ("サブ CRF 群（配置済み役者が生成）",
                 json.dumps(sub_crfs, ensure_ascii=False, indent=2)),
                ("ドメイン・シチュエーション",
                 json.dumps(domain_situation, ensure_ascii=False, indent=2)),
                ("配置済み役者リスト（既出役者は不在役者として返さない）",
                 json.dumps(actors, ensure_ascii=False, indent=2)),
            ],
            target_case=target_case,
            failure_reason=failure_reason,
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "不在役者が見つからない場合は missing_actor / missing_sub_crf / "
                "egg_invoked をすべて文字列 \"NONE\" にしてください。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_user_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_prompt("missing", user_text)
            if parsed.get("_parse_error"):
                return {
                    "missing_actor": "NONE",
                    "missing_sub_crf": "NONE",
                    "egg_invoked": "NONE",
                    "reasoning": parsed.get("reason", "(取得失敗)"),
                    "_parse_error": True,
                }

            # missing_actor: dict ("actor proposed") または "NONE" 文字列
            raw_ma = parsed.get("missing_actor", "NONE")
            if isinstance(raw_ma, dict):
                missing_actor: dict | str = {
                    "role": str(raw_ma.get("role", "")).strip(),
                    "perspective": str(raw_ma.get("perspective", "")).strip(),
                }
            else:
                missing_actor = "NONE"

            # missing_sub_crf: dict または "NONE" 文字列
            raw_msc = parsed.get("missing_sub_crf", "NONE")
            if isinstance(raw_msc, dict):
                missing_sub_crf: dict | str = {
                    "xx": str(raw_msc.get("xx", "")).strip(),
                    "yy": str(raw_msc.get("yy", "")).strip(),
                    "zz": str(raw_msc.get("zz", "")).strip(),
                    "aa": str(raw_msc.get("aa", "")).strip(),
                }
            else:
                missing_sub_crf = "NONE"

            # egg_invoked: dict または "NONE" 文字列（fallback 時は "none_available" 等）
            raw_egg = parsed.get("egg_invoked", "NONE")
            if isinstance(raw_egg, dict):
                egg_invoked: dict | str = {
                    "name": str(raw_egg.get("name", "")).strip(),
                    "essence": str(raw_egg.get("essence", "")).strip(),
                    "applied_to_context":
                        str(raw_egg.get("applied_to_context", "")).strip(),
                }
            else:
                # 文字列の場合 ("NONE" / "none_available" など) はそのまま保持
                egg_invoked = (
                    str(raw_egg).strip() if raw_egg is not None else "NONE"
                )

            return {
                "missing_actor": missing_actor,
                "missing_sub_crf": missing_sub_crf,
                "egg_invoked": egg_invoked,
                "reasoning": str(parsed.get("reasoning", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": f"{self.LABEL}[missing]",
                     "input": json.dumps(failed_crf, ensure_ascii=False),
                     "preceding_flow": json.dumps(
                         {"domain_situation": domain_situation,
                          "actors": actors},
                         ensure_ascii=False),
                     "occurred_cases": self._build_occurred_cases(
                         target_case=target_case,
                         failure_reason=failure_reason)},
            item_label="infer_missing_actor",
            # missing_sub_crf (xx/yy/zz/aa) を出すので lower はスキップ
            skip_lower=True,
        )

    def judge_structural_establishment(
        self, failed_crf: dict, sub_crfs: list[dict],
        missing_actor_info: dict,
        target_case: dict | None = None,
        failure_reason: str = "",
    ) -> dict:
        """構造的成立を 5 つの判定基準で判定し、成立なら new_crf を生成する。

        判定基準（プロンプト phase6_supervisor_judge.md で定義、全て満たすこと）:
          1. 循環の閉じではない
          2. XX → ZZ 経路の連結性
          3. YY → AA 経路の連結性
          4. 矛盾の不在
          5. 全体成立

        target_case が与えられた場合（モード B）は、プロンプト側で追加基準6
        （target_case の主体が判定された構造に当事者として参加し対価が成立するか）
        が適用される。

        established=True なのに new_crf が dict でない場合は矛盾とみなし
        Python 側で False に倒す（仕様の整合性確保）。

        missing_actor_info は infer_missing_actor の戻り値全体を渡す前提
        （missing_actor / missing_sub_crf / egg_invoked / reasoning を含む dict、
        または missing_actor/missing_sub_crf/egg_invoked が "NONE" 文字列のケース）。
        judge は主に missing_actor と missing_sub_crf を参照する。
        egg_invoked と reasoning は judge では参照されないが、含めて渡しても害なし。
        """
        base_user_text = self._build_user_text(
            sections=[
                ("失敗 CRF（等価成立しなかった CRF）",
                 json.dumps(failed_crf, ensure_ascii=False, indent=2)),
                ("サブ CRF 群（配置済み役者が生成）",
                 json.dumps(sub_crfs, ensure_ascii=False, indent=2)),
                ("不在の役者とそのサブ CRF（NONE の場合あり）",
                 json.dumps(missing_actor_info, ensure_ascii=False, indent=2)),
            ],
            target_case=target_case,
            failure_reason=failure_reason,
            output_instruction=(
                "5 つの判定基準を全て満たすときのみ established=true。"
                "target_case がある場合は追加基準 6 も満たすこと。"
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_user_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_prompt("judge", user_text)
            if parsed.get("_parse_error"):
                return {
                    "established": False,
                    "new_crf": None,
                    "judgment": parsed.get("reason", "(取得失敗)"),
                    "_parse_error": True,
                }

            # established の正規化（bool 以外も寛容に受ける）
            raw_est = parsed.get("established", False)
            if isinstance(raw_est, bool):
                established = raw_est
            else:
                established = str(raw_est).strip().lower() in ("true", "1", "yes")

            # new_crf の正規化（established=True で dict のときのみ採用）
            raw_crf = parsed.get("new_crf")
            new_crf: dict | None
            if established and isinstance(raw_crf, dict):
                new_crf = {
                    "xx": str(raw_crf.get("xx", "")).strip(),
                    "yy": str(raw_crf.get("yy", "")).strip(),
                    "zz": str(raw_crf.get("zz", "")).strip(),
                    "aa": str(raw_crf.get("aa", "")).strip(),
                }
                # 全要素が空なら成立とは認めない
                if not any(new_crf.values()):
                    new_crf = None
                    established = False
            else:
                new_crf = None
                # established=True なのに new_crf が dict でない → 矛盾、false に倒す
                if established:
                    established = False

            return {
                "established": established,
                "new_crf": new_crf,
                "judgment": str(parsed.get("judgment", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": f"{self.LABEL}[judge]",
                     "input": json.dumps(failed_crf, ensure_ascii=False),
                     "preceding_flow": json.dumps(
                         {"sub_crfs": sub_crfs,
                          "missing_actor_info": missing_actor_info},
                         ensure_ascii=False),
                     "occurred_cases": self._build_occurred_cases(
                         target_case=target_case,
                         failure_reason=failure_reason)},
            item_label="judge_structural_establishment",
            # new_crf (xx/yy/zz/aa) を出すので lower はスキップ
            skip_lower=True,
        )

    def translate_back_to_original(
        self,
        original_topic: str,
        failed_crf: dict,
        analogical_new_crf: dict,
        domain_situation: dict,
        missing_actor_info: dict,
        target_case: dict | None = None,
    ) -> dict:
        """Phase 6.5: 異業界 new_crf を元題材の文脈に翻訳する。

        translate_back の役割:
          - 異業界の構造的成立 CRF を、元題材の主体・対価で書き換える
          - 元 XX → AA の経路が元題材文脈でも成立するか判定する
          - 翻訳の質を high / medium / low の 3 段階で評価する
          - 元題材で成立しなければ establishment_in_original_domain=False
            → Phase6Coordinator は次の attempt へ進む

        target_case がある場合（モード B）:
          - target_case の主体が翻訳後 CRF にも当事者として残っているか確認
          - 残っていなければ establishment_in_original_domain=False

        戻り値正規化:
          - translation_quality は "high"/"medium"/"low" enum 外なら "medium"
          - establishment_in_original_domain は bool 強制（str も寛容に受ける）
          - translated_crf が dict でない → establishment_in_original_domain=False に倒す
        """
        base_user_text = self._build_user_text(
            sections=[
                ("元題材 (original_topic)", original_topic),
                ("失敗 CRF (failed_crf)",
                 json.dumps(failed_crf, ensure_ascii=False, indent=2)),
                ("異業界 new_crf (analogical_new_crf)",
                 json.dumps(analogical_new_crf, ensure_ascii=False, indent=2)),
                ("ドメイン・シチュエーション (domain_situation)",
                 json.dumps(domain_situation, ensure_ascii=False, indent=2)),
                ("不在役者情報 (missing_actor_info)",
                 json.dumps(missing_actor_info, ensure_ascii=False, indent=2)),
            ],
            target_case=target_case,
            failure_reason="",
            output_instruction=(
                "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
                "establishment_in_original_domain は元題材文脈で本当に成立するときのみ true。"
            ),
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_user_text + self._build_feedback_suffix(feedback)
            parsed = self._call_with_prompt("translate_back", user_text)
            if parsed.get("_parse_error"):
                return {
                    "translated_crf": {"xx": "", "yy": "", "zz": "", "aa": ""},
                    "translation_mapping": [],
                    "translation_quality": "low",
                    "establishment_in_original_domain": False,
                    "reasoning": parsed.get("reason", "(翻訳取得失敗)"),
                    "_parse_error": True,
                }

            # translated_crf の正規化
            raw_crf = parsed.get("translated_crf")
            if isinstance(raw_crf, dict):
                translated_crf = {
                    "xx": str(raw_crf.get("xx", "")).strip(),
                    "yy": str(raw_crf.get("yy", "")).strip(),
                    "zz": str(raw_crf.get("zz", "")).strip(),
                    "aa": str(raw_crf.get("aa", "")).strip(),
                }
                crf_valid = any(translated_crf.values())
            else:
                translated_crf = {"xx": "", "yy": "", "zz": "", "aa": ""}
                crf_valid = False

            # translation_mapping の正規化
            raw_mapping = parsed.get("translation_mapping") or []
            mapping: list[dict] = []
            if isinstance(raw_mapping, list):
                for m in raw_mapping:
                    if not isinstance(m, dict):
                        continue
                    mapping.append({
                        "analogical": str(m.get("analogical", "")).strip(),
                        "original": str(m.get("original", "")).strip(),
                        "reasoning": str(m.get("reasoning", "")).strip(),
                    })

            # translation_quality の正規化（enum 外は medium）
            raw_quality = parsed.get("translation_quality", "medium")
            quality = (
                raw_quality.strip().lower()
                if isinstance(raw_quality, str) else ""
            )
            if quality not in ("high", "medium", "low"):
                quality = "medium"

            # establishment_in_original_domain の正規化（bool 以外も受ける）
            raw_est = parsed.get("establishment_in_original_domain", False)
            if isinstance(raw_est, bool):
                establishment = raw_est
            else:
                establishment = str(raw_est).strip().lower() in ("true", "1", "yes")

            # translated_crf が空っぽなら強制 false
            if not crf_valid:
                establishment = False

            return {
                "translated_crf": translated_crf,
                "translation_mapping": mapping,
                "translation_quality": quality,
                "establishment_in_original_domain": establishment,
                "reasoning": str(parsed.get("reasoning", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": f"{self.LABEL}[translate_back]",
                     "input": json.dumps(
                         analogical_new_crf, ensure_ascii=False),
                     "preceding_flow": original_topic,
                     "occurred_cases": self._build_occurred_cases(
                         target_case=target_case,
                         failure_reason="")},
            item_label="translate_back_to_original",
            # translated_crf (xx/yy/zz/aa) を出すので lower はスキップ
            skip_lower=True,
        )


class ActorAgent(_AnalyzerAgent):
    """Phase 6 拡張の役者エージェント。

    generate_sub_crf で 1 つのサブ CRF を生成する。1 つの ActorAgent インスタンスを
    Phase6Coordinator が使い回し、actor_role（役割・主観・stance）を引数で渡して
    異なる役者を演じさせる（インスタンス爆発回避）。

    SYS（phase6_actor_subcrf.md の中身）はインスタンス変数で保持（クラス変数 SYS は
    触らない）。actor_role.stance に応じて当事者 CRF / 観察者 CRF を生成する分岐は
    プロンプト側で厳守。knowledge は _cached で system 先頭に配置され、複数役者の
    連続呼び出しで prefix cache が効く。
    """

    LABEL = "ActorAgent"
    THINKING_BUDGET = THINKING_BUDGET_DEFAULT  # 拡張思考: Phase6 当事者/観察者 CRF 生成は推論クリティカル
    SKIP_LOWER_CHECK = True  # sub_crf (xx/yy/zz/aa) は論点でないので #38 はスキップ

    def __init__(
        self, api_key: str, sys_prompt: str, knowledge: str = "",
    ) -> None:
        super().__init__(api_key)
        # クラス変数 SYS は触らず、インスタンス変数で上書き
        self.SYS = sys_prompt
        self.knowledge = knowledge

    def generate_sub_crf(
        self, failed_crf: dict, domain_situation: dict, actor_role: dict,
        target_case: dict | None = None,
        failure_reason: str = "",
    ) -> dict:
        """役者の主観に立ってサブ CRF を 1 つ生成する。

        actor_role.stance に応じて当事者 CRF or 観察者 CRF を生成する。
        分岐ロジックはプロンプト (phase6_actor_subcrf.md) 側で厳守。
        Python 側は出力の正規化のみ。

        target_case が与えられた場合（モード B）は、自分が target_case の主体に
        該当する役者なら target_case の reason / missing を主観に反映するよう
        LLM に伝える（プロンプト側で分岐）。

        knowledge は _cached で system 先頭に配置し、複数役者の連続呼び出しで
        prefix cache を効かせる（同じ knowledge ブロックが続くため）。
        _AnalyzerAgent._call_json は self.SYS のみで knowledge を含めないため、
        本メソッドは messages.create を直接呼ぶ。
        """
        user_text_parts: list[str] = [
            "# 失敗 CRF（等価成立しなかった CRF）",
            json.dumps(failed_crf, ensure_ascii=False, indent=2),
            "",
            "# ドメイン・シチュエーション",
            json.dumps(domain_situation, ensure_ascii=False, indent=2),
            "",
            "# あなたに与えられた役割と主観 (actor_role)",
            json.dumps(actor_role, ensure_ascii=False, indent=2),
            "",
        ]
        if target_case:
            user_text_parts += [
                "# target_case（ケース非成立への対応モード）",
                json.dumps(target_case, ensure_ascii=False, indent=2),
                "",
            ]
        if failure_reason.strip():
            user_text_parts += [
                "# failure_reason",
                failure_reason,
                "",
            ]
        user_text_parts += [
            "# 出力指示",
            "actor_role.stance に応じて当事者 CRF または観察者 CRF を生成すること。"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。",
        ]
        base_user_text = "\n".join(user_text_parts)

        system_blocks: list[dict] = []
        if self.knowledge:
            system_blocks.append(_cached(f"# 知識ベース\n\n{self.knowledge}"))
        if self.SYS:
            system_blocks.append({"type": "text", "text": self.SYS})
        if not system_blocks:
            return self._empty_result(
                f"{self.LABEL} SYS プロンプトが空", parse_error=True,
            )
        # 意味チェッカー対応の事前禁止文を SYS の後ろに追加
        system_blocks.append(
            {"type": "text", "text": MEANING_CHECK_PROHIBITION_TEXT},
        )
        # ActorAgent は常に sub_crf (xx/yy/zz/aa) を出力するため、
        # CRF の書き方規定を必ず追加注入する
        system_blocks.append(
            {"type": "text", "text": CRF_WRITING_RULES_TEXT},
        )

        label = self.LABEL

        def _generate(feedback: str = "") -> dict:
            user_text = base_user_text + self._build_feedback_suffix(feedback)
            try:
                msg = _create_with_usage(
                    self.client,
                    agent_label=label,
                    item_label="generate_sub_crf",
                    attempt=getattr(self, "_current_attempt", 1),
                    model=MODEL,
                    system=system_blocks,
                    messages=[{"role": "user", "content": user_text}],
                    **self._thinking_and_tokens(self.MAX_TOKENS),
                )
                raw = _extract_response_text(msg).strip()
            except APIError as e:
                return self._empty_result(
                    f"{label} APIエラー: {e}", parse_error=True,
                )
            except Exception as e:
                return self._empty_result(
                    f"{label} 予期せぬエラー: {e}", parse_error=True,
                )

            parsed = _parse_json_dict(raw, source_label=label)
            if parsed.get("_parse_error"):
                return self._empty_result(
                    parsed.get("reason", ""), parse_error=True,
                    raw=parsed.get("raw", ""),
                )

            # sub_crf の正規化
            raw_crf = parsed.get("sub_crf") or {}
            if isinstance(raw_crf, dict):
                sub_crf = {
                    "xx": str(raw_crf.get("xx", "")).strip(),
                    "yy": str(raw_crf.get("yy", "")).strip(),
                    "zz": str(raw_crf.get("zz", "")).strip(),
                    "aa": str(raw_crf.get("aa", "")).strip(),
                }
            else:
                sub_crf = {"xx": "", "yy": "", "zz": "", "aa": ""}

            return {
                "sub_crf": sub_crf,
                "perspective_used": str(parsed.get("perspective_used", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": json.dumps(failed_crf, ensure_ascii=False),
                     "preceding_flow": json.dumps(
                         {"actor_role": actor_role,
                          "domain_situation": domain_situation},
                         ensure_ascii=False),
                     "occurred_cases": self._build_occurred_cases(
                         target_case=target_case,
                         failure_reason=failure_reason)},
            item_label="generate_sub_crf",
        )

    @staticmethod
    def _empty_result(reason: str, parse_error: bool = False,
                      raw: str = "") -> dict:
        """エラー時の空 sub_crf を返すヘルパー。"""
        result: dict = {
            "sub_crf": {"xx": "", "yy": "", "zz": "", "aa": ""},
            "perspective_used": "",
        }
        if parse_error:
            result["_parse_error"] = True
            result["reason"] = reason
            if raw:
                result["raw"] = raw
        return result


class Phase6Coordinator:
    """Phase 6 拡張の制御。等価非成立の週で起動され、構造的成立する CRF を探す。

    SupervisorAgent と ActorAgent を保持し、最大 PHASE6_MAX_ATTEMPTS 回の
    attempts ループを回す。各 attempt の流れ:

      1. supervisor.set_domain_situation        - 舞台設定（attempt 回数別の方針）
      2. supervisor.configure_actors            - 役者配置
      3. actor.generate_sub_crf                 - 各役者がサブ CRF を生成（並列・順次）
      4. supervisor.infer_missing_actor         - 不在役者の Counterfactual 推論
                                                  → "NONE" なら judge スキップ
      5. supervisor.judge_structural_establishment - 構造的成立を判定
                                                    → established なら early return

    全 attempts 完了しても成立しなければ abandoned で終了。
    エラーは各メソッドが _parse_error 付きで返すので、Coordinator はそのまま
    attempts に記録してループを継続する（API エラーで全体が止まらない設計）。
    """

    def __init__(
        self, api_key: str, prompts: dict[str, str], knowledge: str = "",
    ) -> None:
        # 並列化で per-thread に local ActorAgent を生成する際に必要な素材を保持
        self.api_key = api_key
        self.actor_sys = prompts.get("actor_subcrf", "")
        self.knowledge = knowledge
        self.supervisor = SupervisorAgent(api_key, prompts, knowledge=knowledge)
        self.actor = ActorAgent(
            api_key, self.actor_sys, knowledge=knowledge,
        )

    def _gen_one_sub_crf(
        self,
        actor_role: dict,
        failed_crf: dict,
        domain_situation: dict,
        target_case: dict | None,
        failure_reason: str,
    ) -> dict:
        """1 役者分の generate_sub_crf を per-thread の ActorAgent で実行する。

        ActorAgent インスタンスは _produce_with_checks のループ内で
        self._current_attempt を書換するため、複数役者を同一インスタンスで
        並列実行すると attempt 番号がレース。per-thread に local 生成して回避。
        Anthropic クライアント自体は thread-safe で生成コストも軽い。
        """
        local_actor = ActorAgent(
            self.api_key, self.actor_sys, knowledge=self.knowledge,
        )
        return local_actor.generate_sub_crf(
            failed_crf, domain_situation, actor_role,
            target_case=target_case,
            failure_reason=failure_reason,
        )

    def _generate_sub_crfs_parallel(
        self,
        actors: list[dict],
        failed_crf: dict,
        domain_situation: dict,
        target_case: dict | None,
        failure_reason: str,
    ) -> list[dict]:
        """役者ごとの generate_sub_crf を並列実行し、actors の順に並べて返す。

        PHASE6_ACTOR_PARALLELISM=1 のとき、または actors が空・1 件のときは
        既存挙動と同じく逐次で self.actor を使う（per-thread インスタンス生成も省略）。
        """
        if not actors:
            return []
        max_workers = min(len(actors), max(PHASE6_ACTOR_PARALLELISM, 1))
        if max_workers <= 1:
            return [
                self.actor.generate_sub_crf(
                    failed_crf, domain_situation, actor_role,
                    target_case=target_case,
                    failure_reason=failure_reason,
                )
                for actor_role in actors
            ]
        sub_crfs: list[dict | None] = [None] * len(actors)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    self._gen_one_sub_crf,
                    actor_role, failed_crf, domain_situation,
                    target_case, failure_reason,
                ): idx
                for idx, actor_role in enumerate(actors)
            }
            for future in futures:
                idx = futures[future]
                sub_crfs[idx] = future.result()
        # type: list[dict | None] → list[dict]（None は理論上残らないが、防御）
        return [r for r in sub_crfs if r is not None]

    def run(
        self,
        failed_crf: dict,
        original_topic: str,
        target_case: dict | None = None,
        failure_reason: str = "",
    ) -> dict:
        """attempts ループを回し、構造的成立する new_crf を探す（Phase 6.5 translate_back 統合）。

        モード判別:
          - target_case=None: モード A（等価非成立への対応）
          - target_case=dict: モード B（ケース非成立への対応、target_case を全工程に伝搬）

        original_topic:
          - 元題材。Phase 6.5 (translate_back) で異業界 new_crf を元題材文脈に翻訳する際に使う

        failure_reason:
          - モード A: equivalence.judgment_reason などの非成立理由
          - モード B: target_case で何が成立しないかの説明
          - 各 SupervisorAgent / ActorAgent の user_text に渡される

        戻り値スキーマ（Phase 6.5 拡張版）:
          {"status": "established" | "abandoned",
           "new_crf": dict | None,             # 元題材文脈に翻訳された CRF（採用版）
           "analogical_new_crf": dict | None,  # 異業界での発見 CRF（参考）
           "translation": dict | None,         # translate_back の結果詳細
           "mode": "A" | "B",
           "target_case": dict | None,
           "failure_reason": str,
           "attempts": [...]}

        フロー:
          - established（judge）: 異業界では構造的成立
          - translate_back を呼び、元題材文脈での成立を判定
          - establishment_in_original_domain=True → 採用、early return
          - establishment_in_original_domain=False → 次の attempt（別ドメインを試す）
          - missing_actor が "NONE" 文字列なら judge も translate_back もスキップ
        """
        mode = "B" if target_case else "A"
        attempts: list[dict] = []

        for attempt_num in range(1, PHASE6_MAX_ATTEMPTS + 1):
            attempt_record: dict = {
                "attempt": attempt_num,
                # Step 5 補足: target_case を attempt_record に明示記録
                # （Step 4 動作確認で「rationale 文言から推測」する必要があった反省）
                "target_case": target_case,
            }

            # 1. ドメイン・シチュエーション設定（target_case を伝搬）
            domain_situation = self.supervisor.set_domain_situation(
                failed_crf, attempt_num, attempts,
                target_case=target_case,
                failure_reason=failure_reason,
            )
            attempt_record["domain_situation"] = domain_situation

            # 2. 役者配置
            actors_result = self.supervisor.configure_actors(
                failed_crf, domain_situation,
                target_case=target_case,
                failure_reason=failure_reason,
            )
            actors = actors_result.get("actors") or []
            attempt_record["actors"] = actors

            # 3. 各役者がサブ CRF を生成（互いに独立なので並列化、結果順は actors の順を保つ）
            sub_crfs = self._generate_sub_crfs_parallel(
                actors, failed_crf, domain_situation,
                target_case=target_case, failure_reason=failure_reason,
            )
            attempt_record["sub_crfs"] = sub_crfs

            # 4. 不在役者の Counterfactual 推論
            missing_actor_info = self.supervisor.infer_missing_actor(
                failed_crf, sub_crfs, domain_situation, actors,
                target_case=target_case,
                failure_reason=failure_reason,
            )
            attempt_record["missing_actor"] = missing_actor_info

            # 5. NONE 判定: missing_actor が "NONE" 文字列なら judge をスキップ
            if missing_actor_info.get("missing_actor") == "NONE":
                attempt_record["judgment"] = {
                    "established": False,
                    "new_crf": None,
                    "judgment": "不在役者が見つからなかったため判定スキップ",
                }
                attempt_record["translation"] = None
                attempts.append(attempt_record)
                continue

            # 6. 構造的成立の判定（target_case があれば追加基準 6 も適用）
            judgment = self.supervisor.judge_structural_establishment(
                failed_crf, sub_crfs, missing_actor_info,
                target_case=target_case,
                failure_reason=failure_reason,
            )
            attempt_record["judgment"] = judgment

            # 7. 異業界で成立しなかった → 次の attempt
            if not judgment.get("established"):
                attempt_record["translation"] = None
                attempts.append(attempt_record)
                continue

            # 8. Phase 6.5: 異業界 new_crf を元題材へ翻訳
            analogical_new_crf = judgment.get("new_crf") or {}
            translation = self.supervisor.translate_back_to_original(
                original_topic=original_topic,
                failed_crf=failed_crf,
                analogical_new_crf=analogical_new_crf,
                domain_situation=domain_situation,
                missing_actor_info=missing_actor_info,
                target_case=target_case,
            )
            attempt_record["translation"] = translation
            attempts.append(attempt_record)

            # 9. 元題材で成立 → 採用、early return
            if translation.get("establishment_in_original_domain"):
                return {
                    "status": "established",
                    "new_crf": translation.get("translated_crf"),
                    "analogical_new_crf": analogical_new_crf,
                    "translation": translation,
                    "mode": mode,
                    "target_case": target_case,
                    "failure_reason": failure_reason,
                    "attempts": attempts,
                }

            # 10. 異業界で成立、元題材で不成立 → 次の attempt（別ドメインを試す）
            # continue は明示しなくても for ループの次に進む

        # PHASE6_MAX_ATTEMPTS 回試して成立しなかった
        return {
            "status": "abandoned",
            "new_crf": None,
            "analogical_new_crf": None,
            "translation": None,
            "mode": mode,
            "target_case": target_case,
            "failure_reason": failure_reason,
            "attempts": attempts,
        }


# ────────────────────────────────────────
# Stage 3: 最終エッセンス抽出
# ────────────────────────────────────────

class Summarizer(_AnalyzerAgent):
    """Phase 5 用に再設計：最終エッセンスを中学生レベルで抽出する。

    Phase 4 までの『議論ログ要約 → 中学生テスト → 書き直しループ』は削除。
    Stage 2 完了後に1回だけ呼ばれ、初期/最終 CRF と週ごとの変化を読んでエッセンスを返す。
    """

    LABEL = "Summarizer"

    SYS = (
        "あなたは議論の最終エッセンスを抽出する分析者です。\n"
        "渡される『題材』『初期 CRF』『最終 CRF』『週ごとの CRF 変化と等価性判定』を読んで、\n"
        "この議論で得られた本質的な発見を、中学生にも分かるレベルで抽出してください。\n\n"
        "厳守事項:\n"
        "1. 議論内造語を使わない\n"
        "2. 中学生にも分かる言葉で書く\n"
        "3. 『で、どうなった？』『なぜそうなった？』を含む\n"
        "4. 抽象論で逃げない。具体例があれば使い、なければ『具体例が出ていない』と書く\n"
        "5. CRF の初期→最終の変化（XX/YY/ZZ/AA のどれが何に変わったか）を示す\n\n"
        "出力は JSON オブジェクトのみ。前置き・後置き禁止。\n"
        "{\n"
        '  "title_1line": "1行タイトル",\n'
        '  "before_after": "議論前→議論後の変化（CRF の主要要素の変化を含む）",\n'
        '  "key_finding": "核心となる発見（1-2行）",\n'
        '  "essence": "中学生にも分かるエッセンス（3-5行）"\n'
        "}"
    )

    def extract_essence(
        self, topic: str, initial_crf: dict, final_crf: dict,
        weeks: list[dict],
    ) -> dict:
        weeks_block_lines = []
        for w in weeks:
            week_num = w.get("week", "?")
            current = w.get("current_crf") or {}
            rewritten = w.get("rewritten_crf") or {}
            equivalence = w.get("equivalence") or {}
            weeks_block_lines += [
                f"--- Week {week_num} ---",
                "週開始時の CRF:",
                _format_crf(current),
                "書き直し後の CRF:",
                _format_crf(rewritten),
                f"変化の説明: {w.get('change_from_original', '')}",
                f"等価か: {'等価' if equivalence.get('is_equivalent') else '非等価'}",
                f"判定理由: {equivalence.get('judgment_reason', '')}",
                "",
            ]
        weeks_block = "\n".join(weeks_block_lines) or "(週データなし)"

        base_text = (
            "# 題材\n"
            f"{topic}\n\n"
            "# 初期 CRF\n"
            f"{_format_crf(initial_crf)}\n\n"
            "# 最終 CRF\n"
            f"{_format_crf(final_crf)}\n\n"
            "# 週ごとの変化\n"
            f"{weeks_block}\n\n"
            "# 出力指示\n"
            "上記スキーマに従う JSON オブジェクト『のみ』を返してください。"
        )

        def _generate(feedback: str = "") -> dict:
            user_text = base_text + self._build_feedback_suffix(feedback)
            parsed = self._call_json(user_text)
            if parsed.get("_parse_error"):
                return {
                    "title_1line": "(取得失敗)",
                    "before_after": "",
                    "key_finding": "",
                    "essence": "",
                    "_parse_error": True,
                    "reason": parsed.get("reason", ""),
                    "raw": parsed.get("raw", ""),
                }
            return {
                "title_1line": str(parsed.get("title_1line", "")).strip(),
                "before_after": str(parsed.get("before_after", "")).strip(),
                "key_finding": str(parsed.get("key_finding", "")).strip(),
                "essence": str(parsed.get("essence", "")).strip(),
            }

        return self._produce_with_checks(
            _generate,
            context={"agent_label": self.LABEL,
                     "input": _format_crf(final_crf),
                     "preceding_flow": topic + "\n" + weeks_block},
            item_label="extract_essence",
        )


# ────────────────────────────────────────
# BrushupOrchestrator: Phase 5 メインループ
# ────────────────────────────────────────

class BrushupOrchestrator:
    """Phase 5 のメインオーケストレータ。

    Stage 1: ContextConstrainer → build_initial_crf → CRFRefiner で違和感対話
    Stage 2: 最大 MAX_WEEKS 週ループ。各週 9 コール（HDA + Path A + Path B 4本
             + Viewpoint + Rewriter + Equivalence）。等価で終了。
    Stage 3: Summarizer.extract_essence で最終エッセンス抽出
    """

    def __init__(
        self, api_key: str, knowledge: str, stage_a_prompt: str,
        references: str = "",
        phase6_enabled: bool = True,
        phase6_prompts: dict[str, str] | None = None,
        inject_knowledge: bool | None = None,
        cheap_hda: bool = False,
    ) -> None:
        self.api_key = api_key
        self.knowledge = knowledge
        self.stage_a_prompt = stage_a_prompt
        self.references = references
        # inject_knowledge: None = グローバル KNOWLEDGE_INJECT_DEFAULT を参照（既定）
        # True/False の明示指定はテスト用途。
        if inject_knowledge is None:
            inject_knowledge = KNOWLEDGE_INJECT_DEFAULT
        self.inject_knowledge = inject_knowledge
        # cheap_hda=True なら HDAResponder だけ最軽量モデル (test profile = Haiku)
        # で動かす。HDA はノイズ生成主体なので質より量、思考過程の長文出力 ×
        # Opus 単価が一番効くため、ここを Haiku に落とすと -$3-4/run。
        # 他の agent (Path A/B, Phase6 等) は MODEL グローバル (full=Opus) のまま。
        self.cheap_hda = cheap_hda
        self._hda_model: str | None = (
            MODEL_PROFILES["test"] if cheap_hda else None
        )
        # HDA Responder / Phase6 系に渡す knowledge。inject_knowledge=False なら空文字
        # で渡し、これらの agent の system prefix cache から knowledge ブロックを外す。
        # SubIssueGenerator (Brain B) は別経路で常に knowledge を受け取る（独立配線）。
        self._knowledge_for_agents = knowledge if inject_knowledge else ""
        # max_retries=3 で SDK レベルの自動再試行を有効化
        # （529 Overloaded / 429 RateLimit / 5xx を exponential backoff で再送）
        self.client = Anthropic(api_key=api_key, max_retries=3)
        # Phase 6 拡張（無効時は Coordinator を持たない）
        self.phase6_enabled = phase6_enabled and bool(phase6_prompts)
        # 並列化用に prompts を保持（per-thread の Phase6Coordinator 生成に必要）
        self.phase6_prompts = phase6_prompts or {}
        self.phase6_coordinator: Phase6Coordinator | None = None
        if self.phase6_enabled and phase6_prompts:
            self.phase6_coordinator = Phase6Coordinator(
                api_key, phase6_prompts, knowledge=self._knowledge_for_agents,
            )

        # CRF refiner / 寺西エージェント群 / 視点 / 書き直し / 等価性 / 最終エッセンス
        # それぞれ別 Anthropic インスタンス（コンテキスト分離）
        self.context_constrainer = ContextConstrainer()
        self.crf_refiner = CRFRefiner(api_key)
        self.synthesizer = SynthesizerAgent(api_key)
        self.concretizer = ConcretizerAgent(api_key)
        self.abstractor = AbstractorAgent(api_key)
        self.verifier = VerifierAgent(api_key)
        self.summarizer_sub = SummarizerSubAgent(api_key)
        self.viewpoint_enumerator = ViewpointEnumerator(api_key)
        self.crf_rewriter = CRFRewriter(api_key)
        self.equivalence_evaluator = EquivalenceEvaluator(api_key)
        # Phase 5.1: 仮説検証フェーズ
        self.case_verifier = CRFCaseVerifier(api_key)
        # 指示文 E-1: 失敗を別 CRF として仕込む AA 矯正エージェント
        self.failure_recast = FailureRecastAgent(api_key)
        # Phase7 (missing-recursion): missing を CRF 候補に写す + 意味 dedup の 3 agent
        self.missing_gate = MissingCRFGateAgent(api_key)
        self.missing_to_crf = MissingToCRFAgent(api_key)
        self.missing_dedup = MissingDedupAgent(api_key)
        self.final_summarizer = Summarizer(api_key)

        # フェーズ 1-A: Week 1 で CRFCaseVerifier の cases から振り分け、
        # Week 2 で Week 1 abandoned を処理する新ループ用の蓄積バッファ。
        # run() が結果 dict にコピーする。stage2_main_loop の冒頭で clear。
        self._stage2_sub_issues: list[dict] = []
        self._stage2_workplan_elements: list[dict] = []
        # 指示文 E-1: AA 矯正後の新 CRF から収穫した sub_issues。
        # 元失敗ケース→既存 Phase6 と並走で、AA 行動軸の失敗を別フィールドに記録。
        # フェーズ E-3 (brain_b 側 IssueConverger) が素材として使う。
        self._stage2_aa_corrected_sub_issues: list[dict] = []
        # FailureRecastAgent.recast の生出力 (groups リスト) も記録（デバッグ・分析用）
        self._stage2_failure_recast_groups: list[dict] = []
        # Phase7 (missing-recursion) の計装ログ（反証用）。result に出す。
        self._stage2_phase7_log: dict = {}

    # ─── Stage 1 ───────────────────────────

    def stage1_initial_crf(self) -> tuple[dict, dict, int]:
        """ContextConstrainer の 3 問 → 初期 CRF → 違和感対話。

        returns: (constraints, initial_crf, refiner_turns_consumed)
        """
        constraints = self.context_constrainer.ask()
        initial_crf = build_initial_crf(self.client, constraints)
        refined_crf, turns = self._refine_crf_with_user(initial_crf)
        return constraints, refined_crf, turns

    def _refine_crf_with_user(self, initial_crf: dict) -> tuple[dict, int]:
        """違和感確認の対話モード。OK で終了、最大 MAX_REFINER_TURNS ターン。"""
        current_crf = dict(initial_crf)
        turns_used = 0

        ok_words = {"ok", "おk", "おｋ", "なし", "ない", "進める",
                    "違和感ない", "問題ない", "そのまま"}

        for turn in range(MAX_REFINER_TURNS):
            print("\n【現在の CRF】")
            print(f"  XX（自分）: {current_crf.get('xx', '(未取得)')}")
            print(f"  YY（相手）: {current_crf.get('yy', '(未取得)')}")
            print(f"  ZZ（差し出すもの）: {current_crf.get('zz', '(未取得)')}")
            print(f"  AA（得たいもの）: {current_crf.get('aa', '(未取得)')}")

            try:
                user_input = input(
                    "\nこの CRF で違和感ありますか？\n"
                    "違和感があれば指摘してください。なければ『OK』と入力：\n> "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n（中断）現在の CRF で進めます。")
                break

            if not user_input or user_input.lower() in ok_words:
                break

            turns_used += 1
            refined = self.crf_refiner.refine(current_crf, user_input)
            if refined.get("_parse_error"):
                print("修正に失敗しました。現在の CRF で進めます。")
                break

            current_crf = {
                "xx": refined.get("xx", current_crf["xx"]),
                "yy": refined.get("yy", current_crf["yy"]),
                "zz": refined.get("zz", current_crf["zz"]),
                "aa": refined.get("aa", current_crf["aa"]),
            }
            print(f"\n修正内容: {refined.get('change_summary', '（説明なし）')}")

            if turn == MAX_REFINER_TURNS - 1:
                print(
                    f"\n（最大 {MAX_REFINER_TURNS} ターンに達しました。"
                    "現在の CRF で進めます。）"
                )

        return current_crf, turns_used

    # ─── Stage 2 ───────────────────────────

    def stage2_main_loop(
        self, topic: str, initial_crf: dict, constraints: dict,
    ) -> tuple[list[dict], dict, str]:
        """フェーズ 1-A: 2 週で打ち切る新ループ。

        Week 1: HDA → Path A/B → Viewpoint → Rewrite → Equivalence →
                CRFCaseVerifier（等価判定の真偽に関わらず常に呼ぶ）。
                cases[] を成立 / 不成立に振り分け：
                  成立   → workplan_elements (type=established_case)
                  不成立 → 1 件ずつ Phase 6 モード B にループ投入
                    established → sub_issues + workplan_elements (type=phase6_established_crf)
                    abandoned   → sub_issues のみ（Week 2 候補へ）
        Week 2: Week 1 で abandoned だった sub_issue を順次フル処理
                （HDA → Path A/B → Viewpoint → Rewrite → Phase 6、CRFCaseVerifier は呼ばない）。
                established/abandoned を Week 1 と同様に sub_issues / workplan_elements に記録。
        Week 3+: 実行しない（内部 break）。

        旧 Phase 6 モード A（等価非成立週で自動起動）は Week 1 では呼ばない。
        モード A コード自体は stage2_with_target_case 等のために残す。

        returns: (weeks, final_crf, final_status, final_crf_source)
                  final_status は "robust" / "exhausted" / "interrupted"。
                  final_crf_source は指示文 I で導入: final_crf がどこから来たかを
                  明示する dict {kind, week_index, ...}。Brain B が viewpoints を
                  「final_crf と同じ週」から読むために使う。
                  ※ sub_issues / workplan_elements は self._stage2_sub_issues /
                  self._stage2_workplan_elements に蓄積され、run() / main() が拾う。
        """
        # フェーズ 1-A 蓄積バッファをクリア（再実行対応）
        self._stage2_sub_issues = []
        self._stage2_workplan_elements = []
        # 指示文 E-1 バッファもクリア
        self._stage2_aa_corrected_sub_issues = []
        self._stage2_failure_recast_groups = []
        self._stage2_phase7_log = {}
        week1_abandoned_sub_issues: list[dict] = []

        responder = HDAResponder(
            self.client, self._knowledge_for_agents, self.stage_a_prompt, constraints,
            references=self.references,
            model=self._hda_model,
        )

        current_crf = dict(initial_crf)
        current_context = topic
        # 指示文 I: final_crf のソース週情報を追跡。current_crf が更新された
        # ポイントごとに更新する。初期値は "initial" (stage2 が回らない場合)。
        final_crf_source: dict = {
            "kind": "initial",
            "week_index": None,
        }
        weeks: list[dict] = []
        final_status = "exhausted"

        for week_num in range(1, MAX_WEEKS + 1):
            # フェーズ 1-A: Week 3 以降は実行しない
            if week_num >= 3:
                break

            if week_num == 1:
                # === Week 1: 1 回だけフル処理 + 全不成立ケース処理 ===
                # 候補1 並列化: _run_single_week 内で Equivalence と CRFCaseVerifier
                # を 2 並列実行する (run_case_verifier=True)。重複呼出しを削除。
                week_data = self._run_single_week(
                    current_context, current_crf, week_num, topic,
                    responder, weeks,
                    run_case_verifier=True,
                )
                weeks.append(week_data)
                # case_verification は週データ内に格納済み
                case_verification = week_data["case_verification"]

                current_crf = week_data["rewritten_crf"]
                # 指示文 I: current_crf を更新したので source を week[0] に
                # (weeks.append 直後で 0-based index は len(weeks) - 1)
                final_crf_source = {
                    "kind": "week",
                    "week_index": len(weeks) - 1,
                }

                # cases を成立 / 不成立に振り分け
                established_cases, failed_cases = self._split_cases(case_verification)

                # 成立ケース → workplan_elements
                for case in established_cases:
                    self._register_established_case("w1", case)

                # 不成立ケース → Phase 6 モード B を並列実行 → 順次登録
                # （Phase 6 呼び出しは互いに独立。id 採番のため登録は順次保つ）
                if failed_cases:
                    phase6_runs = self._run_phase6_for_failed_cases_parallel(
                        failed_cases, week_data, topic,
                    )
                    for case, run in zip(failed_cases, phase6_runs):
                        if run is None:
                            continue
                        sub_issue = self._register_phase6_sub_issue(
                            week_id="w1",
                            source="week1_case_verifier",
                            run=run,
                            week_data=week_data,
                            parent_sub_issue_id=None,
                        )
                        if not sub_issue["established"]:
                            week1_abandoned_sub_issues.append(sub_issue)

                    # 指示文 E-1: 並走で AA 矯正 CRF を立てて 1 段だけ verify+Phase6
                    # 失敗を「YY の行動 AA」で再フレーミング、別フィールドに収穫。
                    self._run_failure_recast_pipeline(
                        failed_cases=failed_cases,
                        original_crf=week_data["rewritten_crf"],
                        topic_context=current_context,
                        topic=topic,
                        week_data=week_data,
                    )

                # overall_verdict が robust なら早期終了
                if case_verification.get("overall_verdict") == "robust":
                    final_status = "robust"
                    break

                continue

            if week_num == 2:
                # === Week 2: Week 1 で abandoned だった sub_issue を順次処理 ===
                if not week1_abandoned_sub_issues:
                    break  # 再処理対象なし

                for parent_si in week1_abandoned_sub_issues:
                    target_case = parent_si["target_case"]
                    focused_context = self._build_focused_context(
                        topic, current_crf, target_case,
                    )
                    week_data = self._run_single_week(
                        focused_context, current_crf, week_num, topic,
                        responder, weeks,
                    )
                    weeks.append(week_data)

                    # CRFCaseVerifier は呼ばない。直接 Phase 6 モード B
                    self._dispatch_phase6_for_failed_case(
                        week_id="w2",
                        source="week2_abandoned_retry",
                        case=target_case,
                        week_data=week_data,
                        original_topic=topic,
                        parent_sub_issue_id=parent_si["sub_issue_id"],
                    )

                break  # Week 2 終了

        # === Phase7 (missing-recursion) ===
        # Phase6 が established/abandoned を確定した直後（週ループ完了後）に、
        # 全 abandoned の missing を新 CRF 候補として再帰させ、ループ自身に選別させる。
        # net-new 原理は synthetic week として weeks に足し、Brain B が無改変で
        # principle_issue 化する。
        if PHASE7_ENABLED:
            abandoned = [
                s for s in self._stage2_sub_issues
                if isinstance(s, dict) and s.get("established") is False
            ]
            # egg-binding v0.10: existing_principles に egg.id を併走させて
            # MissingDedup のサブシグナルにする (list[{principle, egg_id}])。
            existing_principles = []
            for w in weeks:
                vp = w.get("viewpoints") or {}
                p = str(vp.get("principle", "")).strip()
                if not p:
                    continue
                existing_principles.append({
                    "principle": p,
                    "egg_id": _egg_id_from_viewpoints(vp),
                })
            original_aa = str(current_crf.get("aa", "")).strip()
            p7_records, p7_log = self._run_phase7_missing_recursion(
                abandoned, topic, original_aa, existing_principles, responder,
            )
            self._stage2_phase7_log = p7_log
            for i, rec in enumerate(p7_records, start=1):
                weeks.append({
                    "week": f"p7_{i}",
                    "context": f"Phase7 (missing-recursion): {rec['source']}",
                    "question": "",
                    "current_crf": dict(current_crf),
                    "rewritten_crf": dict(rec["crf"]),
                    # egg-binding v0.10: Phase7 record の egg を viewpoints に伝搬し
                    # reader_digest / 下流 dedup から見えるようにする。
                    "viewpoints": {
                        "players": [],
                        "principle": rec["principle"],
                        "egg": rec.get("egg") or {
                            "status": "none", "id": None, "candidate_egg": None,
                        },
                    },
                    "bridge_issue": rec["bridge_issue"],
                    "derivation_note": {},
                    "change_from_original": f"Phase7: {rec['source']}",
                    "source": rec["source"],
                    "phase7_established_cases": rec.get("established_cases", []),
                    "equivalence": None,
                    "case_verification": None,
                    "phase6": None,
                })
            print(
                f"\n[Phase7] missing-recursion: abandoned={p7_log.get('abandoned_total', 0)} "
                f"gate_pass={p7_log.get('gate_pass', 0)} gate_reject={p7_log.get('gate_reject', 0)} "
                f"promoted={p7_log.get('promoted', 0)} net_new={p7_log.get('net_new', 0)} "
                f"dedup_drop={p7_log.get('dedup_drop', 0)}"
            )

        return weeks, current_crf, final_status, final_crf_source

    # ─── Phase7 (missing-recursion) ───────────────

    def _run_phase7_missing_recursion(
        self, abandoned_sub_issues: list[dict], topic: str,
        original_aa: str, existing_principles: list[str], responder,
    ) -> tuple[list[dict], dict]:
        """abandoned の missing を CRF 候補に写し、サブループ(深さ1)で選別して
        net-new な原理を拾い直す。

        選別3段: gate(交換か) → 成立(case_verify が成立ケース≥1) → 重複排除。
        昇格(成立≥1)後のみ trunk と同じ焦点化議論で原理抽出 → rewriter を bridge 専用
        に呼ぶ(principle 固定入力、bridge だけ採り CRF は converter のものを保持)。

        戻り値 (records, log)。
          records: [{principle, bridge_issue, crf, case_name, source, established_cases}]
        """
        log = {
            "abandoned_total": len(abandoned_sub_issues),
            "gate_pass": 0, "gate_reject": 0, "aa_drift_discard": 0,
            "establish_zero": 0, "promoted": 0, "net_new": 0, "dedup_drop": 0,
            "external_preconditions": [],
        }
        records: list[dict] = []
        if not abandoned_sub_issues:
            return records, log
        # 重複排除の母集合（trunk＋このサブループで昇格したぶんを成長させる）。
        # egg-binding v0.10: 各要素は {"principle": str, "egg_id": str|None}。
        # 後方互換: existing_principles が list[str] でも受ける (egg_id=None)。
        seen_principles: list[dict] = []
        for item in existing_principles:
            if isinstance(item, dict):
                p = str(item.get("principle", "")).strip()
                if p:
                    seen_principles.append(
                        {"principle": p, "egg_id": item.get("egg_id")}
                    )
            elif isinstance(item, str) and item.strip():
                seen_principles.append({"principle": item.strip(), "egg_id": None})

        for si in abandoned_sub_issues:
            tc = si.get("target_case") or {}
            missing = str(tc.get("missing", "")).strip()
            case_name = str(tc.get("case_name", "")).strip()
            if not missing:
                continue

            # ① gate: 交換に写せるか
            gate = self.missing_gate.classify(missing, case_name)
            if not gate.get("is_crf", True):
                log["gate_reject"] += 1
                log["external_preconditions"].append({
                    "case_name": case_name, "reason": gate.get("reason", ""),
                })
                continue
            log["gate_pass"] += 1

            # ② CRF 化 (aa 固定)
            conv = self.missing_to_crf.convert(missing, case_name, original_aa)
            sub_crf = conv.get("crf") or {}
            if not conv.get("aa_pinned", False) or not all(
                str(sub_crf.get(k, "")).strip() for k in ("xx", "yy", "zz", "aa")
            ):
                log["aa_drift_discard"] += 1  # aa が飛ぶ or 不完全 CRF は破棄
                continue

            # ③ サブループ(深さ1): case_verify 先（新 CRF 用に成立ケースを新規生成）
            cv = self.case_verifier.verify(sub_crf, topic_context=topic)
            established_cases = [
                c for c in (cv.get("cases") or [])
                if isinstance(c, dict) and c.get("is_equivalent")
            ]
            if not established_cases:
                log["establish_zero"] += 1  # どこでも成立しない＝痩せた missing
                continue
            log["promoted"] += 1

            # 重複排除（pre-discussion・意味比較）: 高い焦点化議論(6コール)を払う前に、
            # 候補(missing+CRF)が既存軸と同軸かを判定し、明白な同軸は議論せず落とす。
            dd = self.missing_dedup.is_duplicate(
                case_name, missing, sub_crf, seen_principles,
            )
            if dd.get("is_duplicate", False):
                log["dedup_drop"] += 1
                continue

            # net-new のみ: trunk と同じ焦点化議論で原理抽出 + bridge 専用 rewriter
            principle, bridge_issue, viewpoints = self._extract_principle_for_subcrf(
                sub_crf, case_name, missing, topic, responder,
            )
            if not principle:
                continue
            log["net_new"] += 1
            egg_id = _egg_id_from_viewpoints(viewpoints)
            seen_principles.append({"principle": principle, "egg_id": egg_id})
            records.append({
                "principle": principle,
                "bridge_issue": bridge_issue,
                "egg": viewpoints.get("egg")
                       if isinstance(viewpoints.get("egg"), dict)
                       else {"status": "none", "id": None, "candidate_egg": None},
                "crf": sub_crf,
                "case_name": case_name,
                "source": f"abandoned:{case_name}:missing",
                "established_cases": [
                    str(c.get("case_name", "")).strip() for c in established_cases
                ],
            })

        return records, log

    def _extract_principle_for_subcrf(
        self, sub_crf: dict, case_name: str, missing: str, topic: str, responder,
    ) -> tuple[str, str, dict]:
        """成立した sub-CRF について trunk と同じ焦点化議論(HDA+PathA/B+Viewpoint)で
        原理を抽出し、principle を固定入力で rewriter に渡して bridge_issue だけ採る。
        出力 CRF は converter のもの(sub_crf)を保持し、rewriter の CRF 書換は捨てる。

        戻り値 (principle, bridge_issue, viewpoints)。深さは trunk と同じ 1 ラウンド。
        viewpoints (egg-binding v0.10 で {players, principle, egg} を含む) は
        Phase7 record と dedup の egg id シグナルに使う。
        """
        focused = self._build_focused_context(
            topic, sub_crf, {"case_name": case_name, "reason": missing},
        )
        question = self._crf_to_question(sub_crf, focused)
        hda_response = responder.respond(question, [])
        synth_response, sub_responses = self._run_path_a_and_b_parallel(
            question, hda_response, sub_crf,
        )
        viewpoints = self.viewpoint_enumerator.enumerate(
            hda_response, synth_response, sub_responses,
        )
        principle = str(viewpoints.get("principle", "")).strip()
        # bridge 専用: principle を固定入力で渡し、bridge をそれ "から" emit させる
        # (rewriter に principle を再導出させない)。CRF は捨て converter のものを保持。
        rewrite_result = self.crf_rewriter.rewrite(sub_crf, viewpoints)
        bridge_issue = str(rewrite_result.get("bridge_issue", "")).strip()
        return principle, bridge_issue, viewpoints

    # ─── フェーズ 1-A ヘルパー ───────────────

    @staticmethod
    def _make_sub_issue_id(week_id: str, idx: int) -> str:
        return f"{week_id}_si_{idx:02d}"

    @staticmethod
    def _make_workplan_element_id(week_id: str, idx: int) -> str:
        return f"{week_id}_we_{idx:02d}"

    @staticmethod
    def _split_cases(case_verification: dict) -> tuple[list[dict], list[dict]]:
        """cases[] を is_equivalent=true / false に分割。"""
        cases = (case_verification or {}).get("cases") or []
        if not isinstance(cases, list):
            return [], []
        established = [c for c in cases if isinstance(c, dict) and c.get("is_equivalent")]
        failed = [c for c in cases if isinstance(c, dict) and not c.get("is_equivalent")]
        return established, failed

    def _register_established_case(self, week_id: str, case: dict) -> dict:
        """CRFCaseVerifier の成立ケースを workplan_elements に登録。

        type=established_case、source_sub_issue_id=None で記録。
        フェーズ 1-B: action="verify" フラグを付与（仮説検証対象であることを明示）。
        """
        wp_idx = len(self._stage2_workplan_elements) + 1
        elem = {
            "workplan_element_id": self._make_workplan_element_id(week_id, wp_idx),
            "type": "established_case",
            "week_id": week_id,
            "source_sub_issue_id": None,
            "action": "verify",  # 1-B: 仮説検証対象フラグ
            "verification_note": (
                "成立ケース。CRFCaseVerifier で is_equivalent=true と判定された仮説。"
                "現場で実際に成立するかを検証する。"
            ),
            "content": dict(case),
        }
        self._stage2_workplan_elements.append(elem)
        return elem

    def _run_failure_recast_pipeline(
        self,
        failed_cases: list[dict],
        original_crf: dict,
        topic_context: str,
        topic: str,
        week_data: dict,
    ) -> None:
        """指示文 E-1: 失敗を別 CRF として仕込み verify のみ走らせる。

        3 ステップ（E-fix 修正1で Phase6 を除去、verify のみに簡素化）：
          (1) FailureRecastAgent で failed_cases を AA グルーピング、新 CRF 2-4 個を立てる
          (2) 各 new_crf について CRFCaseVerifier.verify を 1 回
          (3) verify の非成立 cases を直接 self._stage2_aa_corrected_sub_issues に収穫

        Phase6 は呼ばない。下流の IssueConverger は missing / destination_aa を
        stakes 素材として読むだけで、established や phase6_status を見ない。Phase6
        を回しても消費されない情報のためにコストを払うことになるため除去。
        コスト: FailureRecast 1 + verify × グループ数(2-4) = 3-5 コール。

        topic / week_data は API シグネチャ後方互換のため受け取るが内部では未使用。
        再帰禁止 (1 段打ち切り)。AA 矯正後の sub_issues はフェーズ E-3 が素材として使う。
        """
        del topic, week_data  # 修正1 で未使用化（呼び出し側互換のため引数は残す）
        if not failed_cases:
            return

        print("\n[E-1] FailureRecastAgent: failed_cases を AA グルーピング中...")
        recast_result = self.failure_recast.recast(
            failed_cases=failed_cases,
            original_crf=original_crf,
            topic_context=topic_context,
        )
        groups = recast_result.get("groups") or []
        if not groups:
            print("  → AA グループが取れず、E-1 ステップをスキップ")
            return

        self._stage2_failure_recast_groups.extend(groups)
        print(f"  → {len(groups)} AA グループに集約:")
        for g in groups:
            print(f"    - AA: {g.get('representative_aa', '')[:60]}")
            print(f"      cases: {', '.join(g.get('grouped_case_names', []))[:80]}")

        # 候補2 並列化: 各グループの new_crf を verify する処理を ThreadPoolExecutor で
        # 並列実行。per-thread に local CRFCaseVerifier instance を作って race 回避。
        # 結果の sub_failed 収穫（id 採番）は順次行う。
        valid_groups = [
            (gi, g) for gi, g in enumerate(groups, start=1)
            if g.get("new_crf")
        ]
        api_key = self.api_key

        def _verify_one(group: dict) -> dict:
            new_crf = group.get("new_crf") or {}
            aa_kind = str(group.get("aa_kind", "other")).strip() or "other"
            local_verifier = CRFCaseVerifier(api_key)
            return local_verifier.verify(
                new_crf, topic_context,
                include_premise_failures=True,
                aa_kind=aa_kind,
            )

        # verify を並列実行（順序は valid_groups の順を保持）
        verifications: list[dict] = [{} for _ in valid_groups]
        if valid_groups:
            max_workers = min(len(valid_groups), 5)
            print(
                f"\n  [E-1] {len(valid_groups)} グループの verify を "
                f"{max_workers} 並列で実行..."
            )
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futures = {
                    ex.submit(_verify_one, g): idx
                    for idx, (_, g) in enumerate(valid_groups)
                }
                for fut in futures:
                    idx = futures[fut]
                    verifications[idx] = fut.result()

        # 結果を順次収穫 (id 採番のため順序保持で逐次処理)
        for (gi, group), verification in zip(valid_groups, verifications):
            new_crf = group.get("new_crf") or {}
            aa_kind = str(group.get("aa_kind", "other")).strip() or "other"
            sub_failed = [
                c for c in (verification.get("cases") or [])
                if isinstance(c, dict) and not c.get("is_equivalent")
            ]
            print(
                f"  [E-1] グループ {gi}/{len(groups)} verify 完了 "
                f"(aa_kind={aa_kind}, 失敗 {len(sub_failed)} 件)"
            )
            for case in sub_failed:
                missing = (
                    str(case.get("missing_for_equivalence", "")).strip()
                    or str(case.get("missing", "")).strip()
                )
                aa_idx = len(self._stage2_aa_corrected_sub_issues) + 1
                self._stage2_aa_corrected_sub_issues.append({
                    "aa_sub_issue_id": f"w1_aa_si_{aa_idx:02d}",
                    "source": "e1_aa_recast",
                    "week_id": "w1",
                    "aa_group_index": gi,
                    "representative_aa": group.get("representative_aa", ""),
                    "aa_kind": aa_kind,
                    "grouped_original_cases":
                        group.get("grouped_case_names", []),
                    "new_crf_used": dict(new_crf),
                    "case_name": str(case.get("case_name", "")).strip(),
                    "missing": missing,
                    "destination_aa": group.get("representative_aa", ""),
                    # 指示文 G-a: 前提失敗フラグも引き継ぐ
                    "failure_kind": str(case.get("failure_kind", "")).strip(),
                })
            # 全 case が成立 (=AA 矯正 CRF が題材で robust) の場合は sub_issue が
            # 出ないが、AA グループ情報はプレースホルダーとして残す（フェーズ E-3
            # で参照可能。stakes 素材として representative_missing を使える）
            if not sub_failed:
                aa_idx = len(self._stage2_aa_corrected_sub_issues) + 1
                self._stage2_aa_corrected_sub_issues.append({
                    "aa_sub_issue_id": f"w1_aa_si_{aa_idx:02d}",
                    "source": "e1_aa_recast_robust",
                    "week_id": "w1",
                    "aa_group_index": gi,
                    "representative_aa": group.get("representative_aa", ""),
                    "aa_kind": group.get("aa_kind", "other"),
                    "grouped_original_cases":
                        group.get("grouped_case_names", []),
                    "new_crf_used": dict(new_crf),
                    "case_name": "",
                    "missing": group.get("representative_missing", ""),
                    "destination_aa": group.get("representative_aa", ""),
                })
        print(
            f"\n  [E-1] AA 矯正 sub_issues 収穫: "
            f"{len(self._stage2_aa_corrected_sub_issues)} 件 (verify のみ)"
        )

    def _run_path_a_and_b_parallel(
        self,
        question: str,
        hda_response: str,
        current_crf: dict,
    ) -> tuple[dict, dict]:
        """Path A (Synthesizer) と Path B (Concretizer/Abstractor/Verifier/
        SummarizerSub) を 5 並列実行する。

        全 5 agent は hda_response (+ question / current_crf を読むだけ) に
        依存し、互いに独立。per-thread に local instance を生成して
        _current_attempt 等の mutable 属性のレースを回避する。

        戻り値: (synth_response, sub_responses_dict)
        sub_responses は {concretizer, abstractor, verifier, summarizer_sub}。
        """
        api_key = self.api_key

        def _synth() -> dict:
            return SynthesizerAgent(api_key).synthesize(
                question, hda_response, current_crf,
            )

        def _concretize() -> dict:
            return ConcretizerAgent(api_key).concretize(hda_response)

        def _abstract() -> dict:
            return AbstractorAgent(api_key).abstract(hda_response)

        def _verify() -> dict:
            return VerifierAgent(api_key).verify(hda_response, current_crf)

        def _summarize() -> dict:
            return SummarizerSubAgent(api_key).summarize(hda_response)

        with ThreadPoolExecutor(max_workers=5) as ex:
            fut_synth = ex.submit(_synth)
            fut_concrete = ex.submit(_concretize)
            fut_abstract = ex.submit(_abstract)
            fut_verify = ex.submit(_verify)
            fut_summarize = ex.submit(_summarize)

            synth_response = fut_synth.result()
            sub_responses = {
                "concretizer": fut_concrete.result(),
                "abstractor": fut_abstract.result(),
                "verifier": fut_verify.result(),
                "summarizer_sub": fut_summarize.result(),
            }
        return synth_response, sub_responses

    def _make_thread_local_phase6_coordinator(self) -> "Phase6Coordinator":
        """並列ケースループ用に per-thread の Phase6Coordinator を新規生成。

        Phase6Coordinator 内の SupervisorAgent / ActorAgent も `_current_attempt`
        等の mutable 属性を持つため、同一インスタンスで複数 Phase 6 を並列
        実行すると attempt 番号がレース。per-call で新規生成して回避する。
        knowledge も orchestrator の inject_knowledge 設定に従う。
        """
        return Phase6Coordinator(
            self.api_key, self.phase6_prompts,
            knowledge=self._knowledge_for_agents,
        )

    def _run_phase6_for_failed_case(
        self,
        case: dict,
        week_data: dict,
        original_topic: str,
    ) -> dict:
        """純粋部分：1 件の不成立ケースに対して Phase 6 モード B を走らせる。

        副作用なし（sub_issue 登録・print・week_data 更新は行わない）。
        並列実行可能。戻り値は _register_phase6_sub_issue に渡す中間 dict。

        戻り値: {"target_case": dict, "failure_reason": str, "phase6_result": dict}
        case は CRFCaseVerifier 形式 / Phase 6 形式のどちらでも受ける。
        """
        target_case = {
            "case_name": str(case.get("case_name", "")).strip(),
            "reason": str(
                case.get("reason") or case.get("judgment") or ""
            ).strip(),
            "missing": str(
                case.get("missing") or case.get("missing_for_equivalence") or ""
            ).strip(),
        }
        failure_reason = (
            f"ケース「{target_case['case_name']}」で非成立: "
            f"{target_case['missing'] or target_case['reason']}"
        )

        if self.phase6_enabled and self.phase6_coordinator is not None:
            # per-call の Phase6Coordinator で SupervisorAgent / ActorAgent の
            # mutable 属性のレースを回避（並列化対応）。
            coord = self._make_thread_local_phase6_coordinator()
            phase6_result = coord.run(
                failed_crf=week_data["rewritten_crf"],
                original_topic=original_topic,
                target_case=target_case,
                failure_reason=failure_reason,
            )
        else:
            phase6_result = {
                "status": "disabled",
                "new_crf": None,
                "judgment": "Phase 6 無効、結果なし",
                "mode": "B",
                "target_case": target_case,
                "failure_reason": failure_reason,
                "attempts": [],
            }

        return {
            "target_case": target_case,
            "failure_reason": failure_reason,
            "phase6_result": phase6_result,
        }

    def _register_phase6_sub_issue(
        self,
        week_id: str,
        source: str,
        run: dict,
        week_data: dict,
        parent_sub_issue_id: str | None = None,
    ) -> dict:
        """副作用部分：_run_phase6_for_failed_case の結果を登録する（順次必要）。

        id 採番（si_idx / wp_idx）と _stage2_sub_issues / _stage2_workplan_elements
        への append、_print_phase6、week_data["phase6"] 更新を行う。
        並列実行不可（id 順序を保つため、複数件の登録は呼び出し側が順次回す）。
        """
        target_case = run["target_case"]
        phase6_result = run["phase6_result"]

        # 出力 + 後方互換の week_data 更新
        if phase6_result.get("status") != "disabled":
            self._print_phase6(phase6_result)
            week_data["phase6"] = phase6_result  # 最後の Phase 6 結果を入れる

        established = phase6_result.get("status") == "established"
        si_idx = sum(
            1 for s in self._stage2_sub_issues if s["week_id"] == week_id
        ) + 1
        sub_issue_id = self._make_sub_issue_id(week_id, si_idx)
        sub_issue = {
            "sub_issue_id": sub_issue_id,
            "source": source,
            "week_id": week_id,
            "case_name": target_case["case_name"],
            "target_case": target_case,
            "established": established,
            "phase6_status": str(phase6_result.get("status", "")),
            "parent_sub_issue_id": parent_sub_issue_id,
        }
        self._stage2_sub_issues.append(sub_issue)

        # established なら workplan_elements に new_crf を登録（1-B: action="verify" フラグ付き）
        if established and phase6_result.get("new_crf"):
            wp_idx = len(self._stage2_workplan_elements) + 1
            self._stage2_workplan_elements.append({
                "workplan_element_id": self._make_workplan_element_id(week_id, wp_idx),
                "type": "phase6_established_crf",
                "week_id": week_id,
                "source_sub_issue_id": sub_issue_id,
                "action": "verify",  # 1-B: 仮説検証対象フラグ
                "verification_note": (
                    "Phase 6 で構造的成立に化けた CRF。"
                    "元題材文脈で実際に成立するか（XX が ZZ を差し出し YY が AA を返す経路が"
                    "現実に回るか）を検証する。"
                ),
                "content": dict(phase6_result.get("new_crf") or {}),
            })

        return sub_issue

    def _run_phase6_for_failed_cases_parallel(
        self,
        failed_cases: list[dict],
        week_data: dict,
        original_topic: str,
    ) -> list[dict | None]:
        """複数の不成立ケースに対する Phase 6 を並列実行し、入力順に並べて返す。

        PHASE6_CASE_PARALLELISM=1 のとき、または failed_cases が 1 件以下のときは
        既存挙動と同じく逐次で実行する。
        登録（id 採番・append・print）は呼び出し側が順次行う。
        """
        if not failed_cases:
            return []
        max_workers = min(len(failed_cases), max(PHASE6_CASE_PARALLELISM, 1))
        if max_workers <= 1:
            return [
                self._run_phase6_for_failed_case(case, week_data, original_topic)
                for case in failed_cases
            ]
        runs: list[dict | None] = [None] * len(failed_cases)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    self._run_phase6_for_failed_case,
                    case, week_data, original_topic,
                ): idx
                for idx, case in enumerate(failed_cases)
            }
            for future in futures:
                idx = futures[future]
                runs[idx] = future.result()
        return runs

    def _dispatch_phase6_for_failed_case(
        self,
        week_id: str,
        source: str,
        case: dict,
        week_data: dict,
        original_topic: str,
        parent_sub_issue_id: str | None = None,
    ) -> dict:
        """1 件の不成立ケースを Phase 6 モード B に投入し、sub_issue を生成・記録。

        established なら workplan_elements にも phase6_established_crf を登録。
        case は CRFCaseVerifier 形式 ({case_name, judgment, missing_for_equivalence, ...})
        または Phase 6 形式 ({case_name, reason, missing, ...}) のどちらでも受ける。

        Week 2 等の 1 件ずつ処理する箇所から呼ばれる薄ラッパ。
        Week 1 の複数件並列化は _run_phase6_for_failed_case + _register_phase6_sub_issue
        を直接呼ぶ。
        """
        run = self._run_phase6_for_failed_case(case, week_data, original_topic)
        return self._register_phase6_sub_issue(
            week_id=week_id,
            source=source,
            run=run,
            week_data=week_data,
            parent_sub_issue_id=parent_sub_issue_id,
        )

    def stage2_with_target_case(
        self, topic: str, initial_crf: dict, constraints: dict,
        target_case: dict,
    ) -> tuple[list[dict], dict, str]:
        """Brain B Step 4 から呼ばれる『target_case 直接モード』。

        通常の stage2_main_loop の週ループ＋等価判定をスキップし、
        Week 1 で HDA→Path A/B→Viewpoint→Rewriter→Equivalence を 1 度だけ回した上で、
        Phase 6 モード B を target_case 付きで強制起動する。

        Brain A 再起動（Round 2）で「特定の target_case で構造的成立を探す」目的に
        絞った最小実行。MAX_WEEKS の通常ループは使わない。

        target_case: {case_name, reason, missing?} 形式（Phase 6 モード B 互換）。

        returns: (weeks, final_crf, final_status)
                  final_status は "target_case_resolved" | "target_case_unresolved"
                  | "phase6_disabled"。
        """
        responder = HDAResponder(
            self.client, self._knowledge_for_agents, self.stage_a_prompt, constraints,
            references=self.references,
            model=self._hda_model,
        )

        focused_context = self._build_focused_context(
            topic, initial_crf, target_case,
        )

        print("\n[Brain A target_case 直接モード] Week 1 を実行...")
        week_data = self._run_single_week(
            focused_context, initial_crf, week_num=1,
            original_topic=topic,
            responder=responder, prior_weeks=[],
        )

        # Phase 6 mode B を target_case 付きで強制起動
        final_crf = week_data["rewritten_crf"]
        final_status = "target_case_unresolved"

        if self.phase6_enabled and self.phase6_coordinator is not None:
            failure_reason = (
                f"ケース「{target_case.get('case_name', '')}」で非成立: "
                f"{target_case.get('reason', '')}"
            )
            print("\n[Brain A target_case 直接モード] "
                  "Phase 6 モード B を target_case 付きで強制起動...")
            phase6_result = self.phase6_coordinator.run(
                failed_crf=week_data["rewritten_crf"],
                original_topic=topic,
                target_case=target_case,
                failure_reason=failure_reason,
            )
            week_data["phase6"] = phase6_result
            self._print_phase6(phase6_result)
            if phase6_result.get("status") == "established":
                final_crf = phase6_result.get("new_crf") or week_data["rewritten_crf"]
                final_status = "target_case_resolved"
        else:
            print("[Brain A target_case 直接モード] Phase 6 無効、Week 1 結果のみ採用")
            final_status = "phase6_disabled"

        return [week_data], final_crf, final_status

    def _run_single_week(
        self, current_context: str, current_crf: dict, week_num: int,
        original_topic: str,
        responder: HDAResponder, prior_weeks: list[dict],
        run_case_verifier: bool = False,
    ) -> dict:
        """1週分の議論を実行。HDA → Path A + Path B → Viewpoint → Rewrite → Equivalence
        (+ オプションで CRFCaseVerifier 並列)。

        current_context: 第1週は題材そのまま、第2週以降は非成立ケースを反映した文脈。
        original_topic: 元の題材（履歴管理・参照用）。
        run_case_verifier: True のとき Equivalence と CRFCaseVerifier を 2 並列実行し、
          結果を week_data["equivalence"] / week_data["case_verification"] に入れる。
          Week 1 で stage2_main_loop が True にし、CRFCaseVerifier の重複呼出しを避ける。
        """
        bar = "=" * 60
        print(f"\n{bar}")
        print(f"WEEK {week_num} / {MAX_WEEKS}")
        print(f"{bar}")

        # 第2週以降は焦点文脈を表示
        if current_context != original_topic:
            print("\n【今週の文脈（前週の非成立ケース起点）】")
            print(current_context)

        print("\n【現在の CRF（週開始時）】")
        print(f"  XX（自分）: {current_crf.get('xx', '(未取得)')}")
        print(f"  YY（相手）: {current_crf.get('yy', '(未取得)')}")
        print(f"  ZZ（差し出すもの）: {current_crf.get('zz', '(未取得)')}")
        print(f"  AA（得たいもの）: {current_crf.get('aa', '(未取得)')}")

        # 問いを CRF + 文脈から生成
        question = self._crf_to_question(current_crf, current_context)
        print(f"\n【問い】\n  {question}")

        # 1. HDAResponder
        hda_response = responder.respond(question, prior_weeks)
        print(f"\n【HDA応答】\n{hda_response}")

        # 2-3. Path A + Path B 5 並列実行（hda_response にしか依存しないため独立）
        # 旧コードは「独立なので順次実行で十分」だったが、ThreadPoolExecutor で
        # 5 並列にすると _run_single_week の論理時間を大幅に圧縮できる。
        # per-thread に local instance を作って _current_attempt 等の mutable 属性の
        # race を回避（Phase6 ActorAgent 並列化と同じパターン）。
        # Anthropic SDK client は thread-safe で生成コストも軽い。
        synth_response, sub_responses = self._run_path_a_and_b_parallel(
            question, hda_response, current_crf,
        )
        self._print_synthesizer(synth_response)
        self._print_sub_agents(sub_responses)

        # 4. 視点洗い出し
        viewpoints = self.viewpoint_enumerator.enumerate(
            hda_response, synth_response, sub_responses,
        )
        self._print_viewpoints(viewpoints)

        # 5. CRF 書き直し
        rewrite_result = self.crf_rewriter.rewrite(current_crf, viewpoints)
        rewritten_crf = rewrite_result.get("rewritten_crf") or dict(current_crf)
        change_from_original = rewrite_result.get("change_from_original", "")
        # rewriter-emits: derivation_note (構造) と bridge_issue (目的語の問い) を
        # 切り詰めず構造のまま週レコードに残す。Brain B はこれを読んで
        # principle_issue を surface する (パース不要・欠損なし)。
        derivation_note = rewrite_result.get("derivation_note") or {}
        bridge_issue = str(rewrite_result.get("bridge_issue", "")).strip()
        self._print_rewritten_crf(rewritten_crf, change_from_original)

        # 6. 等価性評価（と、run_case_verifier=True ならケース検証も 2 並列実行）
        # 両方とも rewritten_crf を読むだけで独立、per-thread instance で race を回避。
        if run_case_verifier:
            equivalence, case_verification = self._run_eq_and_case_verify_parallel(
                rewritten_crf, current_context,
            )
        else:
            equivalence = self.equivalence_evaluator.evaluate(rewritten_crf)
            case_verification = None
        self._print_equivalence(equivalence)
        if case_verification is not None:
            self._print_case_verification(case_verification)

        return {
            "week": week_num,
            "context": current_context,
            "question": question,
            "current_crf": current_crf,
            "hda_response": hda_response,
            "synthesizer_response": synth_response,
            "sub_agent_responses": sub_responses,
            "viewpoints": viewpoints,
            "rewritten_crf": rewritten_crf,
            "change_from_original": change_from_original,
            # rewriter-emits: 切り詰め要約 (change_from_original) ではなく構造で残す
            "derivation_note": derivation_note,
            "bridge_issue": bridge_issue,
            "equivalence": equivalence,
            # Phase 5.1: 等価判定 true の週でのみ stage2_main_loop が後付けで追加
            # ただし run_case_verifier=True なら既にここで埋まっている
            "case_verification": case_verification,
            # Phase 6: 等価非成立の週で phase6_enabled なら stage2_main_loop が後付け
            "phase6": None,
        }

    def _run_eq_and_case_verify_parallel(
        self,
        rewritten_crf: dict,
        topic_context: str,
    ) -> tuple[dict, dict]:
        """EquivalenceEvaluator と CRFCaseVerifier を 2 並列実行する。

        両方とも rewritten_crf を読むだけで互いに無依存。per-thread に local
        instance を作って _current_attempt 等の mutable 属性のレースを回避する
        (Phase6 ActorAgent 並列化と同じパターン)。

        戻り値: (equivalence_result, case_verification_result)
        """
        api_key = self.api_key

        def _eq() -> dict:
            return EquivalenceEvaluator(api_key).evaluate(rewritten_crf)

        def _verify() -> dict:
            return CRFCaseVerifier(api_key).verify(rewritten_crf, topic_context)

        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_eq = ex.submit(_eq)
            fut_verify = ex.submit(_verify)
            return fut_eq.result(), fut_verify.result()

    @staticmethod
    def _crf_to_question(crf: dict, context: str) -> str:
        """CRF と文脈から問いを生成。文脈には題材または前週の焦点が入る。"""
        return (
            f"{context}\n\n"
            f"現在の CRF:\n"
            f"  XX（自分）: {crf.get('xx', '?')}\n"
            f"  YY（相手）: {crf.get('yy', '?')}\n"
            f"  ZZ（差し出すもの）: {crf.get('zz', '?')}\n"
            f"  AA（得たいもの）: {crf.get('aa', '?')}\n\n"
            f"この関係について、どう設計するか？"
        )

    @staticmethod
    def _build_focused_context(
        original_topic: str, current_crf: dict, next_focus: dict,
    ) -> str:
        """Phase 5.1: 非成立ケースを起点にした次週の文脈を構築。"""
        case_name = next_focus.get("case_name", "") or "（ケース名未取得）"
        reason = next_focus.get("reason", "") or "（理由未取得）"
        return (
            f"題材: {original_topic}\n"
            f"前週の議論で、CRF が『{case_name}』のケースで成立しなかった。\n"
            f"理由: {reason}\n"
            f"今週は、このケースで CRF を成立させるには何が必要かを議論する。"
        )

    # ─── 画面表示ヘルパー（_run_single_week 内から呼ぶ） ───

    @staticmethod
    def _print_synthesizer(synth: dict) -> None:
        print("\n【寺西エージェント Path A（SynthesizerAgent）】")
        print(f"  ノイズ: {synth.get('noise_picked', '') or '(なし)'}")
        print(f"  発散: {synth.get('divergence', '') or '(なし)'}")
        print(f"  整理: {synth.get('structuring', '') or '(なし)'}")
        print(f"  検証: {synth.get('verification', '') or '(なし)'}")
        print(f"  比喩拡張: {synth.get('metaphor_extension', '') or '(なし)'}")

    @staticmethod
    def _print_sub_agents(subs: dict) -> None:
        concretizer = subs.get("concretizer") or {}
        abstractor = subs.get("abstractor") or {}
        verifier = subs.get("verifier") or {}
        summarizer_sub = subs.get("summarizer_sub") or {}
        print("\n【寺西エージェント Path B】")
        print("  ConcretizerAgent（具体化）:")
        for e in (concretizer.get("concrete_examples") or []) or ["(なし)"]:
            print(f"    - {e}")
        print("  AbstractorAgent（上位概念化）:")
        for c in (abstractor.get("upper_concepts") or []) or ["(なし)"]:
            print(f"    - {c}")
        print("  VerifierAgent（別視点検証）:")
        for a in (verifier.get("alternative_axes") or []) or ["(なし)"]:
            print(f"    別の軸: {a}")
        print(f"    検証メモ: {verifier.get('verification_notes', '') or '(なし)'}")
        print("  SummarizerSubAgent（まとめ）:")
        print(f"    まとめ: {summarizer_sub.get('summary', '') or '(なし)'}")
        print(f"    構造: {summarizer_sub.get('structure', '') or '(なし)'}")

    @staticmethod
    def _print_viewpoints(viewpoints: dict) -> None:
        players = viewpoints.get("players") or []
        print("\n【視点洗い出し】")
        print(f"  プレイヤー: {', '.join(players) if players else '(なし)'}")
        # lens を軸から原理へ: principle 一本を表示。旧 axes / common_traits は
        # スキーマから消えたので表示しない。
        principle = viewpoints.get("principle", "")
        if principle:
            print(f"  原理 (principle): {principle}")
        else:
            print(f"  原理 (principle): (未取得)")
        # egg-binding v0.4: bound / foundation_echo / candidate / none
        egg = viewpoints.get("egg")
        if isinstance(egg, dict) and egg.get("status"):
            status = egg.get("status")
            if status == "bound":
                print(f"  egg: {egg.get('id') or '(id 欠落)'}")
            elif status == "foundation_echo":
                print(f"  egg(foundation echo): {egg.get('id') or '(id 欠落)'}")
            elif status == "candidate":
                cand = egg.get("candidate_egg") or "(candidate_egg 欠落)"
                print(f"  egg候補: {cand}")
            else:
                print(f"  egg: (none)")

    @staticmethod
    def _print_rewritten_crf(rewritten: dict, change: str) -> None:
        print("\n【書き直された CRF】")
        print(f"  XX（自分）: {rewritten.get('xx', '(未取得)')}")
        print(f"  YY（相手）: {rewritten.get('yy', '(未取得)')}")
        print(f"  ZZ（差し出すもの）: {rewritten.get('zz', '(未取得)')}")
        print(f"  AA（得たいもの）: {rewritten.get('aa', '(未取得)')}")
        print(f"  変化: {change or '(説明なし)'}")

    @staticmethod
    def _print_equivalence(equivalence: dict) -> None:
        is_eq = bool(equivalence.get("is_equivalent"))
        mark = "✓" if is_eq else "✗"
        print("\n【対価等価性評価】")
        print(f"  等価か: {mark}")
        print(f"  判定理由: {equivalence.get('judgment_reason', '') or '(なし)'}")
        if not is_eq:
            missing = equivalence.get("missing_for_equivalence", "")
            if missing:
                print(f"  足りないもの: {missing}")

    @staticmethod
    def _print_case_verification(case_verification: dict) -> None:
        """Phase 5.1: 等価判定 true の週で実施した仮説検証の結果を表示。"""
        print("\n【仮説検証（異なるケースでの検証）】")
        verdict = case_verification.get("overall_verdict", "")
        print(f"  全体判定: {verdict}")
        cases = case_verification.get("cases") or []
        if cases:
            print("\n  ケースごとの検証:")
            for case in cases:
                mark = "✓" if case.get("is_equivalent") else "✗"
                case_name = case.get("case_name", "(名前なし)")
                print(f"    {mark} {case_name}: "
                      f"{'成立' if case.get('is_equivalent') else '非成立'}")
                judgment = case.get("judgment", "")
                if judgment:
                    print(f"      判定: {judgment}")
                if not case.get("is_equivalent"):
                    missing = case.get("missing_for_equivalence", "")
                    if missing:
                        print(f"      足りないもの: {missing}")
        else:
            print("  （ケース取得なし）")

        next_focus = case_verification.get("next_focus") or {}
        focus_name = next_focus.get("case_name", "")
        if focus_name:
            print(f"\n  次週の焦点: {focus_name}")
            reason = next_focus.get("reason", "")
            if reason:
                print(f"  選択理由: {reason}")
        else:
            print("\n  → robust（すべてのケースで成立、ループ終了）")

    @staticmethod
    def _print_phase6(phase6_result: dict) -> None:
        """Phase 6 拡張の結果を画面表示（Step 5: translate_back 統合版）。

        established 時: analogical_new_crf（異業界での構造）と translated_crf
        （元題材への翻訳、採用版）の両方を表示。
        abandoned 時: 最後の attempt の translation.reasoning も補足表示。
        """
        status = phase6_result.get("status", "?")
        attempts = phase6_result.get("attempts") or []
        mode = phase6_result.get("mode", "?")
        target_case = phase6_result.get("target_case")

        header = f"\n【Phase 6 拡張】 mode={mode}"
        if target_case and isinstance(target_case, dict):
            case_name = target_case.get("case_name", "")
            if case_name:
                header += f" (target_case=「{case_name}」)"
        print(header)
        print(f"  status: {status}")
        print(f"  attempts: {len(attempts)} / {PHASE6_MAX_ATTEMPTS}")

        if status == "established":
            analogical = phase6_result.get("analogical_new_crf") or {}
            translated = phase6_result.get("new_crf") or {}
            translation = phase6_result.get("translation") or {}

            print("\n  ◆ 異業界で発見した構造 (analogical_new_crf):")
            print(f"    XX: {analogical.get('xx', '(未取得)')}")
            print(f"    YY: {analogical.get('yy', '(未取得)')}")
            print(f"    ZZ: {analogical.get('zz', '(未取得)')}")
            print(f"    AA: {analogical.get('aa', '(未取得)')}")

            print("\n  ◆ 元題材への翻訳 (採用版、new_crf):")
            print(f"    XX: {translated.get('xx', '(未取得)')}")
            print(f"    YY: {translated.get('yy', '(未取得)')}")
            print(f"    ZZ: {translated.get('zz', '(未取得)')}")
            print(f"    AA: {translated.get('aa', '(未取得)')}")

            quality = translation.get("translation_quality", "(未取得)")
            print(f"\n  ◆ translation_quality: {quality}")
            mapping = translation.get("translation_mapping") or []
            if mapping:
                print("  ◆ translation_mapping:")
                for m in mapping:
                    print(f"    - {m.get('analogical', '?')} → {m.get('original', '?')}")
            reasoning = translation.get("reasoning", "")
            if reasoning:
                print(f"  ◆ reasoning: {reasoning}")

        elif status == "abandoned":
            print("  → 構造的成立を発見できず、元 CRF を継続")
            # 最後の attempt の translation.reasoning（あれば）を補足表示
            last_translation = None
            for a in reversed(attempts):
                t = a.get("translation")
                if isinstance(t, dict):
                    last_translation = t
                    break
            if last_translation:
                print(
                    f"  ◆ 直近 translation: quality="
                    f"{last_translation.get('translation_quality', '?')}, "
                    f"establishment_in_original_domain="
                    f"{last_translation.get('establishment_in_original_domain', False)}"
                )
                reasoning = last_translation.get("reasoning", "")
                if reasoning:
                    print(f"    reasoning: {reasoning}")

    # ─── Stage 3 ───────────────────────────

    def stage3_essence(
        self, topic: str, initial_crf: dict, final_crf: dict,
        weeks: list[dict],
    ) -> dict:
        return self.final_summarizer.extract_essence(
            topic, initial_crf, final_crf, weeks,
        )

    # ─── 入り口 ───────────────────────────

    def run(self, topic: str) -> dict:
        """Stage 1 → Stage 2 → Stage 3 を順に実行。"""
        constraints, initial_crf, refiner_turns = self.stage1_initial_crf()
        weeks, final_crf, final_status, final_crf_source = self.stage2_main_loop(
            topic, initial_crf, constraints,
        )
        essence = self.stage3_essence(topic, initial_crf, final_crf, weeks)

        return {
            "topic": topic,
            "model": MODEL,
            "constraints": constraints,
            "initial_crf": initial_crf,
            "final_crf": final_crf,
            # 指示文 I: final_crf がどこから来たかの明示タグ
            "final_crf_source": final_crf_source,
            "weeks": weeks,
            "final_status": final_status,
            # フェーズ 1-A: Week 1/2 で蓄積された不成立サブ論点・WorkPlan 要素
            "sub_issues": list(self._stage2_sub_issues),
            "workplan_elements": list(self._stage2_workplan_elements),
            # 指示文 E-1: AA 矯正後の sub_issues と FailureRecast の生グループ
            "aa_corrected_sub_issues":
                list(self._stage2_aa_corrected_sub_issues),
            "failure_recast_groups":
                list(self._stage2_failure_recast_groups),
            # Phase7 (missing-recursion) 計装（反証用）
            "phase7_log": dict(self._stage2_phase7_log),
            "essence": essence,
            "crf_refiner_turns": refiner_turns,
            # ファイル全体・主要 agent の版を出力 JSON に記録（後追跡用）
            "minimal_brushup_version": MINIMAL_BRUSHUP_VERSION,
            "agent_versions": {
                "CRFCaseVerifier": CRFCaseVerifier.VERSION,
                "ViewpointEnumerator": ViewpointEnumerator.VERSION,
                "CRFRewriter": CRFRewriter.VERSION,
                "FailureRecastAgent": FailureRecastAgent.VERSION,
                "provenance_order": "0.1",
            },
        }


# ────────────────────────────────────────
# 最終ヘッダー表示
# ────────────────────────────────────────

def print_final_header(result: dict) -> None:
    """Phase 5 の最終ヘッダー表示。題材→CRF変化→週ごと→エッセンス。"""
    bar = "=" * 60
    print(f"\n{bar}\n最終結果\n{bar}\n")

    topic = result.get("topic", "(未取得)")
    initial_crf = result.get("initial_crf") or {}
    final_crf = result.get("final_crf") or {}
    weeks = result.get("weeks") or []
    final_status = result.get("final_status", "exhausted")
    essence = result.get("essence") or {}
    refiner_turns = result.get("crf_refiner_turns", 0)

    print(f"題材: {topic}")
    print(f"CRF refiner ターン数: {refiner_turns}")
    print(f"週数: {len(weeks)} / {MAX_WEEKS}")
    print(f"最終ステータス: {final_status}")

    print("\n【初期 CRF】")
    print(f"  XX: {initial_crf.get('xx', '(未取得)')}")
    print(f"  YY: {initial_crf.get('yy', '(未取得)')}")
    print(f"  ZZ: {initial_crf.get('zz', '(未取得)')}")
    print(f"  AA: {initial_crf.get('aa', '(未取得)')}")

    print("\n【最終 CRF】")
    print(f"  XX: {final_crf.get('xx', '(未取得)')}")
    print(f"  YY: {final_crf.get('yy', '(未取得)')}")
    print(f"  ZZ: {final_crf.get('zz', '(未取得)')}")
    print(f"  AA: {final_crf.get('aa', '(未取得)')}")

    print("\n【週ごとの CRF 変化】")
    for w in weeks:
        week_num = w.get("week", "?")
        current = w.get("current_crf") or {}
        rewritten = w.get("rewritten_crf") or {}
        eq = w.get("equivalence") or {}
        eq_mark = "✓ 等価" if eq.get("is_equivalent") else "✗ 非等価"
        print(f"\n  Week {week_num} ({eq_mark}):")
        print(
            f"    {current.get('xx', '?')} / {current.get('yy', '?')} / "
            f"{current.get('zz', '?')} / {current.get('aa', '?')}"
        )
        print("       ↓")
        print(
            f"    {rewritten.get('xx', '?')} / {rewritten.get('yy', '?')} / "
            f"{rewritten.get('zz', '?')} / {rewritten.get('aa', '?')}"
        )
        change = w.get("change_from_original", "")
        if change:
            print(f"    変化: {change}")

    # Phase 5.1: 仮説検証フェーズを通った週のサマリ
    weeks_with_verification = [
        w for w in weeks if w.get("case_verification")
    ]
    if weeks_with_verification:
        print("\n【週ごとの仮説検証結果サマリ】")
        for w in weeks_with_verification:
            cv = w.get("case_verification") or {}
            verdict = cv.get("overall_verdict", "(取得失敗)")
            print(f"\n  Week {w.get('week', '?')} (✓ 等価):")
            print(f"    検証: {verdict}")
            if verdict != "robust":
                next_focus = cv.get("next_focus") or {}
                focus_name = next_focus.get("case_name", "")
                if focus_name:
                    print(f"    非成立ケース: {focus_name}")
                reason = next_focus.get("reason", "")
                if reason:
                    print(f"    次週の焦点: {reason}")

    # Phase 6: 週ごとの Phase 6 拡張サマリ（Step 5: translate_back 情報も）
    print("\n【週ごとの Phase 6 サマリ】")
    for w in weeks:
        week_num = w.get("week", "?")
        phase6 = w.get("phase6")
        if phase6 is None:
            print(f"  Week {week_num}: Phase 6 起動せず")
            continue
        status = phase6.get("status", "?")
        mode = phase6.get("mode", "?")
        attempts = phase6.get("attempts") or []
        attempts_count = len(attempts)

        if status == "established":
            # translate_back の quality を取得
            translation = phase6.get("translation") or {}
            quality = translation.get("translation_quality", "?")
            print(
                f"  Week {week_num}: ✓ Phase 6 成立 "
                f"(mode={mode}, attempt {attempts_count} で発見、翻訳 quality={quality})"
            )
        elif status == "abandoned":
            # abandoned の理由を診断: 全 attempt で何が起きたかをカウント
            translate_failed = sum(
                1 for a in attempts
                if isinstance(a.get("translation"), dict)
                and not a["translation"].get("establishment_in_original_domain", False)
            )
            judge_failed = sum(
                1 for a in attempts
                if isinstance(a.get("judgment"), dict)
                and not a["judgment"].get("established", False)
                and a.get("translation") is None
            )
            none_skipped = sum(
                1 for a in attempts
                if a.get("missing_actor", {}).get("missing_actor") == "NONE"
            )
            reason_parts = []
            if translate_failed:
                reason_parts.append(f"translate_back 失敗 {translate_failed}")
            if judge_failed:
                reason_parts.append(f"judge 不成立 {judge_failed}")
            if none_skipped:
                reason_parts.append(f"不在役者なし {none_skipped}")
            reason_str = (
                f"、{' / '.join(reason_parts)}" if reason_parts else ""
            )
            print(
                f"  Week {week_num}: ✗ Phase 6 諦め "
                f"(mode={mode}, {attempts_count} attempts{reason_str})"
            )
        else:
            print(f"  Week {week_num}: Phase 6 status={status} (mode={mode})")

    print("\n【最終エッセンス（中学生レベル）】")
    if essence.get("_parse_error"):
        print(f"  (エッセンス抽出に失敗: {essence.get('reason', '')})")
    else:
        print(f"  タイトル: {essence.get('title_1line', '(未取得)')}")
        print(f"  議論前→議論後: {essence.get('before_after', '(未取得)')}")
        print(f"  核心の発見: {essence.get('key_finding', '(未取得)')}")
        print(f"  エッセンス:\n    {essence.get('essence', '(未取得)')}")

    print(f"\n{bar}")


# ────────────────────────────────────────
# main
# ────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="HDA Brushup Agent (Phase 5.1 + 卵バージョン切替)",
    )
    parser.add_argument(
        "--eggs",
        choices=list(KNOWLEDGE_FILES.keys()),
        default="all",
        help=(
            "卵バージョンの選択。"
            "all: 通常運用（Columbus Eggs 全部入り）。"
            "none: 仮説検証実験用（卵 0 個版、CRF/レンズの基本概念は維持）。"
        ),
    )
    parser.add_argument(
        "--no-phase6",
        action="store_true",
        help=(
            "Phase 6 拡張を無効化（Phase 5.1 と同じ動作になる）。"
            "等価非成立時の監督・役者による構造的成立探索をスキップする。"
        ),
    )
    # 非対話 (CLI) モード用の引数（Brain B Step 4 から subprocess で呼ぶときに使う）
    # 既存の対話モードは --topic を指定しない場合に維持される。
    parser.add_argument(
        "--topic",
        default=None,
        help=(
            "題材を CLI から直接指定（非対話モード）。"
            "指定すると input() による題材取得をスキップする。"
        ),
    )
    parser.add_argument(
        "--reuse-constraints-json",
        default=None,
        help=(
            "ContextConstrainer の 3 問への回答を JSON 文字列で指定し、"
            "CRF 対話（3 問 + CRFRefiner 違和感対話）をスキップする。"
            "brain_b_step4 が Round 2+ で Round 1 の constraints を引き継ぐための"
            "内部用フラグ。人間が手動で実行する場合は使用しない。"
            "例: '{\"subject_and_counterpart\":\"...\",\"what_to_offer\":\"...\",\"what_to_gain\":\"...\"}'"
        ),
    )
    parser.add_argument(
        "--target-case-json",
        default=None,
        help=(
            "Phase 6 モード B に直接渡す target_case を JSON 文字列で指定。"
            "例: '{\"case_name\":\"...\",\"reason\":\"...\",\"missing\":\"...\"}'。"
            "指定すると stage2 の通常ループをスキップし、Week 1 で target_case 付き Phase 6 を強制起動。"
            "Brain B Step 4 から再要求するときに使う。"
        ),
    )
    parser.add_argument(
        "--weeks",
        type=int,
        default=MAX_WEEKS,
        help=(
            f"Stage 2 のメインループ最大週数（既定: {MAX_WEEKS}）。"
            "--weeks 1 でクイック実行（テスト用）。"
            "MAX_WEEKS モジュール定数を実行時に上書きする。"
        ),
    )
    parser.add_argument(
        "--phase6-max-attempts",
        type=int,
        default=None,
        help=(
            f"Phase 6 の 1 ケースあたりの最大 attempt 数（既定: {PHASE6_MAX_ATTEMPTS}）。"
            "--phase6-max-attempts 1 で再試行なし（コスト 1/3、不成立を粘らない）。"
            "PHASE6_MAX_ATTEMPTS モジュール定数を実行時に上書きする。"
        ),
    )
    parser.add_argument(
        "--meaning-check-max-retries",
        type=int,
        default=None,
        help=(
            f"意味チェッカー不合格時の再生成回数（既定: {MEANING_CHECK_MAX_RETRIES}"
            "、つまり生成計 {既定+1} 回）。"
            "0 = 再生成なし（1 回判定だけ、不合格は通す）、"
            "2 = 計 3 回（旧既定、品質重視、コスト 2-3x）。"
            "MEANING_CHECK_MAX_RETRIES モジュール定数を実行時に上書きする。"
        ),
    )
    # Lower checker は既定で OFF (MEANING_CHECK_SKIP_LOWER_ALL=True)。
    # --lower-check で復活、--no-lower-check は冗長だが後方互換のため残す。
    _lower_group = parser.add_mutually_exclusive_group()
    _lower_group.add_argument(
        "--lower-check",
        dest="lower_check",
        action="store_true",
        default=None,
        help=(
            "LowerEggChecker (#38 視点変換チェッカー) を有効化（既定: OFF）。"
            "厳密な品質確認をしたい場合に指定。コスト +$2.8/run。"
        ),
    )
    _lower_group.add_argument(
        "--no-lower-check",
        dest="lower_check",
        action="store_false",
        default=None,
        help="LowerEggChecker をスキップ（既定動作と同じ、明示用）。",
    )
    parser.add_argument(
        "--inject-knowledge",
        action="store_true",
        help=(
            "HDA Responder / Phase6 Supervisor / Phase6 Actor の system に knowledge "
            "(knowledge_v10_6.md, 約 50K tokens) を注入する。既定 OFF（Stage A "
            "プロンプトに卵情報 190 言及が含まれており、HDA の議論は概ね Stage A "
            "だけで成立する）。SubIssueGenerator は本フラグに関わらず常に knowledge "
            "を受け取る。削減効果が逆向き（注入で +$7.5/run）になる点に注意。"
        ),
    )
    parser.add_argument(
        "--cheap-hda",
        action="store_true",
        help=(
            "HDA Responder だけを最軽量モデル (test profile = Haiku) で実行する。"
            "HDA はノイズ生成主体で内容の質を問わない用途向け。"
            "他の agent (Path A/B, Phase6 等) は MODEL グローバル (full=Opus) のまま。"
            "削減効果: 実測 -$3-4/run（HDA Responder $6 → $0.2 級）。"
        ),
    )
    parser.add_argument(
        "--model-profile",
        choices=sorted(MODEL_PROFILES.keys()),
        default=None,
        help=(
            "モデルプロファイル切替。"
            "test=最軽量(Haiku) / light=中量(Sonnet) / full=Opus(既定)。"
            "未指定なら現状の MODEL 定数 (full) を使用。"
        ),
    )
    parser.add_argument(
        "--test-mode",
        choices=sorted(TEST_MODES),
        default="prod",
        help=(
            "テストモード（動作軸、--model-profile とは独立）。"
            "smoke=最軽量、意味チェッカー off、Phase6 完全 off（日常の動作確認）。"
            "structure=意味チェッカー off、Phase6 は通常通り全ケース・フル attempt"
            "（構造検証用）。prod=既存挙動（既定）。"
            "smoke 指定時、--model-profile 未指定なら test を自動適用。"
        ),
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()

    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("エラー: .env に ANTHROPIC_API_KEY が設定されていません。", file=sys.stderr)
        return 1

    # 起動時に minimal_brushup のバージョンを表示（プロンプト変更の追跡用）
    print(f"[情報] minimal_brushup v{MINIMAL_BRUSHUP_VERSION}", file=sys.stderr)

    # --weeks で MAX_WEEKS を上書き（テスト用クイック実行）
    if args.weeks is not None and args.weeks > 0:
        global MAX_WEEKS
        if args.weeks != MAX_WEEKS:
            print(f"[情報] MAX_WEEKS を {MAX_WEEKS} → {args.weeks} に変更",
                  file=sys.stderr)
        MAX_WEEKS = args.weeks

    # --phase6-max-attempts で PHASE6_MAX_ATTEMPTS を上書き（コスト制御）
    if args.phase6_max_attempts is not None and args.phase6_max_attempts > 0:
        global PHASE6_MAX_ATTEMPTS
        if args.phase6_max_attempts != PHASE6_MAX_ATTEMPTS:
            print(
                f"[情報] PHASE6_MAX_ATTEMPTS を {PHASE6_MAX_ATTEMPTS} "
                f"→ {args.phase6_max_attempts} に変更",
                file=sys.stderr,
            )
        PHASE6_MAX_ATTEMPTS = args.phase6_max_attempts

    # --meaning-check-max-retries で MEANING_CHECK_MAX_RETRIES を上書き
    if args.meaning_check_max_retries is not None and args.meaning_check_max_retries >= 0:
        global MEANING_CHECK_MAX_RETRIES
        if args.meaning_check_max_retries != MEANING_CHECK_MAX_RETRIES:
            print(
                f"[情報] MEANING_CHECK_MAX_RETRIES を {MEANING_CHECK_MAX_RETRIES} "
                f"→ {args.meaning_check_max_retries} に変更（生成計 "
                f"{args.meaning_check_max_retries + 1} 回）",
                file=sys.stderr,
            )
        MEANING_CHECK_MAX_RETRIES = args.meaning_check_max_retries
        # brain_b / brain_b_step2 にも伝播（値コピー対策）
        for mod_name in ("brain_b", "brain_b_step2"):
            mod = sys.modules.get(mod_name)
            if mod is not None and hasattr(mod, "MEANING_CHECK_MAX_RETRIES"):
                mod.MEANING_CHECK_MAX_RETRIES = MEANING_CHECK_MAX_RETRIES

    # --lower-check / --no-lower-check で LowerEggChecker のスキップを上書き
    # 既定（None）は MEANING_CHECK_SKIP_LOWER_ALL のグローバル既定 (True = スキップ) に従う
    _lc = getattr(args, "lower_check", None)
    if _lc is True:  # --lower-check 指定 → 有効化
        _set_meaning_check_skip_lower_all(False)
        print("[情報] LowerEggChecker (#38) を有効化 (--lower-check)", file=sys.stderr)
    elif _lc is False:  # --no-lower-check 指定 → スキップ（既定と同じ、明示確認）
        _set_meaning_check_skip_lower_all(True)
        print("[情報] LowerEggChecker (#38) をスキップ (--no-lower-check)", file=sys.stderr)
    else:
        if MEANING_CHECK_SKIP_LOWER_ALL:
            print("[情報] LowerEggChecker (#38) スキップ (既定)。"
                  "有効化するには --lower-check を指定。", file=sys.stderr)

    # --test-mode を先に適用（smoke は MEANING_CHECK_ENABLED / PHASE6_ENABLED を
    # 書換し、model-profile 未指定なら test も連動適用する）
    if args.test_mode and args.test_mode != "prod":
        applied = _apply_test_mode(
            args.test_mode,
            model_profile_explicit=args.model_profile is not None,
        )
        print(
            f"[情報] test-mode: {args.test_mode} "
            f"(meaning_check={applied['meaning_check_enabled']}, "
            f"phase6={applied['phase6_enabled']}, "
            f"model_overridden={applied['model_overridden']})",
            file=sys.stderr,
        )

    # --model-profile でモデルを切替
    if args.model_profile:
        new_model = _apply_model_profile(args.model_profile)
        print(f"[情報] model profile: {args.model_profile} → {new_model}",
              file=sys.stderr)

    knowledge_filename = KNOWLEDGE_FILES[args.eggs]
    knowledge_path = KNOWLEDGE_DIR / knowledge_filename
    print(f"卵バージョン: {args.eggs} ({knowledge_filename})")

    # 題材の取得を前倒し（ファイル名に題材スニペットを入れるため、ログパス設定前に
    # topic を確定する）。--topic で CLI 指定があれば input() スキップ。
    # ※ --topic の有無は「題材入力プロンプトのスキップ可否」だけを決める。
    # CRF（ContextConstrainer の 3 問 + CRFRefiner 違和感対話）は常に実行する。
    topic_from_cli = bool(args.topic)
    if topic_from_cli:
        topic = args.topic.strip()
        if not topic:
            print("エラー: --topic が空文字です。", file=sys.stderr)
            return 1
        print(f"\n題材: {topic[:100]}")
    else:
        try:
            topic = input("題材を入力してください > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(
                "\nエラー: 題材の入力中に中断されました（stdin が端末でない場合は"
                "--topic を指定してください）。", file=sys.stderr,
            )
            return 1
        if not topic:
            print("エラー: 題材が空です。", file=sys.stderr)
            return 1

    _topic_slug = topic_slug(topic)
    _test_mode = args.test_mode or "prod"

    # トークン使用量計測ログのパス設定（instrumentation.py が利用可能なら自動、
    # ファイル名に test_mode と題材スニペットを組み込む）
    if _auto_set_token_log_path is not None:
        _tok_log = _auto_set_token_log_path(
            prefix="token_usage_log", topic=topic, test_mode=_test_mode,
        )
        if _tok_log is not None:
            print(f"[情報] トークン使用量ログ: {_tok_log}", file=sys.stderr)

    # 意味チェッカー（卵 #37 + #38）のコスト警告
    if MEANING_CHECK_ENABLED and _meaning_check_run_checkers is not None:
        print(
            "[コスト警告] 意味チェッカー (卵 #37 + #38) が有効です。"
            "全 LLM 呼び出しに対し追加で 2 個の判定呼び出しが発生し、"
            f"不合格時は最大 {MEANING_CHECK_MAX_RETRIES} 回まで再生成します。"
            "セッション全体で API コスト・遅延が 3〜9 倍になる可能性があります。"
            "オフにするには環境変数 MEANING_CHECK_DISABLED=1 を設定してください。",
            file=sys.stderr,
        )
        # 詳細ログ（JSONL）を outputs/ 配下に出す。各 attempt の合格/不合格、
        # negative/positive/expected_output 等を 1 行ずつ追記。
        OUTPUT_DIR.mkdir(exist_ok=True)
        _log_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        _log_path = (
            OUTPUT_DIR
            / f"meaning_check_log_{_log_ts}_{_test_mode}_{_topic_slug}.jsonl"
        )
        _set_meaning_check_log_path(_log_path)
        print(f"[情報] 意味チェッカー詳細ログ: {_log_path}", file=sys.stderr)
    elif _meaning_check_run_checkers is None:
        print("[情報] meaning_checker モジュール未検出、意味チェッカーをスキップ",
              file=sys.stderr)
    else:
        print("[情報] 意味チェッカー無効 (MEANING_CHECK_DISABLED=1)",
              file=sys.stderr)

    try:
        knowledge = load_text(knowledge_path)
        stage_a_prompt = load_text(PROMPT_PATH)
    except (FileNotFoundError, OSError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    # references/ から参考資料を自動ロード（あれば HDAResponder に注入される）
    references_text, references_files = _load_references(REFERENCES_DIR)
    if references_files:
        print(f"参考資料: {len(references_files)} ファイル読込")
        for name in references_files:
            print(f"  - {name}")
    else:
        print(f"参考資料: なし（{REFERENCES_DIR.name}/ が空または不在）")

    # Phase 6 プロンプト 5 個をロード（--no-phase6 でも一応読み込む。失敗時は警告のみ）
    phase6_enabled = PHASE6_ENABLED and not args.no_phase6
    phase6_prompts: dict[str, str] = {}
    if phase6_enabled:
        try:
            for key, filename in PHASE6_PROMPT_FILES.items():
                phase6_prompts[key] = load_text(PHASE6_PROMPTS_DIR / filename)
            print(f"Phase 6 拡張: 有効（プロンプト {len(phase6_prompts)} ファイル読込）")
        except (FileNotFoundError, OSError) as e:
            print(f"警告: Phase 6 プロンプト読込失敗 → 無効化: {e}", file=sys.stderr)
            phase6_enabled = False
            phase6_prompts = {}
    else:
        print("Phase 6 拡張: 無効（--no-phase6 または PHASE6_ENABLED=False）")

    # --inject-knowledge で HDA / Phase6 への knowledge 注入を ON にする
    _inject = bool(getattr(args, "inject_knowledge", False))
    if _inject:
        print("[情報] --inject-knowledge: HDA / Phase6 に knowledge を注入",
              file=sys.stderr)
    else:
        print("[情報] knowledge 注入 OFF (HDA / Phase6 は Stage A プロンプトのみ)。"
              "ON にするには --inject-knowledge を指定。", file=sys.stderr)
    _cheap_hda = bool(getattr(args, "cheap_hda", False))
    if _cheap_hda:
        print(f"[情報] --cheap-hda: HDA Responder を {MODEL_PROFILES['test']} で実行 "
              "(他の agent は MODEL グローバルのまま)",
              file=sys.stderr)
    orchestrator = BrushupOrchestrator(
        api_key, knowledge, stage_a_prompt, references=references_text,
        phase6_enabled=phase6_enabled,
        phase6_prompts=phase6_prompts,
        inject_knowledge=_inject,
        cheap_hda=_cheap_hda,
    )

    # target_case の解析（CLI 経由で渡される）
    target_case: dict | None = None
    if args.target_case_json:
        try:
            target_case = json.loads(args.target_case_json)
            if not isinstance(target_case, dict):
                print("エラー: --target-case-json は dict である必要があります",
                      file=sys.stderr)
                return 1
            print(f"target_case: "
                  f"{target_case.get('case_name', '(unnamed)')}")
        except json.JSONDecodeError as e:
            print(f"エラー: --target-case-json のパース失敗: {e}", file=sys.stderr)
            return 1

    # --reuse-constraints-json: brain_b_step4 が Round 2+ で Round 1 の constraints を
    # 引き継ぐための内部用フラグ。これがあれば CRF 対話を完全スキップする。
    reuse_constraints: dict | None = None
    if args.reuse_constraints_json:
        try:
            reuse_constraints = json.loads(args.reuse_constraints_json)
            if not isinstance(reuse_constraints, dict):
                print("エラー: --reuse-constraints-json は dict である必要があります",
                      file=sys.stderr)
                return 1
        except json.JSONDecodeError as e:
            print(f"エラー: --reuse-constraints-json のパース失敗: {e}",
                  file=sys.stderr)
            return 1

    result: dict = {}
    interrupted = False
    try:
        # Stage 1: constraints と initial_crf を決定する。経路は 3 通り：
        #   (1) --reuse-constraints-json 指定: 与えられた constraints を再利用、対話スキップ
        #   (2) smoke モード: 題材から LLM で CRF を生成（対話を挟まず何度も回せる）
        #   (3) 既定: stage1_initial_crf() で ContextConstrainer 3 問 + CRFRefiner 違和感対話
        if reuse_constraints is not None:
            constraints = reuse_constraints
            initial_crf = build_initial_crf(orchestrator.client, constraints)
            refiner_turns = 0
            print(
                f"[CRF 引継ぎ] reuse-constraints-json を使用 (refiner スキップ)。"
                f"initial CRF: XX={initial_crf.get('xx','?')[:40]}, "
                f"YY={initial_crf.get('yy','?')[:40]}"
            )
        elif args.test_mode == "smoke":
            constraints, initial_crf = smoke_generate_initial_crf(
                orchestrator.client, topic,
            )
            refiner_turns = 0
            print(
                f"[smoke モード] 題材から LLM 生成 initial CRF: "
                f"XX={initial_crf.get('xx','?')[:40]}, "
                f"YY={initial_crf.get('yy','?')[:40]}, "
                f"ZZ={initial_crf.get('zz','?')[:40]}, "
                f"AA={initial_crf.get('aa','?')[:40]}"
            )
        else:
            constraints, initial_crf, refiner_turns = (
                orchestrator.stage1_initial_crf()
            )

        # Stage 2: target_case 指定なら直接モード、未指定なら通常ループ
        if target_case:
            # stage2_with_target_case は旧 3 要素戻り値、final_crf_source は
            # ここでは生成しない（Phase6 直接モード、後段で kind="phase6_new_crf"
            # 等が必要なら別途実装）。デフォルトで "phase6_target" を入れる。
            weeks, final_crf, final_status = (
                orchestrator.stage2_with_target_case(
                    topic, initial_crf, constraints, target_case,
                )
            )
            final_crf_source = {
                "kind": "phase6_target",
                "week_index": None,
            }
        else:
            weeks, final_crf, final_status, final_crf_source = (
                orchestrator.stage2_main_loop(
                    topic, initial_crf, constraints,
                )
            )

        # Stage 3
        essence = orchestrator.stage3_essence(
            topic, initial_crf, final_crf, weeks,
        )

        result = {
            "topic": topic,
            "model": MODEL,
            "constraints": constraints,
            "initial_crf": initial_crf,
            "final_crf": final_crf,
            # 指示文 I: final_crf のソース週情報（Brain B が viewpoints を
            # 「final_crf と同じ週」から読むために使う）
            "final_crf_source": final_crf_source,
            "weeks": weeks,
            "final_status": final_status,
            "sub_issues": list(getattr(orchestrator, "_stage2_sub_issues", [])),
            "workplan_elements": list(getattr(orchestrator, "_stage2_workplan_elements", [])),
            # 指示文 E-1: AA 矯正後の sub_issues と生グループ
            "aa_corrected_sub_issues": list(
                getattr(orchestrator, "_stage2_aa_corrected_sub_issues", [])
            ),
            "failure_recast_groups": list(
                getattr(orchestrator, "_stage2_failure_recast_groups", [])
            ),
            # Phase7 (missing-recursion) 計装（反証用）
            "phase7_log": dict(getattr(orchestrator, "_stage2_phase7_log", {}) or {}),
            # ファイル全体・主要 agent の版を出力 JSON に記録
            "minimal_brushup_version": MINIMAL_BRUSHUP_VERSION,
            "agent_versions": {
                "CRFCaseVerifier": CRFCaseVerifier.VERSION,
                "ViewpointEnumerator": ViewpointEnumerator.VERSION,
                "CRFRewriter": CRFRewriter.VERSION,
                "FailureRecastAgent": FailureRecastAgent.VERSION,
                "MissingCRFGateAgent": MissingCRFGateAgent.VERSION,
                "MissingToCRFAgent": MissingToCRFAgent.VERSION,
                "MissingDedupAgent": MissingDedupAgent.VERSION,
            },
            "essence": essence,
            "crf_refiner_turns": refiner_turns,
            "topic_from_cli": topic_from_cli,
            "crf_reused": reuse_constraints is not None,
            "target_case_input": target_case,
        }
    except KeyboardInterrupt:
        interrupted = True
        print("\n中断されました。途中までの結果を保存します。", file=sys.stderr)

    if not result:
        result = {
            "topic": topic,
            "model": MODEL,
            "constraints": {},
            "initial_crf": {},
            "final_crf": {},
            "weeks": [],
            "final_status": "interrupted" if interrupted else "error",
            "sub_issues": [],
            "workplan_elements": [],
            "essence": {},
            "crf_refiner_turns": 0,
        }

    # 卵バージョン情報を保存（実行後の比較分析用）
    result["eggs_version"] = args.eggs
    result["knowledge_file"] = knowledge_filename
    # 参考資料の使用履歴も保存（中身は重いのでファイル名だけ）
    result["references_files"] = references_files
    # Phase 6 拡張の有効/無効も保存
    result["phase6_enabled"] = phase6_enabled

    print_final_header(result)

    try:
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            OUTPUT_DIR
            / f"output_{timestamp}_{_test_mode}_eggs_{args.eggs}_{_topic_slug}.json"
        )
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("\n結果を保存しました:")
        print(f"  {output_path.resolve()}")
    except OSError as e:
        print(f"エラー: 出力ファイルの書き込みに失敗: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
