"""Brain B Step 4: target_case を Brain A に再要求するオーケストレータ。

Round 1: minimal_brushup.py → brain_b.py → brain_b_step2.py を順に実行。
         Brain B Step 2/3 の出力から target_cases_for_brain_a を抽出。
Round 2: 各 target_case について minimal_brushup.py を --target-case-json 付きで
         再起動 → brain_b.py → brain_b_step2.py を再実行。
最後: 全ラウンドの出力 JSON のパスを集めて統合 JSON として保存。

最小実装：
  - 1 ループだけ（Round 2 で再帰しない）
  - subprocess で既存スクリプトを呼び出す疎結合
  - 既存スクリプト (brain_b.py / brain_b_step2.py) は無変更

実行例:
    py brain_b_step4.py --topic "..." --profile profiles/sample_manager.json
    py brain_b_step4.py --topic "..." --profile profiles/sample_supervisor.json --eggs all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Windows コンソールの cp932 対策
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except (AttributeError, OSError):
    pass

# 共通定数を minimal_brushup から借りる（既存ファイルは未変更）
from minimal_brushup import (
    BASE_DIR,
    OUTPUT_DIR,
    KNOWLEDGE_FILES,
)

BRAIN_B_STEP4_VERSION = "0.3"

# 収束ベースのループ上限。
# 停止条件は (1) 2 round 連続 high で品質安定収束、(2) target_case ゼロで収束、
# どちらも起きなければ MAX_ROUNDS で打ち切り。
MAX_ROUNDS = 5

# 品質安定収束に必要な連続 high 回数
QUALITY_STABLE_CONSECUTIVE = 2

# 中間ファイル（output_*.json / brain_b_output_*.json / brain_b_step2_output_*.json）の
# 保存先。最終成果物（brain_b_step4_output_*.json / brain_b_tree_*.html）は
# OUTPUT_DIR 直下、中間ファイルはここに集約してフォルダを整理する。
INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"
INTERMEDIATE_PREFIX = "intermediate"  # rounds[] 内で記録する相対パスの先頭


# ────────────────────────────────────────
# Subprocess ヘルパー
# ────────────────────────────────────────

class SubprocessRunner:
    """既存スクリプトを subprocess で呼び出すラッパー。

    各スクリプトは結果を outputs/ 配下に保存するので、起動前後の
    ファイル一覧を比較して新規作成された出力ファイルを特定する。
    """

    def __init__(
        self,
        base_dir: Path,
        model_profile: str | None = None,
        test_mode: str | None = None,
        phase6_max_attempts: int | None = None,
        workplan_enabled: bool | None = None,
        meaning_check_max_retries: int | None = None,
        lower_check: bool | None = None,
        inject_knowledge: bool = False,
        cheap_hda: bool = False,
    ) -> None:
        self.base_dir = base_dir
        self.python = sys.executable  # 現在の Python (venv 互換)
        # 各 subprocess に伝搬するフラグ（None なら付けない＝受信側の既定）
        self.model_profile = model_profile
        self.test_mode = test_mode
        self.phase6_max_attempts = phase6_max_attempts
        self.workplan_enabled = workplan_enabled  # True/False/None
        self.meaning_check_max_retries = meaning_check_max_retries
        self.lower_check = lower_check  # True/False/None
        self.inject_knowledge = inject_knowledge
        self.cheap_hda = cheap_hda

    def _maybe_append_model_profile(self, cmd: list[str]) -> None:
        """cmd に --model-profile を末尾追加（self.model_profile があれば）。"""
        if self.model_profile:
            cmd += ["--model-profile", self.model_profile]

    def _maybe_append_test_mode(self, cmd: list[str]) -> None:
        """cmd に --test-mode を末尾追加（self.test_mode が prod 以外の場合）。"""
        if self.test_mode and self.test_mode != "prod":
            cmd += ["--test-mode", self.test_mode]

    def _maybe_append_phase6_max_attempts(self, cmd: list[str]) -> None:
        """cmd に --phase6-max-attempts を末尾追加（Brain A のみが受け取る）。"""
        if self.phase6_max_attempts is not None and self.phase6_max_attempts > 0:
            cmd += ["--phase6-max-attempts", str(self.phase6_max_attempts)]

    def _maybe_append_inject_knowledge(self, cmd: list[str]) -> None:
        """cmd に --inject-knowledge を末尾追加（Brain A のみが受け取る）。"""
        if self.inject_knowledge:
            cmd += ["--inject-knowledge"]

    def _maybe_append_cheap_hda(self, cmd: list[str]) -> None:
        """cmd に --cheap-hda を末尾追加（Brain A のみが受け取る）。"""
        if self.cheap_hda:
            cmd += ["--cheap-hda"]

    def _maybe_append_meaning_check_max_retries(self, cmd: list[str]) -> None:
        """cmd に --meaning-check-max-retries を末尾追加。
        minimal_brushup / brain_b / brain_b_step2 すべてが受ける。"""
        if self.meaning_check_max_retries is not None and self.meaning_check_max_retries >= 0:
            cmd += ["--meaning-check-max-retries", str(self.meaning_check_max_retries)]

    def _maybe_append_lower_check(self, cmd: list[str]) -> None:
        """cmd に --lower-check / --no-lower-check を末尾追加（明示指定時のみ）。"""
        if self.lower_check is True:
            cmd += ["--lower-check"]
        elif self.lower_check is False:
            cmd += ["--no-lower-check"]

    def _maybe_append_common_flags(self, cmd: list[str]) -> None:
        """model-profile / test-mode / meaning-check-max-retries / lower-check を
        まとめて末尾に追加。phase6-max-attempts は Brain A だけが受ける。"""
        self._maybe_append_model_profile(cmd)
        self._maybe_append_test_mode(cmd)
        self._maybe_append_meaning_check_max_retries(cmd)
        self._maybe_append_lower_check(cmd)

    def _files_in_outputs(self, glob: str) -> set[Path]:
        return set((self.base_dir / "outputs").glob(glob))

    def run_brain_a(
        self,
        topic: str,
        eggs: str = "all",
        target_case: dict | None = None,
        reuse_constraints: dict | None = None,
    ) -> Path:
        """minimal_brushup.py を起動して outputs/output_*.json のパスを返す。

        reuse_constraints: 指定すると minimal_brushup に --reuse-constraints-json
        として渡し、CRF 対話（3 問 + 違和感対話）をスキップさせる。
        Round 1 では None で起動し、人間が一度答える（端末を継承）。
        Round 2+ では Round 1 の出力 JSON から取り出した constraints を渡して
        対話の再質問を避ける。
        """
        before = self._files_in_outputs("output_*_eggs_*.json")
        cmd = [
            self.python, str(self.base_dir / "minimal_brushup.py"),
            "--topic", topic,
            "--eggs", eggs,
        ]
        if target_case is not None:
            cmd += ["--target-case-json",
                    json.dumps(target_case, ensure_ascii=False)]
        if reuse_constraints is not None:
            cmd += ["--reuse-constraints-json",
                    json.dumps(reuse_constraints, ensure_ascii=False)]
        self._maybe_append_common_flags(cmd)
        self._maybe_append_phase6_max_attempts(cmd)
        self._maybe_append_inject_knowledge(cmd)
        self._maybe_append_cheap_hda(cmd)
        self._run(cmd, label="Brain A")
        return self._latest_new("output_*_eggs_*.json", before)

    def run_brain_b_step1(self, input_json_path: Path, eggs: str = "all") -> Path:
        """brain_b.py を起動して outputs/brain_b_output_*.json のパスを返す。"""
        before = self._files_in_outputs("brain_b_output_*_eggs_*.json")
        cmd = [
            self.python, str(self.base_dir / "brain_b.py"),
            str(input_json_path),
            "--eggs", eggs,
        ]
        # workplan_enabled: True/False/None。明示時のみフラグを送る
        if self.workplan_enabled is True:
            cmd += ["--workplan"]
        elif self.workplan_enabled is False:
            cmd += ["--no-workplan"]
        self._maybe_append_common_flags(cmd)
        self._run(cmd, label="Brain B Step 1")
        return self._latest_new("brain_b_output_*_eggs_*.json", before)

    def run_brain_b_step2(
        self, input_json_path: Path, profile_path: Path, eggs: str = "all",
        fixed_cases: list[dict] | None = None,
    ) -> Path:
        """brain_b_step2.py を起動して outputs/brain_b_step2_output_*.json を返す。

        fixed_cases が指定されたら --fixed-cases-json として渡し、子プロセス側で
        ConcernCaseGenerator をスキップさせる。
        """
        before = self._files_in_outputs("brain_b_step2_output_*_eggs_*.json")
        cmd = [
            self.python, str(self.base_dir / "brain_b_step2.py"),
            str(input_json_path),
            "--profile", str(profile_path),
            "--eggs", eggs,
        ]
        if fixed_cases is not None:
            cmd += ["--fixed-cases-json",
                    json.dumps(fixed_cases, ensure_ascii=False)]
        self._maybe_append_common_flags(cmd)
        self._run(cmd, label="Brain B Step 2")
        return self._latest_new(
            "brain_b_step2_output_*_eggs_*.json", before,
        )

    # ─── 共通処理 ──────────────────────────

    def _run(self, cmd: list[str], label: str) -> None:
        print(f"\n  [subprocess] {label}: {' '.join(cmd[1:4])} ...")
        # 子プロセスは標準出力を直接コンソールへ流す（進捗が見える）
        result = subprocess.run(
            cmd, cwd=str(self.base_dir),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"{label} subprocess failed (returncode={result.returncode})"
            )
        print(f"  [subprocess] {label}: 完了")

    def _latest_new(self, glob: str, before: set[Path]) -> Path:
        after = self._files_in_outputs(glob)
        new_files = sorted(
            after - before, key=lambda p: p.stat().st_mtime, reverse=True,
        )
        if not new_files:
            raise RuntimeError(
                f"新しい出力ファイルが見つかりません (glob={glob})"
            )
        return new_files[0]


# ────────────────────────────────────────
# Brain B Step 4 Orchestrator
# ────────────────────────────────────────

class BrainBStep4Orchestrator:
    """1 ループのみのオーケストレータ（再帰なし）。"""

    def __init__(
        self,
        base_dir: Path,
        model_profile: str | None = None,
        test_mode: str | None = None,
        phase6_max_attempts: int | None = None,
        workplan_enabled: bool | None = None,
        meaning_check_max_retries: int | None = None,
        lower_check: bool | None = None,
        inject_knowledge: bool = False,
        cheap_hda: bool = False,
    ) -> None:
        # 指定された各フラグを SubprocessRunner 経由で subprocess に伝搬
        self.runner = SubprocessRunner(
            base_dir,
            model_profile=model_profile,
            test_mode=test_mode,
            phase6_max_attempts=phase6_max_attempts,
            workplan_enabled=workplan_enabled,
            meaning_check_max_retries=meaning_check_max_retries,
            lower_check=lower_check,
            inject_knowledge=inject_knowledge,
            cheap_hda=cheap_hda,
        )

    def run(
        self,
        topic: str,
        profile_path: Path,
        eggs: str = "all",
    ) -> dict:
        """収束ベースのループ。

        Round 1: 通常実行 + ConcernCaseGenerator で固定悩みケースを確定
        Round 2..N: 1 つの target_case を 1 ラウンドで処理、評価は固定悩みケースで
        停止条件（早い者勝ち）:
          (a) overall_completion_quality が QUALITY_STABLE_CONSECUTIVE 回連続 high
          (b) target_case が出なくなった
          (c) MAX_ROUNDS に達した
        """
        print("=" * 60)
        print(f"Brain B Step 4 Orchestrator v{BRAIN_B_STEP4_VERSION}")
        print("=" * 60)
        print(f"\n題材: {topic}")
        print(f"プロファイル: {profile_path}")
        print(f"卵バージョン: {eggs}")
        print(f"MAX_ROUNDS: {MAX_ROUNDS}")
        print(f"中間ファイル保存先: {INTERMEDIATE_DIR}")

        # 中間ファイル用ディレクトリを作っておく
        INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)

        rounds: list[dict] = []
        fixed_cases: list[dict] | None = None  # Round 1 で確定、Round 2+ で固定
        # Round 1 の人間 CRF 対話結果。Round 2+ で再質問を避けるため引き継ぐ。
        fixed_constraints: dict | None = None
        target_case_for_next: dict | None = None  # 次 Round に渡す target_case
        target_case_id_for_next: str = ""
        termination_reason = f"max_rounds_reached({MAX_ROUNDS})"
        recent_qualities: list[str] = []  # 各 round の overall_completion_quality を蓄積

        for round_num in range(1, MAX_ROUNDS + 1):
            print("\n" + "─" * 60)
            print(
                f"[Round {round_num}/{MAX_ROUNDS}] "
                + ("通常実行（fixed_cases 確定 round）" if round_num == 1
                   else f"target_case={target_case_id_for_next} を Brain A に再要求")
            )
            print("─" * 60)

            # Brain A: Round 1 は対話付き通常実行、Round 2+ は target_case 付き
            # かつ Round 1 で確定した fixed_constraints を再利用（対話再質問を回避）
            if round_num == 1:
                ra_out = self.runner.run_brain_a(topic, eggs=eggs)
            else:
                ra_out = self.runner.run_brain_a(
                    topic, eggs=eggs,
                    target_case=target_case_for_next,
                    reuse_constraints=fixed_constraints,
                )
            ra_out = self._move_to_intermediate(ra_out)

            # Round 1 で確定した constraints を以降 Round で固定（人間が一度だけ答える）
            if round_num == 1:
                fixed_constraints = self._extract_constraints(ra_out)
                if fixed_constraints is None:
                    print(
                        "[警告] Round 1 の Brain A 出力から constraints を抽出できず。"
                        "Round 2+ でも CRF 対話が走る可能性があります。",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"[Round 1] constraints を Round 2+ 用に確定: "
                        f"{list(fixed_constraints.keys())}"
                    )

            # Brain B Step 1
            rb1_out = self.runner.run_brain_b_step1(ra_out, eggs=eggs)
            rb1_out = self._move_to_intermediate(rb1_out)

            # Brain B Step 2: Round 1 で生成、Round 2+ で固定
            rb2_out = self.runner.run_brain_b_step2(
                rb1_out, profile_path, eggs=eggs,
                fixed_cases=fixed_cases,  # Round 1 では None
            )
            rb2_out = self._move_to_intermediate(rb2_out)

            # Round 1 で悩みケースを固定（後続 Round の評価対象として使い回す）
            if round_num == 1:
                fixed_cases = self._extract_main_cases(rb2_out)
                print(
                    f"\n[Round 1] 悩みケース {len(fixed_cases)} 個を以降 Round で固定"
                )
                for c in fixed_cases:
                    print(f"  - {c.get('case_id', '?')}: "
                          f"{c.get('case_text', '')[:80]}")

            # overall_completion_quality を取り出して連続 high を判定
            overall_q = self._extract_overall_quality(rb2_out)
            recent_qualities.append(overall_q)
            print(f"\n[Round {round_num}] overall_completion_quality: "
                  f"{overall_q or '(unknown)'}")

            # target_cases 抽出（同じ固定ケースに対する評価結果）
            target_cases = self._extract_target_cases(rb2_out)
            print(f"[Round {round_num}] target_cases_for_brain_a: "
                  f"{len(target_cases)} 個")
            for tc in target_cases:
                tc_inner = tc.get("target_case", {})
                print(f"  - {tc.get('case_id', '?')}: "
                      f"{tc_inner.get('case_name', '(unnamed)')[:60]}")

            rounds.append({
                "round_id": round_num,
                "brain_a_output": self._stored_name(ra_out),
                "brain_b_step1_output": self._stored_name(rb1_out),
                "brain_b_step2_output": self._stored_name(rb2_out),
                "overall_completion_quality": overall_q,
                "target_cases_found": target_cases,
                "for_target_case": (
                    None if round_num == 1
                    else {
                        "case_id": target_case_id_for_next,
                        "target_case": target_case_for_next,
                    }
                ),
            })

            # 収束判定 (a): N 連続 high で品質安定収束
            if (
                len(recent_qualities) >= QUALITY_STABLE_CONSECUTIVE
                and all(
                    q == "high"
                    for q in recent_qualities[-QUALITY_STABLE_CONSECUTIVE:]
                )
            ):
                print(f"\n[Round {round_num}] "
                      f"{QUALITY_STABLE_CONSECUTIVE} round 連続 high "
                      f"→ 品質安定で収束")
                termination_reason = "converged_quality_stable"
                break

            # 収束判定 (b): target_case が無くなった
            if not target_cases:
                print(f"\n[Round {round_num}] target_case なし → 収束")
                termination_reason = "converged_no_target"
                break

            # 次 Round 用に 1 つだけ取り出す（深さ優先で逐次処理）
            first = target_cases[0]
            target_case_for_next = first.get("target_case") or {}
            target_case_id_for_next = str(first.get("case_id", "")).strip() or "?"

            if round_num == MAX_ROUNDS:
                print(f"\n[Round {round_num}] MAX_ROUNDS={MAX_ROUNDS} に到達 → 打ち切り")

        return {
            "topic": topic,
            "profile_file": str(profile_path.name),
            "eggs_version": eggs,
            "fixed_cases": fixed_cases or [],
            "rounds": rounds,
            "termination_reason": termination_reason,
            "quality_per_round": recent_qualities,
            "final_summary": self._build_final_summary(rounds),
            "metadata": {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "brain_b_step4_version": BRAIN_B_STEP4_VERSION,
                "round_count": len(rounds),
                "max_rounds": MAX_ROUNDS,
                "quality_stable_consecutive": QUALITY_STABLE_CONSECUTIVE,
                "termination_reason": termination_reason,
                "intermediate_dir": INTERMEDIATE_PREFIX,
            },
        }

    # ─── 内部ヘルパー ──────────────────────

    @staticmethod
    def _move_to_intermediate(path: Path) -> Path:
        """outputs/ 直下に出来た中間ファイルを outputs/intermediate/ に移動して返す。

        subprocess 側（minimal_brushup.py / brain_b.py / brain_b_step2.py）は無変更で
        outputs/ に出力するため、orchestrator 側で受け取り直後に移す。
        """
        INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)
        new_path = INTERMEDIATE_DIR / path.name
        # 同名ファイルがあれば上書き（クロスプラットフォーム）
        path.replace(new_path)
        return new_path

    @staticmethod
    def _stored_name(intermediate_path: Path) -> str:
        """rounds[] の brain_*_output フィールドに格納する相対パスを返す。

        ``OUTPUT_DIR / 戻り値`` で実ファイルにアクセスできる形式で揃える。
        中間ファイルは intermediate/ 配下に集約されている前提。
        """
        return f"{INTERMEDIATE_PREFIX}/{intermediate_path.name}"

    @staticmethod
    def _extract_target_cases(brain_b_step2_path: Path) -> list[dict]:
        """Brain B Step 2 出力から target_cases_for_brain_a を抽出。"""
        try:
            with brain_b_step2_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[警告] Brain B Step 2 出力の読込失敗: {e}",
                  file=sys.stderr)
            return []
        summary = data.get("summary") or {}
        tcs = summary.get("target_cases_for_brain_a") or []
        return [tc for tc in tcs if isinstance(tc, dict)]

    @staticmethod
    def _extract_main_cases(brain_b_step2_path: Path) -> list[dict]:
        """Brain B Step 2 出力から main_cases を抽出。Round 1 で固定化するために使う。"""
        try:
            with brain_b_step2_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[警告] Brain B Step 2 出力の読込失敗: {e}",
                  file=sys.stderr)
            return []
        cases = data.get("main_cases") or []
        return [c for c in cases if isinstance(c, dict)]

    @staticmethod
    def _extract_constraints(brain_a_output_path: Path) -> dict | None:
        """Brain A 出力 JSON から constraints を取り出す。

        Round 1 で人間が CRF 対話で答えた値を Round 2+ に引き継ぐために使う。
        読み取り失敗・キー欠落時は None を返し、呼び出し側で fallback（None なら
        Round 2+ でも対話が走る、ただし呼び出し側で明示警告する）。
        """
        try:
            with brain_a_output_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[警告] Brain A 出力の読込失敗 (constraints): {e}",
                  file=sys.stderr)
            return None
        constraints = data.get("constraints")
        if not isinstance(constraints, dict) or not constraints:
            return None
        return constraints

    @staticmethod
    def _extract_overall_quality(brain_b_step2_path: Path) -> str:
        """Brain B Step 2 出力から summary.overall_completion_quality を取り出す。

        収束判定 (a)「N 連続 high」のために使う。読み取り失敗時は空文字列を返し、
        以降の judge 比較 (== "high") は自然に false になる。
        """
        try:
            with brain_b_step2_path.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[警告] Brain B Step 2 出力の読込失敗 (overall_quality): {e}",
                  file=sys.stderr)
            return ""
        summary = data.get("summary") or {}
        return str(summary.get("overall_completion_quality", "") or "")

    @staticmethod
    def _build_final_summary(rounds: list[dict]) -> dict:
        """全ラウンドの CRF / overall を統合した最終サマリ。

        Brain A 出力の中の final_crf と Brain B Step 2 の overall_completion_quality
        を集める。
        """
        all_final_crf: list[dict] = []
        all_overall_quality: list[str] = []
        for r in rounds:
            ba_path = OUTPUT_DIR / r["brain_a_output"]
            try:
                with ba_path.open(encoding="utf-8") as f:
                    ba = json.load(f)
                fc = ba.get("final_crf") or {}
                all_final_crf.append({
                    "round_id": r["round_id"],
                    "final_crf": fc,
                    "final_status": ba.get("final_status", ""),
                })
            except (OSError, json.JSONDecodeError):
                pass
            bb2_path = OUTPUT_DIR / r["brain_b_step2_output"]
            try:
                with bb2_path.open(encoding="utf-8") as f:
                    bb2 = json.load(f)
                q = (bb2.get("summary") or {}).get(
                    "overall_completion_quality", "",
                )
                if q:
                    all_overall_quality.append(f"R{r['round_id']}: {q}")
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "all_final_crf": all_final_crf,
            "overall_quality_per_round": all_overall_quality,
        }


# ────────────────────────────────────────
# main / argparse
# ────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Brain B Step 4 v{BRAIN_B_STEP4_VERSION}: "
            "Brain B 評価で出た target_case を Brain A に再要求するオーケストレータ。"
            " Round 1（通常）→ target_case 抽出 → Round 2（再要求）→ 統合 JSON 保存。"
            " 1 ループのみ（再帰なし）。subprocess で既存スクリプトを呼ぶ。"
        ),
    )
    parser.add_argument(
        "--topic",
        required=True,
        help="議論の題材（Brain A に渡される）",
    )
    parser.add_argument(
        "--profile",
        required=True,
        help="部長／上司プロファイル JSON へのパス "
             "(profiles/sample_manager.json または profiles/sample_supervisor.json)",
    )
    parser.add_argument(
        "--eggs",
        choices=list(KNOWLEDGE_FILES.keys()),
        default="all",
        help="卵カタログのバージョン。Brain A / Brain B Step 1 / Step 2 すべてに伝搬。",
    )
    from minimal_brushup import MODEL_PROFILES as _MP, TEST_MODES as _TM
    parser.add_argument(
        "--model-profile",
        choices=sorted(_MP.keys()),
        default=None,
        help=(
            "モデルプロファイル切替（test/light/full、既定: 未指定 = full）。"
            "各 subprocess に同じフラグで伝搬する。"
        ),
    )
    parser.add_argument(
        "--test-mode",
        choices=sorted(_TM),
        default="prod",
        help=(
            "テストモード（動作軸）。smoke=最軽量+チェッカー off+Phase6 off、"
            "structure=チェッカー off、prod=既存挙動（既定）。"
            "各 subprocess に同じフラグで伝搬する。"
        ),
    )
    parser.add_argument(
        "--phase6-max-attempts",
        type=int,
        default=None,
        help=(
            "Phase 6 の 1 ケースあたりの最大 attempt 数を上書き（既定: minimal_brushup"
            " 側の PHASE6_MAX_ATTEMPTS = 3）。--phase6-max-attempts 1 で再試行なし。"
            "Brain A subprocess に伝搬する（Brain B 系には影響なし）。"
        ),
    )
    # WorkPlan 既定 OFF。--workplan で有効化、--no-workplan は明示用。
    _wp_g = parser.add_mutually_exclusive_group()
    _wp_g.add_argument(
        "--workplan",
        dest="workplan_enabled",
        action="store_true",
        default=None,
        help="Brain B の WorkPlan 系を有効化（既定: OFF）。Brain B subprocess に伝搬。",
    )
    _wp_g.add_argument(
        "--no-workplan",
        dest="workplan_enabled",
        action="store_false",
        default=None,
        help="WorkPlan 系をスキップ（既定動作と同じ、明示用）。",
    )
    parser.add_argument(
        "--meaning-check-max-retries",
        type=int,
        default=None,
        help=(
            "意味チェッカー不合格時の再生成回数（既定: minimal_brushup 側 = 1）。"
            "0 で再生成なし。全 subprocess (Brain A / B Step 1 / Step 2) に伝搬。"
        ),
    )
    _lc_g = parser.add_mutually_exclusive_group()
    _lc_g.add_argument(
        "--lower-check",
        dest="lower_check",
        action="store_true",
        default=None,
        help="LowerEggChecker (#38) を有効化（既定: OFF）。全 subprocess に伝搬。",
    )
    _lc_g.add_argument(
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
            "HDA Responder / Phase6 に knowledge を注入（既定 OFF）。"
            "OFF だと Stage A プロンプトの卵情報のみ参照。削減効果は逆向き"
            "（注入で +$7.5/run）。Brain A subprocess に伝搬。"
        ),
    )
    parser.add_argument(
        "--cheap-hda",
        action="store_true",
        help=(
            "HDA Responder だけ Haiku で実行。ノイズ生成主体で質を問わない用途。"
            "削減効果: 実測 -$3-4/run。Brain A subprocess に伝搬。"
        ),
    )
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()

    profile_path = Path(args.profile)
    if not profile_path.is_file():
        print(f"エラー: プロファイルが見つかりません: {profile_path}",
              file=sys.stderr)
        return 1

    if getattr(args, "model_profile", None):
        print(f"[情報] model profile (subprocess に伝搬): {args.model_profile}",
              file=sys.stderr)
    test_mode = getattr(args, "test_mode", "prod") or "prod"
    if test_mode != "prod":
        print(f"[情報] test-mode (subprocess に伝搬): {test_mode}",
              file=sys.stderr)
    p6_attempts = getattr(args, "phase6_max_attempts", None)
    if p6_attempts is not None:
        print(f"[情報] phase6-max-attempts (Brain A に伝搬): {p6_attempts}",
              file=sys.stderr)
    workplan_enabled = getattr(args, "workplan_enabled", None)
    if workplan_enabled is True:
        print("[情報] --workplan (Brain B Step 1 に伝搬): WorkPlan を有効化",
              file=sys.stderr)
    elif workplan_enabled is False:
        print("[情報] --no-workplan (Brain B Step 1 に伝搬): WorkPlan をスキップ",
              file=sys.stderr)
    mc_retries = getattr(args, "meaning_check_max_retries", None)
    if mc_retries is not None:
        print(
            f"[情報] meaning-check-max-retries (全 subprocess に伝搬): {mc_retries}",
            file=sys.stderr,
        )
    lower_check = getattr(args, "lower_check", None)
    if lower_check is True:
        print("[情報] --lower-check (全 subprocess に伝搬): Lower checker 有効",
              file=sys.stderr)
    elif lower_check is False:
        print("[情報] --no-lower-check (全 subprocess に伝搬): Lower checker スキップ",
              file=sys.stderr)
    inject_knowledge = getattr(args, "inject_knowledge", False)
    if inject_knowledge:
        print("[情報] --inject-knowledge (Brain A に伝搬): knowledge を HDA/Phase6 に注入",
              file=sys.stderr)
    cheap_hda = getattr(args, "cheap_hda", False)
    if cheap_hda:
        print("[情報] --cheap-hda (Brain A に伝搬): HDA Responder を Haiku で実行",
              file=sys.stderr)
    orchestrator = BrainBStep4Orchestrator(
        BASE_DIR,
        model_profile=getattr(args, "model_profile", None),
        test_mode=test_mode,
        phase6_max_attempts=p6_attempts,
        workplan_enabled=workplan_enabled,
        meaning_check_max_retries=mc_retries,
        lower_check=lower_check,
        inject_knowledge=inject_knowledge,
        cheap_hda=cheap_hda,
    )
    try:
        result = orchestrator.run(
            topic=args.topic.strip(),
            profile_path=profile_path,
            eggs=args.eggs,
        )
    except KeyboardInterrupt:
        print("\n中断されました。", file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"\n[エラー] {e}", file=sys.stderr)
        return 1

    # 統合 JSON を保存
    try:
        from minimal_brushup import topic_slug
        _topic_slug = topic_slug(args.topic or "")
        OUTPUT_DIR.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            OUTPUT_DIR
            / f"brain_b_step4_output_{timestamp}_{test_mode}_eggs_{args.eggs}_{_topic_slug}.json"
        )
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("\n" + "=" * 60)
        print("Brain B Step 4 完了")
        print("=" * 60)
        print(f"\nラウンド数: {len(result.get('rounds', []))}")
        print(f"統合 JSON: {output_path.resolve()}")
    except OSError as e:
        print(f"エラー: 統合 JSON の保存失敗: {e}", file=sys.stderr)
        return 1

    # HTML エクスポート（任意処理：失敗しても JSON 保存自体は成功扱い）
    try:
        from brain_b_html_export import export_html
        html_path = export_html(
            output_path,
            output_html_path=OUTPUT_DIR / f"brain_b_tree_{timestamp}.html",
        )
        print(f"HTML レポート: {html_path.resolve()}")
    except Exception as e:
        print(f"[警告] HTML 生成失敗: {e}", file=sys.stderr)
        # JSON は保存できているのでエラー扱いにしない

    return 0


if __name__ == "__main__":
    sys.exit(main())
