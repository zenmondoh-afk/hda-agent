"""instrumentation.py: Anthropic messages.create のトークン使用量計測ラッパ。

全 messages.create 呼び出し点で `wrap_messages_create(client, ...)` を経由させると、
戻り値の `msg.usage` から input/output/cache 情報を取り出し、
`outputs/token_usage_log_<ts>.jsonl` に追記する。

設計方針:
- fail-safe: usage 欠損や書き込み失敗で本処理を止めない
- 最小侵襲: client.messages.create と同じシグネチャ、agent_label/item_label/attempt を追加引数で受ける
- ログ書き出し先は module-level state（minimal_brushup の _MEANING_CHECK_LOG_STATE と同じ流儀）
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

# ログパスの mutable container（main で set してから使う）
_TOKEN_LOG_STATE: dict[str, "Path | None"] = {"path": None}


def set_token_usage_log_path(path: "Path | None") -> None:
    """token_usage_log の出力先を設定。main() で 1 度呼ぶ。"""
    _TOKEN_LOG_STATE["path"] = path


def _append_jsonl(record: dict) -> None:
    """1 record を JSONL に追記。失敗は黙って無視（パイプライン優先）。"""
    path = _TOKEN_LOG_STATE.get("path")
    if path is None:
        return
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _extract_usage(msg: Any) -> dict:
    """msg.usage から計測可能な数値を吸い出す。欠損は 0 でフォールバック。

    Anthropic SDK の msg.usage は以下のフィールドを持つ:
      - input_tokens
      - output_tokens
      - cache_creation_input_tokens (cache write 量)
      - cache_read_input_tokens     (cache hit 量、TTL 内)
    """
    usage = getattr(msg, "usage", None)
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "_usage_missing": True}
    return {
        "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
        "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
        "cache_creation_input_tokens": int(
            getattr(usage, "cache_creation_input_tokens", 0) or 0),
        "cache_read_input_tokens": int(
            getattr(usage, "cache_read_input_tokens", 0) or 0),
    }


def wrap_messages_create(
    client: Any,
    *,
    agent_label: str = "",
    item_label: str = "",
    attempt: int = 1,
    **create_kwargs: Any,
) -> Any:
    """client.messages.create を 1 回呼んで結果を返しつつ、usage を JSONL に記録。

    使い方:
        from instrumentation import wrap_messages_create
        msg = wrap_messages_create(
            self.client,
            agent_label=self.LABEL,
            item_label="generate",
            attempt=1,
            model=MODEL, max_tokens=MAX_TOKENS,
            system=system_blocks,
            messages=[...],
        )

    注: 例外は元の messages.create と同じく上位に伝播させる（fail-safe は計測側のみ）。
    """
    ts_iso = datetime.now().isoformat(timespec="seconds")
    pc_start = time.perf_counter()
    msg = client.messages.create(**create_kwargs)
    pc_end = time.perf_counter()
    api_duration_s = pc_end - pc_start

    try:
        usage = _extract_usage(msg)
        _append_jsonl({
            "record_type": "api_call",
            "ts": ts_iso,
            "api_duration_s": api_duration_s,
            # 後方互換のため elapsed_sec も残す（同値）
            "elapsed_sec": api_duration_s,
            "agent_label": agent_label,
            "item_label": item_label,
            "attempt": attempt,
            "model": create_kwargs.get("model", ""),
            "max_tokens": create_kwargs.get("max_tokens", 0),
            **usage,
        })
    except Exception as e:  # noqa: BLE001 — fail-safe on logging only
        try:
            print(f"[instrumentation] log write failed: {e}",
                  file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass

    return msg


class _LogicalGenContext:
    """論理生成 1 回（_produce_with_checks ループ全体）のメタ情報保持。

    呼び出し側が outcome を set してから with ブロックを抜けると、
    measure_logical_generation のクローズ時に JSONL に記録される。
    """

    def __init__(self) -> None:
        self.attempts_used: int = 0
        self.final_passed: bool | None = None
        self.final_stage: str = ""

    def set_outcome(
        self, *, passed: bool, attempts: int, stage: str = "",
    ) -> None:
        self.final_passed = passed
        self.attempts_used = attempts
        self.final_stage = stage


@contextmanager
def measure_logical_generation(
    agent_label: str, item_label: str,
):
    """論理生成 1 回（gen + checker + retries）の wall time を測定する CM。

    with measure_logical_generation("Synth", "synthesize") as ctx:
        ... _produce_with_checks loop ...
        ctx.set_outcome(passed=True, attempts=1)

    JSONL に record_type="logical_gen" として 1 行追記する。
    fail-safe: 内部例外は本処理を止めない。
    """
    ts_iso = datetime.now().isoformat(timespec="seconds")
    pc_start = time.perf_counter()
    ctx = _LogicalGenContext()
    err: BaseException | None = None
    try:
        yield ctx
    except BaseException as e:
        err = e
        raise
    finally:
        pc_end = time.perf_counter()
        wall_duration_s = pc_end - pc_start
        try:
            _append_jsonl({
                "record_type": "logical_gen",
                "ts": ts_iso,
                "wall_duration_s": wall_duration_s,
                "agent_label": agent_label,
                "item_label": item_label,
                "attempts_used": ctx.attempts_used,
                "final_passed": ctx.final_passed,
                "final_stage": ctx.final_stage,
                "raised": err.__class__.__name__ if err else "",
            })
        except Exception:  # noqa: BLE001
            pass


def auto_set_log_path_if_needed(
    prefix: str = "token_usage_log",
    topic: str = "",
    test_mode: str = "prod",
) -> "Path | None":
    """ログパス未設定なら outputs/{prefix}_<ts>_<testmode>_<topic_slug>.jsonl に
    自動設定。設定済みなら何もしない。

    main() に 1 行差し込めば動作するヘルパ。
    timestamp は先頭直後に置き、時系列ソートを壊さない。
    topic が空 → "untitled"、test_mode 既定は "prod"。
    """
    if _TOKEN_LOG_STATE.get("path") is not None:
        return _TOKEN_LOG_STATE["path"]
    try:
        from minimal_brushup import OUTPUT_DIR, topic_slug
        OUTPUT_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = topic_slug(topic)
        mode = test_mode or "prod"
        path = OUTPUT_DIR / f"{prefix}_{ts}_{mode}_{slug}.jsonl"
        set_token_usage_log_path(path)
        return path
    except Exception:  # noqa: BLE001
        return None
