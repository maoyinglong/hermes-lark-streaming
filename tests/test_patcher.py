"""Patcher tests — copy real run.py, apply/remove/verify against the copy.

Usage:
    ~/.hermes/hermes-agent/venv/bin/python3 -m pytest tests/test_patcher.py -v
"""

from __future__ import annotations

import ast
import os
import shutil
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import hermes_lark_streaming.__main__ as main_module
import hermes_lark_streaming.patcher as patcher_module
from hermes_lark_streaming.patcher import (
    MARKERS,
    MK_CRON_DELIVER,
    MK_CRON_DELIVER_END,
    CronPatcher,
    Patcher,
    PatcherError,
    _cron_deliver_hook,
    _find_answer_delta_site,
    _modular_complete_hook,
    _remove_block,
    _start_hook,
)

SOURCE_ROOT = Path(os.environ.get("HERMES_TEST_SOURCE_ROOT", "/usr/local/lib/hermes-agent"))


@pytest.fixture()
def run_copy(tmp_path: Path) -> Path:
    """Copy the real gateway layout, preserving split-module detection."""
    src_dir = SOURCE_ROOT / "gateway"
    dst_dir = tmp_path / "gateway"
    dst_dir.mkdir()
    for name in (
        "run.py",
        "run_inbound.py",
        "run_turn.py",
        "run_turn_runner.py",
        "run_turn_progress.py",
        "run_background.py",
        "run_busy.py",
    ):
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)
    dst = dst_dir / "run.py"
    if not dst.is_file():
        pytest.fail(f"Hermes gateway source not found under {src_dir}")
    # Production may already carry the plugin hooks after an upgrade.  Tests need
    # the same Hermes version and layout, but an unpatched baseline, so normalize
    # only the isolated copy before exercising apply/remove/restore.
    for path in dst_dir.glob("run*.py"):
        content = path.read_text(encoding="utf-8")
        for begin, end in MARKERS:
            content = _remove_block(content, begin, end)
        content = content.replace(
            "            _lark_old_msg_id = turn.ctx.inbound_message_id or turn.ctx.event_message_id or ''\n",
            "",
        )
        path.write_text(content, encoding="utf-8")
    return dst


@pytest.fixture()
def patched_production_copy(tmp_path: Path) -> Path:
    """Copy the currently patched production core verbatim for upgrade tests."""
    src_dir = SOURCE_ROOT / "gateway"
    dst_dir = tmp_path / "gateway"
    dst_dir.mkdir()
    for src in src_dir.glob("run*.py"):
        shutil.copy2(src, dst_dir / src.name)
    dst = dst_dir / "run.py"
    if not dst.is_file():
        pytest.fail(f"Hermes gateway source not found under {src_dir}")
    if not any(begin in path.read_text(encoding="utf-8") for path in dst_dir.glob("run*.py") for begin, _ in MARKERS):
        pytest.fail("production gateway copy is not patched; upgrade regression would be invalid")
    return dst


@pytest.fixture()
def scheduler_copy(tmp_path: Path) -> Path:
    """Copy scheduler plus its split delivery module when present."""
    src_dir = SOURCE_ROOT / "cron"
    dst_dir = tmp_path / "cron"
    dst_dir.mkdir()
    for name in ("scheduler.py", "scheduler_delivery.py"):
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)
    dst = dst_dir / "scheduler.py"
    if not dst.is_file():
        pytest.fail(f"Hermes scheduler source not found under {src_dir}")
    delivery = dst_dir / "scheduler_delivery.py"
    if delivery.is_file():
        content = delivery.read_text(encoding="utf-8")
        content = _remove_block(content, MK_CRON_DELIVER, MK_CRON_DELIVER_END)
        delivery.write_text(content, encoding="utf-8")
    return dst


def _patcher(path: Path) -> Patcher:
    return Patcher(run_path=path)


def _cron_patcher(path: Path) -> CronPatcher:
    return CronPatcher(cron_path=path)


def _gateway_snapshot(patcher: Patcher) -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for path in patcher.target_paths}


def _gateway_text(patcher: Patcher) -> str:
    return "\n".join(_gateway_snapshot(patcher).values())


@pytest.fixture()
def modular_gateway_copy(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    """A minimal v2026.9 split layout with every behavior-based patch anchor."""
    gateway = tmp_path / "gateway"
    cron = tmp_path / "cron"
    gateway.mkdir()
    cron.mkdir()
    run = gateway / "run.py"
    inbound = gateway / "run_inbound.py"
    turn = gateway / "run_turn.py"
    runner = gateway / "run_turn_runner.py"
    busy = gateway / "run_busy.py"
    scheduler = cron / "scheduler.py"
    delivery = cron / "scheduler_delivery.py"
    run.write_text("# Gateway assembly module\n", encoding="utf-8")
    inbound.write_text(
        textwrap.dedent("""\
        class GatewayInboundMixin:
            async def _hm_admit_event(self, event):
                source = event.source
                return event, source, False
        """),
        encoding="utf-8",
    )
    turn.write_text(
        textwrap.dedent("""\
        import inspect
        from contextlib import suppress

        class GatewayTurnMixin:
            async def _handle_message_with_agent(self, event, source, _quick_key, run_generation):
                agent_result = {}
                response = ""
                _turn_seconds = 0.0
                self._hmwa_discard_stale_result(source, _quick_key, run_generation)
                return await self._hmwa_deliver_turn_response(
                    event, source, agent_result, response)

            async def _run_background_task_inner(self, prompt, source, event_message_id):
                response = ""
                adapter = self._adapter_for_source(source)
                images, text_content = adapter.extract_images(response)

            async def _run_agent_deliver_first_response(self, turn_ctx, adapter, response, result, stream_task):
                session_key = turn_ctx.session_key
                _delivery_result = response if isinstance(response, dict) else (result or {})
                return _delivery_result

            async def _run_agent_queued_followup(
                self, turn_ctx, adapter, pending, pending_event, response, result, stream_task,
            ):
                next_source = source = turn_ctx.source
                next_message_id = None
                next_inbound_id = None
                if pending_event is not None:
                    next_source = pending_event.source
                    next_message_id = self._reply_anchor_for_event(pending_event)
                    next_inbound_id = pending_event.message_id
                # Restart the typing indicator; the outer typing task may be stale.
                if not result.get("interrupted"):
                    await self._run_agent_deliver_first_response(turn_ctx, adapter, response, result, stream_task)
                followup_result = {}
                merged = _preserve_queued_followup_history_offset(result, followup_result)
                return merged
        """),
        encoding="utf-8",
    )
    runner.write_text(
        textwrap.dedent("""\
        class TurnRunner:
            def progress_callback(self, event_type, tool_name=None, preview=None):
                ctx = self._ctx
                return ctx

            def _status_callback_sync(self, event_type, message):
                return message

            def _setup_stream_consumer(self):
                ctx = self._ctx
                delta_sinks = []
                def stream_delta_cb(text):
                    if ctx._run_still_current():
                        for sink in delta_sinks:
                            sink.on_delta(text)
                def interim_assistant_cb(text, *, already_streamed=False):
                    if not ctx._run_still_current():
                        return
                return stream_delta_cb, interim_assistant_cb

            def _wire_turn_agent_callbacks(self, agent, reasoning_config, runner):
                ctx = self._ctx
                agent.reasoning_config, agent.service_tier = reasoning_config, runner._service_tier
                agent.background_review_callback, bg_release = self._make_bg_review_callbacks()
        """),
        encoding="utf-8",
    )
    busy.write_text(
        textwrap.dedent("""\
        class GatewayBusySessionMixin:
            def _redirect_active_turn(self, running_agent, text, session_key, event):
                if not self._try_agent_verb(running_agent, "redirect", text, session_key, event=event):
                    return False
                turn = self._fold_into_running_turn(running_agent, session_key, event)
                if turn is None:
                    return True
                anchor = self._reply_anchor_for_event(event)
                inbound_id = str(event.message_id) if event.message_id else None
                if turn.ctx is not None:
                    turn.ctx.event_message_id = anchor
                    turn.ctx.inbound_message_id = inbound_id
                return True
        """),
        encoding="utf-8",
    )
    scheduler.write_text("from cron.scheduler_delivery import _deliver_result\n", encoding="utf-8")
    delivery.write_text(
        textwrap.dedent("""\
        def _deliver_result(job, content, adapters=None, loop=None):
            cleaned_delivery_content = content
            targets = []
            for target in targets:
                t = _prepare_target_delivery(
                    job, target, adapters=adapters, loop=loop)
                if t is None:
                    continue
                if t.platform_name == "":
                    continue
                target_errors = []
                delivered = t.live_adapter_ready and _deliver_via_live_adapter(
                    t, cleaned_delivery_content, [], target_errors=target_errors)
        """),
        encoding="utf-8",
    )
    return run, inbound, turn, runner, scheduler


def _build_cron_hook_runner():
    namespace: dict = {
        "job": {
            "name": "test",
            "next_run_at": "2026-06-10T14:30:00+08:00",
        }
    }
    source = (
        "def deliver(targets, cleaned_delivery_content, loop):\n"
        "    fallback = []\n"
        "    for platform_name, chat_id in targets:\n"
        "        delivered = False\n"
        f"{_cron_deliver_hook('        ')}"
        "        fallback.append(chat_id)\n"
        "    return fallback\n"
    )
    exec(compile(source, "<cron-hook-test>", "exec"), namespace)
    return namespace["deliver"]


class TestVerify:
    def test_verify_passes_on_real_run(self, run_copy: Path) -> None:
        _patcher(run_copy).verify_target()

    def test_verify_fails_on_missing_handler(self, tmp_path: Path) -> None:
        p = tmp_path / "run.py"
        p.write_text(
            textwrap.dedent("""\
            async def _stream_delta_cb(text):
                pass
            async def progress_callback(event_type):
                pass
        """)
        )
        with pytest.raises(PatcherError, match="_handle_message_with_agent"):
            _patcher(p).verify_target()

    def test_verify_fails_on_missing_callback(self, tmp_path: Path) -> None:
        p = tmp_path / "run.py"
        p.write_text(
            textwrap.dedent("""\
            async def _handle_message_with_agent(source, event):
                self.hooks.emit("agent:end", {})
        """)
        )
        with pytest.raises(PatcherError, match="Missing injection targets"):
            _patcher(p).verify_target()

    def test_verify_fails_on_missing_reasoning_anchor(self, tmp_path: Path) -> None:
        p = tmp_path / "run.py"
        p.write_text(
            textwrap.dedent("""\
            async def _handle_message_with_agent(source, event):
                self.hooks.emit("agent:end", {})
            async def _stream_delta_cb(text):
                pass
            async def progress_callback(event_type):
                pass
            def _interim_assistant_cb(text):
                pass
            # Restart typing indicator so the user sees activity
            was_interrupted = result.get("interrupted")
            return _preserve_queued_followup_history_offset(result, followup_result)
        """)
        )
        with pytest.raises(PatcherError, match="reasoning_config"):
            _patcher(p).verify_target()

    def test_verify_fails_on_missing_complete_anchor(self, tmp_path: Path) -> None:
        """通过所有其他锚点，但缺 COMPLETE 锚点 `_already_sent = bool(`。"""
        p = tmp_path / "run.py"
        p.write_text(
            textwrap.dedent("""\
            async def _handle_message_with_agent(source, event):
                self.hooks.emit("agent:end", {})
            async def _stream_delta_cb(text):
                pass
            async def progress_callback(event_type):
                pass
            def _interim_assistant_cb(text):
                pass
            # Restart typing indicator so the user sees activity
            was_interrupted = result.get("interrupted")
            return _preserve_queued_followup_history_offset(result, followup_result)
            agent.reasoning_config = reasoning_config
            agent.background_review_callback = _bg_review_send
            images, text_content = adapter.extract_images(response)
        """)
        )
        with pytest.raises(PatcherError, match="complete anchor"):
            _patcher(p).verify_target()

    def test_verify_fails_on_missing_abort_anchor(self, tmp_path: Path) -> None:
        """通过所有其他锚点，但缺 ABORT 锚点 `Discarding stale agent result`。"""
        p = tmp_path / "run.py"
        p.write_text(
            textwrap.dedent("""\
            async def _handle_message_with_agent(source, event):
                self.hooks.emit("agent:end", {})
            async def _stream_delta_cb(text):
                pass
            async def progress_callback(event_type):
                pass
            def _interim_assistant_cb(text):
                pass
            # Restart typing indicator so the user sees activity
            was_interrupted = result.get("interrupted")
            return _preserve_queued_followup_history_offset(result, followup_result)
            agent.reasoning_config = reasoning_config
            agent.background_review_callback = _bg_review_send
            images, text_content = adapter.extract_images(response)
            _already_sent = bool(agent_result.get("already_sent"))
        """)
        )
        with pytest.raises(PatcherError, match="abort anchor"):
            _patcher(p).verify_target()


class TestApplyRemove:
    def test_apply_injects_all_markers(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        content = _gateway_text(patcher)
        for begin, end in MARKERS:
            assert begin in content, f"Missing marker: {begin}"
            assert end in content, f"Missing marker: {end}"

    def test_apply_produces_valid_python(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        for path, content in _gateway_snapshot(patcher).items():
            ast.parse(content, filename=str(path))

    def test_find_answer_delta_site_uses_primary_stream_consumer_callback(self) -> None:
        lines = textwrap.dedent("""\
            if _want_stream_deltas:
                def _stream_delta_cb(text: str) -> None:
                    if ctx._run_still_current():
                        _stream_consumer.on_delta(text)
                        if _stts_consumer_ref is not None:
                            _stts_consumer_ref.on_delta(text)
            if _stream_delta_cb is None and _stts_consumer_ref is not None:
                def _stream_delta_cb(text: str) -> None:
                    if ctx._run_still_current():
                        _stts_consumer_ref.on_delta(text)
        """).splitlines(keepends=True)

        loc = _find_answer_delta_site(lines)

        assert loc is not None
        assert "_stream_consumer.on_delta" in lines[loc[0] + 1]

    def test_apply_injects_answer_hook_into_primary_stream_consumer_callback(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        lines = _gateway_text(patcher).splitlines()
        hook_idx = next(i for i, line in enumerate(lines) if "# HERMES_LARK_ANSWER_BEGIN" in line)
        window = "\n".join(lines[max(0, hook_idx - 8): hook_idx + 16])

        assert "for sink in delta_sinks:" in window
        assert "sink.on_delta(text)" in window
        assert "if _stream_delta_cb is None and _stts_consumer_ref is not None" not in window

    def test_apply_uses_current_turn_message_id_for_card_session(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        content = _gateway_text(patcher)

        assert "# HERMES_LARK_NORMALIZE_BEGIN" in content
        assert "source = event.source\n        # HERMES_LARK_NORMALIZE_BEGIN" in content
        assert "on_feishu_normalize(" in content
        assert "on_message_started(" in content
        assert "_lark_anchor_id = real_feishu_reply_anchor(self._reply_anchor_for_event(event))" in content
        assert "message_id=_lark_inbound_id" in content
        assert "anchor_id=_lark_anchor_id" in content
        assert "_lark_old_message_id = stable_turn_session_id(turn_ctx) or ''" in content
        assert "new_message_id=_lark_next_message_id" in content
        assert "anchor_id=_lark_next_anchor_id" in content
        assert "# HERMES_LARK_FOLLOWUP_COMPLETE_BEGIN" in content
        assert "message_id=stable_turn_session_id(turn_ctx) or ''" in content
        assert "# HERMES_LARK_FOLLOWUP_RESULT_BEGIN" in content
        assert "on_queued_followup_result(" in content
        assert "on_message_completed_wait(" in content
        assert "on_message_needs_text_fallback" in content
        assert "_lark_card_sent = await on_message_completed_wait(" in content
        assert "agent_result.pop('already_sent', None)" in content
        assert "turn_session_id(source, getattr(event, 'message_id', None))" in content
        assert "message_id=_lark_completion_id" in content
        assert "ctx = self._ctx" in content
        assert "message_id=stable_turn_session_id(ctx) or ''" in content
        assert "on_answer_delta(message_id=stable_turn_session_id(ctx) or ''" in content
        assert "on_thinking_delta(message_id=stable_turn_session_id(ctx) or ''" in content
        assert "on_reasoning_delta(message_id=stable_turn_session_id(ctx) or ''" in content
        assert "Hermes Lark tool hook failed" in content
        assert "on_background_deliver(" in content
        assert "_bg_preview = prompt[:60] + ('...' if len(prompt) > 60 else '')" in content
        assert "content=text_content" in content
        assert "reply_to_message_id=real_feishu_reply_anchor(event_message_id)" in content
        assert "if not images and not media_files:" in content

    def test_apply_idempotent(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        after_first = _gateway_snapshot(patcher)
        patcher.apply()  # second apply should be no-op
        after_second = _gateway_snapshot(patcher)
        assert after_first == after_second

    def test_apply_upgrades_partial_patch(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        begin, end = next(pair for pair in MARKERS if "BACKGROUND_REVIEW" in pair[0])
        marker_path = next(path for path in patcher.target_paths if begin in path.read_text(encoding="utf-8"))
        content = _remove_block(marker_path.read_text(encoding="utf-8"), begin, end)
        marker_path.write_text(content, encoding="utf-8")

        patcher.apply()
        upgraded = _gateway_text(patcher)

        assert upgraded.count(begin) == 1
        assert upgraded.count(end) == 1

    def test_apply_upgrades_current_patched_production_copy_without_preclean(
        self, patched_production_copy: Path
    ) -> None:
        patcher = _patcher(patched_production_copy)
        busy = patched_production_copy.parent / "run_busy.py"
        sentinel = "\n# THIRD_PARTY_PATCH_MUST_SURVIVE\n"
        # The live source may already be migrated. Recreate the old binding in the fixture only.
        content = busy.read_text(encoding="utf-8")
        if '_lark_old_message_id = stable_turn_session_id(turn.ctx)' in content:
            content = content.replace('_lark_old_message_id', '_lark_old_msg_id').replace(
                '_lark_old_msg_id = stable_turn_session_id(turn.ctx)',
                "_lark_old_msg_id = turn.ctx.inbound_message_id or turn.ctx.event_message_id or ''")
        busy.write_text(content + sentinel, encoding="utf-8")
        before = _gateway_snapshot(patcher)

        assert "# HERMES_LARK_REDIRECT_BEGIN" in before[busy]
        assert "_lark_old_msg_id = turn.ctx.inbound_message_id" in before[busy]

        patcher.apply()
        upgraded = _gateway_snapshot(patcher)

        assert "stable_turn_session_id(turn.ctx)" in upgraded[busy]
        assert "_lark_old_msg_id = turn.ctx.inbound_message_id" not in upgraded[busy]
        assert sentinel.strip() in upgraded[busy]
        for begin, end in MARKERS:
            joined = "\n".join(upgraded.values())
            assert joined.count(begin) == joined.count(end) == 1
        for path, content in before.items():
            backup = path.with_suffix(path.suffix + ".hermes_lark.bak")
            assert backup.read_text(encoding="utf-8") == content

        patcher.apply()
        assert _gateway_snapshot(patcher) == upgraded

        patcher.remove()
        removed = _gateway_snapshot(patcher)
        assert sentinel.strip() in removed[busy]
        assert not any(begin in "\n".join(removed.values()) for begin, _ in MARKERS)

        patcher.restore()
        assert _gateway_snapshot(patcher) == before

    def test_apply_rolls_back_all_modules_after_mid_transaction_failure(
        self, modular_gateway_copy: tuple[Path, Path, Path, Path, Path]
    ) -> None:
        patcher = _patcher(modular_gateway_copy[0])
        before = _gateway_snapshot(patcher)
        real_atomic_write = patcher_module._atomic_write
        calls = 0

        def fail_second_write(path: Path, content: str) -> None:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated transaction failure")
            real_atomic_write(path, content)

        with (
            patch.object(patcher_module, "_atomic_write", side_effect=fail_second_write),
            pytest.raises(OSError, match="simulated transaction failure"),
        ):
            patcher.apply()

        assert _gateway_snapshot(patcher) == before

    def test_apply_hard_fails_when_injection_site_missing(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        sites = patcher._modular_sites()
        broken_sites = dict(sites)
        broken_sites["complete"] = (broken_sites["complete"][0], None)
        with (
            patch.object(patcher, "_modular_sites", side_effect=[sites, broken_sites]),
            pytest.raises(PatcherError, match="locate complete injection site"),
        ):
            patcher.apply()

    def test_remove_restores_markers_free(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        original = _gateway_snapshot(patcher)
        patcher.apply()
        patcher.remove()
        after_remove = _gateway_snapshot(patcher)
        assert after_remove == original

    def test_remove_produces_valid_python(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        patcher.remove()
        for path, content in _gateway_snapshot(patcher).items():
            ast.parse(content, filename=str(path))

    def test_remove_on_unpatched_is_noop(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        original = _gateway_snapshot(patcher)
        patcher.remove()
        assert _gateway_snapshot(patcher) == original

    def test_apply_then_remove_repeatedly(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        original = _gateway_snapshot(patcher)
        for _ in range(3):
            patcher.apply()
            patcher.remove()
        assert _gateway_snapshot(patcher) == original


class TestLegacySingleFileLayout:
    def test_verify_apply_remove_restore(self, tmp_path: Path) -> None:
        # Frozen structural fixture: no network or dependency on a retired checkout.
        source = textwrap.dedent('''\
            async def _handle_message(self, event):
                source = event.source
            async def _handle_message_with_agent(self, source, event):
                async def progress_callback(event_type):
                    pass
                def _status_callback_sync(event_type, message):
                    pass
                def _stream_delta_cb(text):
                    _stream_consumer.on_delta(text)
                def _interim_assistant_cb(text):
                    pass
                agent.reasoning_config = reasoning_config
                agent.background_review_callback = _bg_review_send
                self.hooks.emit("agent:end", {})
                # Discarding stale agent result
                if stale:
                    return None
                # Restart typing indicator so the user sees activity
                was_interrupted = result.get("interrupted")
                images, text_content = adapter.extract_images(response)
                _already_sent = bool(agent_result.get("already_sent"))
                return _preserve_queued_followup_history_offset(result, followup_result)
        ''')
        target = tmp_path / "run.py"
        target.write_text(source, encoding="utf-8")
        patcher = _patcher(target)
        assert not patcher._is_modular
        patcher.verify_target()
        patcher.apply()
        patched = target.read_text(encoding="utf-8")
        ast.parse(patched)
        for begin, end in MARKERS:
            assert patched.count(begin) == patched.count(end) == 1
        assert "_stream_consumer.on_delta(text)" in patched
        assert "new_message_id=_lark_next_message_id" in patched
        assert "on_queued_followup_boundary(message_id=turn_session_id(source, event_message_id) or '', result=result)" in patched
        patcher.apply()
        assert target.read_text(encoding="utf-8") == patched
        patcher.remove()
        assert target.read_text(encoding="utf-8") == source
        patcher.apply()
        patcher.restore()
        assert target.read_text(encoding="utf-8") == source


class TestBackupRestore:
    def test_backup_created_on_apply(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        patcher.apply()
        for path in patcher.target_paths:
            assert path.with_suffix(path.suffix + ".hermes_lark.bak").exists()

    def test_restore_recovers_original(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        original = _gateway_snapshot(patcher)
        patcher.apply()
        patcher.restore()
        assert _gateway_snapshot(patcher) == original

    def test_restore_fails_without_backup(self, run_copy: Path) -> None:
        patcher = _patcher(run_copy)
        with pytest.raises(PatcherError, match="No backup found"):
            patcher.restore()


class TestModularGatewayPatcher:
    def test_verify_apply_compile_and_remove_split_modules(
        self, modular_gateway_copy: tuple[Path, Path, Path, Path, Path]
    ) -> None:
        run, inbound, turn, runner, _ = modular_gateway_copy
        patcher = _patcher(run)
        originals = {path: path.read_text(encoding="utf-8") for path in (inbound, turn, runner)}

        assert patcher._is_modular is True
        patcher.verify_target()
        patcher.apply()

        for path in (inbound, turn, runner):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        assert "# HERMES_LARK_NORMALIZE_BEGIN" in inbound.read_text(encoding="utf-8")
        turn_text = turn.read_text(encoding="utf-8")
        assert "# HERMES_LARK_FOLLOWUP_DELIVERY_BEGIN" in turn_text
        assert "stable_turn_session_id(turn_ctx)" in turn_text
        runner_text = runner.read_text(encoding="utf-8")
        assert "on_answer_delta" in runner_text
        assert "on_reasoning_delta" in runner_text

        first = {path: path.read_text(encoding="utf-8") for path in (inbound, turn, runner)}
        patcher.apply()
        assert first == {path: path.read_text(encoding="utf-8") for path in (inbound, turn, runner)}

        patcher.remove()
        patcher.remove()
        assert originals == {path: path.read_text(encoding="utf-8") for path in (inbound, turn, runner)}

    @pytest.mark.asyncio
    async def test_non_feishu_start_hook_does_not_create_card_session(self) -> None:
        namespace: dict = {}
        exec(
            "async def run(self, source, event):\n"
            + _start_hook("    ")
            + "    return event.message_id\n",
            namespace,
        )
        source = SimpleNamespace(platform=SimpleNamespace(value="telegram"), chat_id="tg-chat")
        event = SimpleNamespace(platform="telegram", message_id="tg-message")
        owner = SimpleNamespace(_reply_anchor_for_event=lambda _event: "tg-anchor")

        with patch("hermes_lark_streaming.patch.on_message_started") as started:
            result = await namespace["run"](owner, source, event)

        assert result == "tg-message"
        started.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_feishu_complete_hook_preserves_already_sent(self) -> None:
        namespace: dict = {}
        exec(
            "async def run(source, event, agent_result):\n"
            "    response = 'telegram response'\n"
            "    _turn_seconds = 1.0\n"
            + _modular_complete_hook("    ")
            + "    return agent_result\n",
            namespace,
        )
        source = SimpleNamespace(platform=SimpleNamespace(value="telegram"))
        event = SimpleNamespace(platform="telegram", message_id="tg-message")
        result = {"already_sent": True}

        with (
            patch("hermes_lark_streaming.patch.on_message_completed_wait", new=AsyncMock()) as completed,
            patch("hermes_lark_streaming.patch.on_message_needs_text_fallback") as fallback,
        ):
            returned = await namespace["run"](source, event, result)

        assert returned == {"already_sent": True}
        completed.assert_not_awaited()
        fallback.assert_not_called()


# --- CronPatcher ---


class TestCronVerify:
    def test_verify_passes(self, scheduler_copy: Path) -> None:
        _cron_patcher(scheduler_copy).verify_target()

    def test_verify_fails_missing_delivered_false(self, tmp_path: Path) -> None:
        p = tmp_path / "scheduler.py"
        p.write_text("cleaned_delivery_content = ''\n")
        with pytest.raises(PatcherError, match="delivered = False"):
            _cron_patcher(p).verify_target()

    def test_verify_fails_missing_cleaned_content(self, tmp_path: Path) -> None:
        p = tmp_path / "scheduler.py"
        p.write_text("    delivered = False\n")
        with pytest.raises(PatcherError, match="cleaned_delivery_content"):
            _cron_patcher(p).verify_target()


class TestCronApplyRemove:
    def test_apply_injects_markers(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        cp.apply()
        content = cp.target_path.read_text(encoding="utf-8")
        assert MK_CRON_DELIVER in content
        assert MK_CRON_DELIVER_END in content

    def test_apply_produces_valid_python(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        cp.apply()
        content = cp.target_path.read_text(encoding="utf-8")
        compile(content, str(cp.target_path), "exec")

    def test_apply_idempotent(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        cp.apply()
        first = cp.target_path.read_text(encoding="utf-8")
        cp.apply()
        assert cp.target_path.read_text(encoding="utf-8") == first

    def test_remove_restores_original(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        original = cp.target_path.read_text(encoding="utf-8")
        cp.apply()
        cp.remove()
        assert cp.target_path.read_text(encoding="utf-8") == original

    def test_remove_on_unpatched_is_noop(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        original = cp.target_path.read_text(encoding="utf-8")
        cp.remove()
        assert cp.target_path.read_text(encoding="utf-8") == original

    def test_injected_hook_references_on_cron_deliver(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        cp.apply()
        content = cp.target_path.read_text(encoding="utf-8")
        assert "on_cron_deliver" in content
        assert "platform_name.lower()" in content
        assert "delivered = True" in content

    def test_injected_hook_skips_duplicate_card_target(self) -> None:
        deliver = _build_cron_hook_runner()
        sent = []

        def fake_on_cron_deliver(
            *, chat_id, content, loop, task_name, run_time
        ):
            sent.append((chat_id, content, task_name, run_time))
            return True

        targets = [("feishu", "oc_same"), ("feishu", "oc_same")]
        with patch(
            "hermes_lark_streaming.patch.on_cron_deliver",
            side_effect=fake_on_cron_deliver,
        ):
            fallback = deliver(targets, " failed ", object())

        assert len(sent) == 1
        assert sent[0][:3] == ("oc_same", "failed", "test")
        from datetime import datetime, timezone
        run_time = datetime.fromisoformat(sent[0][3])
        assert abs((datetime.now(timezone.utc) - run_time).total_seconds()) < 10
        assert sent[0][3] != "2026-06-10T14:30:00+08:00"
        assert fallback == []

    def test_injected_hook_retries_duplicate_target_after_failure(self) -> None:
        deliver = _build_cron_hook_runner()
        targets = [("feishu", "oc_same"), ("feishu", "oc_same")]
        with patch(
            "hermes_lark_streaming.patch.on_cron_deliver",
            side_effect=[False, True],
        ) as mock_deliver:
            fallback = deliver(targets, "failed", object())

        assert mock_deliver.call_count == 2
        assert fallback == ["oc_same"]

    def test_modular_scheduler_delivery_target(
        self, modular_gateway_copy: tuple[Path, Path, Path, Path, Path]
    ) -> None:
        _, _, _, _, scheduler = modular_gateway_copy
        delivery = scheduler.parent / "scheduler_delivery.py"
        cp = _cron_patcher(scheduler)
        original = delivery.read_text(encoding="utf-8")

        assert cp._is_modular is True
        assert cp._target_path == delivery
        cp.verify_target()
        cp.apply()
        compile(delivery.read_text(encoding="utf-8"), str(delivery), "exec")
        patched = delivery.read_text(encoding="utf-8")
        assert "# HERMES_LARK_CRON_DELIVER_BEGIN" in patched
        assert "run_time=__import__('datetime').datetime.now().astimezone().isoformat()" in patched
        assert "run_time=job.get('next_run_at', '')" not in patched
        assert "t.platform_name.lower()" in patched

        cp.apply()
        assert delivery.read_text(encoding="utf-8") == patched
        cp.remove()
        cp.remove()
        assert delivery.read_text(encoding="utf-8") == original

    def test_install_command_upgrades_legacy_cron_marker_and_is_idempotent(
        self, scheduler_copy: Path
    ) -> None:
        cp = _cron_patcher(scheduler_copy)
        cp.apply()
        target = cp.target_path
        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        begin = next(i for i, line in enumerate(lines) if line.strip() == MK_CRON_DELIVER)
        end = next(i for i, line in enumerate(lines) if line.strip() == MK_CRON_DELIVER_END)
        indent = lines[begin][: len(lines[begin]) - len(lines[begin].lstrip())]
        lines[begin : end + 1] = [
            f"{indent}{MK_CRON_DELIVER}\n",
            f"{indent}# OLD_CRON_BODY\n",
            f"{indent}{MK_CRON_DELIVER_END}\n",
        ]
        target.write_text("".join(lines), encoding="utf-8")

        gateway = MagicMock()
        gateway.is_fully_patched.return_value = True
        with (
            patch.object(main_module, "_get_patcher", return_value=gateway),
            patch.object(main_module, "_get_cron_patcher", return_value=cp),
        ):
            assert main_module._cmd_install() == 0
            upgraded = target.read_text(encoding="utf-8")
            assert "OLD_CRON_BODY" not in upgraded
            assert "on_cron_deliver(" in upgraded
            assert main_module._cmd_install() == 0

        assert target.read_text(encoding="utf-8") == upgraded

    def test_install_command_fails_when_cron_patcher_is_none(self, capsys: pytest.CaptureFixture[str]) -> None:
        gateway = MagicMock()
        gateway.is_fully_patched.return_value = True
        with (
            patch.object(main_module, "_get_patcher", return_value=gateway),
            patch.object(main_module, "_get_cron_patcher", return_value=None),
        ):
            ret = main_module._cmd_install()
            assert ret == 1
            captured = capsys.readouterr()
            assert "Installation incomplete" in captured.out

    def test_install_command_fails_when_cron_patcher_apply_raises(self, capsys: pytest.CaptureFixture[str]) -> None:
        gateway = MagicMock()
        gateway.is_fully_patched.return_value = True
        failing_cron_patcher = MagicMock()
        failing_cron_patcher.apply.side_effect = RuntimeError("disk write failed")
        with (
            patch.object(main_module, "_get_patcher", return_value=gateway),
            patch.object(main_module, "_get_cron_patcher", return_value=failing_cron_patcher),
        ):
            ret = main_module._cmd_install()
            assert ret == 1
            captured = capsys.readouterr()
            assert "Installation incomplete" in captured.out
            assert "disk write failed" in captured.out

    def test_install_command_succeeds_when_cron_patcher_succeeds(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        gateway = MagicMock()
        gateway.is_fully_patched.return_value = True
        with (
            patch.object(main_module, "_get_patcher", return_value=gateway),
            patch.object(main_module, "_get_cron_patcher", return_value=cp),
        ):
            ret = main_module._cmd_install()
            assert ret == 0


class TestCronBackupRestore:
    def test_backup_created_on_apply(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        cp.apply()
        backup = cp.target_path.with_suffix(cp.target_path.suffix + ".hermes_lark.bak")
        assert backup.exists()

    def test_restore_recovers_original(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        original = cp.target_path.read_text(encoding="utf-8")
        cp.apply()
        cp.restore()
        assert cp.target_path.read_text(encoding="utf-8") == original

    def test_restore_fails_without_backup(self, scheduler_copy: Path) -> None:
        cp = _cron_patcher(scheduler_copy)
        with pytest.raises(PatcherError, match="No backup found"):
            cp.restore()


class TestOnCronDeliverHook:
    def test_returns_false_when_disabled(self) -> None:
        from hermes_lark_streaming.patch import on_cron_deliver

        with patch("hermes_lark_streaming.patch.get_controller") as mock_get:
            ctrl = MagicMock()
            ctrl.enabled = False
            mock_get.return_value = ctrl
            assert on_cron_deliver(chat_id="c1", content="text", loop=MagicMock()) is False

    def test_returns_false_when_no_loop(self) -> None:
        from hermes_lark_streaming.patch import on_cron_deliver

        with patch("hermes_lark_streaming.patch.get_controller") as mock_get:
            ctrl = MagicMock()
            ctrl.enabled = True
            mock_get.return_value = ctrl
            assert on_cron_deliver(chat_id="c1", content="text", loop=None) is False

    def test_delegates_to_controller(self) -> None:
        from hermes_lark_streaming.patch import on_cron_deliver

        loop = MagicMock()
        with patch("hermes_lark_streaming.patch.get_controller") as mock_get:
            ctrl = MagicMock()
            ctrl.enabled = True
            ctrl.on_cron_deliver.return_value = True
            mock_get.return_value = ctrl
            result = on_cron_deliver(chat_id="c1", content="hello", loop=loop)
            assert result is True
            ctrl.on_cron_deliver.assert_called_once_with(
                chat_id="c1", content="hello", loop=loop,
                task_name="", run_time="",
            )


class TestQueuedFollowupHooks:
    @pytest.mark.asyncio
    async def test_boundary_marks_result_when_card_sent(self) -> None:
        from hermes_lark_streaming.patch import on_queued_followup_boundary

        with patch("hermes_lark_streaming.patch.get_controller") as mock_get:
            ctrl = MagicMock()
            ctrl.enabled = True
            ctrl.on_completed_wait = AsyncMock(return_value=True)
            mock_get.return_value = ctrl
            result = {"final_response": "ok", "model": "m"}

            assert await on_queued_followup_boundary(message_id="msg", result=result) is True

            assert result["response_previewed"] is True
            assert result["already_sent"] is True

    @pytest.mark.asyncio
    async def test_boundary_consumes_fallback_when_card_not_sent(self) -> None:
        from hermes_lark_streaming.patch import on_queued_followup_boundary

        with patch("hermes_lark_streaming.patch.get_controller") as mock_get:
            ctrl = MagicMock()
            ctrl.enabled = True
            ctrl.on_completed_wait = AsyncMock(return_value=False)
            mock_get.return_value = ctrl
            result = {"final_response": "plain"}

            assert await on_queued_followup_boundary(message_id="msg", result=result) is False

            ctrl.consume_text_fallback.assert_called_once_with("msg")
            assert "response_previewed" not in result

    def test_result_hook_preserves_deepest_completion_id(self) -> None:
        from hermes_lark_streaming.patch import on_queued_followup_result

        with patch("hermes_lark_streaming.patch.get_controller") as mock_get:
            ctrl = MagicMock()
            ctrl.enabled = True
            mock_get.return_value = ctrl
            result = {"_hermes_lark_completion_id": "deep"}

            on_queued_followup_result(message_id="outer", followup_result=result)

            assert result["_hermes_lark_completion_id"] == "deep"