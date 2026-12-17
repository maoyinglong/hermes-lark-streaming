"""Offline join tests for real Hermes callbacks and injected CardKit hooks."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, StreamingConfig
from hermes_lark_streaming.controller import StreamCardController
from hermes_lark_streaming.feishu import FeishuAPIError, FeishuClient
from hermes_lark_streaming.identity import turn_session_id
from hermes_lark_streaming.patcher import (
    Patcher,
    _modular_complete_hook,
    _start_hook,
)
from hermes_lark_streaming.streaming.session import CardSession, SessionState

# v1.0.x moved Feishu out of core: Platform.FEISHU only exists once the platform
# plugin registers itself. Tests need a feishu member without booting plugins.
def _feishu_platform():
    member = getattr(Platform, "FEISHU", None)
    return member if member is not None else Platform._add_pseudo_member("feishu")

FEISHU = _feishu_platform()


SOURCE_ROOT = Path(os.environ.get("HERMES_TEST_SOURCE_ROOT", "/usr/local/lib/hermes-agent"))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def patched_gateway_classes(tmp_path_factory: pytest.TempPathFactory):
    """Directly upgrade a copy of the already-patched production gateway."""
    gateway = tmp_path_factory.mktemp("callback_join") / "gateway"
    gateway.mkdir()
    for name in (
        "run.py",
        "run_inbound.py",
        "run_turn.py",
        "run_turn_runner.py",
        "run_turn_progress.py",
        "run_background.py",
        "run_busy.py",
    ):
        shutil.copy2(SOURCE_ROOT / "gateway" / name, gateway / name)
    Patcher(run_path=gateway / "run.py").apply()

    progress_name = "_hermes_lark_test_run_turn_progress"
    runner_name = "_hermes_lark_test_run_turn_runner"
    busy_name = "_hermes_lark_test_run_busy"
    turn_name = "_hermes_lark_test_run_turn"
    previous_progress = sys.modules.get("gateway.run_turn_progress")
    sys.path.insert(0, str(SOURCE_ROOT))
    try:
        progress_module = _load_module(progress_name, gateway / "run_turn_progress.py")
        sys.modules["gateway.run_turn_progress"] = progress_module
        runner_module = _load_module(runner_name, gateway / "run_turn_runner.py")
        busy_module = _load_module(busy_name, gateway / "run_busy.py")
        turn_module = _load_module(turn_name, gateway / "run_turn.py")
    finally:
        sys.path.remove(str(SOURCE_ROOT))
        if previous_progress is None:
            sys.modules.pop("gateway.run_turn_progress", None)
        else:
            sys.modules["gateway.run_turn_progress"] = previous_progress
    yield runner_module.TurnRunner, busy_module.GatewayBusySessionMixin, turn_module.GatewayTurnMixin
    sys.modules.pop(progress_name, None)
    sys.modules.pop(runner_name, None)
    sys.modules.pop(busy_name, None)
    sys.modules.pop(turn_name, None)


@pytest.fixture(scope="module")
def patched_turn_runner_class(patched_gateway_classes):
    return patched_gateway_classes[0]


def _enabled_controller() -> StreamCardController:
    ctrl = StreamCardController()
    ctrl._cfg._raw = {
        "streaming": {"enabled": True},
        "feishu": {"app_id": "test", "app_secret": "test"},
    }
    ctrl._initialized = True
    client = AsyncMock(spec=FeishuClient)
    client.cardkit_create = AsyncMock(side_effect=["card_1", "card_2", "card_3"])
    client.reply_card_by_id = AsyncMock(return_value="om_card_reply")
    client.send_card_by_id_to_chat = AsyncMock(return_value="om_card_chat")
    client.cardkit_batch_update = AsyncMock()
    client.cardkit_stream_element = AsyncMock()
    client.cardkit_close_streaming = AsyncMock()
    client.cardkit_update = AsyncMock()
    ctrl._client = client
    return ctrl


def _compile_start_callback():
    namespace: dict = {}
    source = "async def callback(self, source, event):\n" + _start_hook("    ") + "    return event.message_id\n"
    exec(compile(source, "<lark-start-hook>", "exec"), namespace)
    return namespace["callback"]


def _compile_complete_callback():
    namespace: dict = {}
    source = (
        "async def callback(source, event, agent_result, response):\n"
        "    _turn_seconds = 1.0\n"
        + _modular_complete_hook("    ")
        + "    return agent_result\n"
    )
    exec(compile(source, "<lark-complete-hook>", "exec"), namespace)
    return namespace["callback"]


def _turn_runner(
    turn_runner_class,
    inbound_id: str,
    *,
    chat_id: str = "oc_chat",
    event_message_id=None,
    platform=FEISHU,
):
    native = MagicMock()
    native.stream_deltas_enabled = True
    ctx = SimpleNamespace(
        mute_notification_reply=False,
        streaming_tts_consumer_holder=[None],
        scheduled_heartbeat=False,
        interim_assistant_messages_enabled=True,
        resolve_display_setting=lambda *args: True,
        user_config={},
        source=SimpleNamespace(platform=platform, chat_id=chat_id),
        _status_thread_metadata={},
        progress_queue=None,
        log_queue=None,
        event_message_id=event_message_id,
        inbound_message_id=inbound_id,
        _run_still_current=lambda: True,
        stream_consumer_holder=[None],
        _status_adapter=MagicMock(),
    )
    runner = SimpleNamespace(
        config=SimpleNamespace(streaming=StreamingConfig(enabled=True)),
        _delivery_adapter_for=lambda source: MagicMock(),
        _build_stream_consumer_config=lambda *args, **kwargs: (SimpleNamespace(), None),
    )
    with patch("gateway.stream_consumer.GatewayStreamConsumer", return_value=native):
        turn_runner = turn_runner_class(runner, ctx)
        _, delta, _, _ = turn_runner._setup_stream_consumer("feishu")
    return turn_runner, delta, native


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,label", [({}, "已完成"), ({"failed": True}, "出错"), ({"error": "IP_NOT_ALLOWED"}, "出错"), ({"interrupted": True}, "已停止")])
async def test_internal_completion_joins_real_callbacks_by_stable_inbound_id(patched_turn_runner_class, outcome, label) -> None:
    ctrl = _enabled_controller()
    event_id = ["completion", "proc_test", 123.5]
    inbound_id = str(event_id)
    source = SimpleNamespace(platform=SimpleNamespace(value="feishu"), chat_id="oc_chat")
    event = SimpleNamespace(platform="feishu", message_id=event_id)
    owner = SimpleNamespace(_reply_anchor_for_event=lambda current: current.message_id)
    session_id = turn_session_id(source, event_id)
    assert session_id is not None

    with patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl):
        await _compile_start_callback()(owner, source, event)
        session = ctrl._sessions[session_id]
        assert session.anchor_id is None
        assert session.create_task is not None
        await session.create_task

        turn_runner, delta, native = _turn_runner(patched_turn_runner_class, inbound_id)
        turn_runner.progress_callback("tool.started", tool_name="terminal", preview="echo ok")
        delta("provisional answer")
        assert session.tool_use.build_display_steps()[0]["name"] == "terminal"
        native.on_delta.assert_not_called()

        result = await _compile_complete_callback()(source, event, dict(outcome), "final answer")
        rendered = str(ctrl._client.cardkit_update.await_args)
        assert label in rendered and "final answer" in rendered
        if outcome:
            assert "已完成" not in rendered

    assert result["already_sent"] is True
    ctrl._client.reply_card_by_id.assert_not_awaited()
    ctrl._client.send_card_by_id_to_chat.assert_awaited_once_with("oc_chat", "card_1")
    ctrl._client.cardkit_update.assert_awaited()


@pytest.mark.asyncio
async def test_normal_user_message_replies_to_real_anchor() -> None:
    ctrl = _enabled_controller()
    source = SimpleNamespace(platform=SimpleNamespace(value="feishu"), chat_id="oc_chat")
    event = SimpleNamespace(platform="feishu", message_id="om_user")
    owner = SimpleNamespace(_reply_anchor_for_event=lambda current: current.message_id)
    session_id = turn_session_id(source, event.message_id)
    assert session_id is not None

    with patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl):
        await _compile_start_callback()(owner, source, event)
        await ctrl._sessions[session_id].create_task

    ctrl._client.reply_card_by_id.assert_awaited_once_with("om_user", "card_1")
    ctrl._client.send_card_by_id_to_chat.assert_not_awaited()


def test_concurrent_real_progress_callbacks_do_not_cross_bind(patched_turn_runner_class) -> None:
    ctrl = _enabled_controller()
    loop = asyncio.new_event_loop()
    try:
        source_a = SimpleNamespace(platform=FEISHU, chat_id="chat_a")
        source_b = SimpleNamespace(platform=FEISHU, chat_id="chat_b")
        key_a = turn_session_id(source_a, "shared_inbound")
        key_b = turn_session_id(source_b, "shared_inbound")
        assert key_a is not None and key_b is not None and key_a != key_b
        first = CardSession(key_a, "chat_a", loop)
        second = CardSession(key_b, "chat_b", loop)
        first.state = second.state = SessionState.STREAMING
        ctrl._sessions.update({key_a: first, key_b: second})
        runner_a, _, _ = _turn_runner(
            patched_turn_runner_class, "shared_inbound", chat_id="chat_a", event_message_id="om_shared"
        )
        runner_b, _, _ = _turn_runner(
            patched_turn_runner_class, "shared_inbound", chat_id="chat_b", event_message_id="om_shared"
        )

        with patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl):
            runner_a.progress_callback("tool.started", tool_name="read", preview="a")
            runner_b.progress_callback("tool.started", tool_name="terminal", preview="b")

        assert [step["name"] for step in first.tool_use.build_display_steps()] == ["read"]
        assert [step["name"] for step in second.tool_use.build_display_steps()] == ["terminal"]
        assert ctrl.on_tool_update(message_id="", tool_name="wrong", status="started") is False
        assert ctrl.on_answer(message_id="unknown", text="wrong") is False
        assert set(ctrl._sessions) == {key_a, key_b}
    finally:
        loop.close()


def test_other_platform_real_progress_callback_cannot_claim_feishu_session(patched_turn_runner_class) -> None:
    ctrl = _enabled_controller()
    loop = asyncio.new_event_loop()
    try:
        source = SimpleNamespace(platform=FEISHU, chat_id="oc_chat")
        key = turn_session_id(source, "shared_id")
        assert key is not None
        session = CardSession(key, "oc_chat", loop)
        session.state = SessionState.STREAMING
        ctrl._sessions[key] = session
        turn_runner, _, _ = _turn_runner(patched_turn_runner_class, "shared_id")
        turn_runner._ctx.source.platform = Platform.TELEGRAM
        turn_runner._progress_live_status = MagicMock()

        with patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl):
            turn_runner.progress_callback("tool.started", tool_name="terminal", preview="must not bind")

        assert session.tool_use.build_display_steps() == []
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_same_raw_id_in_two_chats_isolated_across_start_tool_and_complete(
    patched_turn_runner_class,
) -> None:
    ctrl = _enabled_controller()
    raw_id = ["completion", "shared-process", 1]
    source_a = SimpleNamespace(platform=SimpleNamespace(value="feishu"), chat_id="oc_a")
    source_b = SimpleNamespace(platform=SimpleNamespace(value="feishu"), chat_id="oc_b")
    event_a = SimpleNamespace(platform="feishu", message_id=raw_id)
    event_b = SimpleNamespace(platform="feishu", message_id=raw_id)
    owner = SimpleNamespace(_reply_anchor_for_event=lambda current: current.message_id)
    key_a = turn_session_id(source_a, raw_id)
    key_b = turn_session_id(source_b, raw_id)
    assert key_a is not None and key_b is not None and key_a != key_b

    with patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl):
        await _compile_start_callback()(owner, source_a, event_a)
        await _compile_start_callback()(owner, source_b, event_b)
        await asyncio.gather(ctrl._sessions[key_a].create_task, ctrl._sessions[key_b].create_task)

        session_a = ctrl._sessions[key_a]
        session_b = ctrl._sessions[key_b]
        runner_a, _, _ = _turn_runner(patched_turn_runner_class, str(raw_id), chat_id="oc_a")
        runner_b, _, _ = _turn_runner(patched_turn_runner_class, str(raw_id), chat_id="oc_b")
        runner_a.progress_callback("tool.started", tool_name="read", preview="a")
        runner_b.progress_callback("tool.started", tool_name="terminal", preview="b")

        result_a = await _compile_complete_callback()(source_a, event_a, {}, "answer a")
        result_b = await _compile_complete_callback()(source_b, event_b, {}, "answer b")

    assert [step["name"] for step in session_a.tool_use.build_display_steps()] == ["read"]
    assert [step["name"] for step in session_b.tool_use.build_display_steps()] == ["terminal"]
    assert result_a["already_sent"] is True
    assert result_b["already_sent"] is True
    assert key_a not in ctrl._sessions and key_b not in ctrl._sessions
    assert {call.args[0] for call in ctrl._client.send_card_by_id_to_chat.await_args_list} == {"oc_a", "oc_b"}


def test_real_run_busy_redirect_invokes_managed_hook_with_scoped_ids(patched_gateway_classes) -> None:
    _, busy_mixin, _ = patched_gateway_classes
    old_source = SimpleNamespace(platform=FEISHU, chat_id="oc_redirect")
    old_ctx = SimpleNamespace(
        source=old_source,
        inbound_message_id="om_old",
        event_message_id="om_old",
    )
    turn = SimpleNamespace(ctx=old_ctx, event=None)
    owner = SimpleNamespace(
        _try_agent_verb=lambda *args, **kwargs: True,
        _fold_into_running_turn=lambda *args, **kwargs: turn,
        _reply_anchor_for_event=lambda event: event.message_id,
    )
    new_event = SimpleNamespace(
        source=SimpleNamespace(platform=FEISHU, chat_id="oc_redirect"),
        message_id="om_new",
    )
    old_key = turn_session_id(old_source, "om_old")
    new_key = turn_session_id(new_event.source, "om_new")
    assert old_key is not None and new_key is not None

    with patch("hermes_lark_streaming.patch.on_message_interrupted") as interrupted:
        redirected = busy_mixin._redirect_active_turn(owner, object(), "redirect", "session", new_event)

    assert redirected is True
    interrupted.assert_called_once_with(
        message_id=old_key,
        new_message_id=new_key,
        chat_id="oc_redirect",
        anchor_id="om_new",
    )
    assert old_ctx.inbound_message_id == "om_new"
    assert old_ctx.event_message_id == "om_new"


@pytest.mark.asyncio
async def test_real_redirect_then_failed_card_creation_sends_plain_final_exactly_once(
    patched_gateway_classes,
) -> None:
    """Join the injected busy redirect and real turn completion/delivery path offline."""
    _, busy_mixin, turn_mixin = patched_gateway_classes
    ctrl = _enabled_controller()
    ctrl._client.cardkit_create = AsyncMock(
        side_effect=["card_old", FeishuAPIError("redirect create failed", code=230099)]
    )

    class LocalTransport:
        def __init__(self) -> None:
            self.sent: list[tuple[str, str]] = []

        def _streaming_tts_turn_completed(self, *args, **kwargs) -> bool:
            return False

        async def send(self, chat_id: str, text: str, **kwargs) -> None:
            self.sent.append((chat_id, text))

    class Harness(busy_mixin, turn_mixin):
        pass

    transport = LocalTransport()
    harness = Harness()
    source = SimpleNamespace(platform=FEISHU, chat_id="oc_redirect", user_id="ou_test")
    old_key = turn_session_id(source, "om_old")
    new_key = turn_session_id(source, "om_new")
    assert old_key is not None and new_key is not None
    old_ctx = SimpleNamespace(
        source=source,
        inbound_message_id="om_old",
        event_message_id="om_old",
    )
    old_event = SimpleNamespace(
        source=source, platform="feishu", message_id="om_old", text="original",
        reply_to_message_id=None, reply_expected=True, message_type="text", metadata={},
    )
    running_turn = SimpleNamespace(ctx=old_ctx, event=old_event)
    new_event = SimpleNamespace(
        source=source,
        platform="feishu",
        message_id="om_new",
        text="redirect",
        reply_to_message_id=None,
        reply_expected=True,
        message_type="text",
        metadata={},
    )
    harness._try_agent_verb = lambda *args, **kwargs: True
    harness._fold_into_running_turn = lambda *args, **kwargs: running_turn
    harness._reply_anchor_for_event = lambda event: event.message_id
    # v1.0.x completion path consults the Discord realtime mixin; this harness is feishu-only.
    harness._voice_realtime_controller_for_event = lambda event: None
    harness._hold_bot_chain_after_failure = lambda *args, **kwargs: None  # v1.0.x bot loop guard mixin

    agent_result = {
        "final_response": "plain fallback",
        "already_sent": True,
        "messages": [],
        "model": "offline-test",
    }

    entered = asyncio.Event()
    resume = asyncio.Event()

    async def run_agent(**kwargs):
        assert kwargs["inbound_message_id"] == "om_old"
        entered.set()
        await resume.wait()
        return agent_result

    async def shape(*args, **kwargs):
        return agent_result["final_response"], False, []

    session_entry = SimpleNamespace(session_id="session-test")
    prepared = SimpleNamespace(
        history=[],
        message_text="redirect",
        context_prompt="",
        title_user_message=None,
        persist_user_message=None,
        persist_user_timestamp=None,
        persist_user_display_kind="user",
        persistence_owner="test",
    )
    setup = (
        source,
        session_entry,
        "session-key",
        prepared,
        None,
        object(),
        (None, source),
    )

    harness._run_agent = run_agent
    harness._hmwa_stop_typing_for_turn = AsyncMock()
    harness._is_session_run_current = lambda *args: True
    harness._hmwa_shape_agent_response = shape
    harness._usage_window_chat_wording = lambda result, response: response
    harness._hmwa_prepend_reasoning = lambda result, response, *args: response
    harness._hmwa_runtime_footer_line = lambda *args: None
    harness._hmwa_post_turn_hooks = AsyncMock()
    harness._hmwa_classify_turn_failure = lambda *args: (False, False, False)
    harness._hmwa_compression_exhaustion_reset = AsyncMock(
        return_value=(agent_result["final_response"], session_entry)
    )
    harness._hmwa_persist_turn_transcript = AsyncMock()
    harness._record_room_silence_decision = AsyncMock()
    harness._delivery_adapter_for = lambda current_source: transport
    harness._should_send_voice_reply = lambda *args, **kwargs: False
    harness._note_bot_reply = lambda *args: None
    harness._clear_session_env = lambda *args: None

    from hermes_lark_streaming.patch import on_message_completed_wait

    with (
        patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl),
        patch("hermes_lark_streaming.patch.on_message_completed_wait", wraps=on_message_completed_wait) as complete,
        patch("gateway.run_turn_setup_guard.run_preagent_setup", new=AsyncMock(return_value=(setup, None))),
    ):
        handler = asyncio.create_task(
            harness._handle_message_with_agent(old_event, source, "quick-key", 1)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            assert not handler.done()
            await asyncio.wait_for(ctrl._sessions[old_key].create_task, timeout=5)
            assert ctrl._sessions[old_key].state == SessionState.STREAMING
            assert harness._redirect_active_turn(object(), "redirect", "session-key", new_event) is True
            assert old_event.reply_anchor_override == "om_new"
            assert old_ctx.inbound_message_id == "om_new"
            assert not handler.done()
            await asyncio.wait_for(ctrl._sessions[new_key].create_task, timeout=5)
            assert ctrl._sessions[new_key].state == SessionState.FAILED
            resume.set()
            final_text = await asyncio.wait_for(handler, timeout=5)
            if final_text is not None:
                await transport.send(source.chat_id, final_text)
        finally:
            if not handler.done():
                handler.cancel()
                await asyncio.gather(handler, return_exceptions=True)

    complete.assert_awaited_once()
    assert complete.await_args.kwargs["message_id"] == old_key
    assert complete.await_args.kwargs["answer"] == "plain fallback"
    assert agent_result.get("already_sent") is None
    assert transport.sent == [("oc_redirect", "plain fallback")]
    for method in (ctrl._client.cardkit_create, ctrl._client.reply_card_by_id,
                   ctrl._client.send_card_by_id_to_chat, ctrl._client.cardkit_update,
                   ctrl._client.cardkit_batch_update, ctrl._client.cardkit_stream_element,
                   ctrl._client.cardkit_close_streaming):
        assert "plain fallback" not in str(method.await_args_list)
    assert new_key not in ctrl._sessions
    assert ctrl._client.cardkit_create.await_count == 2


@pytest.mark.asyncio
async def test_internal_card_create_failure_preserves_gateway_fallback() -> None:
    ctrl = _enabled_controller()
    ctrl._client.cardkit_create = AsyncMock(side_effect=FeishuAPIError("create failed", code=230099))
    event_id = ["completion", "proc_failed", 456.0]
    source = SimpleNamespace(platform=SimpleNamespace(value="feishu"), chat_id="oc_chat")
    event = SimpleNamespace(platform="feishu", message_id=event_id)
    owner = SimpleNamespace(_reply_anchor_for_event=lambda current: current.message_id)
    session_id = turn_session_id(source, event_id)
    assert session_id is not None

    with patch("hermes_lark_streaming.patch.get_controller", return_value=ctrl):
        await _compile_start_callback()(owner, source, event)
        session = ctrl._sessions[session_id]
        await session.create_task
        result = await _compile_complete_callback()(source, event, {"already_sent": True}, "plain fallback")

    assert "already_sent" not in result
    assert session_id not in ctrl._sessions
    ctrl._client.reply_card_by_id.assert_not_awaited()
    ctrl._client.send_card_by_id_to_chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_internal_split_creates_next_card_in_chat_without_reply() -> None:
    ctrl = _enabled_controller()
    session = CardSession("['completion', 'proc_split', 1]", "oc_split", asyncio.get_running_loop())
    session.state = SessionState.STREAMING
    session.set_card(card_id="card_old", card_msg_id="om_old_card")
    session.segment_state.on_reasoning_delta("sealed")
    session.segment_state.segments[0].created = True
    ctrl._sessions[session.message_id] = session

    assert await ctrl._do_split_card(session, 1, [], set(), {}, []) is True

    ctrl._client.reply_card_by_id.assert_not_awaited()
    ctrl._client.send_card_by_id_to_chat.assert_awaited_once_with("oc_split", "card_1")
    assert session.card_id == "card_1"
    assert session.split_index == 1
