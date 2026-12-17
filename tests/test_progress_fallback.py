import asyncio
from unittest.mock import MagicMock, AsyncMock, patch
import pytest
import httpx
from hermes_lark_streaming.streaming.controller import StreamingController
from hermes_lark_streaming.streaming.session import CardSession, SessionState
from hermes_lark_streaming.feishu import FeishuClient, FeishuAPIError

pytestmark = pytest.mark.asyncio

def setup_turn():
    c = StreamingController()
    c._client = AsyncMock()
    c._ensure_init = AsyncMock()
    c._cfg = MagicMock(header_enabled=False, body_text_size="normal")
    s = CardSession("internal", "oc_test", asyncio.get_running_loop())
    s.set_anchor("om_inbound")
    return c, s

async def test_create_recovers_once():
    c,s = setup_turn()
    c._client.cardkit_create.side_effect = [httpx.ConnectTimeout("a"), TimeoutError(), "card"]
    c._client.reply_card_by_id.return_value = "om_sent"
    with patch("asyncio.sleep", new_callable=AsyncMock):
        await c._do_create_card(s)
    assert s.state == SessionState.STREAMING and not s.progress_failures
    c._client.reply_progress.assert_awaited_once()
    c._client.reply_card_by_id.assert_awaited_once_with("om_inbound", "card")

async def test_no_visible_replay():
    c,s = setup_turn()
    c._mark_text_fallback_needed = MagicMock()
    c._client.reply_card_by_id.side_effect = TimeoutError()
    await c._do_create_card(s)
    c._client.reply_card_by_id.assert_awaited_once()
    c._mark_text_fallback_needed.assert_called_once_with(s)

@pytest.mark.parametrize("err", [FeishuAPIError("test"), httpx.ConnectTimeout("test")])
async def test_flush_threshold_and_recovery(err):
    c,s = setup_turn()
    s.card_id = "card"
    s.state = SessionState.STREAMING
    s.segment_state.on_reasoning_delta("private")
    c._client.cardkit_batch_update.side_effect = err
    for i in range(3):
        try:
            await c._do_flush(s)
        except httpx.ConnectTimeout:
            pass
        assert c._client.reply_progress.await_count == int(i>0)
    assert "private" not in str(c._client.reply_progress.await_args)
    c._client.cardkit_batch_update.side_effect = None
    await c._do_flush(s)
    assert not s.progress_failures
    c._client.cardkit_stream_element.side_effect = TimeoutError()
    s.progress_notice_at -= 125
    for i in range(2):
        s.segment_state.on_reasoning_delta("private")
        await c._do_flush(s)
    assert c._client.reply_progress.await_count == 2
    c._client.cardkit_stream_element.side_effect = None
    await c._do_flush(s)
    assert not s.progress_failures

async def test_abort_and_isolation():
    c,s = setup_turn()
    s.progress_failures = 1
    s.state = SessionState.ABORTED
    await c._progress_failure(s)
    s.state = SessionState.STREAMING
    s.anchor_id = None
    await c._progress_failure(s)
    c._client.reply_progress.assert_not_awaited()

async def test_text_sdk():
    c = object.__new__(FeishuClient)
    c._client = MagicMock()
    send = c._client.im.v1.message.areply = AsyncMock(return_value=MagicMock())
    await c.reply_progress("om_test", "进度")
    req = send.await_args.args[0]
    assert req.message_id == "om_test" and req.request_body.msg_type == "text"
