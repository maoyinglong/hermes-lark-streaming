"""Offline integration: actual Hermes callbacks -> plugin hooks -> controller.
No SDK or model requests. Fake transport/sinks only; run also in production bootstrap.
"""
import asyncio
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

from gateway.config import Platform, StreamingConfig
from gateway.run_turn_runner import TurnRunner
from gateway.warning_notifications import DiagnosticText
from hermes_lark_streaming.controller import StreamCardController
from hermes_lark_streaming.streaming.session import CardSession, SessionState
from hermes_lark_streaming.streaming.segments import SegmentState, SegmentType

# v1.0.x moved Feishu out of core: Platform.FEISHU only exists once the platform
# plugin registers itself. Tests need a feishu member without booting plugins.
def _feishu_platform():
    member = getattr(Platform, "FEISHU", None)
    return member if member is not None else Platform._add_pseudo_member("feishu")

FEISHU = _feishu_platform()


class OwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ctrl = StreamCardController()
        self.ctrl._cfg._raw = {'streaming': {'enabled': True}, 'feishu': {'app_id': 'test', 'app_secret': 'test'}}
        from hermes_lark_streaming.identity import turn_session_id
        self.key = turn_session_id(NS(platform=FEISHU,chat_id='chat'),'msg')
        self.assertIsNotNone(self.key)
        self.session = CardSession(self.key, 'chat', asyncio.get_running_loop())
        self.session.state = SessionState.STREAMING
        self.session.set_card(card_id='card', card_msg_id='cardmsg')
        self.ctrl._sessions[self.key] = self.session
        self.ctrl._schedule_flush = MagicMock()
        self.native = MagicMock()
        self.native.stream_deltas_enabled = True
        self.tts = MagicMock()
        self.ctx = NS(mute_notification_reply=False, streaming_tts_consumer_holder=[self.tts],
            scheduled_heartbeat=False, interim_assistant_messages_enabled=True,
            resolve_display_setting=lambda *a: True, user_config={},
            source=NS(platform=FEISHU, chat_id='chat'), _status_thread_metadata={},
            progress_queue=None, inbound_message_id='msg', event_message_id='msg', _run_still_current=lambda: True,
            stream_consumer_holder=[None], _status_adapter=MagicMock())
        runner = NS(config=NS(streaming=StreamingConfig(enabled=True)),
                    _delivery_adapter_for=lambda _: MagicMock(),
                    _build_stream_consumer_config=lambda *a, **kw: (NS(), None))
        self.hook_patch = patch('hermes_lark_streaming.patch.get_controller', return_value=self.ctrl)
        self.hook_patch.start()
        with patch('gateway.stream_consumer.GatewayStreamConsumer', return_value=self.native):
            self.turn_runner = TurnRunner(runner, self.ctx)
            _, self.delta, self.interim, _ = self.turn_runner._setup_stream_consumer('feishu')

    async def asyncTearDown(self):
        self.hook_patch.stop()
        self.ctrl._cleanup(self.key)

    def assert_quiet(self):
        self.native.on_delta.assert_not_called()
        self.native.on_commentary.assert_not_called()
        self.native.on_segment_break.assert_not_called()
        self.tts.on_delta.assert_not_called()

    async def test_fragmented_interim_never_reaches_native_or_card(self):
        for text in ['**Investigating User Access**', '正在检查聊天权限', 'Checking Chat History Access']:
            for width in [1, 3, 7, len(text)]:
                for i in range(0, len(text), width):
                    self.delta(text[i:i+width])
                self.delta(None)
                self.interim(text, already_streamed=True)
                self.ctrl.on_tool_update(message_id=self.key, tool_name='read_file', status='started')
                self.ctrl.on_tool_update(message_id=self.key, tool_name='read_file', status='completed')
                self.assert_quiet()
                self.assertFalse(any(s.type == SegmentType.ANSWER for s in self.session.segment_state.segments))
        self.assertEqual(sum(s.type == SegmentType.TOOL for s in self.session.segment_state.segments), 1)

    async def test_unstreamed_interim_is_consumed(self):
        self.interim('我先检查一下配置', already_streamed=False)
        self.assert_quiet()
        self.assertEqual(self.session.segment_state.segments, [])

    async def test_authoritative_final_verbatim_including_code_json_and_english(self):
        for final in ['Investigating User Access', '正常中文答案', 'English answer.', '```python\nprint("Investigating")\n```', '{"status":"Checking Chat History Access"}', '用户原文：正在检查配置', 'HTTP 429: RESOURCE_EXHAUSTED. This turn did not complete.']:
            for char in 'untrusted incomplete pre-tool commentary':
                self.delta(char)
            self.ctrl._apply_completion_payload(session=self.session, answer=final, duration=0, model='', tokens=None, context=None)
            answers = [s.text for s in self.session.segment_state.segments if s.type == SegmentType.ANSWER]
            self.assertEqual(answers, [final])
        self.assert_quiet()

    async def test_thirty_tool_rounds_aggregate(self):
        for _ in range(30):
            self.delta('我来检查')
            self.interim('我来检查', already_streamed=True)
            self.ctrl.on_tool_update(message_id=self.key, tool_name='terminal', status='started')
            self.ctrl.on_tool_update(message_id=self.key, tool_name='terminal', status='completed')
        self.assertEqual(len(self.session.segment_state.segments), 1)
        self.assert_quiet()

    async def test_failed_card_still_owns_interim_until_final_fallback(self):
        self.session.mark_failed()
        self.delta('Investigating User Access')
        self.interim('Investigating User Access', already_streamed=True)
        self.assert_quiet()
        self.assertFalse(await self.ctrl.on_completed_wait(message_id=self.key, answer='HTTP 429: RESOURCE_EXHAUSTED'))
        self.assertTrue(self.ctrl.consume_text_fallback(self.key))
        self.assertFalse(self.ctrl.consume_text_fallback(self.key))

    async def test_cancelled_session_consumes_late_deltas(self):
        with patch.object(self.ctrl, '_complete_session'):
            self.ctrl.on_aborted(message_id=self.key)
        self.delta('late commentary')
        self.interim('late commentary', already_streamed=True)
        self.assert_quiet()

    async def test_inactive_plugin_falls_back_normally(self):
        self.ctrl._cfg._raw = {'streaming': {'enabled': False}}
        self.delta('normal answer')
        self.native.on_delta.assert_called_once_with('normal answer')

    async def test_non_feishu_no_ownership(self):
        self.ctx.source.platform = Platform.TELEGRAM
        self.ctrl.on_message_started(message_id=self.key, chat_id='chat', platform='telegram')
        self.delta('normal telegram')
        self.native.on_delta.assert_called_once_with('normal telegram')

    async def test_final_payload_reaches_real_card_builder_and_transport(self):
        import json
        client = NS(cardkit_close_streaming=AsyncMock(), cardkit_update=AsyncMock())
        self.ctrl._client = client
        self.delta('Investigating User Access')
        self.interim('Investigating User Access', already_streamed=True)
        final = '正式答案 English answer.\n```json\n{"key":"value"}\n```'
        with patch.object(self.ctrl, '_cache_card_text'):
            self.assertTrue(await self.ctrl.on_completed_wait(message_id=self.key, answer=final))
        client.cardkit_update.assert_awaited_once()
        payload = json.dumps(client.cardkit_update.await_args.args[1], ensure_ascii=False)
        self.assertIn('English answer.', payload)
        self.assertNotIn('Investigating User Access', payload)
        self.assert_quiet()

    async def test_final_transport_exhaustion_returns_false_not_success(self):
        self.ctrl._client = NS(cardkit_close_streaming=AsyncMock(), cardkit_update=AsyncMock(side_effect=RuntimeError('HTTP 429')))
        self.delta('Checking Chat History Access')
        with patch('hermes_lark_streaming.streaming.controller.asyncio.sleep', new_callable=AsyncMock):
            self.assertFalse(await self.ctrl.on_completed_wait(message_id=self.key, answer='HTTP 429: turn failed'))
        self.assertEqual(self.ctrl._client.cardkit_update.await_count, 3)
        self.assertNotIn(self.key, self.ctrl._sessions)
        self.assertTrue(self.ctrl.consume_text_fallback(self.key))
        self.assertFalse(self.ctrl.consume_text_fallback(self.key))
        self.assert_quiet()

    async def test_terminal_diagnostic_is_owned_but_nonterminal_and_plain_text_are_not(self):
        terminal = DiagnosticText('❌ Rate limited after 3 retries — HTTP 429: RESOURCE_EXHAUSTED')
        self.assertTrue(self.ctrl.owns_terminal_diagnostic(message_id=self.key, message=terminal))
        self.assertFalse(self.ctrl.owns_terminal_diagnostic(
            message_id=self.key, message=DiagnosticText('⚠️ Provider connection is slow')
        ))
        self.assertFalse(self.ctrl.owns_terminal_diagnostic(
            message_id=self.key, message='❌ Rate limited after 3 retries — quoted assistant text'
        ))

        self.turn_runner._status_callback_sync('status', terminal)
        self.ctx._status_adapter.send.assert_not_called()

    async def test_created_answer_element_is_not_popped_by_text_heuristic(self):
        state = SegmentState()
        state.on_answer_delta('Investigating User Access')
        answer = state.segments[0]
        answer.created = True
        state.on_tool_event(1)
        self.assertIs(state.segments[0], answer)
        self.assertTrue(answer.created)


if __name__ == '__main__':
    unittest.main()