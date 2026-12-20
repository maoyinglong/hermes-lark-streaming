"""StreamCardController — 流式卡片主控制器（单例）."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import logging
import threading
import time
import uuid
from collections.abc import Callable, Coroutine
from concurrent.futures import Future as ConcurrentFuture
from typing import Any

from .config import Config
from .feishu import (
    FeishuClient,
    FeishuClientConfig,
)
from .identity import real_feishu_reply_anchor, stable_inbound_id
from .streaming.controller import StreamingController
from .streaming.segments import SegmentType
from .streaming.session import CardSession, SessionState


_logger = logging.getLogger("hermes_lark_streaming")
_CARD_CREATION_WAIT_SEC = 10.0


def _strip_media_for_card(text: str) -> str:
    """Remove MEDIA:<path> directives from the answer shown inside a card.

    The gateway extracts and uploads those files on the normal final-send
    path; the streaming card path hands the raw final reply to the plugin, so
    the ``MEDIA:/root/...`` lines otherwise remain visible in the card body.
    Reuse the gateway's canonical display cleaner (same regex, same rules) and
    fall back to a conservative line filter if the gateway module is absent.
    """
    if not text or "MEDIA:" not in text:
        return text
    try:
        from gateway.platforms.base import BasePlatformAdapter

        return BasePlatformAdapter.strip_media_directives_for_display(text)
    except Exception:
        lines = [line for line in text.splitlines() if not line.strip().startswith("MEDIA:")]
        return "\n".join(lines).rstrip()


_TERMINAL_DIAGNOSTIC_PREFIXES = (
    "❌ Rate limited after ",
    "❌ API failed after ",
    "❌ Billing or credits exhausted",
    "❌ Provider reported usage/credit exhaustion",
)


class StreamCardController(StreamingController):
    """流式卡片控制器 — 管理多条消息的卡片生命周期."""

    def __init__(self) -> None:
        self._cfg = Config()
        self._client: FeishuClient | None = None
        self._sessions: dict[str, CardSession] = {}
        self._interrupt_map: dict[str, str] = {}
        self._delivered: OrderedDict[str, float] = OrderedDict()
        self._completing: dict[str, asyncio.Task[bool]] = {}
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._session_ttl = self._cfg.card_duration_sec
        self._loop: asyncio.AbstractEventLoop | None = None
        self._text_fallback_needed: set[str] = set()
        self._text_fallback_aliases: dict[str, set[str]] = {}

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled and bool(self._cfg.feishu_app_id or self._cfg.env_app_id)

    async def _ensure_init(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            app_id = self._cfg.feishu_app_id or self._cfg.env_app_id
            app_secret = self._cfg.feishu_app_secret or self._cfg.env_app_secret
            if not app_id or not app_secret:
                raise RuntimeError("feishu credentials not configured")
            self._client = FeishuClient(
                FeishuClientConfig(
                    app_id=app_id,
                    app_secret=app_secret,
                    base_url=self._cfg.feishu_base_url,
                )
            )
            self._initialized = True

    def _get_loop(self) -> asyncio.AbstractEventLoop | None:
        """获取事件循环，缓存以便跨线程复用."""
        try:
            loop = asyncio.get_running_loop()
            self._loop = loop
            return loop
        except RuntimeError:
            pass
        if self._loop is not None and not self._loop.is_closed():
            return self._loop
        return None

    def _get_active_session(self, message_id: str) -> CardSession | None:
        """获取非终态的活跃 session，不存在或已终态返回 None."""
        session = self._sessions.get(message_id)
        if session is None or session.state.is_terminal:
            return None
        return session

    def _fire_and_forget(
        self,
        coro: Coroutine[Any, Any, Any],
        loop: asyncio.AbstractEventLoop,
    ) -> asyncio.Future[Any] | ConcurrentFuture | None:
        try:
            task = loop.create_task(coro)
            task.add_done_callback(self._on_bg_task_done)
            return task
        except RuntimeError:
            try:
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
                fut.add_done_callback(self._on_bg_task_done)
                return fut
            except Exception:
                _logger.debug("fire_and_forget failed", exc_info=True)
                return None

    def on_message_started(
        self,
        *,
        message_id: str | None,
        chat_id: str,
        anchor_id: str | None = None,
        platform: str | None = None,
    ) -> None:
        """消息处理开始 — 创建会话 + 发占位卡片."""
        if not self.enabled:
            return
        if platform:
            p = str(platform).lower()
            if "feishu" not in p and "lark" not in p:
                return
        message_id = stable_inbound_id(message_id)
        if not message_id:
            _logger.warning("on_message_started: missing message_id, chat=%s", chat_id[:12])
            return
        if message_id in self._sessions or self._recently_delivered(message_id):
            return

        self._prune_stale_sessions()

        loop = self._get_loop()
        if loop is None:
            _logger.warning("no event loop available, skipping: msg=%s", message_id[:12])
            return
        session = CardSession(message_id, chat_id, loop)
        session.set_anchor(real_feishu_reply_anchor(anchor_id))
        self._sessions[message_id] = session
        _logger.info(
            "session created: msg=%s chat=%s anchor=%s",
            message_id[:12],
            chat_id[:12],
            (session.anchor_id or "")[:12],
        )

        session.create_task = self._fire_and_forget(self._do_create_card(session), loop)

    def _mark_text_fallback_needed(self, session: CardSession, *aliases: str) -> None:
        keys = {session.message_id, *(alias for alias in aliases if alias)}
        keys.update(key for key, value in self._interrupt_map.items() if value == session.message_id)
        for key in tuple(keys):
            keys.update(self._text_fallback_aliases.get(key, ()))
        self._text_fallback_needed.update(keys)
        for key in keys:
            self._text_fallback_aliases[key] = set(keys)

    def consume_text_fallback(self, message_id: str) -> bool:
        """Return whether gateway should undo already_sent and deliver plain text."""
        if message_id not in self._text_fallback_needed:
            return False
        keys = self._text_fallback_aliases.pop(message_id, {message_id})
        for key in keys:
            self._text_fallback_needed.discard(key)
            self._text_fallback_aliases.pop(key, None)
        return True

    def owns_terminal_diagnostic(self, *, message_id: str, message: Any) -> bool:
        """Consume only terminal engine diagnostics duplicated by the final card payload.

        ``DiagnosticText`` is a trusted engine classification.  Requiring both that
        marker and an owned CardKit session avoids suppressing assistant text, command
        output, other platforms, or warnings that are not repeated in ``final_response``.
        """
        if not self.enabled or message_id not in self._sessions:
            return False
        from gateway.warning_notifications import DiagnosticText

        return isinstance(message, DiagnosticText) and str(message).strip().startswith(
            _TERMINAL_DIAGNOSTIC_PREFIXES
        )

    def on_thinking(self, *, message_id: str, text: str) -> bool:
        """思考内容增量."""
        if not self.enabled:
            return False
        # This callback is interim assistant commentary, NOT native reasoning.
        # Owning a turn means consuming it even after card failure/cancellation;
        # False hands the exact same text to the gateway's independent sender.
        return message_id in self._sessions

    def on_reasoning(self, *, message_id: str, text: str) -> bool:
        """Native model reasoning delta (incremental append)."""
        if not self.enabled:
            return False
        if not self._cfg.show_reasoning:
            return False
        session = self._get_active_session(message_id)
        if session is None or session.guard.should_skip("on_reasoning"):
            return False

        if session.segment_state is None:
            return False

        session.segment_state.on_reasoning_delta(text)
        self._schedule_flush(session)
        return True

    def on_tool_update(
        self,
        *,
        message_id: str,
        tool_name: str,
        status: str,
        detail: str = "",
    ) -> bool:
        """工具调用事件."""
        if not self.enabled:
            return False
        session = self._get_active_session(message_id)
        if session is None:
            mapped_id = self._interrupt_map.get(message_id)
            if mapped_id:
                session = self._get_active_session(mapped_id)
        if session is None or session.guard.should_skip("on_tool_update"):
            return message_id in self._sessions
        if session.segment_state is None:
            return True

        if status in ("running", "started", "tool.started"):
            session.tool_use.record_start(tool_name, detail)
        else:
            is_error = status in ("error", "failed")
            session.tool_use.record_end(
                tool_name,
                error=detail if is_error else "",
                output="" if is_error else detail,
            )

        session.segment_state.on_tool_event(len(session.tool_use.build_display_steps()))
        self._schedule_flush(session)
        return True

    def on_answer(self, *, message_id: str, text: str) -> bool:
        """答案文本增量（流式）."""
        if not self.enabled:
            return False
        # Hermes provides untyped deltas BEFORE it knows whether this generation
        # ends in a tool call. No prefix/language heuristic can classify these
        # safely. Consume provisional text; publish authoritative final_response
        # at completion only. Tool/reasoning panels can still stream normally.
        # Do not buffer: failed turns must never replay historical commentary.
        return message_id in self._sessions

    def on_aborted(self, *, message_id: str) -> None:
        """用户 /stop 导致消息被中断."""
        if not self.enabled:
            return
        session = self._get_active_session(message_id)
        if session is None:
            return

        session.state = SessionState.ABORTED
        session.flush.mark_completed()
        _logger.info("on_aborted: msg=%s state=ABORTED", message_id[:12])

        self._complete_session(session)

    def on_interrupted(
        self,
        *,
        old_message_id: str,
        new_message_id: str,
        chat_id: str,
        anchor_id: str | None = None,
    ) -> None:
        """用户发送新消息导致前一条消息被中断 — abort A + create B."""
        if not self.enabled:
            return

        old_session = self._get_active_session(old_message_id)
        if old_session is not None:
            old_session.state = SessionState.ABORTED
            old_session.flush.mark_completed()
            _logger.info(
                "on_interrupted: abort old msg=%s",
                old_message_id[:12],
            )
            self._complete_session(old_session)

        if new_message_id not in self._sessions:
            loop = self._get_loop()
            if loop is not None:
                session = CardSession(new_message_id, chat_id, loop)
                session.set_anchor(real_feishu_reply_anchor(anchor_id))
                self._sessions[new_message_id] = session
                _logger.info(
                    "on_interrupted: create new msg=%s chat=%s anchor=%s",
                    new_message_id[:12],
                    chat_id[:12],
                    (session.anchor_id or "")[:12],
                )
                session.create_task = self._fire_and_forget(self._do_create_card(session), loop)

        self._interrupt_map[old_message_id] = new_message_id
        for key, val in list(self._interrupt_map.items()):
            if val == old_message_id:
                self._interrupt_map[key] = new_message_id

    def _recently_delivered(self, key: str) -> bool:
        cutoff = time.monotonic() - self._session_ttl
        while self._delivered and next(iter(self._delivered.values())) <= cutoff:
            self._delivered.popitem(last=False)
        return key in self._delivered

    async def on_completed_wait(
        self,
        *,
        message_id: str,
        answer: str = "",
        duration: float = 0.0,
        model: str = "",
        tokens: dict | None = None,
        context: dict | None = None,
    ) -> bool:
        """消息处理完成，并等待卡片真正收尾后返回是否已发送."""
        if not self.enabled:
            return False
        if self._recently_delivered(message_id):
            return True
        canonical = self._interrupt_map.get(message_id, message_id)
        pending = self._completing.get(canonical)
        if pending is not None:
            return await asyncio.shield(pending)
        session = self._completion_session(message_id)
        if session is None:
            return False
        aliases = tuple(k for k, v in self._interrupt_map.items() if v == session.message_id)
        async def finish() -> bool:
            try:
                sent = await self._finish_card(session, aliases, answer, duration, model, tokens, context)
                if sent:
                    now = time.monotonic()
                    for key in (session.message_id, *aliases):
                        self._delivered[key] = now
                        self._delivered.move_to_end(key)
                    while len(self._delivered) > 2048:
                        self._delivered.popitem(last=False)
                return sent
            finally:
                self._completing.pop(session.message_id, None)
        task = asyncio.create_task(finish())
        self._completing[session.message_id] = task
        return await task

    async def _finish_card(self, session, aliases, answer, duration, model, tokens, context) -> bool:
        message_id = session.message_id
        if not await self._wait_for_card_creation(session):
            _logger.info("on_completed_wait: msg=%s card creation not ready, yielding to gateway", message_id[:12])
            self._mark_text_fallback_needed(session, *aliases)
            self._cleanup(message_id)
            return False

        if session.state == SessionState.FAILED:
            _logger.info("on_completed_wait: msg=%s state=FAILED, yielding to gateway", message_id[:12])
            self._mark_text_fallback_needed(session, *aliases)
            self._cleanup(message_id)
            return False

        if not session.has_card:
            _logger.info("on_completed_wait: msg=%s has no card, yielding to gateway", message_id[:12])
            self._mark_text_fallback_needed(session, *aliases)
            self._cleanup(message_id)
            return False

        _logger.info(
            "on_completed_wait: msg=%s has_card=%s state=%s",
            message_id[:12],
            session.has_card,
            session.state,
        )

        self._apply_completion_payload(
            session=session,
            answer=answer,
            duration=duration,
            model=model,
            tokens=tokens,
            context=context,
        )

        res = await self._complete_session_wait(session)
        if not res:
            self._mark_text_fallback_needed(session, *aliases)
        if res and session.card_msg_id and answer:
            self._cache_card_text(session.card_msg_id, answer)
        return res

    @staticmethod
    def _cache_card_text(card_msg_id: str, text: str) -> None:
        if not card_msg_id or not text:
            return
        try:
            from pathlib import Path
            import json
            cache_file = Path("/root/.hermes/cache/feishu_card_text_cache.json")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            data = {}
            if cache_file.exists():
                try:
                    data = json.loads(cache_file.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
            data[card_msg_id] = text[:3000]
            if len(data) > 100:
                keys = list(data.keys())
                data = {k: data[k] for k in keys[-100:]}
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache_file)
        except Exception:
            pass

    def on_cron_deliver(
        self,
        *,
        chat_id: str,
        content: str,
        loop: asyncio.AbstractEventLoop,
        task_name: str = "",
        run_time: str = "",
    ) -> bool:
        """Cron 推送 — 包装为静态卡片发送，成功返回 True."""
        if not self.enabled or not content or not chat_id:
            return False
        future = asyncio.run_coroutine_threadsafe(
            self._do_cron_deliver(chat_id, content, task_name=task_name, run_time=run_time), loop
        )
        try:
            future.result(timeout=30)
            _logger.info("cron card delivered: chat=%s len=%d", chat_id[:12], len(content))
            return True
        except Exception:
            _logger.warning("cron card delivery failed", exc_info=True)
            return False

    async def on_background_deliver(
        self,
        *,
        chat_id: str,
        preview: str,
        content: str,
        reply_to_message_id: str | None = None,
    ) -> bool:
        """Background 任务完成推送 — 包装为静态卡片发送，成功返回 True."""
        if not self.enabled or not content or not chat_id:
            return False
        try:
            await self._do_background_deliver(
                chat_id,
                preview,
                content,
                reply_to_message_id=real_feishu_reply_anchor(reply_to_message_id),
            )
            _logger.info("background card delivered: chat=%s len=%d", chat_id[:12], len(content))
            return True
        except Exception:
            _logger.warning("background card delivery failed", exc_info=True)
            return False

    def defer_background_review(
        self,
        *,
        message_id: str,
        text: str,
        sender: Callable[[str], Any],
    ) -> bool:
        """暂存 Hermes background review 通知，等卡片收尾后再发送."""
        if not self.enabled or not text or not callable(sender):
            return False
        session = self._get_active_session(message_id)
        if session is None:
            return False
        with session.deferred_background_review_lock:
            if session.deferred_background_review_closed:
                return False
            session.deferred_background_reviews.append((text, sender))
        return True

    def _flush_deferred_background_reviews(self, session: CardSession) -> None:
        lock = getattr(session, "deferred_background_review_lock", None)
        reviews = getattr(session, "deferred_background_reviews", None)
        if lock is None or reviews is None:
            return
        with lock:
            session.deferred_background_review_closed = True
            pending = list(reviews)
            reviews.clear()
        for text, sender in pending:
            try:
                sender(text)
            except Exception:
                _logger.debug("background review sender failed", exc_info=True)

    def _cleanup(self, message_id: str) -> None:
        session = self._sessions.pop(message_id, None)
        if session is None:
            return
        stale_keys = [k for k, v in self._interrupt_map.items() if v == message_id]
        for k in stale_keys:
            del self._interrupt_map[k]
        session.flush.mark_completed()
        if session.image_resolver:
            session.image_resolver.cancel_pending()

    def _completion_session(self, message_id: str) -> CardSession | None:
        session = self._sessions.get(message_id)
        if session is not None and (not session.state.is_terminal or session.state == SessionState.FAILED):
            return session

        redirected_id = self._interrupt_map.get(message_id)
        if redirected_id is not None:
            _logger.info(
                "on_completed: redirect msg=%s -> msg=%s",
                message_id[:12],
                redirected_id[:12],
            )
            redirected = self._sessions.get(redirected_id)
            if redirected is not None and (
                not redirected.state.is_terminal or redirected.state == SessionState.FAILED
            ):
                return redirected
        return None

    async def _wait_for_card_creation(self, session: CardSession) -> bool:
        task = session.create_task
        if task is None:
            return True
        try:
            if isinstance(task, asyncio.Future):
                await asyncio.wait_for(task, timeout=_CARD_CREATION_WAIT_SEC)
            else:
                await asyncio.wait_for(asyncio.wrap_future(task), timeout=_CARD_CREATION_WAIT_SEC)
            return True
        except TimeoutError:
            _logger.warning(
                "card creation timed out: msg=%s timeout=%.1fs",
                session.message_id[:12],
                _CARD_CREATION_WAIT_SEC,
            )
            task.cancel()
            session.mark_failed()
            return False
        except asyncio.CancelledError:
            session.mark_failed()
            return False
        except Exception:
            _logger.debug("card creation task failed", exc_info=True)
            return False

    def _apply_completion_payload(
        self,
        *,
        session: CardSession,
        answer: str,
        duration: float,
        model: str,
        tokens: dict | None,
        context: dict | None,
    ) -> None:
        # The gateway uploads MEDIA:<path> files separately on the normal send
        # path, but the card path receives the raw reply; without this the
        # directive lines stay visible inside the card body.
        answer = _strip_media_for_card(answer)
        if session.segment_state:
            # Final payload is authoritative, including English, quoted user
            # text, code, JSON and errors. Never run commentary regexes here.
            answers = [s for s in session.segment_state.segments if s.type == SegmentType.ANSWER]
            if answers:
                answers[0].text = answer
                answers[0].dirty = True
                for seg in answers[1:]:
                    seg.text = ""
                    seg.dirty = True
            elif answer:
                session.segment_state.on_answer_delta(answer)

        session.footer = {
            "duration": duration,
            "model": model,
            **({"input_tokens": tokens.get("input_tokens")} if tokens else {}),
            **({"output_tokens": tokens.get("output_tokens")} if tokens else {}),
            **({k: True for k in ("turn_failed", "turn_aborted") if (context or {}).get(k)}),
            **({"context_used": context.get("used_tokens")} if context else {}),
            **({"context_max": context.get("max_tokens")} if context else {}),
        }

    def _complete_session(self, session: CardSession) -> None:
        """异步完成当前流式卡片."""
        session.flush.mark_completed()
        self._fire_and_forget(self._do_complete_card(session), session._loop)

    async def _complete_session_wait(self, session: CardSession) -> bool:
        """完成当前流式卡片，并等待最终 API 结果."""
        session.flush.mark_completed()
        return await self._do_complete_card(session)

    def _prune_stale_sessions(self) -> None:
        now = time.time()
        stale = []
        for mid, s in self._sessions.items():
            if mid is None:
                continue
            is_term = getattr(getattr(s, "state", None), "is_terminal", True)
            if not is_term:
                # 运行中的长任务（长耗时编译、分析、测试等）严禁按 10 分钟卡片超时粗暴误杀
                # 仅在超过 2 小时极端僵尸阈值时兜底清理
                if now - s.created_at > 7200:
                    stale.append(mid)
            else:
                # 仅对已达终态（COMPLETED / FAILED / ABORTED）的会话按 TTL 执行清理
                if now - s.created_at > self._session_ttl:
                    stale.append(mid)
        for mid in stale:
            _logger.warning("pruning stale session: msg=%s", mid[:12])
            self._cleanup(mid)

    @staticmethod
    def _on_bg_task_done(fut: asyncio.Future[Any] | ConcurrentFuture) -> None:
        try:
            fut.result()
        except asyncio.CancelledError:
            return
        except Exception:
            _logger.warning("background task failed", exc_info=True)


_controller: StreamCardController | None = None
_controller_lock = threading.Lock()


def get_controller() -> StreamCardController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = StreamCardController()
        return _controller
