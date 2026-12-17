"""Turn identity helpers shared by injected hooks and CardKit delivery."""

from __future__ import annotations

import json
from typing import Any


def stable_inbound_id(value: Any) -> str | None:
    """Return the exact, string-stable key used to correlate one inbound turn."""
    if value is None or value == "":
        return None
    return str(value)


def stable_turn_message_id(ctx: Any) -> str | None:
    """Resolve callback ownership without confusing a reply anchor with turn identity.

    Modern Hermes exposes ``inbound_message_id`` on every ``TurnContext``.  An
    explicitly empty value must stay empty: falling back to ``event_message_id``
    there would reintroduce the internal-completion bug.  The fallback is only
    for older Hermes contexts that do not define the inbound field at all.
    """
    marker = object()
    value = getattr(ctx, "inbound_message_id", marker)
    if value is marker:
        value = getattr(ctx, "event_message_id", None)
    return stable_inbound_id(value)


def turn_session_id(source: Any, inbound_id: Any) -> str | None:
    """Build an injective per-chat key for one Feishu/Lark inbound turn.

    Message IDs are normally globally unique, but internal completions and test or
    third-party adapters are not required to preserve that property.  Card ownership
    must therefore include the platform and chat instead of globally claiming a raw
    ID.  JSON encoding keeps the mapping unambiguous even when IDs contain colons or
    other separators.
    """
    message_id = stable_inbound_id(inbound_id)
    chat_id = stable_inbound_id(getattr(source, "chat_id", None))
    platform_obj = getattr(source, "platform", None)
    platform = stable_inbound_id(getattr(platform_obj, "value", platform_obj))
    if not message_id or not chat_id or not platform:
        return None
    return "lark-turn:" + json.dumps(
        [platform.lower(), chat_id, message_id],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def stable_turn_session_id(ctx: Any) -> str | None:
    """Resolve a callback to the same per-chat key created by the start hook."""
    return turn_session_id(getattr(ctx, "source", None), stable_turn_message_id(ctx))


def real_feishu_reply_anchor(value: Any) -> str | None:
    """Return a real Feishu/Lark open_message_id, never an internal turn id."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value.startswith("om_") else None
