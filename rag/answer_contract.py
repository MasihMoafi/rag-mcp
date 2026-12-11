"""Fail-closed decoding for the public answer-only boundary."""

from __future__ import annotations

import json


INVALID_PUBLIC_ANSWER = "RAG answer pipeline returned an invalid public result."


def decode_public_answer(response: object) -> tuple[str, bool]:
    """Return answer/error text and reject every other response shape."""
    if not isinstance(response, str):
        return INVALID_PUBLIC_ANSWER, True
    try:
        payload = json.loads(response)
    except (TypeError, ValueError):
        return INVALID_PUBLIC_ANSWER, True
    return decode_answer_payload(payload)


def decode_answer_payload(payload: object) -> tuple[str, bool]:
    """Read an answer or error from the structured query result."""
    if not isinstance(payload, dict):
        return INVALID_PUBLIC_ANSWER, True
    if set(payload) in ({"result"}, {"result", "reason"}) and isinstance(payload["result"], str) \
            and isinstance(payload.get("reason", ""), str):
        answer = payload["result"].strip()
        if not answer:
            return INVALID_PUBLIC_ANSWER, True
        # A refusal can carry its cause on a second line.
        reason = payload.get("reason", "").strip()
        return (f"{answer}\n{reason}" if reason else answer), False
    if set(payload) == {"error"} and isinstance(payload["error"], str):
        error = payload["error"].strip()
        return (error, True) if error else (INVALID_PUBLIC_ANSWER, True)
    return INVALID_PUBLIC_ANSWER, True
