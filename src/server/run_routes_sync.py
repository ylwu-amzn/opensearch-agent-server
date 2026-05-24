"""Sync (non-streaming) run route helper.

Mirrors :mod:`server.run_routes`'s SSE entry point, but accumulates the agent
event stream into a single JSON envelope instead of streaming SSE chunks. Use
when callers want OpenSearch search-API-like semantics — one HTTP request, one
JSON response, no SSE plumbing.

Wire shape (response body):

.. code-block:: json

    {
      "threadId": "<echo from input>",
      "runId":    "<echo from input>",
      "messages": [...],     // accumulated assistant + tool messages from the run
      "state":    {...},     // last STATE_SNAPSHOT (or empty)
      "result":   <any>,     // verbatim from RUN_FINISHED.result if present
      "extras":   [...]      // unhandled event types preserved for caller introspection
    }

On ``RUN_ERROR`` the response is HTTP 500 with body
``{"error": {"code": "...", "message": "..."}}``.
"""

import logging
import time
from typing import Any

from ag_ui.core.events import EventType
from fastapi import Request
from fastapi.responses import JSONResponse

from server.agent_orchestrator import AgentOrchestrator
from server.exceptions import APIError
from server.route_helpers import save_initial_messages
from server.types import PersistenceProtocol
from server.utils import (
    get_user_id_from_request,
    require_authenticated_if_auth_enabled,
)
from server.validators import ValidatedRunAgentInput
from utils.logging_helpers import log_error_event, log_info_event

logger = logging.getLogger(__name__)


async def create_run_sync_route(
    orchestrator: AgentOrchestrator,
    persistence: PersistenceProtocol | None,
    input_data: ValidatedRunAgentInput,
    request: Request,
) -> JSONResponse:
    """Run an agent to completion and return a single JSON envelope.

    Args:
        orchestrator: AgentOrchestrator instance (same one /runs uses).
        persistence: Optional persistence layer (writes initial messages and
            run metadata, mirroring /runs).
        input_data: Validated RunAgentInput body — same schema as /runs.
        request: FastAPI request (for auth + headers).

    Returns:
        ``JSONResponse`` with the accumulated envelope, status 200 on
        ``RUN_FINISHED`` or 500 on ``RUN_ERROR`` / orchestrator exception.
    """
    require_authenticated_if_auth_enabled(request)

    thread_id = input_data.thread_id
    run_id = input_data.run_id
    run_agent_input = input_data.to_run_agent_input()
    user_id = get_user_id_from_request(request)
    # Mirror /runs's auth-header forwarding to the orchestrator. Inlined here
    # rather than imported because run_routes._extract_auth_headers is a
    # module-private helper (still cheap to keep in sync — the same constant
    # _AUTH_HEADERS_TO_FORWARD lives there, so headers added later will
    # require an update here too. Documented in the e2e test.)
    forwarded_headers: dict[str, str] | None = None
    auth_headers = {
        h: request.headers.get(h)
        for h in ("authorization", "x-amz-security-token", "x-user-id")
        if request.headers.get(h)
    }
    if auth_headers:
        forwarded_headers = auth_headers

    log_info_event(
        logger,
        f"Starting sync AG-UI run: run_id={run_id}, thread_id={thread_id}, "
        f"user_id={user_id}, message_count={len(run_agent_input.messages)}",
        "ag_ui.sync_run_start",
        run_id=run_id,
        thread_id=thread_id,
        user_id=user_id,
    )

    if persistence:
        save_initial_messages(persistence, run_agent_input, thread_id, run_id)

    start_time = time.monotonic()

    try:
        envelope = await _accumulate_run(
            orchestrator=orchestrator,
            run_agent_input=run_agent_input,
            headers=forwarded_headers,
        )
    except APIError:
        # APIError subclasses are caller-facing — let the global handler convert.
        raise
    except Exception as exc:  # noqa: BLE001 — orchestrator can raise anything
        log_error_event(
            logger,
            "Sync run failed.",
            "ag_ui.sync_run_error",
            error=str(exc),
            exc_info=True,
            run_id=run_id,
            thread_id=thread_id,
            user_id=user_id,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "RUN_ERROR",
                    "message": str(exc),
                }
            },
        )

    duration_s = time.monotonic() - start_time
    log_info_event(
        logger,
        f"Completed sync AG-UI run: run_id={run_id}, thread_id={thread_id}, "
        f"duration={duration_s:.2f}s",
        "ag_ui.sync_run_complete",
        run_id=run_id,
        thread_id=thread_id,
        user_id=user_id,
        duration_s=duration_s,
    )

    if envelope.get("error") is not None:
        # Run completed normally but emitted RUN_ERROR.
        return JSONResponse(status_code=500, content={"error": envelope["error"]})

    # Echo threadId / runId as the request requested them.
    envelope["threadId"] = thread_id
    envelope["runId"] = run_id
    return JSONResponse(status_code=200, content=envelope)


async def _accumulate_run(
    orchestrator: AgentOrchestrator,
    run_agent_input: Any,
    headers: dict[str, str] | None,
) -> dict[str, Any]:
    """Drive ``orchestrator.run`` to completion and accumulate its events.

    Returns a dict suitable for JSON-encoding as the sync envelope. If a
    ``RUN_ERROR`` event is emitted, returns ``{"error": {...}}`` and the caller
    surfaces an HTTP 500.
    """
    # Live state being built up across events. messages[] accumulator handles the
    # canonical AG-UI text-message lifecycle (TEXT_MESSAGE_START / *_CONTENT /
    # *_END). MESSAGES_SNAPSHOT replaces the accumulator wholesale (mirrors the
    # ml-commons sync-shim's §5.3 dispatch table).
    open_messages: dict[str, dict[str, Any]] = {}
    messages: list[dict[str, Any]] = []
    state: dict[str, Any] = {}
    result: Any = None
    extras: list[dict[str, Any]] = []

    async for event in orchestrator.run(run_agent_input, headers=headers):
        et = event.type

        if et == EventType.TEXT_MESSAGE_START:
            mid = event.message_id
            open_messages[mid] = {
                "id": mid,
                "role": getattr(event, "role", "assistant"),
                "content": "",
            }
        elif et == EventType.TEXT_MESSAGE_CONTENT:
            mid = event.message_id
            if mid in open_messages:
                open_messages[mid]["content"] += event.delta
            # Unknown messageId: drop silently (consistent with ml-commons §5.3).
        elif et == EventType.TEXT_MESSAGE_END:
            mid = event.message_id
            finalised = open_messages.pop(mid, None)
            if finalised is not None:
                messages.append(finalised)
        elif et == EventType.TEXT_MESSAGE_CHUNK:
            # Collapsed start+content+end.
            mid = event.message_id or ""
            if not mid:
                continue
            if mid not in open_messages:
                open_messages[mid] = {
                    "id": mid,
                    "role": getattr(event, "role", "assistant"),
                    "content": "",
                }
            if event.delta is not None:
                open_messages[mid]["content"] += event.delta
        elif et == EventType.MESSAGES_SNAPSHOT:
            # Replace the accumulator wholesale. Drops any open in-flight messages
            # since the snapshot is now authoritative.
            messages = [
                m.model_dump(by_alias=True, exclude_none=True) for m in event.messages
            ]
            open_messages.clear()
        elif et == EventType.STATE_SNAPSHOT:
            state = event.snapshot if event.snapshot is not None else {}
        elif et == EventType.STATE_DELTA:
            # Apply RFC 6902 patch best-effort. ag_ui's StateDeltaEvent.delta is
            # already a list of patch operations; we apply add/remove/replace
            # against the in-memory dict.
            state = _apply_json_patch(state, event.delta)
        elif et == EventType.TOOL_CALL_RESULT:
            # ToolCallResult lands as a synthetic ToolMessage in messages[].
            messages.append(
                {
                    "id": event.message_id,
                    "role": "tool",
                    "toolCallId": event.tool_call_id,
                    "content": event.content,
                }
            )
        elif et == EventType.RUN_FINISHED:
            # Terminal — preserve the optional result field.
            if getattr(event, "result", None) is not None:
                result = event.result
            break
        elif et == EventType.RUN_ERROR:
            return {
                "error": {
                    "code": event.code or "RUN_ERROR",
                    "message": event.message or "AG-UI run error",
                }
            }
        elif et == EventType.RUN_STARTED:
            # First event — nothing to accumulate, lifecycle marker only.
            continue
        else:
            # Unknown / forwarded event types (Steps, Thinking, Reasoning, Activity,
            # Custom, RawEvent, ToolCall*). Preserve on extras[] so callers that
            # need full fidelity can introspect them.
            extras.append(
                {
                    "type": et,
                    "data": event.model_dump(by_alias=True, exclude_none=True),
                }
            )

    envelope: dict[str, Any] = {
        "messages": messages,
        "state": state,
    }
    if result is not None:
        envelope["result"] = result
    if extras:
        envelope["extras"] = extras
    return envelope


def _apply_json_patch(target: dict[str, Any], patch: Any) -> dict[str, Any]:
    """Apply a minimal RFC 6902 JSON Patch (add/remove/replace) to a dict.

    The full RFC also supports move/copy/test, but those are rare in
    StateDelta; falling back to no-op preserves the previous state. This is
    intentionally lenient — patches that target paths that don't exist are
    tolerated.
    """
    if not isinstance(patch, list):
        return target
    out = dict(target)  # shallow copy is fine for top-level operations
    for op in patch:
        if not isinstance(op, dict):
            continue
        op_type = op.get("op")
        path = op.get("path", "")
        if not path or not path.startswith("/"):
            continue
        # We only support top-level keys — `/foo` not `/foo/bar` for now.
        key = path[1:].split("/")[0].replace("~1", "/").replace("~0", "~")
        if op_type == "add" or op_type == "replace":
            out[key] = op.get("value")
        elif op_type == "remove":
            out.pop(key, None)
    return out
