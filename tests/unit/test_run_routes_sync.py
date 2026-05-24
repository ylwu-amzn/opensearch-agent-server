"""Tests for the sync (non-streaming) run route helper.

Covers _accumulate_run's event dispatch table and _apply_json_patch by
feeding a hand-rolled async iterator of AG-UI events. Avoids spinning up
the full FastAPI app — those tests live in the integration suite.
"""

from typing import Any

import pytest
from ag_ui.core.events import (
    EventType,
    MessagesSnapshotEvent,
    RunErrorEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StateDeltaEvent,
    StateSnapshotEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    ToolCallResultEvent,
)
from ag_ui.core.types import AssistantMessage, UserMessage

from server.run_routes_sync import _accumulate_run, _apply_json_patch


class FakeOrchestrator:
    """Stand-in for AgentOrchestrator that yields a pre-built event sequence."""

    def __init__(self, events: list) -> None:
        self._events = events

    async def run(self, _input_data: Any, *, headers: Any = None):
        for e in self._events:
            yield e


async def _drive(events: list) -> dict:
    """Run _accumulate_run against a pre-built event sequence."""
    orch = FakeOrchestrator(events)
    return await _accumulate_run(
        orchestrator=orch, run_agent_input=None, headers=None
    )


@pytest.mark.asyncio
async def test_text_message_lifecycle_assemblesIntoSingleMessage() -> None:
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        TextMessageStartEvent(message_id="m1", role="assistant"),
        TextMessageContentEvent(message_id="m1", delta="Hello "),
        TextMessageContentEvent(message_id="m1", delta="world"),
        TextMessageEndEvent(message_id="m1"),
        RunFinishedEvent(thread_id="t1", run_id="r1"),
    ]
    env = await _drive(events)
    assert len(env["messages"]) == 1
    assert env["messages"][0] == {
        "id": "m1",
        "role": "assistant",
        "content": "Hello world",
    }
    assert env["state"] == {}


@pytest.mark.asyncio
async def test_messages_snapshot_replacesAccumulatedMessages() -> None:
    """A MESSAGES_SNAPSHOT replaces any in-flight accumulator wholesale."""
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        TextMessageStartEvent(message_id="m1", role="assistant"),
        TextMessageContentEvent(message_id="m1", delta="ignored"),
        # Snapshot before the open message is finalized — accumulator should
        # be replaced.
        MessagesSnapshotEvent(
            messages=[
                UserMessage(id="u1", role="user", content="hi"),
                AssistantMessage(id="a1", role="assistant", content="bye"),
            ]
        ),
        RunFinishedEvent(thread_id="t1", run_id="r1"),
    ]
    env = await _drive(events)
    assert len(env["messages"]) == 2
    assert env["messages"][0]["content"] == "hi"
    assert env["messages"][1]["content"] == "bye"


@pytest.mark.asyncio
async def test_state_snapshot_capturedOnEnvelope() -> None:
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        StateSnapshotEvent(snapshot={"k": "v", "n": 42}),
        RunFinishedEvent(thread_id="t1", run_id="r1"),
    ]
    env = await _drive(events)
    assert env["state"] == {"k": "v", "n": 42}


@pytest.mark.asyncio
async def test_state_delta_appliedAsJsonPatch() -> None:
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        StateSnapshotEvent(snapshot={"x": 1}),
        StateDeltaEvent(
            delta=[
                {"op": "add", "path": "/y", "value": 2},
                {"op": "replace", "path": "/x", "value": 9},
                {"op": "remove", "path": "/z"},  # no-op (z absent)
            ]
        ),
        RunFinishedEvent(thread_id="t1", run_id="r1"),
    ]
    env = await _drive(events)
    assert env["state"] == {"x": 9, "y": 2}


@pytest.mark.asyncio
async def test_run_finished_with_result_preservedOnEnvelope() -> None:
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        RunFinishedEvent(thread_id="t1", run_id="r1", result="final-answer"),
    ]
    env = await _drive(events)
    assert env["result"] == "final-answer"


@pytest.mark.asyncio
async def test_run_error_returnsErrorEnvelope() -> None:
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        RunErrorEvent(code="UPSTREAM_5XX", message="boom"),
    ]
    env = await _drive(events)
    assert env == {"error": {"code": "UPSTREAM_5XX", "message": "boom"}}


@pytest.mark.asyncio
async def test_tool_call_result_appendsToolMessage() -> None:
    events = [
        RunStartedEvent(thread_id="t1", run_id="r1"),
        ToolCallResultEvent(
            message_id="tm1",
            tool_call_id="tc1",
            content='{"ok": true}',
        ),
        RunFinishedEvent(thread_id="t1", run_id="r1"),
    ]
    env = await _drive(events)
    assert env["messages"] == [
        {
            "id": "tm1",
            "role": "tool",
            "toolCallId": "tc1",
            "content": '{"ok": true}',
        }
    ]


def test_apply_json_patch_addReplaceRemove() -> None:
    out = _apply_json_patch(
        {"a": 1, "b": 2},
        [
            {"op": "add", "path": "/c", "value": 3},
            {"op": "replace", "path": "/a", "value": 100},
            {"op": "remove", "path": "/b"},
        ],
    )
    assert out == {"a": 100, "c": 3}


def test_apply_json_patch_invalidPatchIsLenient() -> None:
    # Non-list patch — return target unchanged.
    assert _apply_json_patch({"a": 1}, "not-a-list") == {"a": 1}
    # Op without path — skipped.
    assert _apply_json_patch({"a": 1}, [{"op": "add", "value": 2}]) == {"a": 1}
    # Path not starting with `/` — skipped.
    assert _apply_json_patch({"a": 1}, [{"op": "add", "path": "x", "value": 9}]) == {
        "a": 1
    }
