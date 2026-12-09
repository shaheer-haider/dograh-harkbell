"""``store_call_artifacts: false`` keeps nothing about a call (Harkbell).

Default (key absent, or true) is the engine's behaviour as it was; only an
explicit false changes anything. See ``api/services/call_privacy.py``.
"""

import asyncio
import contextvars
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from loguru import logger

from api.schemas.workflow_configurations import WorkflowConfigurationDefaults
from api.services import call_privacy
from api.services.call_privacy import (
    GATHERED_CONTEXT_KEPT,
    REDACTED,
    redact_for_log,
    redact_unstored_record,
    scrub_gathered_context,
    set_current_run_unstored,
    store_call_artifacts_enabled,
)
from api.services.pipecat.event_handlers import register_event_handlers
from api.services.pipecat.in_memory_buffers import InMemoryLogsBuffer
from api.services.pipecat.termination_funnel_processor import (
    TerminationFunnelProcessor,
)
from pipecat.utils.enums import RealtimeFeedbackType


@pytest.fixture(autouse=True)
def _reset_flag():
    set_current_run_unstored(False)
    yield
    set_current_run_unstored(False)


# --------------------------------------------------------------------------
# The flag
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "configs, expected",
    [
        (None, True),
        ({}, True),
        ({"store_call_artifacts": True}, True),
        ({"store_call_artifacts": None}, True),
        ({"store_call_artifacts": False}, False),
        ({"store_call_artifacts": "false"}, False),
        ({"store_call_artifacts": " False "}, False),
        ({"store_call_artifacts": "true"}, True),
        ({"max_call_duration": 60}, True),
    ],
)
def test_only_an_explicit_false_turns_storage_off(configs, expected):
    assert store_call_artifacts_enabled(configs) is expected


def test_schema_declares_the_flag_and_defaults_to_storing():
    config = WorkflowConfigurationDefaults()
    assert config.store_call_artifacts is True
    assert config.model_dump(exclude_unset=True) == {}
    assert WorkflowConfigurationDefaults(
        store_call_artifacts=False
    ).store_call_artifacts is False
    assert WorkflowConfigurationDefaults(
        store_call_artifacts=None
    ).store_call_artifacts is True


# --------------------------------------------------------------------------
# The logs buffer
# --------------------------------------------------------------------------


def _event(kind: RealtimeFeedbackType, **payload):
    return {"type": kind.value, "payload": payload}


@pytest.mark.asyncio
async def test_a_stored_buffer_keeps_everything():
    buffer = InMemoryLogsBuffer(1)
    await buffer.append(_event(RealtimeFeedbackType.USER_TRANSCRIPTION, text="hi", final=True))
    await buffer.append(_event(RealtimeFeedbackType.BOT_TEXT, text="hello"))
    assert len(buffer.get_events()) == 2
    assert "hello" in buffer.generate_transcript_text()


@pytest.mark.asyncio
async def test_an_unstored_buffer_never_holds_words_or_tool_arguments():
    buffer = InMemoryLogsBuffer(1, store_content=False)
    await buffer.append(
        _event(RealtimeFeedbackType.USER_TRANSCRIPTION, text="my number is 5551234", final=True)
    )
    await buffer.append(_event(RealtimeFeedbackType.BOT_TEXT, text="Thanks, Dana"))
    await buffer.append(
        _event(
            RealtimeFeedbackType.FUNCTION_CALL_START,
            function_name="take_message",
            tool_call_id="t1",
            arguments={"name": "Dana"},
        )
    )
    await buffer.append(
        _event(
            RealtimeFeedbackType.FUNCTION_CALL_END,
            function_name="take_message",
            tool_call_id="t1",
            result={"ok": True, "phone": "5551234"},
        )
    )
    await buffer.append(
        _event(RealtimeFeedbackType.NODE_TRANSITION, node_id="n", node_name="Start")
    )
    await buffer.append(_event(RealtimeFeedbackType.LATENCY_MEASURED, latency_seconds=1.2))

    kept = buffer.get_events()
    assert {e["type"] for e in kept} == {
        RealtimeFeedbackType.NODE_TRANSITION.value,
        RealtimeFeedbackType.LATENCY_MEASURED.value,
    }
    dumped = str(kept)
    for word in ("5551234", "Dana", "take_message"):
        assert word not in dumped
    assert buffer.generate_transcript_text() == ""
    # The call's user_speech tag is read from here and must survive.
    assert buffer.contains_user_speech() is True


@pytest.mark.asyncio
async def test_an_unstored_buffer_does_not_invent_user_speech():
    buffer = InMemoryLogsBuffer(1, store_content=False)
    await buffer.append(_event(RealtimeFeedbackType.USER_TRANSCRIPTION, text="", final=True))
    await buffer.append(_event(RealtimeFeedbackType.USER_TRANSCRIPTION, text="hel", final=False))
    assert buffer.contains_user_speech() is False


# --------------------------------------------------------------------------
# The gathered context
# --------------------------------------------------------------------------


def test_scrub_keeps_how_the_call_went_and_nothing_said_in_it():
    gathered = {
        "call_status": "user_hangup",
        "call_disposition": "completed",
        "mapped_call_disposition": "completed",
        "call_tags": ["user_speech"],
        "nodes_visited": ["Start"],
        "llm_fallback_metrics": {"started": 0, "won": 0},
        "caller_said": "my name is Dana | 5551234",
        "caller_opened": "my name is Dana",
        "agent_said": "Thanks, Dana",
        "tool_results": [{"arguments": {"name": "Dana"}, "result": {}}],
        "extracted_variables": {"name": "Dana"},
        "name": "Dana",
        "answer_supervisor": [{"transcript": "leave a message"}],
        "agent_transfers": [{"to": "+15551234"}],
        "agent_visits": [{"error": "x"}],
    }
    scrubbed = scrub_gathered_context(gathered)
    assert set(scrubbed) == {
        "call_status",
        "call_disposition",
        "mapped_call_disposition",
        "call_tags",
        "nodes_visited",
        "llm_fallback_metrics",
    }
    assert set(scrubbed) <= GATHERED_CONTEXT_KEPT
    assert "Dana" not in str(scrubbed)


# --------------------------------------------------------------------------
# End of call
# --------------------------------------------------------------------------


class _EventSource:
    def __init__(self):
        self.handlers = {}

    def event_handler(self, name):
        def decorator(handler):
            self.handlers[name] = handler
            return handler

        return decorator


async def _drive_call(monkeypatch, *, store: bool | None):
    """Run a call's connect and finish handlers with audio and words in memory."""
    uploads: list[dict] = []

    async def fake_upload(workflow_run_id, **kwargs):
        uploads.append(kwargs)

    handlers = "api.services.pipecat.event_handlers"
    monkeypatch.setattr(f"{handlers}.upload_workflow_run_artifacts", fake_upload)
    monkeypatch.setattr(f"{handlers}.ENABLE_CALL_RECORDING_UPLOAD", True)
    monkeypatch.setattr(
        f"{handlers}.db_client.get_workflow_run_by_id", AsyncMock(return_value=None)
    )
    update = AsyncMock()
    monkeypatch.setattr(f"{handlers}.db_client.update_workflow_run", update)
    monkeypatch.setattr(f"{handlers}._capture_call_event", AsyncMock())
    enqueue = AsyncMock()
    monkeypatch.setattr(f"{handlers}.enqueue_job", enqueue)

    task = _EventSource()
    task.wait_for_observers = AsyncMock()
    task.turn_trace_observer = None
    transport = _EventSource()
    gathered = {
        "call_status": "user_hangup",
        "caller_said": "my name is Dana",
        "agent_said": "Thanks, Dana",
        "tool_results": [{"arguments": {"name": "Dana"}}],
        "extracted_variables": {"name": "Dana"},
    }
    engine = SimpleNamespace(
        end_call_with_reason=AsyncMock(),
        record_call_tags=lambda tags: None,
        record_context=lambda ctx: None,
        get_gathered_context=AsyncMock(return_value=gathered),
        cleanup=AsyncMock(),
        finish_tool_calls=AsyncMock(),
        is_call_disposed=lambda: True,
    )
    logs = InMemoryLogsBuffer(88, store_content=store is not False)
    await logs.append(
        _event(RealtimeFeedbackType.USER_TRANSCRIPTION, text="my name is Dana", final=True)
    )
    await logs.append(_event(RealtimeFeedbackType.BOT_TEXT, text="Thanks, Dana"))
    await logs.append(
        _event(RealtimeFeedbackType.NODE_TRANSITION, node_id="n", node_name="Start")
    )
    audio_buffer = SimpleNamespace(start_recording=AsyncMock(), stop_recording=AsyncMock())

    kwargs = {} if store is None else {"store_call_artifacts": store}
    buffers = register_event_handlers(
        task=task,
        transport=transport,
        workflow_run_id=88,
        engine=engine,
        audio_buffer=audio_buffer,
        in_memory_logs_buffer=logs,
        transcript_log_coordinator=SimpleNamespace(flush=AsyncMock()),
        pipeline_metrics_aggregator=SimpleNamespace(
            get_all_usage_metrics_serialized=lambda: {"call_duration_seconds": 12}
        ),
        termination_funnel=TerminationFunnelProcessor(),
        audio_config=SimpleNamespace(pipeline_sample_rate=16000),
        **kwargs,
    )
    pcm = b"\x00\x01" * 160
    await buffers.mixed.append(pcm)
    await buffers.user.append(pcm)
    await buffers.bot.append(pcm)

    await transport.handlers["on_client_connected"](transport, None)
    await task.handlers["on_pipeline_finished"](task, None)
    return SimpleNamespace(
        uploads=uploads, update=update, enqueue=enqueue, audio_buffer=audio_buffer
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [None, True])
async def test_default_keeps_uploading_audio_and_transcript(monkeypatch, store):
    run = await _drive_call(monkeypatch, store=store)

    run.audio_buffer.start_recording.assert_awaited_once()
    [upload] = run.uploads
    assert upload["mixed_audio_wav"] and upload["user_audio_wav"] and upload["bot_audio_wav"]
    assert "Thanks, Dana" in upload["transcript_text"]

    saved = [c.kwargs for c in run.update.await_args_list]
    [with_context] = [k for k in saved if "gathered_context" in k]
    assert with_context["gathered_context"]["caller_said"] == "my name is Dana"
    [with_logs] = [k for k in saved if "logs" in k]
    types = {e["type"] for e in with_logs["logs"]["realtime_feedback_events"]}
    assert RealtimeFeedbackType.BOT_TEXT.value in types
    run.enqueue.assert_awaited_once()


@pytest.mark.asyncio
async def test_false_stores_no_audio_no_transcript_and_no_words(monkeypatch):
    run = await _drive_call(monkeypatch, store=False)

    # No recording was ever started, so no frame of audio was buffered.
    run.audio_buffer.start_recording.assert_not_awaited()
    assert run.uploads == []

    saved = [c.kwargs for c in run.update.await_args_list]
    dumped = str(saved)
    assert "Dana" not in dumped
    for key in ("recording_url", "transcript_url"):
        assert all(key not in k for k in saved)

    # What the run keeps: usage, status, the words-free events.
    assert any(k.get("usage_info") == {"call_duration_seconds": 12} for k in saved)
    [with_context] = [k for k in saved if "gathered_context" in k]
    assert with_context["gathered_context"] == {"call_status": "user_hangup"}
    assert with_context["is_completed"] is True
    [with_logs] = [k for k in saved if "logs" in k]
    assert [e["type"] for e in with_logs["logs"]["realtime_feedback_events"]] == [
        RealtimeFeedbackType.NODE_TRANSITION.value
    ]

    # The completion job still runs: billing hangs off it.
    run.enqueue.assert_awaited_once()


# --------------------------------------------------------------------------
# Post-call jobs
# --------------------------------------------------------------------------


def _run_for_integrations(configs):
    return SimpleNamespace(
        id=5,
        workflow=SimpleNamespace(name="w"),
        campaign_id=7,
        definition=SimpleNamespace(
            id=1,
            workflow_configurations=configs,
            workflow_json={
                "nodes": [
                    {"id": "qa", "type": "qa"},
                    {"id": "hook", "type": "webhook"},
                ]
            },
        ),
    )


@pytest.mark.asyncio
async def test_post_call_qa_and_webhooks_skip_an_unstored_run(monkeypatch):
    from api.tasks import run_integrations

    ensure_token = AsyncMock()
    qa = AsyncMock()
    monkeypatch.setattr(
        run_integrations.db_client,
        "get_workflow_run_with_context",
        AsyncMock(return_value=(_run_for_integrations({"store_call_artifacts": False}), 3)),
    )
    monkeypatch.setattr(
        run_integrations.db_client, "get_configuration_value", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(run_integrations.db_client, "ensure_public_access_token", ensure_token)
    monkeypatch.setattr(run_integrations, "_run_qa_nodes", qa)

    await run_integrations.run_integrations_post_workflow_run(None, 5)

    ensure_token.assert_not_awaited()
    qa.assert_not_awaited()


@pytest.mark.asyncio
async def test_post_call_qa_still_runs_for_a_stored_run(monkeypatch):
    from api.tasks import run_integrations

    ensure_token = AsyncMock(return_value="tok")
    qa = AsyncMock(return_value={})
    monkeypatch.setattr(
        run_integrations.db_client,
        "get_workflow_run_with_context",
        AsyncMock(return_value=(_run_for_integrations({}), 3)),
    )
    monkeypatch.setattr(
        run_integrations.db_client, "get_configuration_value", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(run_integrations.db_client, "ensure_public_access_token", ensure_token)
    monkeypatch.setattr(run_integrations, "_run_qa_nodes", qa)
    monkeypatch.setattr(
        run_integrations, "run_completion_handlers", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(run_integrations, "_enqueue_webhook_delivery", AsyncMock())
    monkeypatch.setattr(run_integrations, "_build_render_context", lambda *a, **k: {})

    await run_integrations.run_integrations_post_workflow_run(None, 5)

    ensure_token.assert_awaited()
    qa.assert_awaited_once()


# --------------------------------------------------------------------------
# Logs
# --------------------------------------------------------------------------


def test_redact_for_log_follows_the_calls_flag_and_nothing_else():
    assert redact_for_log({"q": "x"}) == {"q": "x"}
    set_current_run_unstored(True)
    assert redact_for_log({"q": "x"}) == REDACTED


@pytest.mark.asyncio
async def test_the_flag_reaches_spawned_tasks_and_not_other_calls():
    async def line_in_a_task():
        return redact_for_log("what the caller said")

    async def call(unstored: bool):
        set_current_run_unstored(unstored)
        # a task created by the call copies the call's context, as every
        # pipeline task does
        return await asyncio.create_task(line_in_a_task())

    # Two calls at once on one event loop, each in its own task.
    stored, unstored = await asyncio.gather(
        asyncio.create_task(call(False)), asyncio.create_task(call(True))
    )
    assert stored == "what the caller said"
    assert unstored == REDACTED
    # The test's own context was never touched.
    assert redact_for_log("x") == "x"


def test_a_real_log_line_is_redacted_through_the_application_logger():
    lines: list[str] = []
    sink_id = logger.add(lines.append, level="INFO", format="{message}")
    try:
        ctx = contextvars.copy_context()

        def emit():
            set_current_run_unstored(True)
            logger.info(f"Arguments: {redact_for_log({'name': 'Dana'})}")

        ctx.run(emit)
        logger.info(f"Arguments: {redact_for_log({'name': 'Dana'})}")
    finally:
        logger.remove(sink_id)
    assert "Dana" not in lines[0] and REDACTED in lines[0]
    assert "Dana" in lines[1]


def _record(path: str, function: str, level_no: int = 30):
    return {
        "file": SimpleNamespace(path=path),
        "function": function,
        "level": SimpleNamespace(no=level_no),
        "message": "Dropping word 'Dana' not recognised by any slot.",
    }


@pytest.mark.parametrize(
    "path, function",
    [
        ("/opt/venv/src/pipecat/utils/context/aggregated_frame_sequencer.py", "process_word"),
        ("/app/pipecat/src/pipecat/utils/context/aggregated_frame_sequencer.py", "force_complete"),
        ("/app/pipecat/src/pipecat/services/openai/base_llm.py", "_process_context"),
        ("/app/pipecat/src/pipecat/services/assemblyai/stt.py", "_receive_messages"),
        ("/app/pipecat/src/pipecat/utils/text/xml_function_tag_filter.py", "filter"),
    ],
)
def test_text_lines_from_the_engines_submodule_are_blanked_for_an_unstored_call(
    path, function
):
    set_current_run_unstored(True)
    record = _record(path, function)
    redact_unstored_record(record)
    assert record["message"] == REDACTED


def test_the_log_patcher_leaves_a_stored_call_and_other_lines_alone():
    path = "/app/pipecat/src/pipecat/utils/context/aggregated_frame_sequencer.py"
    stored = _record(path, "process_word")
    redact_unstored_record(stored)
    assert stored["message"] != REDACTED

    set_current_run_unstored(True)
    other = _record(path, "some_other_function")
    redact_unstored_record(other)
    assert other["message"] != REDACTED
    debug = _record(path, "process_word", level_no=10)
    redact_unstored_record(debug)
    assert debug["message"] != REDACTED
    assert call_privacy.PIPECAT_TEXT_LOG_SITES
