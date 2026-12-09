"""Calls that leave nothing behind (Harkbell).

A workflow whose ``workflow_configurations`` carries ``store_call_artifacts:
false`` runs with nothing about the call stored: no audio, no transcript, no
tool arguments, no extracted answers. What the run keeps is what it costs and
how it ended -- ``usage_info``, duration, timestamps, status, disposition.

The default is the engine's behaviour as it was: ``true``, and an absent key
is ``true``. Only an explicit ``false`` changes anything, so a workflow that
never heard of the flag, and every other tenant on the engine, is untouched.

Three places honour it, and this module is the one definition they share:

* the end-of-call writes (``event_handlers``): no recording, no transcript
  upload, no realtime feedback events, a gathered context cut down to
  ``GATHERED_CONTEXT_KEPT``;
* the post-call jobs (``run_integrations``): no QA, no integration, no
  webhook -- each would read the transcript back or send the run's context on;
* the log lines that print what was said, which ask :func:`redact_for_log`.
"""

from __future__ import annotations

import contextvars
from typing import Any, Mapping

STORE_CALL_ARTIFACTS_KEY = "store_call_artifacts"

REDACTED = "[redacted: call is not stored]"

# Keys of the gathered context that say how the call went rather than what was
# said in it. An allow-list on purpose: the context is also where tools write
# their results, where extraction writes whatever an author asked it for, and
# where Harkbell's own ``caller_said`` / ``agent_said`` ride so that a tool can
# hold a number to the caller's words. A key nobody thought of is dropped.
GATHERED_CONTEXT_KEPT = frozenset(
    {
        "call_disposition",
        "mapped_call_disposition",
        "call_status",
        "call_tags",
        "nodes_visited",
        "llm_fallback_metrics",
        "trace_url",
        "pre_call_fetch_outcome",
        "external_pbx_transferred",
        "sip_call_id",
        "call_id",
    }
)

_unstored_run: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "call_not_stored", default=False
)


def store_call_artifacts_enabled(run_configs: Mapping[str, Any] | None) -> bool:
    """False only when the workflow explicitly turned storage off."""
    if not isinstance(run_configs, Mapping):
        return True
    value = run_configs.get(STORE_CALL_ARTIFACTS_KEY)
    if isinstance(value, str):
        return value.strip().lower() != "false"
    return value is not False


def set_current_run_unstored(unstored: bool) -> None:
    """Make this call's log lines redact what was said (or stop doing so).

    Set once, before the pipeline builds its tasks: asyncio tasks copy the
    context they are created in, which is also how the run id reaches every
    line of a call. Two calls on one process never see each other's value, and
    a stored call sets it to False explicitly so a context that outlives one
    call cannot carry the flag into the next.
    """
    _unstored_run.set(unstored)


def current_run_unstored() -> bool:
    return _unstored_run.get()


def redact_for_log(value: Any) -> Any:
    """``value`` for a log line, unless this call is not stored."""
    return REDACTED if _unstored_run.get() else value


def scrub_gathered_context(gathered_context: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a gathered context a not-stored call may persist."""
    return {
        key: value
        for key, value in gathered_context.items()
        if key in GATHERED_CONTEXT_KEPT
    }


# INFO-and-above log lines the engine's own submodule writes with words in them,
# keyed by (path suffix, function). The submodule is not edited in this tree,
# so for a call that is not stored the log patcher replaces these instead.
# Whole functions rather than line numbers: a line number moves with every
# neighbouring edit, a function name does not.
PIPECAT_TEXT_LOG_SITES = frozenset(
    {
        # "Dropping word 'x' not recognised by any slot": the agent's own words.
        ("utils/context/aggregated_frame_sequencer.py", "process_word"),
        ("utils/context/aggregated_frame_sequencer.py", "force_complete"),
        ("utils/context/aggregated_frame_sequencer.py", "_discard_buffered_words"),
        # A tool call whose arguments would not parse, printed as received.
        ("services/openai/base_llm.py", "_process_context"),
        # The speech-to-text service's message that was not JSON, printed whole.
        ("services/assemblyai/stt.py", "_receive_messages"),
        # The reply before and after tool markup was cut out of it.
        ("utils/text/xml_function_tag_filter.py", "filter"),
    }
)


def redact_unstored_record(record: Mapping[str, Any]) -> None:
    """Loguru patcher step: blank the text-carrying lines of a call not stored."""
    if not _unstored_run.get() or record["level"].no < 20:
        return
    path = record["file"].path.replace("\\", "/")
    function = record["function"]
    if any(
        path.endswith(suffix) and function == name
        for suffix, name in PIPECAT_TEXT_LOG_SITES
    ):
        record["message"] = REDACTED
