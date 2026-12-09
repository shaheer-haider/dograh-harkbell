"""MiniMax with a tool call written as words kept out of the reply.

Now and then MiniMax M3 returns a tool call in ``delta.content`` in its own
grammar (``<function_calls><invoke name="…">``, a bare ``<tool_call>``, or a
bare JSON object ``{"name": "say_goodbye", "arguments": {}}``) instead
of as a structured call. ``tool_markup.py`` keeps that text out of speech, but
the text still became the agent's turn in the conversation, and the model
copies its own previous turns. On a staging text chat (Harkbell round t656b)
one such reply, to "I wanna buy a gift card", was followed by the same markup
on every turn after: "Hello? Can you hear me?" got it, and so did the caller's
goodbye. A caller would have heard nothing for the rest of the call.

This service drops a response's content from the moment it becomes such
markup: all of it when the response opens with one, the rest of it when one
appears after some prose. Nothing dropped is pushed as text, so it never
reaches the assistant's turn in the context, and the next turn has nothing to
copy. Structured tool calls (``delta.tool_calls``) are untouched.

Two things more since production's twin of Mirror Labs answered "Tomorrow at
seven thirty." with ```` ```json\\n{"name": "route_call", …}\\n``` ```` (run
3881, Harkbell T-663):

- An opener split across stream chunks is still an opener. The fence came in
  one chunk and ``{`` in another, so each chunk alone looked like prose, the
  whole call went into the context, and only the speech filter caught the
  JSON — leaving the fences as the reply. A chunk's tail that could still
  become an opener is now held back until the next chunk settles it.
- A call written as JSON is a call the model meant to make. Dropping it kept
  the reply clean but routed nothing: an urgent order never reached the team.
  When the whole response was one complete ``{"name": …, "arguments": {…}}``
  for a tool this response was offered, it is handed to Pipecat as the
  structured call it should have been, and runs. Only then: after prose, or
  beside a second written call, it may be the model thinking aloud — staging
  run 3831 reasoned in words and then called ``route_call`` with a name and an
  order number lifted from the tool's own examples (T-662) — and a made-up
  order reaching the team is worse than a turn the caller repeats. The XML
  grammars are only dropped: their values are all strings, and a guessed type
  is the same trade.

And one thing about the stream itself (Harkbell T-667). Now and then the
response stream through the Fireworks shim stops: the headers arrive, then no
token for a minute. Nothing gave up on it — the OpenAI client's read timeout
is ten minutes — so the turn hung until Harkbell's text-chat client timed out
at 60 s, or on a call until the response watchdog ended the call (staging run
3941). Cloudflare counted the shim's side of it as "clientDisconnected" after
~60 s, in heavy hours on 2026-11-05 and through 2026-11-09, before and after
the engine moved to ECS. A normal turn's output starts within 3.7 s (736 requests,
p99 3.0 s), so a response that has said nothing for ``FIRST_OUTPUT_SECS`` is
abandoned and asked again, twice, before a last attempt that waits as before;
and a stream that goes quiet for ``IDLE_SECS`` after it has started ends that
response with what it said rather than hanging the call.

And one thing about what it says (Harkbell T-662). Now and then MiniMax writes
its own reasoning as the reply -- "callback_asked is false, so I won't ask
about a number. … Wait — the caller is Priya, not Dev. Let me re-read." --
which a caller would hear. ``spoken_reasoning.py`` drops it a sentence at a
time before it reaches the speech service, and ``greeting_repeats.py`` keeps
a later reply from saying the call's greeting again.

And one thing about a step (Harkbell T-709). Now and then DeepSeek writes the
step it means to take as its whole reply, in a voice tag's square brackets —
"[booking]" — instead of calling it: twice on staging nail and lash calls, where
the caller heard nothing and the call stayed on the greeting until they asked
"Hello? Are you there?". A response that opens with a bracketed name is held
until it is more than that; when the whole response was one bracketed name of a
step transition this response was offered, it is handed to Pipecat as that
call, with no words. Only a transition: its arguments are always empty, and a
name in brackets that is anything else — a voice tag, a tool with parameters,
a hang-up — is said or dropped as before.

The guard above sees only the streaming request. The engine also calls the
model without streaming (`run_inference`: variable extraction, dispositions,
answer classification), and staging run 4102 hung on `.8` with the stream
guard silent while Cloudflare showed one shim request held open 60 s — so the
client this service builds carries ``REQUEST_TIMEOUT`` too: 20 s with nothing
read ends any request from it, streaming or not, and the OpenAI client's own
retries (two) ask again.
"""

import asyncio
import json
import re
from collections.abc import AsyncIterator
from enum import StrEnum
from uuid import uuid4

import httpx
from loguru import logger
from openai import APITimeoutError
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)

from api.services.call_privacy import redact_for_log
from api.services.pipecat.greeting_repeats import (
    GreetingRepeatGuard,
    caller_has_spoken,
    greeting_from_context,
)
from api.services.pipecat.reasks import (
    COULD_NOT_UNDERSTAND,
    THRESHOLD as REASK_THRESHOLD,
    ReAskGuard,
    hands_off_itself,
    reask_count,
)
from api.services.pipecat.read_backs import ReadBackGuard
from api.services.pipecat.spoken_reasoning import SpokenReasoningFilter
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.minimax.llm import MiniMaxLLMService
from pipecat.utils.run_context import run_id_var

# T-667: how long a response may say nothing before it is asked again, how
# many times, and how long a started stream may go quiet. Module constants so a
# test can shorten them.
FIRST_OUTPUT_SECS = 8.0
STALL_RETRIES = 2
IDLE_SECS = 8.0
# The longest one reply may stream. A normal reply streams for a few seconds;
# run 4817 (``-harkbell.21``) streamed for over a minute and said nothing,
# because every chunk reset the quiet clock while the filters held all of it
# (spoken_reasoning.MAX_HELD_CHARS). Past this, the reply ends with what it said.
RESPONSE_MAX_SECS = 30.0
# The most dropped markup kept to look for a written call in.
MAX_DROPPED_CHARS = 8000
# Any request from this service's client: 20 s with nothing read, 5 s to connect.
REQUEST_TIMEOUT = httpx.Timeout(20.0, connect=5.0)

_FENCE = "```"
_OPENERS = (
    "<function_calls",
    "<tool_call",
    "<minimax:tool_call",
    "<invoke",
    '{"name"',
    '{ "name"',
    '{"arguments"',
    '{ "arguments"',
    '{"parameters"',
    '{ "parameters"',
)
_OPENER_ANYWHERE = re.compile(
    r'<(?:function_calls|tool_call|minimax:tool_call|invoke)\b'
    r'|\{\s*"(?:name|arguments|parameters)"\s*:'
    r"|```"
)
# The end of a chunk that may be the start of an opener the next chunk
# completes: "<func", "{", '{ "na', "`", "``". Held back, never dropped.
_PARTIAL_OPENER_AT_END = re.compile(r'(?:<[\w:]*|\{\s*(?:"[a-z_]*"?\s*)?|`{1,2})$')
_FENCE_TAG = re.compile(r"```([\w-]*)")
# Harkbell T-709: a step's name in a voice tag's brackets, as a whole response,
# and the start of one a later chunk may finish.
_BRACKETED_NAME_ALONE = re.compile(r"\s*\[\s*([a-z][a-z0-9_]*)\s*\]\s*")
_BRACKETED_NAME_SO_FAR = re.compile(r"\[\s*[a-z0-9_]*\s*\]?\s*")
_WRITTEN_JSON_CALL = re.compile(r'\{\s*"(?:name|arguments|parameters)"\s*:')


class _MarkupState(StrEnum):
    DETECTING = "detecting"
    PASS = "pass"
    DROP = "drop"


def written_json_calls(text: str) -> list[tuple[str, dict]]:
    """Every complete ``{"name": …, "arguments": {…}}`` object in ``text``, in order.

    Fences, prose and anything that does not parse are skipped. ``arguments``
    may be an object or a JSON string holding one, and ``parameters`` is
    accepted for it, because MiniMax has written both.
    """
    calls: list[tuple[str, dict]] = []
    decoder = json.JSONDecoder()
    position = 0
    while True:
        found = _WRITTEN_JSON_CALL.search(text, position)
        if found is None:
            return calls
        try:
            value, end = decoder.raw_decode(text, found.start())
        except json.JSONDecodeError:
            position = found.start() + 1
            continue
        position = end
        if not isinstance(value, dict):
            continue
        name = value.get("name")
        arguments = value.get("arguments", value.get("parameters", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                continue
        if isinstance(name, str) and name and isinstance(arguments, dict):
            if (name, arguments) not in calls:
                calls.append((name, arguments))


def _offered_tool_names(context: LLMContext | None) -> set[str] | None:
    """The tools this response was offered, or None when that cannot be read."""
    if context is None:
        return None
    tools = getattr(context, "tools", None)
    standard = getattr(tools, "standard_tools", None)
    if standard is None:
        return None
    return {tool.name for tool in standard if getattr(tool, "name", None)}


def _has_output(chunk: ChatCompletionChunk) -> bool:
    """Whether a chunk carries something the reply is made of, not just a role or usage."""
    if not chunk.choices:
        return False
    delta = chunk.choices[0].delta
    return bool(delta and (delta.content or delta.tool_calls))


async def _close_stream(stream) -> None:
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if close is not None:
        try:
            await close()
        except Exception as error:  # a stream that died is closed enough
            logger.debug(f"closing an abandoned MiniMax stream: {error}")


def _content_chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="harkbell-held-text",
        choices=[Choice(index=0, delta=ChoiceDelta(content=text), finish_reason=None)],
        created=0,
        model="",
        object="chat.completion.chunk",
    )


def _tool_call_chunk(index: int, name: str, arguments: dict) -> ChatCompletionChunk:
    call = ChoiceDeltaToolCall(
        index=index,
        id=f"call_{uuid4().hex[:24]}",
        type="function",
        function=ChoiceDeltaToolCallFunction(name=name, arguments=json.dumps(arguments)),
    )
    return ChatCompletionChunk(
        id="harkbell-written-call",
        choices=[Choice(index=0, delta=ChoiceDelta(tool_calls=[call]), finish_reason=None)],
        created=0,
        model="",
        object="chat.completion.chunk",
    )


def answers_a_silent_reply(messages) -> bool:
    """Whether this reply answers a tool whose answer asks for no words beside the next call.

    Harkbell. Copy run 7251 (2026-11-23): route_call put an urgent order
    through and its answer said "Call transfer_call now and say nothing
    yourself"; the model said "Thanks. So the buyer can't get in, and the
    event's tonight at eight -- let me get that to the right place." first,
    and the caller waited seven seconds for the transfer while it was spoken.
    The transfer tool says its own sentence. An answer carrying
    ``silent_reply: true`` makes that the engine's rule rather than the
    model's: the reply's words are held, and dropped if it calls a tool.
    """
    for message in reversed(list(messages or [])):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "tool":
            content = message.get("content")
            try:
                value = json.loads(content) if isinstance(content, str) else content
            except (TypeError, ValueError):
                return False
            for candidate in (value, value.get("data") if isinstance(value, dict) else None):
                if isinstance(candidate, dict) and candidate.get("silent_reply") is True:
                    return True
            return False
        if role in ("user", "assistant") and (message.get("content") or "").__str__().strip():
            return False
    return False


class HarkbellMiniMaxLLMService(MiniMaxLLMService):
    """``MiniMaxLLMService`` that never lets a written tool call become the reply."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._reset_markup_state()
        # The call's greeting as it was sent to be spoken (greeting_repeats.py).
        self._greeting: str | None = None

    def create_client(self, *args, **kwargs):
        # Pipecat's client keeps the OpenAI default of ten minutes; a request
        # the provider stops answering then holds the turn until something
        # else gives up (T-667).
        return super().create_client(*args, **kwargs).with_options(timeout=REQUEST_TIMEOUT)

    def _reset_markup_state(self):
        self._markup_state = _MarkupState.DETECTING
        self._markup_buffer = ""
        self._pass_tail = ""
        self._dropped_text = ""
        self._saw_structured_call = False
        self._said_something = False

    def _start_dropping(self, dropped: str = ""):
        self._markup_state = _MarkupState.DROP
        self._markup_buffer = ""
        self._pass_tail = ""
        self._dropped_text = dropped
        logger.warning("MiniMax wrote a tool call as text; dropping it from the reply")

    def _pass_through(self, text: str) -> str | None:
        """Text known not to open with markup: cut it at any opener inside it.

        A tail that could still become an opener waits for the next chunk.
        """
        text = self._pass_tail + text
        self._pass_tail = ""
        found = _OPENER_ANYWHERE.search(text)
        if found is not None:
            self._start_dropping(text[found.start() :])
            return text[: found.start()] or None
        partial = _PARTIAL_OPENER_AT_END.search(text)
        if partial is not None and partial.start() < len(text):
            self._pass_tail = text[partial.start() :]
            text = text[: partial.start()]
        return text or None

    async def _filter_tool_markup(self, text: str) -> str | None:
        """One chunk of visible content, with any written tool call taken out."""
        if self._markup_state == _MarkupState.DROP:
            # Enough for any call written as text; a runaway reply in markup
            # is read with JSON decoding at its end (MAX_HELD_CHARS in
            # spoken_reasoning.py for why a reply's size has to be bounded).
            if len(self._dropped_text) < MAX_DROPPED_CHARS:
                self._dropped_text += text
            return None
        if self._markup_state == _MarkupState.PASS:
            return self._pass_through(text)

        self._markup_buffer += text
        head = self._markup_buffer.lstrip()
        if not head:
            return None
        if head.startswith(_FENCE):
            # A response that opens with a code fence: lose the fence and its
            # language tag, then judge what is inside it as the response.
            tag = _FENCE_TAG.match(head)
            after = head[tag.end() :]
            if not after:
                return None  # "```" or "```js": the tag may not be over yet
            self._markup_buffer = after if after[0].isspace() else head[len(_FENCE) :]
            return await self._filter_tool_markup("")
        if any(head.startswith(opener) for opener in _OPENERS) or _OPENER_ANYWHERE.match(head):
            self._start_dropping(head)
            return None
        if any(opener.startswith(head) for opener in _OPENERS) or _PARTIAL_OPENER_AT_END.fullmatch(head):
            # "<", "<func", "<tool_c", "{", '{\n  "na', "`" — could still become an opener.
            return None
        if _BRACKETED_NAME_SO_FAR.fullmatch(head):
            # "[", "[book", "[booking]" — a voice tag the next chunk's words
            # follow, or a step written as the whole reply (T-709).
            return None
        self._markup_state = _MarkupState.PASS
        buffered, self._markup_buffer = self._markup_buffer, ""
        return self._pass_through(buffered)

    def _held_text(self) -> str:
        """What was held back when the response ended, and is ordinary text after all."""
        if self._markup_state == _MarkupState.DETECTING:
            held = self._markup_buffer
        elif self._markup_state == _MarkupState.PASS:
            held = self._pass_tail
        else:
            held = ""
        self._markup_buffer = ""
        self._pass_tail = ""
        # A lone "<" is a word; a backtick, or a fence that never closed over
        # anything, never is.
        stripped = held.strip()
        return "" if not stripped or stripped.startswith("`") else held

    def _written_step(self, held: str, context: LLMContext | None) -> str | None:
        """The step transition a whole response wrote as "[name]", or None (T-709)."""
        found = _BRACKETED_NAME_ALONE.fullmatch(held)
        if found is None:
            return None
        name = found.group(1)
        offered = _offered_tool_names(context)
        if offered is not None and name not in offered:
            return None
        if not self.has_function(name) or not self._function_is_node_transition(name):
            return None
        return name

    def _written_calls_to_run(self, context: LLMContext | None) -> list[tuple[str, dict]]:
        if self._markup_state != _MarkupState.DROP or self._saw_structured_call:
            return []
        calls = written_json_calls(self._dropped_text)
        if len(calls) != 1 or self._said_something:
            if calls:
                logger.warning(
                    f"MiniMax wrote {[name for name, _ in calls]} as text beside other words; not running"
                )
            return []
        name, arguments = calls[0]
        offered = _offered_tool_names(context)
        if (offered is not None and name not in offered) or not self.has_function(name):
            logger.warning(f"MiniMax wrote a call to {name!r} as text; it is not a tool here")
            return []
        logger.warning(f"MiniMax wrote a call to {name!r} as text; running it as a call")
        return [(name, arguments)]

    async def get_chat_completions(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        # The call's greeting: once a caller has spoken, a reply may not say
        # it again (greeting_repeats.py). Remembered as it was sent to be
        # spoken; a service built for one text-chat turn reads it back from
        # the context instead.
        repeats = None
        readbacks = None
        opening = False
        if caller_has_spoken(context):
            greeting = self._greeting or greeting_from_context(context)
            repeats = GreetingRepeatGuard(greeting) if greeting else None
            # A number read back is the one the caller was heard saying
            # (read_backs.py).
            readbacks = ReadBackGuard.from_context(context)
        else:
            opening = self._greeting is None
        # Three re-asks in a row hand the call on (reasks.py): on a step that
        # offers could_not_understand, the run so far is read off the
        # conversation, and this reply is held if it would be the third.
        reasks = None
        offered = _offered_tool_names(context)
        if (
            offered is not None
            and COULD_NOT_UNDERSTAND in offered
            and self.has_function(COULD_NOT_UNDERSTAND)
        ):
            reasks = ReAskGuard(reask_count(getattr(context, "messages", None)))
        return self._drop_spoken_reasoning(
            self._drop_tool_markup(self._unstalled(context), context),
            repeats=repeats,
            opening=opening,
            reasks=reasks,
            readbacks=readbacks,
            silent=answers_a_silent_reply(getattr(context, "messages", None)),
        )

    async def _drop_spoken_reasoning(
        self,
        stream: AsyncIterator[ChatCompletionChunk],
        *,
        repeats: GreetingRepeatGuard | None = None,
        opening: bool = False,
        reasks: ReAskGuard | None = None,
        readbacks: ReadBackGuard | None = None,
        silent: bool = False,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """The reply without the model's own reasoning in it (``spoken_reasoning.py``).

        Judged a sentence at a time before anything reaches the speech
        service, so what is dropped is never said and never becomes the
        agent's turn in the context. Structured tool calls pass untouched: a
        reply that was all reasoning says nothing, and its calls still run.
        """
        reasoning = SpokenReasoningFilter(repeats=repeats, reasks=reasks, readbacks=readbacks)
        # A reply to an answer that asked for no words of the model's own
        # (``answers_a_silent_reply``) is held until it is known whether it
        # calls a tool: one that does says nothing, one that does not is said.
        held_silent = ""
        tool_names: set[str] = set()
        next_index = 0
        try:
            async for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta
                    for call in delta.tool_calls or []:
                        next_index = max(next_index, (getattr(call, "index", 0) or 0) + 1)
                        name = getattr(getattr(call, "function", None), "name", None)
                        if isinstance(name, str) and name:
                            tool_names.add(name)
                    if delta.content:
                        delta.content = reasoning.feed(delta.content) or None
                        if silent and delta.content:
                            held_silent += delta.content
                            delta.content = None
                yield chunk
            rest = reasoning.finish()
            if silent:
                rest = held_silent + rest
                if tool_names and rest.strip():
                    logger.info(
                        f"[run {run_id_var.get()}] the answer asked for no words beside "
                        f"{sorted(tool_names)}; dropping {redact_for_log(rest.strip()[:120])!r}"
                    )
                    rest = ""
            if rest:
                yield _content_chunk(rest)
            if opening and reasoning.said.strip():
                self._greeting = reasoning.said.strip()
            if reasks is not None:
                for chunk in self._settle_reask(reasks, tool_names, next_index):
                    yield chunk
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()

    def _settle_reask(
        self, reasks: ReAskGuard, tool_names: set[str], next_index: int
    ) -> list[ChatCompletionChunk]:
        """What a reply that was a re-ask ends with: as it was, or the hand-off."""
        run = run_id_var.get()
        if not reasks.holding:
            if reasks.is_reask:
                logger.info(
                    f"[run {run}] re-ask {reasks.number} of {REASK_THRESHOLD}: "
                    f"{redact_for_log(reasks.spoken.strip())!r}"
                )
            return []
        held = "".join(reasks.held)
        if hands_off_itself(tool_names):
            # The model hands the call on by itself: its reply stands.
            logger.info(
                f"[run {run}] re-ask {reasks.number} of {REASK_THRESHOLD} comes with "
                f"the model's own hand-off; leaving it"
            )
            return [_content_chunk(held)] if held else []
        arguments = reasks.hand_off_arguments()
        logger.info(
            f"[run {run}] re-ask {reasks.number} of {REASK_THRESHOLD}: handing the "
            f"call on through {COULD_NOT_UNDERSTAND}({redact_for_log(arguments)}) instead of saying "
            f"{redact_for_log(reasks.spoken.strip())!r}"
        )
        return [_tool_call_chunk(next_index, COULD_NOT_UNDERSTAND, arguments)]

    async def _unstalled(self, context: LLMContext) -> AsyncIterator[ChatCompletionChunk]:
        """The response stream, asked again when it says nothing and ended when it goes quiet."""
        loop = asyncio.get_running_loop()
        attempt = 0
        while True:
            attempt += 1
            bounded = attempt <= STALL_RETRIES
            started = loop.time()
            try:
                request = super().get_chat_completions(context)
                stream = await (asyncio.wait_for(request, FIRST_OUTPUT_SECS) if bounded else request)
            except (TimeoutError, asyncio.TimeoutError, APITimeoutError):
                logger.warning(f"MiniMax did not answer within {FIRST_OUTPUT_SECS}s; asking again ({attempt})")
                continue
            chunks = stream.__aiter__()
            said_something = False
            overran = False
            try:
                while True:
                    left = RESPONSE_MAX_SECS - (loop.time() - started)
                    if left <= 0:
                        overran = True
                        break
                    if said_something:
                        wait = IDLE_SECS
                    elif bounded:
                        wait = max(0.0, FIRST_OUTPUT_SECS - (loop.time() - started))
                    else:
                        wait = None
                    wait = left if wait is None else min(wait, left)
                    try:
                        chunk = await asyncio.wait_for(chunks.__anext__(), wait)
                    except StopAsyncIteration:
                        return
                    except (TimeoutError, asyncio.TimeoutError):
                        overran = loop.time() - started >= RESPONSE_MAX_SECS
                        break
                    if _has_output(chunk):
                        said_something = True
                    yield chunk
            finally:
                await _close_stream(stream)
            if overran:
                logger.warning(
                    f"MiniMax's reply streamed for {RESPONSE_MAX_SECS:g}s; ending the reply there"
                )
                return
            if said_something:
                logger.warning(f"MiniMax's stream went quiet for {IDLE_SECS}s mid-reply; ending the reply there")
                return
            logger.warning(f"MiniMax's stream said nothing within {FIRST_OUTPUT_SECS}s; asking again ({attempt})")

    async def _drop_tool_markup(
        self, stream: AsyncIterator[ChatCompletionChunk], context: LLMContext | None = None
    ) -> AsyncIterator[ChatCompletionChunk]:
        try:
            async for chunk in stream:
                if chunk.choices and len(chunk.choices) > 0 and chunk.choices[0].delta:
                    delta = chunk.choices[0].delta
                    if delta.tool_calls:
                        self._saw_structured_call = True
                    if delta.content:
                        delta.content = await self._filter_tool_markup(delta.content)
                        if delta.content and delta.content.strip():
                            self._said_something = True
                yield chunk
            held = self._held_text()
            step = self._written_step(held, context)
            if step is not None:
                # Never words: the caller would hear a tag, or nothing.
                if not self._saw_structured_call:
                    logger.warning(f"The model wrote the step {step!r} as its reply; taking it")
                    yield _tool_call_chunk(0, step, {})
            elif held:
                yield _content_chunk(held)
            for index, (name, arguments) in enumerate(self._written_calls_to_run(context)):
                yield _tool_call_chunk(index, name, arguments)
        finally:
            self._markup_buffer = ""
            self._pass_tail = ""
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()

    async def _process_context(self, context: LLMContext):
        self._reset_markup_state()
        await super()._process_context(context)
