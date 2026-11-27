"""
Experiment agent variants (opt-in via VAKRA_AGENT_VARIANT; see experiments/EXPERIMENTS.md).

Each variant subclasses the official LangGraphReActAgent and changes ONE thing, so
an experiment's effect can be attributed. Unset VAKRA_AGENT_VARIANT -> the official
agent is used unchanged (benchmark_runner._get_agent).

Variants
--------
graceful   E1: when the step cap (LangGraph recursion limit) is reached, do not fail
           with no answer — make one more model call WITHOUT tools, asking for a final
           answer from the tool results already gathered. Below the cap the agent
           behaves exactly like the official one (the graph is the same; it is only
           streamed so the last state is available when the limit is hit).
valuehint  E2: when a tool call returns an EMPTY result (0, null, [] ...), quietly try other
           spellings of its text arguments against the same tool (case, spaces/underscores,
           first-letter codes) and, if one returns data, append a note to the tool's reply
           naming the value(s) that do. The note never contains the data itself, so the model
           must call the tool again with the value; the recorded trajectory therefore only
           contains real model calls, which the evaluator replays as usual. Calls that do not
           return an empty result are untouched.
"""
import contextvars
import json
import logging
import os

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError

from agents.agent_interface import LangGraphReActAgent

logger = logging.getLogger(__name__)

# Decided before E1-B (user, 2026-11-26): "best answer" wording. An earlier cautious version ended with
# "If the tool results do not contain the answer, say so briefly." — in a single manual check the model
# then declined to answer from {"sum": 12}. A refusal and a wrong answer both score 0, so asking for the
# best answer can only add correct answers on the step-capped questions.
GRACEFUL_FINISH_PROMPT = (
    "You have reached the maximum number of tool calls for this question, so no more tools can be used. "
    "Using the tool results above, give your best final answer to the original question now."
)


class _GracefulGraph:
    """Wraps a compiled LangGraph agent; on GraphRecursionError, answers without tools."""

    def __init__(self, graph, llm):
        self._graph = graph
        self._llm = llm

    async def ainvoke(self, inputs, config=None):
        last = None
        try:
            # stream_mode="values" yields the full state after every step; the final
            # yielded state equals what ainvoke() would have returned.
            async for state in self._graph.astream(inputs, config=config, stream_mode="values"):
                last = state
            return last
        except GraphRecursionError:
            messages = list((last or inputs)["messages"])
            # A trailing assistant turn whose tool calls never ran has no tool results;
            # providers reject that history, and it carries no information — drop it.
            if messages and isinstance(messages[-1], AIMessage) and messages[-1].tool_calls:
                messages = messages[:-1]
            logger.warning("graceful-finish: step cap reached after %d messages; answering without tools", len(messages))
            finish = HumanMessage(content=GRACEFUL_FINISH_PROMPT)
            final = await self._llm.ainvoke(messages + [finish])
            # Some providers return tool calls even without bound tools; keep only the text.
            if getattr(final, "tool_calls", None):
                final = AIMessage(content=final.content or "")
            return {"messages": messages + [finish, final]}

    def __getattr__(self, name):  # anything else (e.g. get_graph) -> the real graph
        return getattr(self._graph, name)


class GracefulFinishAgent(LangGraphReActAgent):
    """Official ReAct agent + graceful finish at the step cap (E1)."""

    def _build_agent(self, tools):
        return _GracefulGraph(super()._build_agent(tools), self._llm)


# ----------------------------------------------------------------------------- E2: value hints
MAX_PROBES = int(os.environ.get("VALUEHINT_MAX_PROBES", "16"))
HINT_LOG = os.environ.get("VALUEHINT_LOG")  # optional JSONL of every probe decision (for analysis)
_QUERY = contextvars.ContextVar("valuehint_query", default=None)  # current question, for the log


def _empty(o):
    if o is None or o == "" or o == [] or o == {}:
        return True
    if isinstance(o, bool):
        return False
    if isinstance(o, (int, float)):
        return o == 0
    if isinstance(o, list):
        return all(_empty(x) for x in o)
    if isinstance(o, dict):
        return all(_empty(v) for v in o.values())
    return False


def is_empty_result(text):
    """True when a tool reply is JSON whose values are all empty / zero / null."""
    try:
        return _empty(json.loads(text))
    except (TypeError, ValueError):
        return False


def _forms(v):
    """Other ways the data may write the text value v (most likely first)."""
    out = [v.lower(), v.upper(), v.title(), v[:1].upper() + v[1:], v.replace(" ", "_"), v.replace("_", " "),
           v.lower().replace(" ", "_"), v.lower().replace("_", " "), v.replace("-", " "), v.lower().replace("-", " ")]
    return out


def value_variants(args):
    """Alternative argument dicts to probe, one text argument changed at a time, then all at once,
    then single-letter codes (e.g. Female -> F) as a last resort."""
    texts = [k for k, v in args.items() if isinstance(v, str) and any(c.isalpha() for c in v) and "%" not in v]
    seen, out = {json.dumps(args, sort_keys=True)}, []

    def add(a):
        key = json.dumps(a, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(a)

    for k in texts:
        for f in _forms(args[k]):
            add({**args, k: f})
    if len(texts) > 1:
        for fn in (str.lower, str.upper, str.title):
            add({**args, **{k: fn(args[k]) for k in texts}})
    for k in texts:
        v = args[k].strip()
        if len(v) > 1 and v.replace(" ", "").isalpha():
            add({**args, k: v[0].upper()})
    return out[:MAX_PROBES]


def hint_text(working):
    vals = "; ".join(", ".join(f"{k}={json.dumps(v)}" for k, v in changed.items()) for changed in working)
    return ("\n\nNote: this call found no matching data, but the data may write a value differently. "
            f"The same tool does return data with: {vals}. If one of these means what the question asks, "
            "call the tool again with that value; otherwise ignore this note.")


def _wrap_tool(tool):
    original = tool.coroutine

    async def probing(**kwargs):
        result = await original(**kwargs)
        if not is_empty_result(result):
            return result
        working = []
        for alt in value_variants(kwargs):
            try:
                r = await original(**alt)
            except Exception:  # a bad variant must never break the agent
                continue
            if not is_empty_result(r) and not str(r).startswith(("Input validation error", "Error")):
                working.append({k: alt[k] for k in alt if alt[k] != kwargs.get(k)})
                if len(working) == 3:
                    break
        if HINT_LOG:
            with open(HINT_LOG, "a") as fh:
                fh.write(json.dumps({"query": _QUERY.get(), "tool": tool.name, "args": kwargs,
                                     "result": str(result)[:200], "working": working}, default=str) + "\n")
        return result + hint_text(working) if working else result

    return StructuredTool(name=tool.name, description=tool.description, args_schema=tool.args_schema,
                          coroutine=probing)


class ValueHintAgent(LangGraphReActAgent):
    """Official ReAct agent + value hints on empty tool results (E2)."""

    def __init__(self, tools=None, **kwargs):
        super().__init__(tools=[_wrap_tool(t) for t in (tools or [])], **kwargs)

    async def run(self, input, additional_instructions=None):
        q = input if isinstance(input, str) else next((m.content for m in reversed(input) if m.role == "user"), "")
        token = _QUERY.set(q)
        try:
            return await super().run(input, additional_instructions=additional_instructions)
        finally:
            _QUERY.reset(token)


VARIANTS = {
    "graceful": GracefulFinishAgent,
    "valuehint": ValueHintAgent,
}


def build_agent_variant(name, **kwargs):
    try:
        cls = VARIANTS[name]
    except KeyError:
        raise ValueError(f"Unknown VAKRA_AGENT_VARIANT={name!r}; known: {sorted(VARIANTS)}") from None
    logger.info("Using experiment agent variant: %s (%s)", name, cls.__name__)
    return cls(**kwargs)
