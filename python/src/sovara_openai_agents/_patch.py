"""Record OpenAI Agents function tools, nested agent-tool traces and each turn's output."""

from __future__ import annotations

import contextvars
import dataclasses
import json
import logging
from functools import wraps
from typing import Any, Literal

from sovara import Step, ToolCall, set_turn_output
from sovara import integration as instrumentation
from sovara.integration import json_value, subtrace

logger = logging.getLogger("sovara_openai_agents")

_STEP_ATTR = "_sovara_openai_agents_step"

# True while a run executes: a run nested in it (an agent tool) answers a tool call, not the turn.
_in_run: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "sovara_openai_agents_in_run", default=False
)


def _is_agent_tool(func_tool: Any) -> bool:
    return bool(getattr(func_tool, "_is_agent_tool", False))


def _agent_tool_name(func_tool: Any) -> str:
    agent_name = getattr(getattr(func_tool, "_agent_instance", None), "name", None)
    return str(agent_name or func_tool.name)


def _agent_tool_input(arguments: str) -> str:
    parsed, parse_error = _parse_tool_arguments(arguments)
    if parse_error is None and parsed is not None:
        input_value = parsed.get("input")
        if set(parsed) == {"input"} and isinstance(input_value, str):
            return input_value
    return arguments


def _trace_io_text(value: Any) -> str:
    """Return a run's output as text: strings unchanged, structured outputs as JSON."""
    if isinstance(value, str):
        return value
    # Structured outputs (output_type) are Pydantic models or dataclasses, which
    # json_value() stores only as a type placeholder.
    try:
        if callable(getattr(value, "model_dump", None)):
            value = value.model_dump(mode="json")
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = dataclasses.asdict(value)
    except Exception:
        pass
    return json.dumps(json_value(value), ensure_ascii=False, sort_keys=True)


def _tool_namespace(tool_call: Any, func_tool: Any) -> str | None:
    namespace = getattr(tool_call, "namespace", None) or getattr(func_tool, "_tool_namespace", None)
    return namespace if isinstance(namespace, str) and namespace else None


def _qualified_tool_name(tool_name: str, namespace: str | None) -> str:
    return f"{namespace}.{tool_name}" if namespace else tool_name


def _parse_tool_arguments(arguments: str) -> tuple[dict[str, Any] | None, str | None]:
    if not arguments:
        return {}, None

    try:
        parsed = json.loads(arguments)
    except Exception as exc:
        return None, f"Invalid JSON arguments: {exc}"

    if not isinstance(parsed, dict):
        return None, "Tool arguments must decode to a JSON object."

    return parsed, None


def _tool_call(func_tool: Any, tool_call: Any) -> ToolCall:
    tool_name = str(func_tool.name)
    namespace = _tool_namespace(tool_call, func_tool)
    arguments = str(getattr(tool_call, "arguments", "") or "")
    parsed_input, parse_error = _parse_tool_arguments(arguments)
    metadata: dict[str, Any] = {
        "tool_class": func_tool.__class__.__name__,
        "strict_json_schema": bool(getattr(func_tool, "strict_json_schema", False)),
        "is_agent_tool": bool(getattr(func_tool, "_is_agent_tool", False)),
        "defer_loading": bool(getattr(func_tool, "defer_loading", False)),
    }
    if namespace:
        metadata["tool_namespace"] = namespace
    if parse_error is not None:
        metadata["tool_arguments_raw"] = arguments
        metadata["arguments_error"] = parse_error
    return ToolCall(
        name=_qualified_tool_name(tool_name, namespace),
        arguments=json_value(parsed_input),
        call_id=str(getattr(tool_call, "call_id", "") or "").strip() or None,
        metadata=metadata,
    )


def _step_of(task_state: Any) -> Step | None:
    return getattr(task_state, _STEP_ATTR, None)


async def _log_trace_io(kind: Literal["input", "output"], text: str) -> None:
    await instrumentation.alog_trace_io(kind, text)


def _set_turn_output(final_output: Any) -> None:
    """Set the bound turn's answer to a finished run's final output; outside a turn, nothing.

    Runs nested in another run (an agent tool) are skipped: their output is the tool's result,
    logged as the child trace's output.
    """
    if final_output is None or _in_run.get():
        return
    try:
        # No step: model steps come from sovara.auto_instrument(), and the server attributes
        # an output without one to the turn's last model step.
        set_turn_output(_trace_io_text(final_output))
    except Exception as exc:
        logger.warning("Failed to set turn output error_type=%s", exc.__class__.__name__)


def _patch_runner() -> None:
    """Set the turn output when a run finishes: run() and run_sync(), and streamed runs."""
    try:
        from agents import run as agents_run
    except ImportError:
        return

    runner_cls = agents_run.AgentRunner
    original_run = runner_cls.run

    @wraps(original_run)
    async def patched_run(self, *args, **kwargs):
        token = _in_run.set(True)
        try:
            result = await original_run(self, *args, **kwargs)
        finally:
            _in_run.reset(token)
        _set_turn_output(getattr(result, "final_output", None))
        return result

    # run_streamed() runs this loop in a task that copies the caller's context, and
    # stream_events() waits for it, so the answer is set before the caller's turn ends.
    original_start_streaming = agents_run.start_streaming

    @wraps(original_start_streaming)
    async def patched_start_streaming(*args, **kwargs):
        token = _in_run.set(True)
        try:
            await original_start_streaming(*args, **kwargs)
        finally:
            _in_run.reset(token)
        streamed_result = kwargs.get("streamed_result")
        if streamed_result is not None and streamed_result.is_complete:
            _set_turn_output(streamed_result.final_output)

    runner_cls.run = patched_run
    agents_run.start_streaming = patched_start_streaming


def openai_agents_patch() -> None:
    """Install OpenAI Agents function-tool and agent-tool instrumentation once.

    Missing agents support is a no-op. Wrap the batch executor and supported invoker
    variant; capture is gated by the recording and tracing flag. Agent tools use child
    traces with the run's input and output as trace input and output; ordinary function
    tools are recorded as tool steps. A finished run inside a turn sets the turn's output.
    Tool arguments, results and run results pass through unchanged.
    """
    try:
        from agents.run_internal import tool_execution
    except ImportError:
        logger.info("openai-agents not installed, skipping openai-agents patches")
        return

    batch_executor_cls = tool_execution._FunctionToolBatchExecutor
    if getattr(batch_executor_cls, "__sovara_openai_agents_patched__", False):
        return

    original_execute_single_tool_body = batch_executor_cls._execute_single_tool_body
    original_invoke_tool_and_run_post_invoke = batch_executor_cls._invoke_tool_and_run_post_invoke
    invoker_name = (
        "_invoke_function_tool_with_metadata"
        if hasattr(tool_execution, "_invoke_function_tool_with_metadata")
        else "invoke_function_tool"
    )
    original_invoke_function_tool = getattr(tool_execution, invoker_name)
    invoker_returns_metadata = invoker_name == "_invoke_function_tool_with_metadata"

    @wraps(original_invoke_function_tool)
    async def patched_invoke_function_tool(*, function_tool, context, arguments):
        if not instrumentation.capture_active() or not _is_agent_tool(function_tool):
            return await original_invoke_function_tool(
                function_tool=function_tool,
                context=context,
                arguments=arguments,
            )

        async with subtrace(_agent_tool_name(function_tool)) as child_trace_id:
            if child_trace_id:
                await _log_trace_io("input", _agent_tool_input(arguments))
            result = await original_invoke_function_tool(
                function_tool=function_tool,
                context=context,
                arguments=arguments,
            )
            output = result.output if invoker_returns_metadata else result
            if child_trace_id and output is not None:
                await _log_trace_io("output", _trace_io_text(output))
            return result

    @wraps(original_execute_single_tool_body)
    async def patched_execute_single_tool_body(
        self,
        *,
        outer_task,
        task_state,
        func_tool,
        tool_call,
        tool_context,
        agent_hooks,
    ):
        if not instrumentation.capture_active() or _is_agent_tool(func_tool):
            return await original_execute_single_tool_body(
                self,
                outer_task=outer_task,
                task_state=task_state,
                func_tool=func_tool,
                tool_call=tool_call,
                tool_context=tool_context,
                agent_hooks=agent_hooks,
            )

        step = await instrumentation.abegin(_tool_call(func_tool, tool_call))
        if step is not None:
            setattr(task_state, _STEP_ATTR, step)

        return await original_execute_single_tool_body(
            self,
            outer_task=outer_task,
            task_state=task_state,
            func_tool=func_tool,
            tool_call=tool_call,
            tool_context=tool_context,
            agent_hooks=agent_hooks,
        )

    @wraps(original_invoke_tool_and_run_post_invoke)
    async def patched_invoke_tool_and_run_post_invoke(
        self,
        *,
        outer_task,
        task_state,
        func_tool,
        tool_call,
        tool_context,
        agent_hooks,
    ):
        step = _step_of(task_state)
        if step is None:
            return await original_invoke_tool_and_run_post_invoke(
                self,
                outer_task=outer_task,
                task_state=task_state,
                func_tool=func_tool,
                tool_call=tool_call,
                tool_context=tool_context,
                agent_hooks=agent_hooks,
            )

        try:
            final_result = await original_invoke_tool_and_run_post_invoke(
                self,
                outer_task=outer_task,
                task_state=task_state,
                func_tool=func_tool,
                tool_call=tool_call,
                tool_context=tool_context,
                agent_hooks=agent_hooks,
            )
        except Exception as exc:
            await instrumentation.areport(step, "fail", exc, propagating=True)
            raise
        except BaseException as exc:
            instrumentation.report_in_background(step, "cancel", exc.__class__.__name__)
            raise
        await instrumentation.areport(step, "finish", json_value(final_result))
        return final_result

    batch_executor_cls._execute_single_tool_body = patched_execute_single_tool_body
    batch_executor_cls._invoke_tool_and_run_post_invoke = patched_invoke_tool_and_run_post_invoke
    setattr(tool_execution, invoker_name, patched_invoke_function_tool)
    _patch_runner()
    batch_executor_cls.__sovara_openai_agents_patched__ = True
    logger.info("openai-agents patches applied")
