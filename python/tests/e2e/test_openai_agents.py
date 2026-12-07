"""OpenAI Agents runs against a real Sovara exec server, with a scripted model."""

import asyncio

import pytest
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
from openai import APIConnectionError, AsyncOpenAI

import sovara
import sovara_openai_agents

QUESTION = "What is the weather in Zurich?"
ANSWER = "It is sunny in Zurich."


@pytest.fixture(scope="module", autouse=True)
def instrumented():
    # The agents SDK would export its own traces to OpenAI.
    set_tracing_disabled(True)
    sovara.auto_instrument()
    sovara_openai_agents.instrument()


@function_tool
def get_weather(city: str) -> str:
    """Return the weather for a city."""
    return f"sunny in {city}"


def _agent(model, instructions: str, answer: str, tools=()) -> Agent:
    model.answers[instructions] = answer
    client = AsyncOpenAI(base_url=model.url, api_key="test", max_retries=0)
    return Agent(
        name=instructions.split(".")[0],
        instructions=instructions,
        model=OpenAIChatCompletionsModel(model="scripted", openai_client=client),
        tools=list(tools),
    )


def _turn(backend, trace_id) -> tuple[dict, list[dict]]:
    """Return the trace's only turn and its steps, after checking the recording completed."""
    recording = backend.recording(trace_id)
    assert [r["status"] for r in recording["recordings"]] == ["completed"]
    [turn] = recording["turns"]
    return turn, [step for step in recording["steps"] if step["turn_id"] == turn["turn_id"]]


def _assert_ended_with(backend, trace_id, output: str) -> dict:
    """Check the turn ended with ``output``, produced by its last model step; return it."""
    turn, steps = _turn(backend, trace_id)
    assert turn["turn_input"] == QUESTION
    assert turn["turn_output"] == output
    # The integration sends no step: model steps come from sovara.auto_instrument(), and the
    # server attributes the output to the turn's last model step.
    model_steps = [step for step in steps if step["step_type"] == "llm_call"]
    assert model_steps, steps
    assert turn["turn_output_step_uuid"] == model_steps[-1]["step_uuid"]
    assert turn["ended_at"] is not None
    return turn


def test_run_sets_the_turn_output(backend, model):
    agent = _agent(model, "Weather agent. Answer briefly.", ANSWER, [get_weather])
    client = backend.client()

    async def main():
        async with client.turn(turn_input=QUESTION):
            return await Runner.run(agent, QUESTION)

    with client.trace("run", capture_logs=False) as trace_id:
        result = asyncio.run(main())
    client.close()

    assert result.final_output == ANSWER
    _assert_ended_with(backend, trace_id, ANSWER)
    _, steps = _turn(backend, trace_id)
    # Model, tool, model: the answer comes from the second model call.
    assert [step["step_type"] for step in steps] == ["llm_call", "tool_call", "llm_call"]
    assert len(model.requests) == 2


def test_run_sync_sets_the_turn_output(backend, model):
    agent = _agent(model, "Weather agent. Answer in one line.", ANSWER)
    client = backend.client()

    with client.trace("run_sync", capture_logs=False) as trace_id:
        with client.turn(turn_input=QUESTION):
            result = Runner.run_sync(agent, QUESTION)
    client.close()

    assert result.final_output == ANSWER
    _assert_ended_with(backend, trace_id, ANSWER)


def test_streamed_run_sets_the_turn_output(backend, model):
    agent = _agent(model, "Streaming agent. Answer briefly.", ANSWER)
    client = backend.client()

    async def main():
        async with client.turn(turn_input=QUESTION):
            result = Runner.run_streamed(agent, QUESTION)
            async for _ in result.stream_events():
                pass
            return result

    with client.trace("streamed", capture_logs=False) as trace_id:
        result = asyncio.run(main())
    client.close()

    assert result.final_output == ANSWER
    _assert_ended_with(backend, trace_id, ANSWER)


def test_agent_tool_output_does_not_answer_the_turn(backend, model):
    researcher = _agent(model, "Researcher. Research the weather.", "Research: sunny.")
    agent = _agent(
        model,
        "Lead agent. Delegate research.",
        ANSWER,
        [researcher.as_tool(tool_name="research", tool_description="Research a topic.")],
    )
    client = backend.client()

    async def main():
        async with client.turn(turn_input=QUESTION):
            return await Runner.run(agent, QUESTION)

    with client.trace("agent tool", capture_logs=False) as trace_id:
        result = asyncio.run(main())
    client.close()

    assert result.final_output == ANSWER
    _assert_ended_with(backend, trace_id, ANSWER)


def test_nested_run_never_answers_the_turn(backend, model):
    researcher = _agent(model, "Researcher. Find the weather.", "Research: sunny.")

    @function_tool
    async def research(input: str) -> str:
        """Research a topic with another agent."""
        return (await Runner.run(researcher, input)).final_output

    instructions = "Failing lead agent. Delegate research."
    agent = _agent(model, instructions, ANSWER, [research])
    # The lead calls the tool, then fails: the scripted model has no answer for it.
    del model.answers[instructions]
    client = backend.client()

    async def main():
        async with client.turn(turn_input=QUESTION):
            await Runner.run(agent, QUESTION)

    with pytest.raises(APIConnectionError):
        with client.trace("failing lead", capture_logs=False) as trace_id:
            asyncio.run(main())
    client.close()

    # The researcher's answer is the tool's result, not the turn's answer.
    [turn] = backend.recording(trace_id)["turns"]
    assert turn["turn_output"] is None
    assert len(model.requests) == 3


def test_structured_output_is_stored_as_json(backend, model):
    from pydantic import BaseModel

    class Forecast(BaseModel):
        city: str
        sky: str

    instructions = "Forecast agent. Answer as JSON."
    agent = _agent(model, instructions, '{"city":"Zurich","sky":"sunny"}')
    agent.output_type = Forecast
    client = backend.client()

    async def main():
        async with client.turn(turn_input=QUESTION):
            return await Runner.run(agent, QUESTION)

    with client.trace("structured", capture_logs=False) as trace_id:
        result = asyncio.run(main())
    client.close()

    assert result.final_output == Forecast(city="Zurich", sky="sunny")
    _assert_ended_with(backend, trace_id, '{"city": "Zurich", "sky": "sunny"}')


def test_run_without_a_turn_sets_no_turn_output(backend, model):
    agent = _agent(model, "Plain agent. Answer briefly.", ANSWER)
    client = backend.client()

    with client.trace("no turn", capture_logs=False) as trace_id:
        result = Runner.run_sync(agent, QUESTION)
    client.close()

    assert result.final_output == ANSWER
    recording = backend.recording(trace_id)
    assert all(turn["turn_output"] is None for turn in recording["turns"])
