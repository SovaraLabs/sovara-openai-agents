import {
  Agent,
  type Model,
  type ModelRequest,
  type ModelResponse,
  Runner,
  tool,
  Usage,
} from "@openai/agents";
import { SovaraClient } from "@sovara/sdk";
import { beforeAll, describe, expect, it } from "vitest";
import { z } from "zod";
import { ensureOpenAIAgentsPatchInstalled } from "../src/patch.js";
import { fakeExecServer } from "./support/fakeExecServer.js";

const QUESTION = "What is the weather in Zurich?";

function message(text: string) {
  return {
    type: "message" as const,
    role: "assistant" as const,
    status: "completed" as const,
    content: [{ type: "output_text" as const, text }],
  };
}

/** A model that calls the first tool offered once, then answers with `answer`. */
class ScriptedModel implements Model {
  constructor(private readonly answer: string) {}

  async getResponse(request: ModelRequest): Promise<ModelResponse> {
    const items = Array.isArray(request.input) ? request.input : [];
    const called = items.some((item) => (item as { type?: string }).type === "function_call_result");
    const [first] = request.tools;
    if (first && !called) {
      const argumentsJson = first.name === "research" ? { input: "Zurich" } : { city: "Zurich" };
      return {
        usage: new Usage(),
        output: [{
          type: "function_call",
          callId: "call-1",
          name: first.name,
          status: "completed",
          arguments: JSON.stringify(argumentsJson),
        }],
      };
    }
    return { usage: new Usage(), output: [message(this.answer)] };
  }

  async *getStreamedResponse(request: ModelRequest) {
    const response = await this.getResponse(request);
    yield {
      type: "response_done" as const,
      response: {
        id: "response-1",
        usage: { requests: 1, inputTokens: 1, outputTokens: 1, totalTokens: 2 },
        // The scripted output holds only assistant messages and function calls.
        output: response.output as never,
      },
    };
  }
}

const weather = tool({
  name: "get_weather",
  description: "Get the weather for a city.",
  parameters: z.object({ city: z.string() }),
  execute: ({ city }) => `sunny in ${city}`,
});

async function inTurn<T>(fn: () => Promise<T>, features: Record<string, unknown> = { turn_end: true }) {
  const server = fakeExecServer({ features });
  const client = new SovaraClient({ projectName: "Project", url: server.url, fetch: server.fetch });
  const result = await client.trace(
    "trace",
    () => client.turn({ turnInput: QUESTION }, fn),
    { captureLogs: false },
  );
  const ends = server.requests.filter((r) => /\/turns\/[^/]+\/end$/.test(r.path)).map((r) => r.body);
  return { result, ends };
}

beforeAll(() => ensureOpenAIAgentsPatchInstalled());

describe("OpenAI Agents turn output", () => {
  // step_uuid is null: the server attributes the output to the turn's last model step.
  it("ends the turn with a run's final output", async () => {
    const agent = new Agent({ name: "Weather", model: new ScriptedModel("It is sunny."), tools: [weather] });

    const { result, ends } = await inTurn(() => new Runner().run(agent, QUESTION));

    expect(result.finalOutput).toBe("It is sunny.");
    expect(ends).toEqual([{ turn_output: "It is sunny.", step_uuid: null }]);
  });

  it("ends the turn with a streamed run's final output", async () => {
    const agent = new Agent({ name: "Weather", model: new ScriptedModel("It is sunny.") });

    const { ends } = await inTurn(async () => {
      const result = await new Runner().run(agent, QUESTION, { stream: true });
      for await (const _ of result) void _;
      await result.completed;
      return result.finalOutput;
    });

    expect(ends).toEqual([{ turn_output: "It is sunny.", step_uuid: null }]);
  });

  it("answers the turn when the caller only consumes the stream", async () => {
    const agent = new Agent({ name: "Weather", model: new ScriptedModel("It is sunny.") });

    const { ends } = await inTurn(async () => {
      const result = await new Runner().run(agent, QUESTION, { stream: true });
      for await (const _ of result) void _;
    });

    expect(ends).toEqual([{ turn_output: "It is sunny.", step_uuid: null }]);
  });

  it("stores a structured final output as JSON", async () => {
    const agent = new Agent({
      name: "Forecast",
      model: new ScriptedModel(JSON.stringify({ city: "Zurich", sky: "sunny" })),
      outputType: z.object({ city: z.string(), sky: z.string() }),
    });

    const { ends } = await inTurn(() => new Runner().run(agent, QUESTION));

    expect(JSON.parse(ends[0]!.turn_output as string)).toEqual({ city: "Zurich", sky: "sunny" });
  });

  it("never answers the turn with an agent tool's run", async () => {
    const researcher = new Agent({ name: "Researcher", model: new ScriptedModel("Research: sunny.") });
    const scripted = new ScriptedModel("unused");
    // The lead agent calls the agent tool, then fails: the turn must keep no answer.
    const lead: Model = {
      async getResponse(request) {
        const called = Array.isArray(request.input)
          && request.input.some((item) => (item as { type?: string }).type === "function_call_result");
        if (called) throw new Error("provider down");
        return scripted.getResponse(request);
      },
      getStreamedResponse: (request) => scripted.getStreamedResponse(request),
    };
    const agent = new Agent({
      name: "Lead",
      model: lead,
      tools: [researcher.asTool({ toolName: "research", toolDescription: "Research a topic." })],
    });

    const { ends } = await inTurn(() => new Runner().run(agent, QUESTION).catch(() => null));

    expect(ends).toEqual([{ turn_output: null, step_uuid: null }]);
  });

  it("leaves the turn without an answer when the run fails", async () => {
    const failing: Model = {
      getResponse: () => Promise.reject(new Error("provider down")),
      getStreamedResponse: () => { throw new Error("provider down"); },
    };
    const agent = new Agent({ name: "Weather", model: failing });

    const server = fakeExecServer({ features: { turn_end: true } });
    const client = new SovaraClient({ projectName: "Project", url: server.url, fetch: server.fetch });
    await expect(client.trace(
      "trace",
      () => client.turn({ turnInput: QUESTION }, () => new Runner().run(agent, QUESTION)),
      { captureLogs: false },
    )).rejects.toThrow("provider down");

    const ends = server.requests.filter((r) => /\/turns\/[^/]+\/end$/.test(r.path)).map((r) => r.body);
    expect(ends).toEqual([{ turn_output: null, step_uuid: null }]);
  });
});
