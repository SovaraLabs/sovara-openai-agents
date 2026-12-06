import { AsyncLocalStorage } from "node:async_hooks";
import type { Agent, FunctionTool, RunContext } from "@openai/agents";
import { setTurnOutput } from "@sovara/sdk";
import { begin, isCaptureActive, jsonValue, report } from "@sovara/sdk/integration";
import type { JsonValue, ToolCall } from "@sovara/sdk";
import { warnOnce } from "./log.js";

const AGENT_PATCHED_SYMBOL = Symbol.for("sovara.openAIAgentsAgentPatched");
const TOOL_PATCHED_SYMBOL = Symbol.for("sovara.openAIAgentsFunctionToolPatched");
const RUNNER_PATCHED_SYMBOL = Symbol.for("sovara.openAIAgentsRunnerPatched");

/** Set while a run executes: a run nested in it (an agent tool) answers a tool call, not the turn. */
const insideRun = new AsyncLocalStorage<true>();

type AnyFunctionTool = FunctionTool<any, any, any> & {
  [TOOL_PATCHED_SYMBOL]?: true;
};

type AgentWithTools = Agent<any, any> & {
  tools: unknown[];
};

type AgentPrototype = {
  getAllTools: (this: AgentWithTools, runContext: RunContext<any>) => Promise<unknown[]>;
  [AGENT_PATCHED_SYMBOL]?: true;
};

type AgentConstructor = {
  prototype: AgentPrototype;
};

type RunResultLike = {
  finalOutput?: unknown;
  interruptions?: unknown[];
  completed?: Promise<void>;
  error?: unknown;
};

type RunnerPrototype = {
  run: (this: unknown, agent: unknown, input: unknown, options?: { stream?: boolean }) => Promise<RunResultLike>;
  [RUNNER_PATCHED_SYMBOL]?: true;
};

type RunnerConstructor = {
  prototype: RunnerPrototype;
};

let installPromise: Promise<void> | undefined;

/** The tool call for a raw JSON argument string; non-JSON input is kept in metadata. */
function toolCall(name: string, input: string, callId: string | undefined): ToolCall {
  const call: ToolCall = { kind: "tool", name, call_id: callId?.trim() || null };
  if (!input) {
    call.arguments = {};
    return call;
  }
  let parsed: JsonValue;
  try {
    parsed = jsonValue(JSON.parse(input));
  } catch {
    call.metadata = { tool_arguments_raw: input };
    return call;
  }
  call.arguments = parsed;
  return call;
}

function patchFunctionTool(tool: unknown): void {
  if (
    !tool
    || typeof tool !== "object"
    || (tool as { type?: unknown }).type !== "function"
    || typeof (tool as { invoke?: unknown }).invoke !== "function"
  ) {
    return;
  }
  const functionTool = tool as AnyFunctionTool;
  if (functionTool[TOOL_PATCHED_SYMBOL]) return;

  const originalInvoke = functionTool.invoke;
  functionTool.invoke = async function sovaraPatchedFunctionTool(runContext, input, details) {
    if (!isCaptureActive()) return originalInvoke.call(this, runContext, input, details);
    const step = await begin(toolCall(functionTool.name, input, details?.toolCall?.callId));
    let result: unknown;
    try {
      result = await originalInvoke.call(this, runContext, input, details);
    } catch (error) {
      await report(step, "fail", [error], { propagating: true });
      throw error;
    }
    await report(step, "finish", [jsonValue(result)]);
    return result;
  };
  Object.defineProperty(functionTool, TOOL_PATCHED_SYMBOL, { value: true });
}

function patchAgentConstructor(AgentClass: AgentConstructor): void {
  const prototype = AgentClass.prototype;
  if (prototype[AGENT_PATCHED_SYMBOL]) return;
  const originalGetAllTools = prototype.getAllTools;
  if (typeof originalGetAllTools !== "function") {
    throw new TypeError("OpenAI Agents Agent.getAllTools() is unavailable.");
  }
  prototype.getAllTools = async function sovaraPatchedGetAllTools(runContext) {
    for (const tool of this.tools) patchFunctionTool(tool);
    return originalGetAllTools.call(this, runContext);
  };
  Object.defineProperty(prototype, AGENT_PATCHED_SYMBOL, { value: true });
}

/** A run's final output as the turn's answer: strings unchanged, structured outputs as JSON. */
function turnOutputText(output: unknown): string | undefined {
  if (output === undefined || output === null) return undefined;
  if (typeof output === "string") return output;
  return JSON.stringify(jsonValue(output));
}

/**
 * Set the bound turn's answer to a finished run's final output; outside a turn, nothing.
 * No step is given: model steps come from autoInstrument(), and the server attributes an
 * output without one to the turn's last model step.
 */
function answerTurn(result: RunResultLike): void {
  try {
    if (result.interruptions?.length) return;
    const text = turnOutputText(result.finalOutput);
    if (text !== undefined) setTurnOutput(text);
  } catch (error) {
    const name = error instanceof Error ? error.name : typeof error;
    warnOnce("openai-agents-turn-output", `[sovara] Failed to set turn output error_type=${name}`);
  }
}

function patchRunnerConstructor(RunnerClass: RunnerConstructor): void {
  const prototype = RunnerClass.prototype;
  if (prototype[RUNNER_PATCHED_SYMBOL]) return;
  const originalRun = prototype.run;
  if (typeof originalRun !== "function") {
    throw new TypeError("OpenAI Agents Runner.run() is unavailable.");
  }
  prototype.run = function sovaraPatchedRun(agent, input, options) {
    if (insideRun.getStore()) return originalRun.call(this, agent, input, options);
    return insideRun.run(true, async () => {
      const result = await originalRun.call(this, agent, input, options);
      if (options?.stream && result.completed) {
        // Registered before the caller can await it, so the answer is set before the caller's
        // turn ends.
        result.completed.then(
          () => {
            if (!result.error) answerTurn(result);
          },
          () => undefined,
        );
      } else {
        answerTurn(result);
      }
      return result;
    });
  };
  Object.defineProperty(prototype, RUNNER_PATCHED_SYMBOL, { value: true });
}

export function ensureOpenAIAgentsPatchInstalled(): Promise<void> {
  installPromise ??= import("@openai/agents")
    .then((module) => {
      patchAgentConstructor(module.Agent as unknown as AgentConstructor);
      patchRunnerConstructor(module.Runner as unknown as RunnerConstructor);
    })
    .catch((error: unknown) => {
      const code = error && typeof error === "object" ? (error as { code?: unknown }).code : undefined;
      if (code === "ERR_MODULE_NOT_FOUND" || code === "MODULE_NOT_FOUND") return;
      warnOnce("openai-agents-patch", "[sovara] Failed to install OpenAI Agents patch.");
    });
  return installPromise;
}
