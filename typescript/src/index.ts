import { ensureOpenAIAgentsPatchInstalled } from "./patch.js";

/**
 * Record OpenAI Agents function tools and turn outputs inside Sovara traces; idempotent.
 *
 * Await it once at startup, before creating agents. A run that finishes inside a turn sets
 * the turn's output to its final output. Model calls are recorded by `autoInstrument()` from
 * `@sovara/sdk` through the HTTP client.
 */
export function instrumentOpenAIAgents(): Promise<void> {
  return ensureOpenAIAgentsPatchInstalled();
}
