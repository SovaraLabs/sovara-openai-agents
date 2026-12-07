# Changelog

## 0.2.0

- A run that finishes inside a turn sets the turn's output to its final output, so judges
  can evaluate the turn; runs nested in agent tools don't. Structured outputs are stored as
  JSON. Requires `@sovara/sdk` 0.13.

## 0.1.3

- First release, moved out of `@sovara/sdk`'s `autoInstrument()`: `instrumentOpenAIAgents()`
  records function tools as tool steps.

