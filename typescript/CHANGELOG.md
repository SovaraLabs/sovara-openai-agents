# Changelog

## 0.2.1

- Supports `@sovara/sdk` 0.14. With 0.2.0, an app that uses it gets a second copy of the SDK,
  and what this package records is lost.

## 0.2.0

- A run that finishes inside a turn sets the turn's output to its final output, so judges
  can evaluate the turn; runs nested in agent tools don't. Structured outputs are stored as
  JSON. Requires `@sovara/sdk` 0.13.

## 0.1.3

- First release, moved out of `@sovara/sdk`'s `autoInstrument()`: `instrumentOpenAIAgents()`
  records function tools as tool steps.

