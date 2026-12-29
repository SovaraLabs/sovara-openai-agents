# Changelog

## 0.2.2

- Supports `sovara` 0.15.

## 0.2.1

- Supports `sovara` 0.14.
- Requires `openai` below 2.45, because `openai-agents` 0.13 fails on every run with newer versions.

## 0.2.0

- A run that finishes inside a turn sets the turn's output to its final output, so judges
  can evaluate the turn. Runs nested in another run, such as agent tools, don't; agent tools
  still set their child trace's output. Structured outputs are stored as JSON in both. Requires `sovara` 0.13.

## 0.1.3

- First release, moved out of the `sovara` SDK's `auto_instrument()`: `instrument()` records
  function tools as tool steps and agent tools as child traces.

