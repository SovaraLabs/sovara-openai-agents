"""A real Sovara exec server and a scripted model for end-to-end tests.

The Sovara server is sovara's ``tests.integration_backend``, run from a sovara checkout:
``SOVARA_SOURCE_DIR`` or, by default, ``../sovara`` next to this repository. It needs that
checkout's ``uv sync`` and the dev Postgres (``./dev.sh`` there). The model is a local
OpenAI-compatible Chat Completions server; no test calls a paid model.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from sovara import SovaraClient

# The test server accepts any credential.
AGENT_TOKEN = "e2e-test"


def sovara_source() -> Path | None:
    """Return the sovara checkout that runs the server, or None when there is none."""
    configured = os.environ.get("SOVARA_SOURCE_DIR")
    source = Path(configured) if configured else Path(__file__).resolve().parents[4] / "sovara"
    if (source / "tests" / "integration_backend.py").is_file():
        return source
    return None


@dataclass
class Backend:
    """A running Sovara test server."""

    url: str

    def recording(self, trace_id: str | None) -> dict[str, Any]:
        """Return the trace's stored steps, turns and recordings."""
        assert trace_id is not None
        response = httpx.get(f"{self.url}/e2e/recordings/{trace_id}", timeout=30)
        response.raise_for_status()
        return response.json()

    def client(self) -> SovaraClient:
        """Return a client for a fresh project."""
        return SovaraClient(
            project_name=f"sdk openai-agents {uuid.uuid4()}",
            base_url=self.url,
            agent_token=AGENT_TOKEN,
        )


def run_backend(source: Path) -> Iterator[Backend]:
    """Start the test server from ``source`` and stop it afterwards."""
    python = source / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    process = subprocess.Popen(
        [str(python), "-m", "tests.integration_backend"],
        cwd=source,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        # Empty when the server exits first; its error is in the output above.
        lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
        url = lines.get(timeout=120).strip()
        assert url.startswith("http://"), "The Sovara test server did not start; see its output."
        httpx.get(f"{url}/health", timeout=30).raise_for_status()
        yield Backend(url)
    finally:
        process.terminate()
        process.wait(timeout=30)


@dataclass
class ScriptedModel:
    """A Chat Completions server: it asks for the first tool offered, then answers.

    The answer for a request is ``answers[agent instructions]``. A request that offers tools
    and has no tool result yet gets a call to its first tool with ``{"input": ...}`` or
    ``{"city": "Zurich"}``.
    """

    url: str
    answers: dict[str, str] = field(default_factory=dict)
    requests: list[dict[str, Any]] = field(default_factory=list)

    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        """Return the assistant message for a request."""
        self.requests.append(body)
        messages = body["messages"]
        tools = body.get("tools") or []
        if tools and not any(message["role"] == "tool" for message in messages):
            function = tools[0]["function"]
            properties = function.get("parameters", {}).get("properties", {})
            arguments = {"input": "Zurich"} if "input" in properties else {"city": "Zurich"}
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{len(self.requests)}",
                        "type": "function",
                        "function": {"name": function["name"], "arguments": json.dumps(arguments)},
                    }
                ],
            }
        system = next(m["content"] for m in messages if m["role"] == "system")
        return {"role": "assistant", "content": self.answers[system]}


def run_model() -> Iterator[ScriptedModel]:
    """Serve a scripted model on a free local port until the test ends."""
    model: ScriptedModel

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            message = model.reply(body)
            finish = "tool_calls" if message.get("tool_calls") else "stop"
            usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            if not body.get("stream"):
                self._send(
                    "application/json",
                    json.dumps(
                        {
                            "id": "chatcmpl-1",
                            "object": "chat.completion",
                            "created": 0,
                            "model": body["model"],
                            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                            "usage": usage,
                        }
                    ),
                )
                return
            assert finish == "stop", "The scripted model streams text answers only."
            chunks = [
                {"role": "assistant", "content": message["content"]},
                {},
            ]
            events = []
            for index, delta in enumerate(chunks):
                chunk = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": "stop" if index == len(chunks) - 1 else None,
                        }
                    ],
                }
                events.append(f"data: {json.dumps(chunk)}\n\n")
            events.append("data: [DONE]\n\n")
            self._send("text/event-stream", "".join(events))

        def _send(self, content_type: str, text: str) -> None:
            data = text.encode()
            self.send_response(200)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    model = ScriptedModel(f"http://127.0.0.1:{server.server_address[1]}/v1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield model
    finally:
        server.shutdown()
        server.server_close()
