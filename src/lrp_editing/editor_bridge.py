"""Use the same bounded editing tools with an externally orchestrated editor agent.

This is a local Unix-socket transport, not an OpenAI API response simulator.
The caller is responsible for selecting the actual editor model and reasoning effort.
"""

import argparse
import json
import socket
import socketserver
import tempfile
import time
from pathlib import Path

from .agent import EditorResult
from .config import EditorConfig, load_config
from .io import append_jsonl, canonical_json, write_json
from .prompts import system_prompt
from .tools import EditingTools

MAX_REQUEST_BYTES = 4 * 1024 * 1024


class LocalToolEditor:
    def __init__(
        self, config: EditorConfig, session: Path, socket_root: Path, timeout_seconds: float = 3600
    ):
        self.config = config
        self.session = session.resolve()
        self.socket_root = socket_root.resolve()
        self.timeout_seconds = timeout_seconds

    def run(self, content: list[dict], tools: EditingTools, transcript: Path) -> EditorResult:
        if self.session.exists():
            raise FileExistsError(f"Session descriptor already exists: {self.session}")
        self.socket_root.mkdir(parents=True, mode=0o700, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="edit-", dir=self.socket_root))
        address = directory / "rpc.sock"
        if len(str(address).encode()) >= 104:
            directory.rmdir()
            raise ValueError("Unix socket path is too long; choose a shorter socket_root")
        state = {"finished": False, "summary": "", "failure": None}
        descriptor = {
            "transport": "copilot_subagent_local_tools",
            "requested_model": self.config.model,
            "requested_reasoning_effort": self.config.reasoning_effort,
            "socket": str(address),
            "status": "ready",
            "run_dir": str(transcript.parent),
            "system_prompt": system_prompt(self.config),
            "prompt_template": self.config.prompt_template,
            "user_content": content,
            "tools": tools.schemas,
            "limits": tools.budget_status(),
            "round_limit_note": "Agent turns are not observable; tool/pass budgets are enforced.",
        }

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.request.settimeout(30)
                raw = self.rfile.readline(MAX_REQUEST_BYTES + 1)
                try:
                    if len(raw) > MAX_REQUEST_BYTES:
                        raise ValueError("Request exceeds size limit")
                    request = json.loads(raw)
                    if not isinstance(request, dict):
                        raise ValueError("Request must be an object")
                    action = request.get("action")
                    if action == "call":
                        name, arguments = request.get("tool"), request.get("arguments")
                        append_jsonl(
                            transcript,
                            {"event": "tool_request", "name": name, "arguments": arguments},
                        )
                        result = tools.dispatch(name, arguments)
                        append_jsonl(
                            transcript, {"event": "tool_result", "name": name, "result": result}
                        )
                    elif action == "finish":
                        summary = request.get("summary")
                        if not isinstance(summary, str) or not summary.strip():
                            raise ValueError("A final explanation is required")
                        if len(summary) > 32000:
                            raise ValueError("Final explanation exceeds size limit")
                        tools.dataset.assert_unchanged()
                        state.update(finished=True, summary=summary)
                        result = {"ok": True, "message": "Candidate submitted for host evaluation"}
                    else:
                        raise ValueError("Action must be call or finish")
                except (ValueError, TypeError, KeyError) as error:
                    result = {"ok": False, "error": str(error)}
                except Exception as error:
                    state.update(finished=True, failure=error)
                    result = {"ok": False, "fatal": True, "error": str(error)}
                    append_jsonl(transcript, {"event": "fatal_tool_error", **result})
                self.wfile.write((canonical_json(result) + "\n").encode())

        append_jsonl(transcript, {"event": "start", **descriptor})
        try:
            with socketserver.UnixStreamServer(str(address), Handler) as server:
                address.chmod(0o600)
                server.timeout = 1
                write_json(self.session, descriptor)
                print(f"EDITOR_READY {self.session}", flush=True)
                deadline = time.monotonic() + self.timeout_seconds
                while not state["finished"]:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("External editor did not finish within the time budget")
                    server.handle_request()
            if state["failure"] is not None:
                raise state["failure"]
            result = EditorResult(
                "completed", state["summary"], None, tools.tool_calls, tools.forward_passes
            )
            append_jsonl(transcript, {"event": "finished", **result.to_dict()})
            descriptor.update(status="completed", result=result.to_dict())
            write_json(self.session, descriptor)
            return result
        except Exception as error:
            descriptor.update(status="failed", error_type=type(error).__name__)
            write_json(self.session, descriptor)
            raise
        finally:
            address.unlink(missing_ok=True)
            directory.rmdir()


def request(session: Path, payload: dict, timeout: float = 900) -> dict:
    descriptor = json.loads(session.read_text())
    if descriptor.get("status") != "ready":
        raise ValueError(f"Editor session is not ready: {descriptor.get('status')}")
    raw = (canonical_json(payload) + "\n").encode()
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("Request exceeds size limit")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(descriptor["socket"])
        client.sendall(raw)
        with client.makefile("rb") as stream:
            response = stream.readline()
    if not response:
        raise RuntimeError("Tool server disconnected without a response")
    return json.loads(response)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    serve = subcommands.add_parser("serve")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--case-id", required=True)
    serve.add_argument("--session", type=Path, required=True)
    serve.add_argument("--socket-root", type=Path, default=Path(".editor-ipc"))
    serve.add_argument("--timeout-seconds", type=float, default=3600)
    serve.add_argument("--cpu-threads", type=int, default=4)
    call = subcommands.add_parser("call")
    call.add_argument("--session", type=Path, required=True)
    call.add_argument("--tool", required=True)
    call.add_argument("--arguments", default="{}")
    finish = subcommands.add_parser("finish")
    finish.add_argument("--session", type=Path, required=True)
    finish.add_argument("--summary", required=True)
    context = subcommands.add_parser("context")
    context.add_argument("--session", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "serve":
        import torch

        from .pipeline import Pipeline

        if args.cpu_threads < 1 or args.timeout_seconds <= 0:
            parser.error("CPU threads and timeout must be positive")
        torch.set_num_threads(args.cpu_threads)
        config = load_config(args.config)
        editor = LocalToolEditor(
            config.editor, args.session, args.socket_root, args.timeout_seconds
        )
        result = Pipeline(config, editor=editor).run(case_ids=[args.case_id])
    elif args.command == "context":
        result = json.loads(args.session.read_text())
    elif args.command == "call":
        result = request(
            args.session,
            {"action": "call", "tool": args.tool, "arguments": json.loads(args.arguments)},
        )
    else:
        result = request(args.session, {"action": "finish", "summary": args.summary})
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
