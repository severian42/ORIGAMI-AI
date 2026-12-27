"""Live Workbench. One pre-bound job, loopback only, no user-supplied file paths."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, secrets, threading
from ..evolve.job_cli import summary


def server(job, model, out, backend="auto", prior=None, port=0):
    token = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(24)
    content = (
        Path(__file__)
        .with_name("jobs.html")
        .read_text()
        .replace("@TOKEN@", token)
        .replace("@NONCE@", nonce)
        .encode()
    )
    lock = threading.Lock()
    worker = ThreadPoolExecutor(max_workers=1)
    result = {"busy": False, "response": None, "error": None}
    out = Path(out)

    def execute(op, data):
        try:
            if op in ("check", "next", "run"):
                n = job.status(out)["completed"] + 1 if op == "next" else None
                answer = job.run(
                    model,
                    out=out,
                    backend=backend,
                    preflight=op == "check",
                    prior=prior,
                    pause_after=n,
                )
                if answer["status"] in ("accepted", "blocked"):
                    answer = summary(job, out)
            elif op == "verify":
                answer = summary(job, out)
            elif op == "archive":
                answer = dict(
                    directory="history", parents=job.archive(out, out / "history")
                )
            elif op == "export":
                answer = dict(
                    directory="approved", routes=job.export(out, out / "approved")
                )
            elif op == "ask":
                with job.serve(model, out) as run:
                    answer = dict(answer=run(data.get("skill"), [data["prompt"]])[0])
            else:
                job.route(out, data["skill"], enabled=op == "enable")
                answer = summary(job, out)
            with lock:
                result.update(busy=False, response=answer, error=None)
        except Exception as err:
            with lock:
                result.update(busy=False, response=None, error=str(err))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data, kind="application/json"):
            blob = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(blob)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self):
            if self.headers.get("Host") != host or self.path != "/":
                return self.reply(403, {})
            self.reply(200, content, "text/html")

        def do_POST(self):
            if (
                self.path != "/command"
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("X-Job") != token
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.reply(403, {})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Message size")
                data = json.loads(self.rfile.read(size))
                op = data["op"]
                if op == "status":
                    with lock:
                        return self.reply(
                            200, dict(result, job=job.status(out), backend=backend)
                        )
                if op not in (
                    "next",
                    "run",
                    "verify",
                    "check",
                    "enable",
                    "disable",
                    "ask",
                    "export",
                    "archive",
                ):
                    raise ValueError("Unknown command")
                with lock:
                    if result["busy"]:
                        return self.reply(409, dict(error="Job is busy"))
                    result.update(busy=True, response=None, error=None)
                    worker.submit(execute, op, data)
                return self.reply(202, {"queued": True})
            except (ValueError, KeyError, TypeError, RecursionError, OSError) as err:
                return self.reply(400, dict(error=str(err)))

    class Workbench(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            worker.shutdown(wait=True)

    http = Workbench(("127.0.0.1", port), Handler)
    host = "127.0.0.1:" + str(http.server_port)
    return http


def serve(job, model, out, backend, prior, port):
    with server(job, model, out, backend, prior, port) as http:
        print(
            f"Open http://127.0.0.1:{http.server_port}/   Ctrl-C to close after active work",
            flush=True,
        )
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
