"""Loopback-only workbench. One owner and one loaded model at a time."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
import json
import secrets
from time import perf_counter
import webbrowser
from .calibrate import SAMPLE, prepare
from . import sensitivity
from .recipes import EXAMPLES, MODELS, run


def page(token="", custom=False, backend="auto", classifier=False, *, evolve_report=None):
    from origami import __version__

    from ..portable.discovery import alias_backend, installed_backends

    installed = installed_backends()
    root = files(__package__)

    def asset(name):
        return root.joinpath(name).read_text(encoding="utf-8")

    data = dict(
        localEvolution=evolve_report,
        examples=EXAMPLES,
        models=MODELS,
        available=installed,
        aliases={name: alias_backend(name, installed) for name in MODELS},
        records=json.loads(asset("examples.json")),
        refunds=json.loads(asset("refunds.json")),
        sample=SAMPLE,
        classifier=classifier,
        alerts=json.loads(asset("alerts.json")),
        evolution=json.loads(asset("evolve.json")),
        preservation=json.loads(asset("preservation.json")),
        generation=json.loads(asset("generation.json")),
        training=json.loads(asset("training.json")),
        receivers=json.loads(asset("receivers.json")),
        receiverTasks=[sensitivity.DECODER, sensitivity.CLASSIFIER],
        calibration=json.loads(asset("calibration.json")),
        preserve=json.loads(asset("preserve.json")),
        token=token,
        custom=custom,
        backend=backend,
        version=__version__,
    )
    return (
        asset("index.html")
        .replace("<!--BRAND-->", asset("brand.html"))
        .replace("/*STYLE*/", asset("workbench.css"))
        .replace(
            "/*SCRIPT*/",
            asset("workbench.js")
            .replace("/*CALIBRATION*/", asset("calibration.js"))
            .replace("/*TRAINING*/", asset("training.js") + "\n" + asset("evolve.js"))
            .replace("/*RECEIVER*/", asset("receiver.js")),
        )
        .replace(
            "WORKBENCH_DATA", json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        )
    )


def validate(data, custom, cached=(), classifier=None):
    if type(data) != dict or set(data) != {"model", "inputs"}:
        raise ValueError("Expected model and inputs")
    name, inputs = data["model"], data["inputs"]
    if not isinstance(name, str) or not (
        (name == "classifier" and classifier)
        or name in MODELS
        or name in cached
        or (name == "custom" and custom)
    ):
        raise ValueError("Choose an available local model")
    if type(inputs) != dict:
        raise ValueError("Invalid inputs")

    def check(x, n):
        if (
            not isinstance(x, str)
            or not x.strip()
            or len(x) > n
            or "<|" in x
            or "\0" in x
        ):
            raise ValueError(f"Use nonempty plain text up to {n} characters")

    if set(inputs) == {"receiver"}:
        sensitivity.prepare(inputs["receiver"], name == "classifier")
    elif name == "classifier":
        raise ValueError("The classifier is available only in Receiver lab")
    elif set(inputs) == {"calibration"}:
        prepare(inputs["calibration"])
    elif set(inputs) == {"prompt", "pairs"}:
        check(inputs["prompt"], 512)
        if type(inputs["pairs"]) != list or not 1 <= len(inputs["pairs"]) <= 6:
            raise ValueError("Use one to six pairs")
        for row in inputs["pairs"]:
            if type(row) != list or len(row) != 2:
                raise ValueError("Supply both sides of every pair")
            for x in row:
                check(x, 256)
            if row[0] == row[1]:
                raise ValueError("Each pair needs two different examples")
        if len(set(map(tuple, inputs["pairs"]))) != len(inputs["pairs"]):
            raise ValueError("Duplicate pair. Use distinct examples.")
        if any(inputs["prompt"] in row for row in inputs["pairs"]):
            raise ValueError("Probe overlaps an example. Try a held-out prompt.")
    elif set(inputs) == {"passage", "question"}:
        check(inputs["passage"], 5000)
        check(inputs["question"], 400)
    else:
        raise ValueError("Invalid operation")
    return name, inputs


class Engine:
    def __init__(self, custom=None, backend="auto", classifier=None):
        self.classifier = classifier
        self.custom = custom
        self.backend = backend
        self.cached = {}
        self.bot = None
        self.name = None

    def discover(self):
        from origami import discover_models
        from ..portable.discovery import checkpoint_key

        options = {}
        for row in discover_models():
            for backend in row["backends"]:
                key = checkpoint_key(row["path"], backend)
                self.cached[key] = row["path"], backend
                options[key] = dict(
                    name=row["name"],
                    backend=backend,
                    installed=backend in row["installed"],
                    size=row["weight_bytes"],
                )
        return options

    def close(self):
        if self.bot is not None:
            self.bot.close()
            self.bot = None
            self.name = None

    def execute(self, payload):
        from origami import autonomous

        name, inputs = validate(payload, self.custom, self.cached, self.classifier)
        started = perf_counter()
        loading = self.name != name
        if loading:
            self.close()
            path, backend = self.cached.get(
                name,
                (self.custom, self.backend) if name == "custom" else (name, "auto"),
            )
            if name == "classifier":
                from origami import from_classifier

                self.bot = from_classifier(self.classifier)
            else:
                self.bot = autonomous(
                    path,
                    download=False,
                    **({"backend": backend} if backend != "auto" else {}),
                )
            self.name = name
        ready = perf_counter()
        try:
            session = self.bot if name == "classifier" else self.bot.session
            if "receiver" in inputs:
                result = sensitivity.run(
                    session, inputs["receiver"], name == "classifier"
                )
            else:
                result = run(self.bot, inputs)
        except Exception:
            if "calibration" in inputs or "receiver" in inputs:
                self.close()
            raise
        result["timing"] = dict(
            load_seconds=ready - started if loading else 0.0,
            run_seconds=perf_counter() - ready,
        )
        info = session.info
        result["checkpoint"] = {
            k: info[k]
            for k in ("backend", "device", "depth", "layers", "dtype", "profile")
        }
        result["checkpoint"]["versions"] = info.get("versions", {})
        return result


class Workbench(ThreadingHTTPServer):
    def __init__(self, port=0, custom=None, backend="auto", classifier=None):
        self.engine = Engine(custom, backend, classifier)
        # Speculative browser connections must never block a live request.
        # Run all checkpoint operations on the same thread, including release.
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.token = secrets.token_urlsafe(32)
        self.html = page(self.token, bool(custom), backend, bool(classifier)).encode()
        super().__init__(("127.0.0.1", port), Handler)
        self.origin = "http://127.0.0.1:" + str(self.server_port)

    def server_close(self):
        super().server_close()
        if self.worker is not None:
            worker, self.worker = self.worker, None
            with worker:
                worker.submit(self.engine.close).result()

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(10)
        return conn, addr


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, status, data):
        html = isinstance(data, bytes)
        blob = data if html else json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header(
            "Content-Type",
            ("text/html" if html else "application/json") + "; charset=utf-8",
        )
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        try:
            self.wfile.write(blob)
        except (ConnectionError, TimeoutError):
            pass

    def local(self):
        return self.headers.get("Host") == "127.0.0.1:" + str(self.server.server_port)

    def do_GET(self):
        if not self.local():
            return self.respond(403, {})
        if self.path != "/":
            return self.respond(404, {})
        self.respond(200, self.server.html)

    def do_POST(self):
        if not (
            self.local()
            and self.headers.get("Origin") == self.server.origin
            and self.headers.get("X-Origami") == self.server.token
            and self.headers.get_content_type() == "application/json"
        ):
            return self.respond(403, {})
        if self.path not in ("/run", "/unload", "/discover"):
            return self.respond(404, {})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 262144:
                return self.respond(413, dict(error="Request too large"))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/discover":
                return self.respond(
                    200, self.server.worker.submit(self.server.engine.discover).result()
                )
            if self.path == "/unload":
                self.server.worker.submit(self.server.engine.close).result()
                return self.respond(200, {})
            result = self.server.worker.submit(
                self.server.engine.execute, data
            ).result()
            return self.respond(200, result)
        except ImportError as exc:
            extra = "apple" if "apple extra" in str(exc) else "hf"
            if isinstance(data, dict) and data.get("model") == "classifier":
                extra = "classifier"
            msg = f"Backend unavailable. Install the {extra} extra in this environment and restart the server. See Quick guide."
        except (FileNotFoundError, OSError):
            msg = "Local weights unavailable. Use origami model info with your folder or alias. See Quick guide."
        except RuntimeError as exc:
            msg = (
                str(exc)
                if str(exc)
                in (
                    "Restore check failed, session closed",
                    "Repeat check failed, session closed",
                )
                else "Model runtime unavailable. Check backend and memory."
            )
        except (ValueError, OverflowError) as exc:
            msg = (
                str(exc)
                if len(str(exc)) < 160 and "/" not in str(exc)
                else "Check model compatibility, input text and context length."
            )
        except Exception:
            msg = "Local inference failed. Check memory and the checkpoint format, then try again."
        self.respond(400, dict(error=msg))


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="origami ui",
        description="Open the local workbench with recorded examples and optional live inference.",
    )
    p.add_argument(
        "--port", type=int, default=0, help="Loopback port, defaults to a free port"
    )
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--model", help="Add a trusted local checkpoint folder as Custom")
    p.add_argument(
        "--export", metavar="FILE", help="Write a standalone, replay-only HTML file"
    )
    p.add_argument(
        "--backend",
        choices=["auto", "mlx", "hf"],
        default="auto",
        help="Select the backend for --model only",
    )
    p.add_argument(
        "--classifier", help="Add a local HF sequence classifier folder to Receiver lab"
    )
    args = p.parse_args(argv)
    if args.classifier:
        from pathlib import Path

        if not Path(args.classifier).expanduser().is_dir():
            p.error("Provide a trusted local sequence classifier folder")
        args.classifier = str(Path(args.classifier).expanduser().resolve())
    if args.backend != "auto" and not args.model:
        p.error("--backend requires a custom --model folder")
    if not 0 <= args.port < 65536:
        p.error("Invalid port")
    if args.model:
        from pathlib import Path

        if not Path(args.model).expanduser().is_dir():
            p.error("Supply an existing local checkpoint directory")
        args.model = str(Path(args.model).expanduser().resolve())
    if args.export:
        try:
            with open(args.export, "x", encoding="utf-8") as f:
                f.write(page())
        except OSError as exc:
            p.error(str(exc))
        return 0
    try:
        with Workbench(args.port, args.model, args.backend, args.classifier) as server:
            print(f"ORIGAMI Workbench  {server.origin}/  ·  Ctrl+C to stop", flush=True)
            if not args.no_browser:
                webbrowser.open(server.origin + "/")
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as e:
        p.error(str(e))
    return 0
