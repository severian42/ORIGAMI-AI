"""Opt-in local device and cold replay checks. No checkpoint downloads."""

from importlib.util import find_spec
from pathlib import Path
from time import perf_counter

from ..episodes import assess, generate
from ..job import DEFAULTS, _key, _open, _writer
from ...portable.discovery import _inspect
from . import ledger, reporting


def doctor(backend, model=None):
    """Distinguish missing extras, device initialization and checkpoint layout."""
    if backend not in ("mlx", "hf"):
        raise ValueError("Choose mlx or hf")
    extra = "apple" if backend == "mlx" else "hf"
    packages = (
        ("mlx", "mlx_lm", "tokenizers", "safetensors")
        if backend == "mlx"
        else ("torch", "transformers", "safetensors")
    )
    missing = [v for v in packages if find_spec(v) is None]
    result = dict(backend=backend, ok=False, stage="packages", missing=missing)
    if missing:
        return dict(
            result, message=f"Install origami-local[{extra}] in this Python environment"
        )
    result["stage"] = "device"
    try:
        if backend == "mlx":
            import mlx.core as mx

            if not mx.metal.is_available():
                raise RuntimeError("No Metal device")
            with mx.stream(mx.gpu):
                mx.eval(mx.ones((2,)) + 1)
            result["device"] = "Metal"
        else:
            import torch

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available() else "cpu"
            )
            torch.ones(1, device=device).sum().item()
            result["device"] = device
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        hint = (
            "Check Metal access in a GPU-enabled process and MLX binary compatibility"
            if backend == "mlx"
            else "Check the PyTorch build and accelerator permissions"
        )
        return dict(result, message=f"Packages found. {hint}. {exc}")
    if model is not None:
        result["stage"] = "checkpoint"
        try:
            path = Path(model).expanduser()
            if backend not in (_inspect(path) or {}).get("backends", []):
                raise ValueError(
                    "Missing or incompatible local config, tokenizer or safetensors layout"
                )
            with _open(str(path), backend, DEFAULTS) as net:
                result["profile"] = net.profile
        except (
            ImportError,
            RuntimeError,
            ValueError,
            OSError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            return dict(
                result,
                message=f"Device initialized. Check the local checkpoint, model family and default size limit. {exc}",
            )
    return dict(
        result,
        ok=True,
        stage="ready",
        message="Run runtime inspect with your course to check its budget and context",
    )


def shape_check(call, prompts, expected):
    """Compare public request forms and qualify exact answers, including abstentions."""

    def differences(got):
        return [
            i + 1 for i, (a, b) in enumerate(zip(got, single, strict=True)) if a != b
        ]

    single = [call([p])[0] for p in prompts]
    mixed = []
    repeated = []
    reverse = []
    for start in range(0, len(prompts), 16):
        block = prompts[start : start + 16]
        mixed.extend(call(block))
        reverse.extend(reversed(call(block[::-1])))
        twice = call([p for p in block for _ in range(2)])
        for i, (a, b) in enumerate(zip(twice[::2], twice[1::2], strict=True)):
            if a != b or a != single[start + i]:
                repeated.append(start + i + 1)
    changes = dict(
        qualification=differences(expected),
        mixed=differences(mixed),
        reversed=differences(reverse),
        repeated=repeated,
    )
    return dict(passed=not any(changes.values()), rows=len(single), changed=changes)


def audit(runtime, course, *, bundle=None, sha256=None, required=None):
    """Replay one course against live routes and optionally a separately loaded bundle."""
    if (bundle is None) != (sha256 is None):
        raise ValueError("Pass bundle and sha256 together")
    started = perf_counter()
    result = {}
    run = _key([course.fingerprint, course.versions])
    with runtime.serve(required=required) as ask:
        runtime.verify(course)
        state, entries = ledger.load(runtime.root)
        skills = {s["name"]: s for s in course.spec["skills"]}
        selected = {
            k: entries[v]
            for k, v in state["active"].items()
            if entries[v]["run"] == run
        }
        if required is not None and not set(required) <= selected.keys():
            raise ValueError("Every required revision must belong to this course")
        if not selected:
            raise ValueError("No active revisions for this course")

        def replay(reader):
            return {
                name: shape_check(
                    lambda p: reader(name, p),
                    [r["prompt"] for r in skills[name]["test"]],
                    event["candidate"]["outputs"],
                )
                for name, event in selected.items()
            }

        result["live"] = replay(ask)
    if bundle is not None:
        with runtime.open_bundle(
            runtime.model, bundle, sha256=sha256, required=list(selected)
        ) as ask:
            result["bundle"] = replay(ask)
    return dict(
        passed=all(v["passed"] for routes in result.values() for v in routes.values()),
        revisions={k: state["active"][k] for k in selected},
        checks=result,
        seconds=perf_counter() - started,
    )


def foundation(runtime, course):
    """Post-selection control. Replay the first approved native lesson from this course."""
    started = perf_counter()
    with _writer(runtime.root):
        runtime.verify(course)
        state, entries = ledger.load(runtime.root)
        run = _key([course.fingerprint, course.versions])
        lessons = [(k, v) for k, v in entries.items() if v["run"] == run]
        key, first = lessons[0]
        if first["method"] != "native" or not first["approved"]:
            raise ValueError("No approved native foundation for the first skill")
        binding = state["binding"]
        if runtime.backend not in ("auto", binding["backend"]):
            raise ValueError("Wrong backend")
        rows = []
        with _open(runtime.model, binding["backend"], binding["settings"]) as net:
            net._runtime_single = True
            if net.profile != binding["base"]:
                raise ValueError("Wrong base model")
            for (revision, event), skill in zip(
                lessons, course.spec["skills"], strict=True
            ):
                name = skill["name"]
                check = course.verifiers.get(name)
                prompts = [r["prompt"] for r in skill["test"]]

                def score(outputs):
                    return assess(skill, skill["test"], outputs, check)

                frozen = score(generate(net, prompts, original=True))
                initial = score(ledger.predict(runtime.root, net, first, prompts))
                active = state["active"].get(name) == revision
                selected = (
                    score(ledger.predict(runtime.root, net, event, prompts))
                    if active
                    else None
                )
                if selected and selected != event["candidate"]:
                    raise RuntimeError(f"Qualification answers changed for {name}")
                rows.append(
                    dict(
                        skill=name,
                        revision=revision,
                        n=len(prompts),
                        frozen=frozen["correct"],
                        foundation=initial["correct"],
                        active=selected["correct"] if selected else None,
                        vs_foundation=(
                            reporting.transitions(initial, selected)
                            if selected
                            else None
                        ),
                    )
                )
            return dict(
                foundation=key,
                lessons=rows,
                work=dict(net.work),
                seconds=perf_counter() - started,
                scope="post-selection on qualification prompts, no new training",
            )
