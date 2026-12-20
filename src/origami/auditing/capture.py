"""Request-local activation witnesses and loaded parameter integrity checks."""

import hashlib, importlib.metadata, platform, time
from dataclasses import asdict
import numpy as np
from ..portable.agent import _reflect, _label_ids
from ..portable.self_review import _review
from .clamp import intervene, check, charge
from .verify import verify
from .result import AuditResult


def parameters(b):
    # Full parameter bytes on the actual device, streamed one tensor at a time.
    digest = hashlib.sha256()
    size = 0
    if hasattr(b, "torch"):
        entries = b.model.named_parameters()

        def raw(x):
            return x.detach().contiguous().reshape(-1).view(b.torch.uint8).cpu().numpy()

    else:
        from mlx.utils import tree_flatten

        entries = tree_flatten(b.engine.net.parameters())

        def raw(x):
            return np.asarray(x.reshape(-1).view(b.engine.mx.uint8))

    for name, x in entries:
        digest.update(repr((name, tuple(x.shape), str(x.dtype))).encode())
        v = raw(x)
        digest.update(v)
        size += v.nbytes
    if size == 0:
        raise ValueError("Missing parameters")
    return [size, digest.hexdigest()]


def native(b, ids):
    if hasattr(b, "torch"):
        with b.torch.inference_mode():
            out = b.model(
                input_ids=b.torch.tensor([ids], device=b.device),
                use_cache=False,
                **b.kw,
            )
            return out.logits[0, -1].float().cpu().numpy().copy()
    mx = b.engine.mx
    return np.array(b.engine.net(mx.array([ids]))[0, -1].astype(mx.float32))


class ObserveLayer:
    """Read-only proxy around a single MLX layer in the decoder's traversal."""

    def __init__(self, layer, index, visit):
        self.layer, self.index, self.visit = layer, index, visit

    def __getattr__(self, n):
        return getattr(self.layer, n)

    def __call__(self, x, *args, **kwargs):
        y = self.layer(x, *args, **kwargs)
        self.visit(self.index, x, y)
        return y


def witnessed(b, ids, site, delta, tag, data):
    # Register before the package installs its edit. Read the outgoing tensor
    # before modification and the *input* of the following block after modification.
    handles = []
    layers = b.layers
    outputs = {}

    def copy(x):
        if hasattr(b, "torch"):
            return x.detach().float().cpu().numpy().copy()
        return np.array(x.astype(b.engine.mx.float32))

    def visit(i, x, y):
        if i == site:
            data[tag + "_before"] = copy(y[0])
        if i == site + 1:
            data[tag + "_after"] = copy(x[0])
        outputs[i] = copy(y[0, -1])

    def hook(i):
        def record(_mod, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            visit(i, x, out[0] if isinstance(out, tuple) else out)

        return record

    try:
        if hasattr(b, "torch"):
            for i, layer in enumerate(layers, 1):
                handles.append(layer.register_forward_hook(hook(i), with_kwargs=True))
        else:
            b.layers = [ObserveLayer(l, i, visit) for i, l in enumerate(layers, 1)]
        op = None if delta is None else (site, delta)
        _, logits, _ = b.run(ids, (), op, 0)
        data[tag + "_logits"] = logits.copy()
        data[tag + "_path"] = np.stack([outputs[i] for i in range(1, b.depth + 1)])
    finally:
        for handle in handles:
            handle.remove()
        if not hasattr(b, "torch"):
            b.layers = layers


class Recorder:
    """Forward to the locked session. Observe its real calls without replacing methods."""

    def __init__(self, s):
        self.s = s
        self.layers = s.layers
        self._backend = s._backend
        self._ids = s._ids
        self.arrays = {}
        self.calls = []
        self.drafts = []

    @property
    def work(self):
        return self.s.work

    def _run(self, ids, edit=None, steps=0, **kwargs):
        h, z, tokens = self.s._run(ids, edit=edit, steps=steps, **kwargs)
        identifiers = list(map(int, ids))
        if steps:
            self.drafts.append(dict(ids=identifiers, tokens=list(map(int, tokens))))
        else:
            i = len(self.calls)
            depths = (*self.layers, self._backend.depth) if h else ()
            self.calls.append(
                dict(
                    ids=identifiers,
                    depths=list(depths),
                    site=None if edit is None else edit[0],
                )
            )
            if h:
                self.arrays[f"h{i}"] = np.stack([h[k][0] for k in depths])
            if edit is not None:
                self.arrays[f"delta{i}"] = np.array(edit[1])
            self.arrays[f"z{i}"] = z.copy()
        return h, z, tokens


def capture(session, q, choices, review):
    import origami

    start = time.perf_counter()
    b = session._backend
    if not (hasattr(b, "torch") or hasattr(b, "engine")):
        raise ValueError("Full audit requires a supported PyTorch or MLX decoder")
    if hasattr(b, "torch") and any(module.training for module in b.model.modules()):
        raise ValueError("Audit requires eval mode")
    if not isinstance(q, str) or not q.strip() or len(q) > 4096:
        raise ValueError("Supply a nonempty question up to 4096 characters")
    before = parameters(b)
    tap = Recorder(session)
    r = _reflect(tap, q, choices)
    if review:
        r = _review(tap, q, r)
    if not r.trace["edited"]:
        if parameters(b) != before:
            raise ArithmeticError("Parameters changed during skipped audit")
        return AuditResult.wrap(
            r,
            question=q,
            extra=dict(parameter_checks=2, total_seconds=time.perf_counter() - start),
        )
    opts = r.trace["candidates"]
    ids = tap.calls[0]["ids"]
    if len(ids) * session.width > 8_000_000:
        raise ValueError("Use a shorter prompt for full tensor evidence")
    arrays = tap.arrays
    ledger = []
    arrays["native"] = native(b, ids)
    charge(session, ids, ledger, "native")
    delta = arrays[f"delta{2*len(opts)}"]
    for name, v in (("clean", None), ("edit", delta), ("reverse", -delta)):
        witnessed(b, ids, r.trace["layer"], v, name, arrays)
        charge(session, ids, ledger, name, v is not None)
    arrays["untapped_after"] = b.run(ids, (), None, 0)[1].copy()
    charge(session, ids, ledger, "untapped_after")
    versions = dict(
        origami=origami.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
    )
    for name in ("torch", "transformers", "mlx", "mlx-lm", "tokenizers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    meta = dict(
        question=q,
        options=opts,
        info=session.info,
        versions=versions,
        review=review,
        labels=list(map(int, _label_ids(session)[: len(opts)])),
        calls=tap.calls,
        draft_calls=tap.drafts,
        result=asdict(r),
        before=before,
        after=parameters(b),
    )
    report = verify(meta, arrays)
    controls = intervene(session, meta, arrays, report, ledger=ledger)
    check(arrays, controls)
    meta["after"] = parameters(b)
    if meta["after"] != before:
        raise ArithmeticError("Parameter digest changed during causal controls")
    n = len(ledger)
    extra = dict(
        passes=ledger,
        prefills=n,
        prompt_tokens=n * len(ids),
        interventions=7,
        parameter_checks=3,
        total_seconds=time.perf_counter() - start,
    )
    result = AuditResult.wrap(
        r, question=q, evidence=(meta, arrays, controls), extra=extra
    )
    result.verify()
    return result
