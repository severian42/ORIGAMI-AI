"""Shared, torch-free, write-once adapter persistence."""

import hashlib, json, os, tempfile
from pathlib import Path
import numpy as np


def digest(values, meta):
    d = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for k, v in sorted(values.items()):
        d.update(k.encode())
        d.update(
            np.ascontiguousarray(
                v.detach().cpu().numpy() if hasattr(v, "detach") else v
            ).tobytes()
        )
    return d.hexdigest()


def write_once(path, payload):
    """Publish a complete file on the same filesystem, refusing to replace an existing one."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        if isinstance(payload, bytes):
            temp.write(payload)
        else:
            temp.writelines(payload)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
    return path


class Artifact:
    storage = "pt"

    def identifier(self):
        return digest(self.snapshot(), self.meta)

    def export(self, path, *, audit_digest=None):
        if self.storage == "pt":
            from safetensors.torch import save
        else:
            from safetensors.numpy import save

        if Path(path).suffix != ".safetensors":
            raise ValueError("Use .safetensors")
        values = self.snapshot()
        meta = dict(self.meta, identifier=digest(values, self.meta))
        if audit_digest:
            meta["audit_digest"] = audit_digest
        return write_once(path, save(values, metadata=meta))

    def load(self, path, *, audit_digest=None):
        from safetensors import SafetensorError

        try:
            return self._read_fold(path, audit_digest)
        except SafetensorError as exc:
            raise ValueError("Invalid or truncated Evolve adapter") from exc

    def _read_fold(self, path, audit_digest):
        from safetensors import safe_open

        if Path(path).stat().st_size > self.count * 4 + 1024 * 1024:
            raise ValueError("Oversized fold")
        with safe_open(path, framework=self.storage, device="cpu") as f:
            meta = f.metadata() or {}
            recorded = meta.pop("audit_digest", None)
            if audit_digest is not None and audit_digest != (recorded or ""):
                raise ValueError("Adapter differs from the audited fold or report")
            stamp = meta.pop("identifier", None)
            if meta != self.meta or set(f.keys()) != self.tensors.keys():
                raise ValueError("Wrong base, format or settings")
            values = {k: f.get_tensor(k) for k in f.keys()}
        if (
            any(
                str(v.dtype) not in ("float32", "torch.float32")
                for v in values.values()
            )
            or digest(values, meta) != stamp
        ):
            raise ValueError("Fold checksum mismatch")
        self.restore(values)
        self.audit_digest = recorded
        return stamp
