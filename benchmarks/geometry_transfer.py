"""Exploratory grouped-query replication. Use Transformers 4.57, no downloads."""

import json, math, sys, time
import numpy as np
import torch
import origami
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def contexts():
    for seed in range(8):
        rng = np.random.default_rng(850 + seed)
        lines = []
        for i in range(34):
            a, b, c = rng.choice(
                "cedar oak fir spruce willow ash elm poplar beech birch alder pine".split(),
                3,
                replace=False,
            )
            n = int(rng.integers(1, 100))
            lines.append(
                [
                    f"def {a}_{i}({b}):\n    return {b} * {n} + {i}",
                    f"{a} asked, 'Is {b} still waiting?'\n{c} replied, 'I saw {b} near the bridge.'",
                    f"Evaluate ({n} + {i}) times 3. Result: {(n+i)*3}.",
                    f"The {a} stands just north of the {b}, and the {c} is beyond the river.",
                ][seed % 4]
            )
        yield seed, "\n".join(lines)


def capture(model, ids, layers):
    queries = {}

    def pre(i):
        def read(mod, args, kw):
            h = kw["hidden_states"] if "hidden_states" in kw else args[0]
            cos, sin = kw["position_embeddings"]
            z = mod.q_proj(h).view(1, len(ids), -1, mod.head_dim).transpose(1, 2)
            queries[i] = apply_rotary_pos_emb(z, z, cos, sin)[0][0].cpu().numpy()

        return read

    handles = []
    try:
        for i in layers:
            handles.append(
                model.model.layers[i].self_attn.register_forward_pre_hook(
                    pre(i), with_kwargs=True
                )
            )
        out = model(
            input_ids=torch.tensor([ids]),
            use_cache=True,
            output_attentions=True,
            logits_to_keep=1,
        )
    finally:
        for h in handles:
            h.remove()
    for i in layers:
        keys, values = [x[0].cpu().numpy() for x in out.past_key_values[i][:2]]
        for g, q in enumerate(np.split(queries[i], len(keys))):
            att = out.attentions[i][0, g * len(q) : (g + 1) * len(q)].numpy()
            yield i, g, q, keys[g], values[g], att


def attention(score):
    x = np.exp(score - score.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


@torch.no_grad()
def main(name):
    torch.set_num_threads(4)
    rows = []
    with origami.from_pretrained(name, device="cpu") as m:
        b = m._backend
        b.model.set_attn_implementation("eager")
        for num, text in contexts():
            ids = b.encode(text)[:192]
            assert len(ids) == 192
            for i, g, q, k, v, att in capture(b.model, ids, [x - 1 for x in m.layers]):
                sal = att[:, 64:128, :128].sum((0, 1))
                first = np.ones(128)
                first[0] = 128
                sink = np.ones(128)
                sink[sal.argmax()] = 128
                shuffled = np.random.default_rng(222 + num).permutation(sal)
                k, v = k[:128], v[:128]
                q = q[:, 128:].reshape(-1, k.shape[1]).astype(float)
                full = q @ k.T
                truth = full.argmax(1)
                scale = math.sqrt(q.shape[1])
                orig = attention(full / scale)
                direct = att[:, 128:, :128].reshape(-1, 128)
                err = np.max(np.abs(orig - direct / direct.sum(-1, keepdims=True)))
                assert err < 2e-5, err
                actual = orig @ v
                for label, w in [
                    ("uniform", None),
                    ("weighted", sal),
                    ("shuffled", shuffled),
                    ("first", first),
                    ("sink", sink),
                ]:
                    start = time.perf_counter()
                    codec = origami.SalienceQuantizer(seed=17).fit(k, w)
                    packet = codec.pack(k)
                    fit = time.perf_counter() - start
                    scores = codec.scores(q, packet)
                    assert np.allclose(scores, q @ codec.unpack(packet).T, atol=1e-9)
                    approx = attention(scores / scale) @ v
                    ties = scores == scores.max(1, keepdims=True)
                    frac = ties[np.arange(len(q)), truth] / ties.sum(1)
                    nonzero = truth != 0
                    rows.append(
                        dict(
                            arm=label,
                            context=num,
                            layer=i,
                            group=g,
                            n=len(q),
                            max_err=float(err),
                            fit=fit,
                            first=int((truth == 0).sum()),
                            sink=int((truth == sal.argmax()).sum()),
                            hits=int((truth == scores.argmax(1)).sum()),
                            fractional=float(frac.sum()),
                            other=float(frac[nonzero].sum()),
                            ties=int((ties.sum(1) > 1).sum()),
                            out_error=float(
                                np.linalg.norm(actual - approx) / np.linalg.norm(actual)
                            ),
                        )
                    )
        print(json.dumps(dict(name=name, model=m.info, rows=rows)))


if __name__ == "__main__":
    main(sys.argv[1])
