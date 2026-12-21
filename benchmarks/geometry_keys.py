"""Reproduce the offline key-only audit with local SmolLM2 and Transformers 4.57."""

import time, json, math
from dataclasses import asdict
import numpy as np
import torch
import origami
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


def capture(model, ids, layers):
    handles = []
    q = {}

    def pre(i):
        def read(mod, args, kw):
            h = kw["hidden_states"] if "hidden_states" in kw else args[0]
            cos, sin = kw["position_embeddings"]
            z = mod.q_proj(h).view(1, len(ids), -1, mod.head_dim).transpose(1, 2)
            q[i] = apply_rotary_pos_emb(z, z, cos, sin)[0][0, 0].cpu().numpy().copy()

        return read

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
        k, v = [x[0, 0].cpu().numpy() for x in out.past_key_values[i][:2]]
        score = q[i] @ k.T / math.sqrt(k.shape[1])
        score[np.triu_indices(len(k), 1)] = -np.inf
        att = np.exp(score - score.max(1, keepdims=True))
        att /= att.sum(1, keepdims=True)
        err = float(np.max(np.abs(out.attentions[i][0, 0].numpy() - att)))
        assert err < 2e-5, err
        yield i, q[i], k, v, att, err


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    records = []
    with origami.from_pretrained("smollm2", device="cpu") as session:
        b = session._backend
        model = b.model.eval()
        model.set_attn_implementation("eager")
        guard = origami.check_cache(
            model,
            torch.tensor(
                [b.encode("The bus leaves at noon. What time does it leave?")]
            ),
        )
        for num, subject in enumerate(
            (
                "a bakery",
                "a train depot",
                "an observatory",
                "an archive",
                "a nursery",
                "a boatyard",
                "a clinic",
                "a theater",
                "a laboratory",
                "a studio",
                "a fire station",
                "a warehouse",
            )
        ):
            rng = np.random.default_rng(num + 202)
            names = rng.permutation(
                "Alex Jo Iris Lou Val Noor Finn Theo Lee Jules Hana Quinn".split()
            )
            text = f"Daily log for {subject}.\n" + "\n".join(
                f"Entry {j}: {name} delivered {rng.integers(5,77)} boxes to bay {rng.integers(1,9)}. A second shipment is expected at {8+j}:00."
                for j, name in enumerate(names)
            )
            ids = b.encode(text)[:192]
            assert len(ids) == 192
            for layer, q, k, v, att, err in capture(model, ids, [7, 23]):
                # Only the first 128 keys are addressable. No suffix salience.
                sal = att[64:128, :128].sum(0)
                shuffled = rng.permutation(sal)
                for seed in (17, 23, 41):
                    for arm, weights, mass in [
                        ("uniform", None, 0),
                        ("weighted", sal, 0),
                        ("uniform_repair", None, 0.04),
                        ("weighted_repair", sal, 0.04),
                        ("shuffled", shuffled, 0),
                    ]:
                        start = time.perf_counter()
                        pq = origami.SalienceQuantizer(
                            seed=seed, min_cell_mass=mass
                        ).fit(k[:128], weights)
                        elapsed = time.perf_counter() - start
                        report = pq.evaluate_functional_vs_geometric(
                            q[128:], k[:128], values=v[:128]
                        )
                        records.append(
                            dict(
                                context=num,
                                layer=layer,
                                seed=seed,
                                arm=arm,
                                fit_seconds=elapsed,
                                attention_check=err,
                                key_bytes=k[:128].nbytes,
                                **report,
                            )
                        )
        print(json.dumps(dict(model=session.info, guard=asdict(guard), rows=records)))


if __name__ == "__main__":
    main()
