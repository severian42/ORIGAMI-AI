# Teach through verified consequences

A shipment has two deliveries of three and seven units. One report needs **2 deliveries** and another needs **10 units**. If each delivery contained one unit, either calculation would look right. Which example would you teach from?

Evolve can search a small set of examples for one where the rules give different results. You can supervise both the decision and its consequence, then remove the example and check whether a saved model can handle a new request. This workflow is experimental and opt-in.

## Try a real check locally

Run the [delivery example](../examples/consequences.py).

Run from the top level of the unpacked [11.6.0 example archive](https://github.com/severian42/ORIGAMI-AI/archive/refs/tags/v11.6.0.zip).

~~~sh
python -m pip install origami-local==11.6.0
python examples/consequences.py
~~~

Python and SQLite independently calculate the competing results. Evolve rejects a collision, picks the cheapest unambiguous case, and maps a trusted observation back to its rule. The final example uses **artificial logits** to show why getting the names right alone cannot pass. The example has no model or network dependency.

## Connect a domain

- Enumerate the actions in a stable order. Encode possible results as nonnegative integer column IDs. Use an application-defined vocabulary when outputs are strings, sets or decimals. Preserve distinctions that matter to the receiver.
- Supply immutable trials. The trusted callbacks `predict` and `verify` each receive a trial and return one result ID per action. The second callback should use an independent implementation. Both must agree for every checked trial. Give each an actual work limit.
- Call `find_witness(trials, predict=..., verify=..., cost=..., budget=32)` from `origami.evolve`. Each inspected trial calls the three functions once. Search covers at most the first 32 trials, not every imaginable example. It minimizes cost among fully separating trials, breaking ties by input order. Costs do not cap total elapsed time. A mismatch raises an exception. If every trial has a collision, the search returns `None`.
- A witness identifies a trial by zero-based `index`. Its `outcomes` encode the action-to-result map. Use `witness.resolve(observed)` to infer the action when an independent specification supplies the observed outcome. An unmatched observation returns `None`. Abstain when the reference is missing or ambiguous.

Two calculators agreeing on arithmetic cannot decide what a person intended. In the reporting study, the reference SQL supplied the intended operation. Running the operation on new values changed the form of supervision without adding an independent human label. The model did not invent or verify the task rules.

## Train an optional adapter

Use the output of your ordinary trainer or a reversible Evolve fold. Give the model two separate prompts for the same request. One asks which operation to use. The other gives the filtered values and asks for the result. Neither includes the answer. Supervise both from your verifier. The helper below is optional in a **custom** MLX or PyTorch training loop.

~~~python
from origami.evolve import consequence_loss

def lesson(operation_scores, result_scores, verified_map, base_loss, backend):
    # One aligned row per request. Keep both tensors in the gradient graph.
    link = consequence_loss(
        operation_scores, result_scores, verified_map, backend=backend
    )
    return base_loss + 0.2 * link
~~~

Use floating logits shaped `[requests, actions]` and `[requests, results]`. The CPU integer map has shape `[requests, actions]`. Its entries must be distinct **within each row** and index the result vocabulary. For three and seven units, actions count and sum map to columns 2 and 10 if the columns encode their literal integers. Backend names are `mlx`, `torch` or `hf`. Check finite losses and gradients before applying an update. Use the [backend tests](../tests/test_verified_outcomes.py) for numerical examples.

For each row let p be the softmax over operations. Gather the result logits in action order and take their softmax q. The helper averages half the sum of KL(p∥q) and KL(q∥p). Both receive gradients. Equal distributions give zero even if both are wrong. The gather also ignores out-of-map outcomes. Include supervised cross entropy over the entire result vocabulary, labels for unassisted decisions and rehearsal in `base_loss`. Check against direct training, the same examples without the auxiliary term and a shuffled control. The coefficient shown here is a study setting.

## Decide whether anything was acquired

Build each held-out family from two requests about the same subject that require different actions, rendered twice. Change the wording and the values. Ask independently for each result on the same new values. Never provide the solver with the competing request, mapping, labels, harness or a previous answer.

Use `consequence_profile` as in the [example](../examples/consequences.py). The before and after operation tensors are `[families, 2 requests, 2 presentations, actions]`. The result tensors are `[families, 2 requests, results]`. Supply the two action labels per family and one new action-to-result map per family. Align by immutable identifiers before converting to arrays. Tied winners fail.

- `missing` means the initial receiver failed to [order the actions](CONTRAST.md) in one or both presentations. It makes no claim about knowledge elsewhere in the network.
- `recovered_order` tracks the direction of the change. `mastered` requires four correct decisions and two correct results. `acquired` requires both initial failure of the ordering and final mastery.
- Count individual `lost_actions` and `lost_results` separately. Apply [independent acceptance checks](MASTERY91.md) to previous tasks before retaining any change. No helper promotes an adapter.

A two-row example might teach the constant two. Vary row counts independently of intent, change the scale of the values, and keep an unseen size for the last check. Report arithmetic separately from an easy return-all action.

## Verify the lesson before teaching it

On a single delivery of seven units, minimum, maximum, sum and average all return seven. A log of the correct answer cannot identify the intended rule. Even a reference program only establishes which calculation the program ran. Supplying a new table where the programs differ helps **if you know the intended operation still applies**.

1. Record the plausible rules and the evidence behind the original label. Check for a collision on the original inputs.
2. Find an example with different consequences. Ask the owner, a specification or an independent system for the correct result on that example. Use `resolve` only with that trusted observation.
3. If the only target comes from rerunning a guessed rule, defer teaching. Keep the alternatives available. A second implementation of the guess can verify its arithmetic while leaving its premise unsettled.

## Evidence from two local models

In a local constrained reporting experiment, adapters for LFM3-1.7B and SmolLM3-3B learned from 240 paired pages with two initializations. The test used 300 fresh pages containing two human requests per field from [WikiSQL](https://github.com/salesforce/WikiSQL). Each request was asked alone. We changed the interface and supplied new, already filtered values for the separate consequence check. These are custom splits and one-token decisions. They do not measure full SQL generation.

| Model | All four operation choices on 300 pages, before → linked | Previously unresolved pages passing all six checks | Previously correct operation answers lost in each linked run |
| --- | --- | --- | --- |
| LFM3 | 111 → 111 and 118 | 0 of 40 | 29 and 34 |
| SmolLM3 | 74 → 110 and 109 | 0 of 35 | 25 and 26 |

Correct operation choices improved on some pages. On the previously unresolved subset, even the four-choice check alone yielded zero acquisitions. A result-only average was misleading. LFM3 chose the return-all symbol on 560 or 570 of 600 requests. On the 428 numerical questions its score fell from 46 to 3 in both linked runs. Swapping the two result targets during teaching reproduced much of the aggregate rise. Varying training lengths also failed to produce strict acquisitions.

These results support using the checks to **reject a misleading improvement**. The training loss remains experimental. No adapter cleared the retention and acquisition requirements. The library keeps the original training defaults.
