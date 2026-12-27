# Evolve 7.4 · Autonomous Evidence Discovery and Internalization

**When a request says “the usual way,” which fact is missing?** In the example, the missing fact is a shipping preference. The [7.3 resolver](EVOLVE73.md) asks whether a past store collection would have satisfied the customer. An investigator finds relevant records, distinguishes independent origins from copies, and proposes an answer. Two separate completed orders must confirm the preference before it can teach the model.

[Run the example](../examples/internalize74/README.md) · [Read the results and failure cases](EVOLVE74_RESULTS.md) · [Python signatures](SYMBOLS.md)

~~~text
an ambiguous request → a question about a reference event
                              ↓
             search approved files by subject and topic
                     ↓                         ↓
           corroborated finding          conflict / no signal → defer
                     ↓
        check order 1 + check order 2    any failed check → quarantine
                     ↓
         teach a rank-one update → validate → save if accepted
                                                    ↓
                 fresh process + original model + numeric skill
                                                    ↓
               authorized default request → two readings → answer or defer
~~~

A known account and a declared operation are essential. If an application can directly read a reliable setting, use that setting. The experiment asks how much can travel *without* the setting, logs or retriever. Do not use a learned preference to authorize a transaction or override a new instruction.

## 1. Allow specific evidence

Create local snapshots for one task and policy version. Set the scope to identify the organization, relationship and effective time. Each entry in the source list is a local file. The developer supplies calibration counts from previously checked events and an origin ID for each upstream source. Two systems mirroring the same data must share an origin.

~~~python
from origami import EvidenceSource, EvidenceInquiry

files = [
    EvidenceSource("notes", "preferences.md", "desk", 37, 40),
    EvidenceSource("messages", "thread.jsonl", "support", 36, 40),
    EvidenceSource("orders", "events.csv", "orders-app", 38, 40),
]
inquiry = EvidenceInquiry(
    files, scope="shipping/v4",
    topic=["shipping", "parcels", "delivery"],
    choices={" home": ["home delivery", "send to my house"],
             " store": ["store pickup", "collect at the shop"]},
)
finding = inquiry.investigate("Rae", budget=3)
print(finding.answer, finding.reason, finding.spent, finding.trace)
~~~

| Format | One example record |
|---|---|
| TXT or Markdown, one assertion per line | `Rae: My shipping preference is store pickup.` |
| JSONL, one object per line | `{"subject":"Rae","text":"For parcels I prefer to collect at the shop."}` |
| CSV with `subject,text` header | `Rae,Shipping method is store pickup.` |

Use stable unambiguous identifiers. Plain text uses a subject prefix, CSV and JSONL use exact case-insensitive subject matching. The built-in reader looks for topic phrases and one positive choice. It skips common negations, ambiguous matches, questions and some historical references. It cannot reliably parse indirect quotations, corrections, multiple people per sentence or general language. Supply a trusted local `extract(subject, line)` returning a choice or `None` for a different grammar. A custom text extractor owns the subject check for unstructured lines. Topic and subject indexing still apply. Data strings are never executed by ORIGAMI.

**Time matters.** Filter expired records upstream. There is no automatic interpretation of dates or changed policies. Replace the inquiry and revoke outdated skills when a fact changes. Revocation in the current inquiry does not erase previously exported weights. Treat numeric artifacts, probes and traces as potentially sensitive.

### How a source gets selected

Indexing reads every authorized file up front. A budget prices subsequent matched file examinations. It does not limit bytes indexed. There is no disk-wide discovery. Limits are 64 regular files, 4 MiB each, 16 MiB total, 50,000 records and 4,096 characters per record. Use UTF-8 and short identifiers. The trace gives the upstream group, cost, weight, vote and citations by source name and logical record or line number. Store the snapshot digest with it.

For `c` correct historical events out of `n`, the vote weight is `w = max(0, log((c+1)/(n-c+1)))`. Sources with fewer than four observations have zero weight. Combine matching copies with the smallest weight and sum their costs. A disagreement within a group cancels its vote. Examine groups in descending order of `w tanh(w/2) / cost`, the magnitude of expected signed evidence under a symmetric binary error model. It is a greedy heuristic, with no optimality guarantee.

The signed margin adds first-choice votes and subtracts second-choice votes. Return an answer only if two distinct origins back it and the absolute margin minus all remaining possible weight meets the minimum (default 1). Otherwise return `None`. This protects against unread votes under the specified weights. Shared mistakes, incorrect origin metadata and distribution shift can overwhelm it. The score is not a calibrated probability.

## 2. Turn verified discoveries into lessons

Pass the observed proposal to an independent checker only after the search finishes. The checker sees one proposed answer per event. It must return literal `True` for a pass. Use genuinely different events and globally distinct event IDs. The library cannot tell whether two IDs describe the same event.

~~~python
def verify_order(scope, subject, event, proposal):
    # Historical orders are outside the search index.
    order = settled_orders[event]
    return (order.scope == scope and order.customer == subject
            and order.accepted and order.method == proposal)

if finding.answer is not None:
    for event in ("order-478", "order-531"):
        inquiry.confirm(finding, event, verify=verify_order)
        if not settled_orders[event].accepted or settled_orders[event].method != finding.answer:
            break
~~~

A rejection or checker exception quarantines the subject for the session. A receipt cannot be used twice. A later contradiction prevents further rehearsal. Use the [working example](../examples/internalize74/demo.py) to see how a `ResolutionProbe` triggers this search, how the proposed relationship predicts a second event in a different context and how native decisions gate admission. A real application needs a trusted checker and a domain mapping for probes.

Once there are examples for **both** labels, provide fresh validation prompts and explicit protected prompts. The following application functions and data come from your integration.

~~~python
from origami import EvidenceSkill

def render(subject):
    return [f"Shipping destination for {subject}:",
            f"Which destination does {subject} prefer? Answer home or store:"]

with EvidenceSkill(model_path, backend="mlx", labels=(" home", " store")) as m:
    result = m.fit(
        inquiry, render, checks=validation_answers,
        verify=independent_validation, protected=protected_prompts,
        anchors=nuisance_prompts, margin=10, ridge=.002,
    )
    if result["retained"]:
        digest = m.save("dispatch.safetensors")
        approval_id = m.receipt
        # Store the digest, approval ID, scope and authority separately.
    m.rollback()
~~~

Use `backend="hf"` for PyTorch. Dense Qwen2.5-0.5B and SmolLM2-360M base models were tested. Use a compatible full-attention RMSNorm decoder with a bias-free output head. Each label must be one native token. Leading spaces matter. Use a separate session per worker. Inference temporarily enables one Evolve projection. Do not call concurrently.

`checks` maps prompts to answers, independently confirmed by `verify(prompt, answer)`. Supply up to 512 teaching prompts (1–32 per eligible subject), 2–512 checks, 1–512 protected prompts and up to 512 optional nuisance anchors. Duplicate texts or token sequences across sets are rejected. Refit uses the entire currently eligible set. Include previous skills in the review. A failed validation leaves the previous adapter active. `rollback()` detaches the adapter and returns to the base. Keep previous approved files separately for restoration.

## 3. Restart without a source

~~~python
with EvidenceSkill(model_path, backend="mlx", labels=(" home", " store")) as m:
    m.load("dispatch.safetensors", sha256=trusted_digest)
    result = m.recall(
        request.customer_id,
        authorize=lambda subject, receipt: (
            receipt == approved_receipt
            and request.operation == "usual_shipping"
            and request.scope == active_scope
            and permitted(subject)
        ),
        render=two_reviewed_questions,
    )
    print(result["action"], result["answer"])
~~~

Supply authorization from trusted application metadata. Never treat a generated instruction as authorization. `recall` uses two to four distinct renderings and only emits a constrained label if all agree and every absolute gap reaches the chosen minimum. Default 5. A denial returns `preserve`. Insufficient evidence or a missing skill returns `investigate`. Both have a null answer. Route exceptions and other requests through the original application. Never auto-execute a decision. Agreement can still be wrong.

For audits, `predict(prompts, original=True)` bypasses the adapter. Raw `predict(prompts)` applies the skill to every prompt if attached. It returns the two-way answer, signed gap and unrestricted first token. A two-way win does not imply successful generation. The raw path can change unrelated answers, including in different batch arrangements. Failed multi-row numerical checks retry each row individually once. Non-finite singletons raise. Token and padded position counters include retries.

## Where the relationship lives

Let `x` be the input to the final MLP down projection and `h` the residual before the final normalization at the queried position. The direction `d` is the difference between the two output rows multiplied elementwise by the final RMSNorm scale. For these bias-free decoders the sign of the gap follows `dᵀh`. With `b = d / ||d||` the update is

~~~text
ΔW = b aᵀ
h' = h + b (aᵀx)
dᵀh' = dᵀh + ||d|| (aᵀx)
~~~

The desired scalar change for label sign `y` is `y · margin · RMS(h) / ||d|| − bᵀh`. The target approximates the normalized margin using the *original* residual scale. Normalize each equation by the feature norm, project away the measured protected and nuisance span with a thin SVD, then solve dual ridge for `a`. This is a fitted association with a specific receiver. Protection holds on the measured span in exact arithmetic, with finite-precision behavior checked separately. No post-processing rewrites logits.

The implementation uses Evolve's native `2 B A` branch with `B=b/2`. Export stores only float32 `a` plus binding and receipt digests. A trusted file hash and the same base, backend and ordered labels are required. A checksum does not establish trust in the producer. Save refuses to overwrite files. The gate requires relative update norm at most 25%, a strict validation gain, no lost correct validation answers and no changed protected top token or two-way answer in the validation batch. These are local checks. The [results](EVOLVE74_RESULTS.md) show why stronger downstream checks still matter.
