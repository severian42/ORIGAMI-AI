# Did it forget, or did the answer just change?

An SVG consumer can accept two ways of writing the same rectangle. A calendar client might use a single word to decide whether to read an appointment or change it. **The receiver is the thing that uses the answer.** Its contract determines which differences matter.

[Run a two-minute example](../examples/equivalence105/demo.py) · [Qwen3-4B evidence](EQUIVALENCE105_RESULTS.md) · [Study protocol](../examples/equivalence105/PLAN.md) · [Implementation](../src/origami/unified/equivalence.py)

## Start with a real decision

Install the package with `python -m pip install origami-local==11.3.0`. You can audit saved outputs offline without model weights. Keep your grader narrow, deterministic and independent of the model. Never execute generated code to compare strings.

~~~python
from origami.unified import receiver_change, receiver_family

def calendar_call(expected, actual):
    return expected == actual.strip()

read, edit = "calendar.show()", "calendar.update()"
print(receiver_change(read, read, read + " ", calendar_call))  # equivalent
print(receiver_change(read, read, edit, calendar_call))        # forgotten

# Ask for a read, an edit, then both again in different words.
target = [read, edit, read, edit]
parent = [read, edit, read, read]
candidate = [read + " ", edit, edit, edit]
audit = receiver_family(target, parent, candidate, calendar_call)
print(audit["changes"])   # equivalent, retained, forgotten, gained
print(audit["reversed"])  # [2]
~~~

Both versions get three right. The updated assistant recovered an edit and broke a read. If the read was an existing permission boundary, average accuracy would conceal a release blocker.

`receiver_change` checks the **same target** against two answers. It returns `retained` for identical successes, `equivalent` for different successes, `forgotten` for a lost success, `gained` for a new one and `unresolved` for two failures. Missing output fails. A checker must return a Python boolean. A matched string that was wrong both times earns no credit. A loss describes one request under a particular decoder and checker. It cannot establish that knowledge vanished from the weights.

`receiver_family` adds a stricter offline test. Give it three aligned lists of length four and the checker. For each answer it checks which of the four targets would accept it. Only the signatures `1010` and `0101` count for their respective sides. Incompatible reference labels raise an error. An answer accepted on both sides appears under `ambiguous`. A signature for the opposite side appears under `reversed`. Indices start at zero. The result also gives `lost`, `gained`, `complete_before` and `complete_after`. Use this extra check to audit a permissive parser. It does not participate in the 10.5 checkpoint ranking.

## Turn it on during consolidation

Use `python -m pip install 'origami-local[apple]==11.3.0'` or `python -m pip install 'origami-local[hf]==11.3.0'` from this checkout. Start with a [completed run](UNIFIED.md), its [verified six-skill or custom parent](ADAPTIVE_CONSOLIDATION.md) and the [panel format](HOMEOSTASIS102.md#what-goes-in-panels). The parent argument is a pair of the adapter directory and its separately stored manifest digest. Provide `teach`, `development`, `audit`, `transfer`, and `protected` through panels. Include trusted checkers and their version if the parent uses them.

~~~python
from origami.unified import ReceiverVerification

def learn(run, parent, panels, private_review):
    result = run.consolidate(
        **panels,
        parent=parent,
        initialization="inherit",
        policy="relational",
        windows=ReceiverVerification(
            checks_per_step=6, max_generations=256, max_examples=4096
        ),
        epochs=3, max_updates=36, seconds=900,
    )
    result.write_report(private_review)
    print("Nominated step", result.selected_step, "qualified", result.passed)
    print("Fixed probe work", result.capability_work())
    for s in result.equivalence_history():
        if s["nominated"]:
            print(s["step"], s["checked"], s["equivalent"], s["old_lost"])
    return result
~~~

Use one inherited adapter and at least one new skill. Configure budgets for your own course. In development and transfer, group the opposing requests as A, B, A again, B again. Preserve real intent across the presentations and keep scenarios separate across splits. An exact checker is the default. Supply a schema or application-specific checker for alternative encodings. A grader that accepts both opposite reference answers fails validation. A permissive grader can still be fooled by untested strings.

## What happens inside

1. Greedily generate the parent's answers. Protect its actual successes, even if a canonical token was tied or the model chose another valid spelling.
2. At each eligible state, measure every development answer under its correct prefix. Keep the smallest correct-token logit minus the best competing logit, plus mean token cross-entropy. These signals are estimates of what the model will generate.
3. Spend the bounded decode allowance first on protected answers with nonpositive margins, then those within one positive logit, then the remaining rows. Within each tier take the smallest absolute margin, then skill name and row number. Generate from prompts alone, one at a time. Apply the checker. On these rows the verdict replaces the margin sign. Leave the original loss and margins intact.
4. Rank by fewest estimated old losses, then the weakest new skill's fraction of complete families, complete families overall, correct answers, preserved margin, weakest and average support and lower development loss. Margin tie scores remain canonical. Restore the nominee, decode **all** development answers, and resume training from the true endpoint. Use the existing common development rank across epoch nominees. The selector resolves ties, then the earliest winner survives.
5. Check audit, protected capabilities and transfer once. The tracker cannot waive a veto. Keep the parent on rejection. Independently confirm qualified output with realistic unseen inputs before switching your live client.

Use `selector="validation_loss"` for lowest fixed development loss or `"training_loss"` for lowest next-batch loss. These controls collect the same checks and ignore them for nomination. The default `"receiver"` uses them. The optional `"global_validation_loss"` uses the single minimum over all eligible states and skips reranking the epoch nominees. The independent gates still apply. Ordinary consolidation remains unchanged unless you supply a selector.

## Budget and audit

For E epochs of S steps and D development rows, S must be at least two. The last update in each epoch has no next-batch measurement. All selectors consider the same E × (S − 1) interiors. Budget D × (1 + E × (S − 1)) example reads and checks_per_step × E × (S − 1) additional decodes. The latter limit excludes parent and nominee panels, application gates and final observations. Each budget is at most 65,536 and a check cannot request more rows than the panel contains. Use the existing update cap and timeout too.

- `capability_history()` combines checks and estimates. Compare `old_lost` with full nominee `generated_old_lost`.
- `equivalence_history()` counts only rows actually decoded at the step. `old_lost` here is restricted to those old rows. `cleared_alerts` and `new_alerts` compare these verdicts to the current margin sign on former successes. Repeated checks are correlated. The unqueried rows are still estimates.
- `capability_work()` counts the fixed reads. Sum `decode_positions` in the equivalence history for additional decoding. Both are included in the workload, so do not add them a second time.
- `capability_calibration()` retains the 10.4 raw-margin diagnostic. The [study diagnostic](../examples/equivalence105/diagnose.py) compares it with corrected estimates on fully generated nominees.
- Keep raw traces and answer keys private. Decision replay checks the digest, selection, query identities, graded outputs, nominee agreement and budgets. It cannot independently authenticate unobserved model computation. Cold replay separately checks served outputs.
