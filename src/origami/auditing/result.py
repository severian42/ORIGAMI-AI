"""A lightweight reflection unless the caller explicitly requests raw evidence."""

from dataclasses import asdict
import numpy as np
from ..portable.agent import Reflection
from .verify import verify, require, unit
from .clamp import check


def trace_check(r):
    t = r.trace
    opts = t["candidates"]
    duration = r.work["seconds"]
    require(
        type(duration) in (float, int) and np.isfinite(duration) and duration >= 0,
        "decision duration",
    )
    if "scores" not in t:
        require(
            not t["edited"]
            and t.get("reason") == "no_distinct_pair"
            and r.action in ("preserve", "abstain")
            and r.answer == (r.draft if r.action == "preserve" else ""),
            "invalid skip",
        )
        return dict(level="skipped", reason=t["reason"], answer=r.answer)
    k = len(opts)
    require(2 <= k <= 4 and len(set(opts)) == k, "candidate set")
    z, n, e = (np.asarray(t[key], float) for key in ("scores", "null_scores", "effect"))
    require(
        z.shape == n.shape == (k, k)
        and e.shape == (k,)
        and all(np.isfinite(a).all() for a in (z, n, e)),
        "scores",
    )
    c = z.mean(0) - 0.35 * n.mean(0)
    f = c + 0.4 * e / max(1.0, np.ptp(e))
    for key, x in [("balanced", z.mean(0)), ("calibrated", c), ("final_scores", f)]:
        require(
            np.shape(t[key]) == x.shape and np.allclose(t[key], x, rtol=0, atol=1e-7),
            key,
        )
    w = int(np.argmax(f))
    first = 0 if t["proposed"] else int(np.argmax(z[0]))
    require(
        t["restored"]
        and t["base"] == int(np.argmax(z[0]))
        and t["winner"] == w
        and r.draft == opts[first]
        and int(np.argmax(z[0] + e)) == t["edited_choice"],
        "decision",
    )
    require(0 <= t["strength"] <= 0.16 and t["layer"] in t["depths"], "edit bound")
    depths = t["depths"]
    mag = np.asarray(t["profile"], float)
    retained = np.asarray(t["retained"], float)
    require(
        mag.shape == retained.shape == (len(depths),)
        and np.isfinite(mag).all()
        and np.isfinite(retained).all()
        and (mag >= 0).all()
        and (retained >= 0).all(),
        "invalid site measurements",
    )
    expected = min(0.16, 1.5 * float(mag[depths.index(t["layer"])]))
    require(
        type(t["edited"]) is bool
        and t["edited"] == (expected > 1e-6)
        and t["strength"] == expected
        and (t["edited"] or not np.any(e)),
        "inconsistent edit strength",
    )
    elapsed = t["primary_seconds"]
    require(
        type(elapsed) in (float, int)
        and np.isfinite(elapsed)
        and 0 <= elapsed <= duration,
        "primary duration",
    )
    primary = t["primary_work"]
    keys = ("prefills", "edits", "prompt_tokens", "generated_tokens")
    counts = lambda d: all(type(d[n]) is int and d[n] >= 0 for n in keys)
    require(
        counts(primary)
        and counts(r.work)
        and primary["prefills"] == 2 * k + 1 + int(t["edited"]) + 2 * int(t["proposed"])
        and primary["edits"] == int(t["edited"])
        and primary["prompt_tokens"] >= primary["prefills"]
        and (t["proposed"] or primary["generated_tokens"] == 0),
        "primary work",
    )
    if "retry" not in t:
        more = t["review"]["work"] if "review" in t else dict.fromkeys(keys, 0)
        require(
            counts(more)
            and more["prefills"] == 2 * int("review" in t)
            and more["edits"] == more["generated_tokens"] == 0
            and more["prompt_tokens"] >= more["prefills"]
            and all(r.work[n] == primary[n] + more[n] for n in keys),
            "review work",
        )
    answer = "" if np.diff(np.sort(f)[-2:])[0] < 1e-7 else opts[w]
    if "review" in t:
        rev = t["review"]
        require(
            answer
            and answer != r.draft
            and rev["signal"] == "observed"
            and rev["relative_shift"] == float(e[w] - e[first])
            and len(rev["margins"]) == 2
            and np.isfinite(rev["margins"]).all()
            and rev["proposal"] == answer
            and rev["accepted"] == (sum(rev["margins"]) > 1.0e-7),
            "review",
        )
        if not rev["accepted"]:
            answer = r.draft
    require(
        answer == r.answer
        and r.action
        == ("abstain" if not answer else "preserve" if answer == r.draft else "revise"),
        "returned answer",
    )
    return dict(
        level="trace" if t["edited"] else "skipped",
        answer=r.answer,
        restoration_reported=True,
    )


def verify_overhead(m, extra, legacy):
    names = [
        "native",
        "clean",
        "edit",
        "reverse",
        "untapped_after",
        "transplant",
        "cancel",
    ]
    if not legacy:
        names.extend(["reverse_transplant", "reverse_cancel", "reverse_direct"])
    names.append("fresh")
    if m["info"]["device"] == "mlx":
        names.append("projection_trunk")
    counts = dict(
        prefills=len(names),
        prompt_tokens=len(names) * len(m["calls"][0]["ids"]),
        interventions=4 if legacy else 7,
        parameter_checks=3,
    )
    require(
        all(type(extra.get(k)) is int and extra[k] == v for k, v in counts.items()),
        "audit work mismatch",
    )
    require(
        (legacy and m["versions"]["origami"] == "1.0.0" and "passes" not in extra)
        or (not legacy and extra.get("passes") == names),
        "audit pass ledger",
    )
    require(
        set(extra)
        == set(counts) | {"total_seconds"} | (set() if legacy else {"passes"}),
        "audit work fields",
    )
    t = extra["total_seconds"]
    dt = m["result"]["work"]["seconds"]
    require(
        all(type(v) in (float, int) and np.isfinite(v) for v in [dt, t])
        and t >= dt >= 0,
        "audit duration",
    )


class AuditResult(Reflection):
    """The five Reflection fields remain safe to serialize separately from raw evidence."""

    @classmethod
    def wrap(cls, r, *, question=None, evidence=None, extra=None, legacy=False):
        obj = cls(r.answer, r.draft, r.action, r.trace, r.work)
        object.__setattr__(obj, "_question", question)
        object.__setattr__(obj, "_evidence", evidence)
        object.__setattr__(obj, "_extra", extra or {})
        object.__setattr__(obj, "_legacy", legacy)
        return obj

    def verify(self, receiver=None):
        """Recompute recorded claims. Does not check the truth of the answer."""
        report = trace_check(self)
        report.update(
            reverse_verified=False,
            overhead_verified=False,
            ledger_verified=False,
            timing="reported",
        )
        if self._evidence is None and self._extra:
            require(
                report["level"] == "skipped"
                and set(self._extra) == {"parameter_checks", "total_seconds"}
                and self._extra["parameter_checks"] == 2
                and np.isfinite(self._extra["total_seconds"])
                and self._extra["total_seconds"] >= self.work["seconds"],
                "skipped audit work",
            )
        if self._evidence is not None:
            m, a, c = self._evidence
            require(self._question == m["question"], "modified question")
            require(m["result"] == asdict(self), "modified reflection")
            report = verify(m, a)
            expected = {"transplant", "cancel", "fresh"}
            verify_overhead(m, self._extra, self._legacy)
            if not self._legacy:
                expected.update(
                    ("reverse_transplant", "reverse_cancel", "reverse_direct")
                )
            if m["info"]["device"] == "mlx":
                expected.update(("all_positions", "last_only"))
            require(set(c) == expected, "incomplete controls")
            report.update(
                level="causal",
                controls=check(a, c),
                reverse_verified=not self._legacy,
                overhead_verified=True,
                timing="reported",
                ledger_verified=not self._legacy,
            )
        if receiver is not None:
            from .control import check_receiver

            report["receiver"] = check_receiver(self, receiver)
        return report

    def inspect(self):
        """Summarize observability and distinguish controller, native and final decisions."""
        t = self.trace
        summary = dict(
            verification=self.verify(),
            draft=self.draft,
            answer=self.answer,
            action=self.action,
            work=self.work,
            audit_work=self._extra,
        )
        if "scores" not in t:
            return summary
        opts = t["candidates"]
        s = np.asarray(t["scores"])
        e = np.asarray(t["effect"])
        ties = [
            [
                opts[j]
                for j in [(i + offset) % len(opts) for offset in range(len(opts))]
                if row[j] == row.max()
            ]
            for i, row in enumerate(s)
        ]
        winners = [x[0] for x in ties]
        summary.update(
            first_read=winners[0],
            balanced=opts[int(np.argmax(t["balanced"]))],
            edited_native=opts[t["edited_choice"]] if t["edited"] else None,
            order_ties=ties,
            order_sensitive=len(set(winners)) > 1,
            order_disagreements=sum(w != winners[0] for w in winners[1:]),
            changed_from_draft=self.answer != self.draft,
            sites=[
                dict(block=l, contrast=m, retained=f, selected=l == t["layer"])
                for l, m, f in zip(t["depths"], t["profile"], t["retained"])
            ],
            order_winners=winners,
            calibrated=opts[int(np.argmax(t["calibrated"]))],
            native=opts[t["edited_choice"]],
            proposal=opts[t["winner"]] if self.action != "abstain" else "",
            label_spread=float(np.ptp(e)),
            final_movement=t["drift"][-1],
            initial_tie=int(np.count_nonzero(s[0] == np.max(s[0]))) > 1,
        )
        if self._evidence is not None:
            m, a, _ = self._evidence
            base = unit(a["clean_path"].astype(float))
            summary["trajectory"] = {
                k: np.linalg.norm(
                    unit(a[k + "_path"].astype(float)) - base, axis=1
                ).tolist()
                for k in ("edit", "reverse")
            }
        return summary

    def export_evidence(self, path):
        from .storage import export

        return export(self, path)

    def visualize(self, path=None):
        """Return offline HTML, or write a new standalone HTML file."""
        from .view import render

        return render(self, path)
