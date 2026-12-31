"""Recover two recurrence rules from an offline, artificial calendar export."""

from origami.evolve import discover_lesson, select_lessons


# Synchronized clocks. At the start both series show 09:00 and 14:00.
# Later the second office is six hours ahead. Times are expressed in hours.
PROBES = {
    "west": {"next week": [9, 14], "April": [9, 15]},
    "east": {"next week": [9, 14], "April": [8, 14]},
}
CHECKS = {"west": {"June": [9, 15]}, "east": {"June": [8, 14]}}


def investigate(occurrences, audit):
    return discover_lesson(
        PROBES,
        CHECKS,
        observe=occurrences.__getitem__,
        confirm=audit.__getitem__,
        budget=2,
    )


if __name__ == "__main__":
    west = investigate({"April": [9, 15]}, {"June": [9, 15]})
    east = investigate({"April": [8, 14]}, {"June": [8, 14]})
    changed = investigate({"April": [8, 14]}, {"June": [9, 15]})
    for lesson in (west, east, changed):
        print(lesson.discovery, lesson.confirmation, lesson.status, lesson.rule)
    assert west.verified and east.verified and not changed.verified

    # Illustrative pre-training scores. In a real job measure each prompt alone.
    # The action vocabulary is [later, earlier]. The answers are the two
    # movements just observed, in the same order as the evidence records.
    scores = [[[2.0, 0.0], [2.0, 0.0]], [[2.0, 0.0], [2.0, 0.0]]]
    result_scores = [[1.0, 0.0], [1.0, 0.0]]
    chosen = select_lessons(
        evidence=[(west, east), (west, changed)],
        strata=["clock change", "rescheduled event"],
        actions=[scores, scores],
        results=[result_scores, result_scores],
        answers=[[0, 1], [0, 1]],
        outcomes=[[0, 1], [0, 1]],
        limit=2,
    )
    print("Eligible practice indexes", chosen)
    assert chosen == (0,)
