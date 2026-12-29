"""Offline, model-free example of assigning a change to its actual consumer."""

from origami.unified import receiver_change
from origami.unified.visual import shape


def same_geometry(expected, answer):
    try:
        return shape(expected) == shape(answer)
    except ValueError:
        return False


def strict(expected, answer):
    return expected == answer


if __name__ == "__main__":
    parent = '<rect width="18" height="7"/>'
    alternate = "<rect height='7' width='18' />"
    swapped = "<rect height='18' width='7' />"
    for name, checker in [("Shape", same_geometry), ("Byte match", strict)]:
        for new in (alternate, swapped):
            print(name, new, receiver_change(parent, parent, new, checker))
    print(
        "Calendar",
        receiver_change(
            "calendar.show()", "calendar.show()", "calendar.update()", strict
        ),
    )
