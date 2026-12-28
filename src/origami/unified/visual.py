"""A deliberately small SVG outcome checker. No rendering or external resources."""

import re


def shape(text):
    """Accept one bounded integer circle or rectangle at the default origin."""
    if not isinstance(text, str) or len(text) > 256:
        raise ValueError("Expected one short SVG element")
    match = re.fullmatch(
        r"""\s*<(circle|rect)((?:\s+(?:r|width|height)\s*=\s*(?:"[0-9]{1,4}"|'[0-9]{1,4}'))+)\s*/>\s*""",
        text,
    )
    if not match:
        raise ValueError("Unsupported SVG syntax")
    tag, attrs = match.groups()
    pairs = re.findall(r"""([a-z]+)\s*=\s*['"]([0-9]+)['"]""", attrs)
    fields = {k: int(v) for k, v in pairs}
    if (
        len(fields) != len(pairs)
        or set(fields) != ({"r"} if tag == "circle" else {"width", "height"})
        or not all(0 < v <= 4096 for v in fields.values())
    ):
        raise ValueError("Invalid shape attributes")
    return tag, tuple(sorted(fields.items()))
