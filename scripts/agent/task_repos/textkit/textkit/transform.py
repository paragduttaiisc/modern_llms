import re

SMALL_WORDS = {"a", "an", "and", "the", "of", "in", "on", "to", "for"}


def slugify(text: str, sep: str = "-") -> str:
    text = re.sub(r"[^a-z0-9]+", sep, text.lower())
    return text.strip(sep)


def title_case(text: str) -> str:
    out = []
    for i, w in enumerate(text.split()):
        if i > 0 and w.lower() in SMALL_WORDS:
            out.append(w.lower())
        else:
            out.append(w[:1].upper() + w[1:].lower())
    return " ".join(out)


def wrap(text: str, width: int) -> list[str]:
    if width < 1:
        raise ValueError("width must be positive")
    lines, current = [], ""
    for w in text.split():
        if not current:
            current = w
        elif len(current) + 1 + len(w) <= width:
            current += " " + w
        else:
            lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines


def truncate(text: str, limit: int, suffix: str = "...") -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - len(suffix), 0)] + suffix
