"""Turn segmented documents into training windows with cut positions."""

from dataclasses import dataclass, replace

NONE, PARAGRAPH, SECTION = 0, 1, 2


@dataclass(frozen=True)
class Unit:
    text: str
    cut_before: int
    heading: bool = False


def doc_units(blocks):
    """Convert (text, is_heading) blocks into units.

    A heading gets a section cut before it and no cut after it, so it stays with its
    section. The first unit of a document marks a section cut (document boundary).
    """
    units = []
    for i, (text, heading) in enumerate(blocks):
        if i == 0:
            cut = SECTION
        elif heading:
            cut = NONE if blocks[i - 1][1] else SECTION
        else:
            cut = NONE if blocks[i - 1][1] else PARAGRAPH
        units.append(Unit(text, cut, heading))
    return units


class Packer:
    """Greedily group units into windows of at most `budget()` tokens.

    `budget` is called for each new window, so window sizes can vary.
    """

    def __init__(self, budget):
        self.budget = budget
        self._reset()

    def _reset(self):
        self.units, self.tags, self.size, self.limit = [], [], 0, self.budget()

    def add(self, unit, n_tokens, tag=None):
        """Add a unit. Returns (units, tags) of the finished window, or None."""
        done = None
        if self.units and self.size + n_tokens > self.limit:
            done = (self.units, self.tags)
            self._reset()
        self.units.append(unit)
        self.tags.append(tag)
        self.size += n_tokens
        return done


def render(units, sep=" "):
    """Join units into one string. Returns (text, cut_pos, cut_level)."""
    parts, cut_pos, cut_level, pos = [], [], [], 0
    for i, unit in enumerate(units):
        if i > 0:
            if unit.cut_before:
                cut_pos.append(pos)
                cut_level.append(unit.cut_before)
            parts.append(sep)
            pos += len(sep)
        parts.append(unit.text)
        pos += len(unit.text)
    return "".join(parts), cut_pos, cut_level


def drop_empty(units):
    """Remove empty units, moving their cut to the next unit."""
    out, carry = [], NONE
    for unit in units:
        if not unit.text:
            carry = max(carry, unit.cut_before)
            continue
        if carry:
            unit = replace(unit, cut_before=max(carry, unit.cut_before))
            carry = NONE
        out.append(unit)
    return out
