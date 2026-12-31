"""Read Markdown documentation pages as (text, is_heading) blocks."""

import re

MACRO_LINE = re.compile(r"^\{\{[^{}]*\}\}$")
MACRO = re.compile(r"\{\{\s*\w+\(\s*\"([^\"]*)\"[^{}]*\)\s*\}\}|\{\{[^{}]*\}\}")


def markdown_blocks(text):
    """Split a Markdown page into (text, is_heading) blocks on blank lines.

    Front matter and macro-only lines are removed. Fenced code stays in one block.
    Line breaks inside a block become spaces.
    """
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    blocks, cur, fence = [], [], False

    def close():
        body = re.sub(r"\s+", " ", MACRO.sub(lambda m: m.group(1) or "", " ".join(cur))).strip()
        if len(body) >= 3:
            blocks.append((body, body.startswith("#")))
        cur.clear()

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        if not fence and not line.strip():
            close()
        elif not MACRO_LINE.match(line.strip()):
            cur.append(line)
            if not fence and line.startswith("#"):
                close()
    close()
    return blocks


COMMENT = re.compile(r"<!--.*?-->|\{/\*.*?\*/\}", re.S)
SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.S)
TAG_LINE = re.compile(r"^\s*</?[A-Z]\w*(\s[^<>]*)?/?>\s*$")
ANCHOR = re.compile(r"[ \t]*\{#[\w-]+\}[ \t]*$")


def clean_page(text):
    """Remove comments, Hugo shortcodes, component tags alone on a line and heading anchors.

    Translated Kubernetes pages keep the English original in comments. Fenced code only
    loses comments and shortcodes.
    """
    lines, fence = [], False
    for line in SHORTCODE.sub("", COMMENT.sub("", text)).split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence:
            line = "" if TAG_LINE.match(line) else ANCHOR.sub("", line)
        lines.append(line)
    return "\n".join(lines)
