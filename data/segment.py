"""Split raw documents into paragraphs and headings."""

import re

NO_SPACE_LANGS = {"zh", "ja"}

MIN_CHARS = 20
MAX_CHARS = 3000
MAX_HEADING_CHARS = 100
END_PUNCT = tuple(".!?:;…。！？：；」』）)\"'»”")

# Wikipedia sections after which the text is mostly references and links.
TAIL_SECTIONS = {
    "en": {"References", "External links", "See also", "Notes", "Further reading", "Bibliography"},
    "fr": {
        "Notes et références",
        "Voir aussi",
        "Bibliographie",
        "Liens externes",
        "Articles connexes",
    },
    "de": {"Literatur", "Weblinks", "Einzelnachweise", "Anmerkungen", "Siehe auch"},
    "es": {"Referencias", "Enlaces externos", "Véase también", "Bibliografía", "Notas"},
    "it": {"Note", "Bibliografia", "Voci correlate", "Altri progetti", "Collegamenti esterni"},
    "pt": {"Referências", "Ligações externas", "Ver também", "Bibliografia", "Notas"},
    "nl": {"Referenties", "Externe links", "Zie ook", "Literatuur", "Bronnen", "Noten"},
    "ar": {"المراجع", "مراجع", "وصلات خارجية", "انظر أيضا", "انظر أيضًا", "مصادر", "روابط خارجية"},
    "zh": {
        "参考文献",
        "外部链接",
        "外部連結",
        "参见",
        "參見",
        "注释",
        "註釋",
        "参考资料",
        "參考資料",
    },
    "ja": {"脚注", "参考文献", "関連項目", "外部リンク", "注釈", "出典"},
}

BULLETS = ("-", "–", "—", "*", "•", "·", "・", "|")
# Chinese Wikipedia variant markup, e.g. -{zh-hans:A;zh-hant:B}-
ZH_VARIANT = re.compile(r"-\{(?:[^{}:;]*:)?([^{};]*)[^{}]*\}-")
LETTERS = re.compile(r"[^\W\d_]{2}")


def heading_like(line):
    return (
        len(line) <= MAX_HEADING_CHARS
        and not line.endswith(END_PUNCT)
        and not line.startswith(BULLETS)
        and LETTERS.search(line) is not None
    )


def segment(text, lang, title=None, web=False):
    """Return a list of (text, is_heading) blocks, or None if the document is unusable.

    A run of one or two short unpunctuated lines followed by text is taken as headings.
    Longer runs are lists: merged into one paragraph, or dropped for web pages.
    """
    if lang == "zh":
        text = ZH_VARIANT.sub(r"\1", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    if title:
        lines.insert(0, title.strip())

    tail = TAIL_SECTIONS.get(lang, set())
    sep = "" if lang in NO_SPACE_LANGS else " "
    blocks, kept_chars, short = [], 0, 0
    i, n = 0, len(lines)
    while i < n:
        if not heading_like(lines[i]):
            line = lines[i]
            if len(line) > MAX_CHARS:
                return None
            if len(line) < MIN_CHARS:
                short += 1
            else:
                blocks.append((line, False))
                kept_chars += len(line)
            i += 1
            continue

        j = i
        while j < n and heading_like(lines[j]):
            j += 1
        run = lines[i:j]
        if blocks and any(line in tail for line in run):
            break
        if len(run) <= 2 and j < n:
            blocks += [(line, True) for line in run]
        elif web:
            short += len(run)
        else:
            merged = sep.join(run)
            if MIN_CHARS <= len(merged) <= MAX_CHARS:
                blocks.append((merged, False))
        i = j

    while blocks and blocks[-1][1]:
        blocks.pop()
    paras = [b for b in blocks if not b[1]]
    if len(paras) < 3:
        return None

    if web:
        # web pages: reject menus, listings and other boilerplate-heavy pages
        total = sum(len(line) for line in lines)
        min_mean = 30 if lang in NO_SPACE_LANGS else 60
        if kept_chars / total < 0.8 or short > 0.3 * len(lines):
            return None
        if kept_chars / len(paras) < min_mean:
            return None
    return blocks
