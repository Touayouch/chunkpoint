import random

from data.augment import asr, drop_headings, noise, strip_punct
from data.blocklist import AdultFilter
from data.labels import IGNORE, token_labels
from data.segment import segment
from data.windows import PARAGRAPH, SECTION, Packer, Unit, doc_units, render

PARA = "This is a paragraph that is long enough to be kept as it is."
WIKI = "\n\n".join(
    [
        PARA,
        "History",
        "Early years",
        PARA + " One.",
        PARA + " Two.",
        "References",
        "Some reference line that is long enough.",
    ]
)


def test_segment_headings_and_tail():
    blocks = segment(WIKI, "en", title="Title")
    assert blocks == [
        ("Title", True),
        (PARA, False),
        ("History", True),
        ("Early years", True),
        (PARA + " One.", False),
        (PARA + " Two.", False),
    ]


def test_segment_merges_lists():
    text = "\n".join([PARA, "Songs", "First song", "Second song", "Third song", PARA, PARA])
    blocks = segment(text, "en")
    assert blocks[1] == ("Songs First song Second song Third song", False)
    assert not any(heading for _, heading in blocks)


def test_segment_rejects_short_docs():
    assert segment(PARA, "en") is None


def test_segment_rejects_boilerplate_web_page():
    menu = "\n".join(["Home", "About us", "Contact", "Shop"] * 5 + [PARA] * 3)
    assert segment(menu, "en", web=True) is None


def test_doc_units_levels():
    blocks = segment(WIKI, "en", title="Title")
    cuts = [u.cut_before for u in doc_units(blocks)]
    # title, para, heading, heading, para, para
    assert cuts == [SECTION, 0, SECTION, 0, 0, PARAGRAPH]


def test_render_offsets():
    units = [Unit("Aa.", SECTION), Unit("Bb.", PARAGRAPH), Unit("Cc.", SECTION)]
    text, pos, level = render(units)
    assert text == "Aa. Bb. Cc."
    assert pos == [3, 7] and level == [PARAGRAPH, SECTION]
    text, pos, _ = render(units, sep="")
    assert text == "Aa.Bb.Cc." and pos == [3, 6]


def test_packer_respects_budget():
    packer = Packer(lambda: 10)
    done = [packer.add(Unit(str(i), 1), 4) for i in range(5)]
    windows = [d for d in done if d]
    assert [len(units) for units, _ in windows] == [2, 2]


def test_drop_headings_keeps_section_cut():
    units = [Unit("Para one.", SECTION), Unit("Head", SECTION, True), Unit("Para two.", 0)]
    out = drop_headings(units, "en", None)
    assert [u.text for u in out] == ["Para one.", "Para two."]
    assert out[1].cut_before == SECTION


def test_asr():
    assert strip_punct("Hello, world. Fine!", "en") == "Hello world Fine"
    assert strip_punct("你好。世界！", "zh") == "你好世界"
    out = asr([Unit("Hello, World.", SECTION), Unit("...", PARAGRAPH)], "en", None)
    assert [u.text for u in out] == ["hello world"]


def test_noise_keeps_units():
    units = [Unit(PARA, SECTION), Unit(PARA, PARAGRAPH)]
    out = noise(units, "en", random.Random(0))
    assert len(out) == 2 and [u.cut_before for u in out] == [SECTION, PARAGRAPH]


def test_token_labels():
    # "<bos> Aa . _Bb . <eos>" with a cut after "Aa."
    offsets = [(0, 0), (0, 2), (2, 3), (3, 6), (6, 7), (0, 0)]
    assert token_labels(offsets, [3], [SECTION]) == [IGNORE, 0, SECTION, 0, 0, IGNORE]


def test_token_labels_cut_inside_token():
    offsets = [(0, 2), (2, 5)]
    assert token_labels(offsets, [3], [PARAGRAPH]) == [0, PARAGRAPH]


def test_bullets_are_not_headings():
    text = "\n".join([PARA, "- A bullet that is long enough", PARA, PARA])
    assert not any(heading for _, heading in segment(text, "en"))


def test_adult_filter():
    blocked = AdultFilter(["sex", "foo", "bar", "sm"], "en")
    assert not blocked("A page about sex education and one foo.")
    assert blocked("Both foo and bar.")
    assert blocked("sex and schoolgirls")
    assert blocked("Clean text.", url="https://example.com/porn/1")
    assert not blocked("History of Essex and Sussex.", url="https://essex.gov.uk/news")


def test_zh_variant_markup():
    line = (
        "这是一个足够长的段落，用来测试维基百科的字词转换标记-{zh-hans:里基;zh-hant:里奇}-的处理。"
    )
    blocks = segment("\n".join([line] * 3), "zh")
    assert "标记里基的处理" in blocks[0][0]
