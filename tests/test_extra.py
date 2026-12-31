from types import SimpleNamespace

from data import extra
from data.build import split_of
from data.extra import markdown_rows, talk_rows, transcript_row, translated
from data.markdown import clean_page, markdown_blocks


def tok(text, add_special_tokens=True):
    if isinstance(text, list):
        return {"input_ids": [t.split() for t in text]}
    return {"input_ids": text.split()}


def test_clean_page():
    page = (
        "<!-- English\n\noriginal -->\n## Titre {#title}\n\n<Intro>\n\nTexte {{< glossary >}} ici."
        "\n\n</Intro>\n\n```js\n<Row>\n\n  <b>x</b>\n</Row>\n```\n\n### Suite {/*next*/}\n\nFin."
    )
    assert markdown_blocks(clean_page(page)) == [
        ("## Titre", True),
        ("Texte ici.", False),
        ("```js <Row> <b>x</b> </Row> ```", False),
        ("### Suite", True),
        ("Fin.", False),
    ]


def test_translated():
    english = [("# Hooks", True), ("Use them well.", False), ("```js x ```", False)]
    assert not translated(english, english)
    assert translated([("# Crochets", True), ("Bien les utiliser.", False), english[2]], english)


def test_markdown_rows_keep_pages_in_one_split():
    pages = {f"p{i}.md": f"# T{i}\n\n" + "\n\n".join(["word " * 9] * 8) for i in range(60)}
    french = {k: v.replace("word", "mot").replace("# T", "# Titre ") for k, v in pages.items()}
    docs = {("react", "en"): pages, ("react", "fr"): french}
    args = SimpleNamespace(
        seed=0, min_tokens=40, max_tokens=200, max_doc_tokens=500, val_share=0.3, markdown=1000
    )
    held = {}
    for lang in ("en", "fr"):
        rows = markdown_rows(lang, docs, tok, args)
        names = {s: {d.split(":")[2] for r in rs for d in r["docs"]} for s, rs in rows.items()}
        assert names["train"] and names["val_markdown"]
        assert not names["train"] & names["val_markdown"]
        held[lang] = names["val_markdown"]
        row = rows["train"][0]
        assert all(row["text"][c] == " " for c in row["cut_pos"])
    assert held["en"] == held["fr"]


def test_transcript_row():
    row = {
        "lang": "en",
        "aug": "none",
        "text": "One, two. Three!",
        "cut_pos": [9],
        "cut_level": [1],
    }
    new = transcript_row(row, tok)
    assert (new["text"], new["cut_pos"], new["cut_level"]) == ("one two three", [7], [1])


def test_talk_rows(monkeypatch):
    blocks = [("Title", True), ("One, two.", False), ("Next", True), ("Three four!", False)]
    blocks += [("Last", True), ("Five six.", False)]
    docs = [(f"wiki:{i}", "", blocks) for i in range(300)]
    monkeypatch.setattr(extra, "documents", lambda *a: iter(docs))
    args = SimpleNamespace(seed=0, min_tokens=20, max_tokens=60, talks=10)
    rows = talk_rows("en", tok, args)
    assert len(rows) == 10
    assert all("title" not in r["text"].lower() and set(r["cut_level"]) == {2} for r in rows)
    assert {split_of(d, extra.FRACTIONS) for r in rows for d in r["docs"]} == {"train"}
