from data.markdown import markdown_blocks
from eval.benchmark import Scores, clean
from eval.methods import align_cuts, chunks_to_cuts, window_starts
from eval.rag import pack
from eval.segeval import pk_wd


def test_pk_wd_perfect_and_empty():
    assert pk_wd([9, 19], [9, 19], 30, k=5)[:2] == (0, 0)
    pk, wd, m = pk_wd([9, 19], [], 30, k=5)
    assert m == 25 and pk == wd == 10


def test_wd_counts_extra_breaks():
    pk, wd, _ = pk_wd([9], [9, 10], 20, k=5)
    assert (pk, wd) == (1, 5)


def test_scores_levels():
    s = Scores(tol=1)
    s.add({5: 1, 10: 2}, {6: 1, 10: 1, 15: 1}, 20)
    r = s.result()
    assert r["any_p"] == round(2 / 3, 4) and r["any_r"] == 1.0
    assert r["section_recall"] == 1.0 and r["section_f1"] == 0.0
    assert r["para_f1"] == 0.5


def test_clean_and_chunks():
    assert clean([(5, 1), (5, 2), (0, 1), (30, 1)], 30) == [(5, 2)]
    assert chunks_to_cuts("ab cd ef", ["ab", "cd", "ef"]) == [(2, 1), (5, 1)]


def test_window_starts_cover():
    starts = window_starts(10, 4, 3)
    assert starts[0] == 0 and starts[-1] + 4 == 10


def test_markdown_blocks():
    page = (
        "---\ntitle: X\n---\n\n{{JSRef}}\n\n# Title\n"
        'Some {{jsxref("Array")}} text\nmore\n\n```js\na\n\nb\n```\n'
    )
    blocks = markdown_blocks(page)
    assert blocks[0] == ("# Title", True)
    assert blocks[1] == ("Some Array text more", False)
    assert blocks[2] == ("```js a b ```", False)


def test_pack_respects_limit_and_cuts():
    text = "aa bb cc dd ee ff"
    offsets = [(0, 2), (2, 5), (5, 8), (8, 11), (11, 14), (14, 17)]
    assert pack(text, [(8, 1)], offsets, 4) == [(0, 8), (8, 17)]
    assert pack(text, [], offsets, 4) == [(0, 11), (11, 17)]
    assert pack(text, [(2, 1), (5, 1)], offsets, 4) == [(0, 5), (5, 17)]


def test_align_cuts_ignores_spacing():
    text = "Hello, world. Next part here. End"
    assert align_cuts(text, ["Hello , world .", "Next part here .", "End"]) == [(13, 1), (29, 1)]
