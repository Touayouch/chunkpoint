"""Demo: paste a text, see the chunks in colors."""

import html
import os
import re

import gradio as gr

from chunkpoint import Splitter

MAX_CHARS = 50_000
COLORS = ["#cfe8ff", "#d5f5d0", "#ffe9b8", "#f6d3ee"]
EXAMPLES = [
    "The first lighthouses were fires lit on hills. Later, towers were built to raise the flame "
    "and make it visible from further away. Sourdough bread needs no yeast from a packet. Flour "
    "and water are left to ferment for several days, and the mixture is fed every morning. "
    "Chess clocks appeared in tournaments in the nineteenth century. Before that, some games "
    "lasted more than ten hours.",
    "Les abeilles communiquent en dansant. La direction de la danse indique où se trouvent les "
    "fleurs. Le budget de la commune a été voté lundi soir. Il prévoit la rénovation de l'école "
    "et de deux ponts. Pour réussir une pâte brisée, il faut du beurre froid et peu d'eau. On la "
    "laisse ensuite reposer une heure.",
    "so today we talk about sleep most adults need between seven and nine hours and the first "
    "hours are the deepest now a word about the garden tomatoes should be planted after the last "
    "frost and watered at the base finally the train schedule changes on monday the first train "
    "leaves at six",
]

splitter = Splitter(os.environ.get("CHUNKPOINT_MODEL", "chunkpoint-small"), backend="onnx")


def render(chunks):
    parts = []
    for i, c in enumerate(chunks):
        parts.append(
            f'<div dir="auto" style="background:{COLORS[i % len(COLORS)]};color:#111;'
            f'padding:8px 12px;margin:6px 0;border-radius:6px">'
            f'<small style="color:#444">{i + 1} | {c.tokens} tokens</small><br>'
            f"{html.escape(c.text)}</div>"
        )
    return "".join(parts)


def split(text, level, max_tokens, min_tokens, flatten):
    text = text[:MAX_CHARS]
    if flatten:
        text = re.sub(r"\s*\n\s*", " ", text)
    chunks = splitter.chunks(text, int(max_tokens), int(min_tokens), level)
    return f"{len(chunks)} chunks", render(chunks)


with gr.Blocks(title="chunkpoint") as demo:
    gr.Markdown(
        "# chunkpoint\nSplit a text where a paragraph or a topic ends. English, French, German, "
        "Spanish, Italian, Portuguese, Dutch, Arabic, Chinese, Japanese."
    )
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text", lines=14, value=EXAMPLES[0], max_length=MAX_CHARS)
            level = gr.Radio(["paragraph", "section"], value="paragraph", label="Level")
            max_tokens = gr.Slider(32, 2048, 512, step=32, label="Max tokens per chunk")
            min_tokens = gr.Slider(0, 256, 0, step=8, label="Min tokens per chunk")
            flatten = gr.Checkbox(True, label="Remove line breaks first")
            button = gr.Button("Split", variant="primary")
        with gr.Column():
            count = gr.Markdown()
            out = gr.HTML()
    inputs = [text, level, max_tokens, min_tokens, flatten]
    gr.Examples([[e] for e in EXAMPLES], [text])
    button.click(split, inputs, [count, out], api_name="split")

if __name__ == "__main__":
    demo.launch()
