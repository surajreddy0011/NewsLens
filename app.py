"""
app.py  (Owner: Suraj Sirikonda)
--------------------------------
Interactive Gradio demo for NewsLens. Run:

    python app.py          # then open http://127.0.0.1:7860

Paste any news article, optionally type a question, and press "Analyze".
"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "src"))
from pipeline import NewsLens  # noqa: E402

lens = NewsLens()

EXAMPLE = (
    "The European Space Agency said on Tuesday that its new climate satellite will be launched next spring from "
    "the Guiana Space Centre in Kourou, French Guiana, aboard an Ariane 6 rocket. The satellite, built by Airbus "
    "Defence and Space in Toulouse, will measure sea levels and the thickness of polar ice with a radar altimeter. "
    "Agency officials told reporters in Paris that data from the mission will be shared free of charge with the "
    "World Meteorological Organization and with national weather services across Europe and Africa. The project "
    "is part of the Copernicus programme funded by the European Union, which aims to give governments better "
    "information for planning flood defences and managing water supplies as the climate warms."
)


def run(article, question):
    if not article or len(article.split()) < 8:
        return {}, "Please paste a longer article.", {}, "", []
    brief = lens.analyze(article, question.strip() or None)
    ents_md = "\n".join(f"**{k}:** {', '.join(v)}" for k, v in brief["entities"].items()) or "_none found_"
    qa = brief.get("qa")
    qa_md = f"**{qa['answer']}**  (confidence {qa['confidence']:.2f})" if qa else "_no question asked_"
    related = [[r["score"], r["topic"], r["text"]] for r in brief["related"]]
    return brief["topic_scores"], brief["summary"], ents_md, qa_md, related


with gr.Blocks(title="NewsLens") as demo:
    gr.Markdown("# NewsLens: Multi-Task News Understanding\n"
                "Topic classification, entity extraction, summarization, related-story search and "
                "question answering in one pipeline.")
    with gr.Row():
        with gr.Column(scale=3):
            article = gr.Textbox(label="News article", lines=12, value=EXAMPLE)
            question = gr.Textbox(label="Ask a question about the article (optional)",
                                  value="Which rocket will launch the satellite?")
            btn = gr.Button("Analyze", variant="primary")
        with gr.Column(scale=2):
            topic = gr.Label(label="Topic (fine-tuned DistilBERT)", num_top_classes=4)
            answer = gr.Markdown(label="Answer")
    summary = gr.Textbox(label="Summary (DistilBART-CNN)", lines=3)
    entities = gr.Markdown()
    related = gr.Dataframe(headers=["similarity", "topic", "related article"], label="Related stories (MiniLM)",
                           wrap=True)
    btn.click(run, [article, question], [topic, summary, entities, answer, related])

if __name__ == "__main__":
    demo.launch()
