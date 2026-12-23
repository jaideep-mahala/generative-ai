"""23 | AI Deployment With Gradio

Build a tabbed Blocks interface with callbacks and a text classifier.
Other tabs show synthetic housing regression and optional paid summarization.
The sentiment model learns word counts from tiny labeled examples.
Use the output to study wiring. The dataset is too small for reliable inference.

Run from the repository root
    python 03_automation/23_ai_deployment_with_gradio.py
    python 03_automation/23_ai_deployment_with_gradio.py --serve

Try it yourself
    Try a sentence with a negation, then expand the training examples.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/artificial-intelligence/python-creating-user-interfaces-for-ai-models-using-gradio/
"""

import sys

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def train():
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    return model.fit(
        [
            "great service",
            "helpful team",
            "excellent help",
            "bad service",
            "slow team",
            "terrible help",
        ],
        ["positive"] * 3 + ["negative"] * 3,
    )


def housing_model():
    """Train a small regression demo on synthetic homes. Prices are arbitrary units."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    x = [[rooms, age] for rooms in range(1, 7) for age in range(0, 41, 2)]
    y = [50 + rooms * 18 - age * 0.6 for rooms, age in x]
    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=7)
    pipeline = make_pipeline(
        StandardScaler(), RandomForestRegressor(n_estimators=40, random_state=7)
    )
    pipeline.fit(x_train, y_train)
    print("Synthetic housing holdout R²", round(pipeline.score(x_test, y_test), 3))
    return pipeline


def summarize(text):
    """Send a passage only when the user clicks the button and a key is set."""
    import os

    if not os.getenv("OPENAI_API_KEY"):
        return "Set OPENAI_API_KEY to use this tab."
    from openai import OpenAI

    return (
        OpenAI()
        .responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            instructions="Summarize the passage in two factual sentences.",
            input=text,
        )
        .output_text
    )


def interface(model):
    import gradio as gr

    with gr.Blocks() as ui:
        with gr.Tab("Addition"):
            a, b = gr.Number(value=2), gr.Number(value=3)
            total = gr.Number(label="Sum")
            gr.Button("Add").click(lambda x, y: x + y, [a, b], total)
        with gr.Tab("Sentiment"):
            sentence = gr.Textbox(label="Review")
            result = gr.Textbox(label="Prediction")
            sentence.change(
                lambda text: str(model.predict([text])[0]) if text.strip() else "",
                sentence,
                result,
            )
        with gr.Tab("Housing regression"):
            regressor = housing_model()
            rooms = gr.Slider(1, 6, value=3, step=1, label="Rooms")
            age = gr.Slider(0, 40, value=10, step=1, label="Building age")
            estimate = gr.Number(label="Synthetic price units")
            gr.Button("Estimate").click(
                lambda r, a: float(regressor.predict([[r, a]])[0]),
                [rooms, age],
                estimate,
            )
        with gr.Tab("Summarize"):
            passage = gr.Textbox(label="Text to send to OpenAI", lines=4)
            summary = gr.Textbox(label="Summary")
            gr.Button("Send to OpenAI (paid)").click(summarize, passage, summary)
    return ui


if __name__ == "__main__":
    model = train()
    if "--serve" not in sys.argv:
        housing_model()
    print(model.predict(["great help", "terrible service"]))
    if "--serve" in sys.argv:
        interface(model).launch(server_name="127.0.0.1", share=False)
