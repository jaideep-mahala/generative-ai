"""24 | AI Deployment With Streamlit

Keep chat history in Streamlit session state and optionally call Gemini.
With no Gemini key the answer comes from a local glossary. When configured,
the app sends the conversation to Gemini each time you submit a message.

Run from the repository root
    python 03_automation/24_ai_deployment_with_streamlit.py
    python -m streamlit run 03_automation/24_ai_deployment_with_streamlit.py --server.address 127.0.0.1 -- --ui

Try it yourself
    Ask about RAG and then MCP. Observe the history after each rerun.

Original teaching example. Reading from GeeksforGeeks
https://www.geeksforgeeks.org/machine-learning/deploy-a-machine-learning-model-using-streamlit-library/
"""

import os
import sys


def reply(messages):
    key = os.getenv("GEMINI_API_KEY")
    if key:
        from google import genai

        client = genai.Client(api_key=key)
        history = "\n".join(f"{role}: {text}" for role, text in messages)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), contents=history
        )
        return response.text or "No text returned."
    glossary = {
        "rag": "RAG retrieves evidence before generating an answer.",
        "mcp": "MCP connects clients to tools and resources.",
    }
    query = messages[-1][1].lower()
    return next(
        (value for term, value in glossary.items() if term in query),
        "Try asking about RAG or MCP.",
    )


def app():
    import streamlit as st

    st.title("Agent study assistant")
    st.caption("Gemini enabled" if os.getenv("GEMINI_API_KEY") else "Local glossary")
    history = st.session_state.setdefault("messages", [])
    for role, text in history:
        st.chat_message(role).write(text)
    if prompt := st.chat_input("Ask a question"):
        history.append(("user", prompt))
        st.chat_message("user").write(prompt)
        answer = reply(history)
        history.append(("assistant", answer))
        st.chat_message("assistant").write(answer)


if __name__ == "__main__":
    if "--ui" in sys.argv:
        app()
    else:
        # Force a local test even if a key is already exported.
        from unittest.mock import patch

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            print(reply([("user", "What is RAG?")]))
