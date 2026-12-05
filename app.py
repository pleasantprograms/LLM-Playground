import streamlit as st

from modules.tokenizer import render_tokenizer_lab

st.set_page_config(
    page_title="LLM Playground",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 LLM Playground")

st.markdown(
    "An interactive laboratory for understanding "
    "Large Language Models."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Explore",
    [
        "Tokenizer Lab",
        "Embedding Lab",
        "Generation Lab",
        "Reliability Lab"
    ]
)

if page == "Tokenizer Lab":
    render_tokenizer_lab()

elif page == "Embedding Lab":
    from modules.embeddings import render_embedding_lab
    render_embedding_lab()

elif page == "Generation Lab":
    from modules.generation import render_generation_lab
    render_generation_lab()

elif page == "Reliability Lab":
    from modules.reliability import render_reliability_lab
    render_reliability_lab()
