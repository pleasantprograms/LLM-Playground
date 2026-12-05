import streamlit as st

from modules.tokenizer import render_tokenizer_lab

st.set_page_config(
    page_title="LLM Playground",
    page_icon="🧠",
    layout="wide"
)

st.markdown(
    """
    <style>
        /* Main content: use the available horizontal space */
        [data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            padding-left: 3rem;
            padding-right: 3rem;
        }

        /* Navigation heading */
        [data-testid="stSidebar"] h1 {
            font-size: 2rem;
            font-weight: 700;
        }

        /* Explore label */
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            font-size: 1.25rem;
            font-weight: 600;
        }

        /* Navigation options */
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            font-size: 1.2rem;
            font-weight: 500;
        }

        /* More space between navigation options */
        [data-testid="stSidebar"] [data-testid="stRadio"] {
            gap: 0.65rem;
        }
    </style>
    """,
    unsafe_allow_html=True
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
