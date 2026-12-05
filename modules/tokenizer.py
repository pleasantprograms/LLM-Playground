
import streamlit as st
import pandas as pd
from transformers import AutoTokenizer


# Load and cache tokenizers so they aren't downloaded repeatedly
@st.cache_resource
def load_tokenizer(model_name):
    return AutoTokenizer.from_pretrained(model_name)


def analyze_text(tokenizer, text):

    # Convert text into tokens
    tokens = tokenizer.tokenize(text)

    # Convert tokens into their corresponding IDs
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    return tokens, token_ids


def render_tokenizer_lab():

    st.header("🔤 Tokenization Explorer")

    st.write(
        "Explore how different tokenizers split text "
        "into smaller units called tokens."
    )

    with st.form("tokenizer_form"):

        text = st.text_area(
            "Enter your text",
            value="I love learning about transformers!",
            height=220
        )

        analyze_button = st.form_submit_button(
            "Analyze Text",
            type="primary"
        )

    if not analyze_button:
        st.caption("Enter your text and click Analyze Text.")
        return

    if not text.strip():
        st.info("Enter some text to begin.")
        return

    # Load both tokenizers
    with st.spinner("Loading tokenizers..."):
        gpt_tokenizer = load_tokenizer("gpt2")
        bert_tokenizer = load_tokenizer("bert-base-uncased")

    # Analyze input
    gpt_tokens, gpt_ids = analyze_text(gpt_tokenizer, text)
    bert_tokens, bert_ids = analyze_text(bert_tokenizer, text)

    # Display comparison
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("GPT-2")
        st.caption("Byte-level BPE")

        st.metric("Token Count", len(gpt_tokens))
        st.metric("Vocabulary Size", gpt_tokenizer.vocab_size)
        st.metric("Max Sequence Length", gpt_tokenizer.model_max_length)

        gpt_df = pd.DataFrame({
            "Token": gpt_tokens,
            "Token ID": gpt_ids
        })

        st.dataframe(gpt_df, use_container_width=True)

    with col2:
        st.subheader("BERT")
        st.caption("WordPiece")

        st.metric("Token Count", len(bert_tokens))
        st.metric("Vocabulary Size", bert_tokenizer.vocab_size)
        st.metric("Max Sequence Length", bert_tokenizer.model_max_length)

        bert_df = pd.DataFrame({
            "Token": bert_tokens,
            "Token ID": bert_ids
        })

        st.dataframe(bert_df, use_container_width=True)

    # Token count comparison
    st.divider()
    st.subheader("Tokenization Comparison")

    comparison = pd.DataFrame({
        "Tokenizer": ["GPT-2", "BERT"],
        "Token Count": [len(gpt_tokens), len(bert_tokens)]
    })

    st.bar_chart(
        comparison.set_index("Tokenizer")
    )

    st.info(
        "Different tokenizers can represent the same text "
        "using different numbers of tokens and different token IDs."
    )
