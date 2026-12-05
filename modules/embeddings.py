import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load model only once
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def render_embedding_lab():

    st.header("🧬 Embedding Explorer")

    st.write(
        "Convert sentences into numerical vectors "
        "and explore their semantic similarity."
    )

    model = load_embedding_model()

    # User input
    st.subheader("Enter your sentences")

    default_text = """I love machine learning.
I enjoy studying artificial intelligence.
The weather is pleasant today."""

    input_text = st.text_area(
        "Enter one sentence per line",
        value=default_text,
        height=150
    )

    sentences = [
        sentence.strip()
        for sentence in input_text.split("\n")
        if sentence.strip()
    ]

    if len(sentences) < 2:
        st.info("Please enter at least two sentences.")
        return

    if len(sentences) > 20:
        st.warning("Please enter no more than 20 sentences.")
        return

    if st.button("Generate Embeddings", type="primary"):

        with st.spinner("Generating embeddings..."):

            # Convert sentences into embeddings
            embeddings = model.encode(
                sentences,
                convert_to_numpy=True,
                normalize_embeddings=True
            )

            # Calculate pairwise cosine similarity
            similarity_matrix = cosine_similarity(embeddings)

        st.success("Embeddings generated successfully!")

        # Display embedding information
        st.subheader("Embedding Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Sentences", len(sentences))

        with col2:
            st.metric("Embedding Dimensions", embeddings.shape[1])

        with col3:
            st.metric("Total Values", embeddings.size)

        # Display individual embeddings
        st.divider()
        st.subheader("Sentence Embeddings")

        for i, sentence in enumerate(sentences):

            with st.expander(f"Sentence {i+1}: {sentence}"):

                st.write("Embedding vector:")

                st.code(
                    np.array2string(
                        embeddings[i][:15],
                        precision=4
                    )
                    + " ..."
                )

                st.caption(
                    "Showing the first 15 values out of "
                    f"{embeddings.shape[1]} dimensions."
                )

        # Similarity matrix
        st.divider()
        st.subheader("Semantic Similarity Matrix")

        similarity_df = pd.DataFrame(
            similarity_matrix,
            index=[f"S{i+1}" for i in range(len(sentences))],
            columns=[f"S{i+1}" for i in range(len(sentences))]
        )

        fig = px.imshow(
            similarity_matrix,
            x=[f"S{i+1}" for i in range(len(sentences))],
            y=[f"S{i+1}" for i in range(len(sentences))],
            color_continuous_scale="RdYlGn",
            zmin=-1,
            zmax=1,
            text_auto=".2f",
            labels={
                "x": "Sentence",
                "y": "Sentence",
                "color": "Similarity"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

        # Display sentence mapping
        st.subheader("Sentence Reference")

        for i, sentence in enumerate(sentences):
            st.write(f"**S{i+1}:** {sentence}")

        # Most similar pair
        st.divider()
        st.subheader("Most Similar Sentences")

        # Ignore diagonal values (a sentence compared with itself)
        comparison_matrix = similarity_matrix.copy()
        np.fill_diagonal(comparison_matrix, -np.inf)

        best_pair = np.unravel_index(
            np.argmax(comparison_matrix),
            comparison_matrix.shape
        )

        i, j = best_pair

        st.write(f"**Sentence {i+1}:** {sentences[i]}")
        st.write(f"**Sentence {j+1}:** {sentences[j]}")

        st.metric(
            "Cosine Similarity",
            f"{similarity_matrix[i, j]:.4f}"
        )
