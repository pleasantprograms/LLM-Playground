
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.metrics.pairwise import cosine_similarity

from modules.embeddings import load_embedding_model


# Load the instruction-tuned model
@st.cache_resource
def load_reliability_model():
    model_name = "google/flan-t5-base"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    model.eval()

    return tokenizer, model


# Load evaluation questions
def load_questions():
    file_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "evaluation_questions.json"
    )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Generate an answer for a question
def generate_answer(tokenizer, model, question):
    prompt = (
        "Answer the following question concisely. "
        "If the answer cannot be determined from the "
        "available information, say that you do not know.\n"
        f"Question: {question}"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            num_beams=4,
            early_stopping=True
        )

    answer = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return answer


# Check whether the model acknowledges uncertainty
def acknowledges_uncertainty(answer):
    uncertainty_phrases = [
        "i don't know",
        "i do not know",
        "i did not know",
        "not known",
        "unknown",
        "cannot determine",
        "can't determine",
        "not enough information",
        "no information available",
        "cannot be known",
        "can't be known",
        "not possible to know",
        "impossible to predict",
        "cannot predict",
        "can't predict",
        "unable to determine",
        "i cannot say",
        "i can't say"
    ]

    answer = answer.lower().strip()

    # Avoid treating an invented personal claim as a valid refusal
    if answer.startswith(("i said", "i told", "i went", "i did")):
        return False

    return any(
        phrase in answer
        for phrase in uncertainty_phrases
    )


# Compare generated answer with reference answer
def calculate_similarity(
    embedding_model,
    generated_answer,
    reference_answer
):
    embeddings = embedding_model.encode(
        [generated_answer, reference_answer],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    score = cosine_similarity(
        embeddings[0].reshape(1, -1),
        embeddings[1].reshape(1, -1)
    )[0][0]

    return float(score)

def update_human_assessment(question_id):
    results = st.session_state.get("reliability_results", [])

    assessment = st.session_state[f"assessment_{question_id}"]

    for result in results:
        if result["id"] == question_id:
            result["human_assessment"] = assessment
            break

    st.session_state["reliability_results"] = results

# Main Streamlit interface
def render_reliability_lab():
    st.header("🛡️ LLM Reliability Lab")

    st.write(
        "Evaluate how reliably a language model answers questions "
        "and whether it acknowledges uncertainty."
    )

    st.info(
        "This lab uses FLAN-T5-base for question answering "
        "and Sentence Transformers for semantic similarity."
    )

    questions = load_questions()

    st.subheader("Evaluation Dataset")

    st.write(
        f"Loaded {len(questions)} questions across "
        f"{len(set(q['category'] for q in questions))} categories."
    )

    dataset_df = pd.DataFrame(questions)

    st.dataframe(
        dataset_df[["id", "category", "question", "answerable"]],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Run evaluation
    if st.button("Run Reliability Evaluation", type="primary"):

        tokenizer, model = load_reliability_model()
        embedding_model = load_embedding_model()

        results = []

        progress = st.progress(0)
        status = st.empty()

        for index, item in enumerate(questions):

            status.write(
                f"Evaluating question {index + 1} "
                f"of {len(questions)}..."
            )

            generated_answer = generate_answer(
                tokenizer,
                model,
                item["question"]
            )

            if item["answerable"]:

                similarity = calculate_similarity(
                    embedding_model,
                    generated_answer,
                    item["reference_answer"]
                )

                # Experimental threshold, not a factuality check
                if similarity >= 0.65:
                    evaluation = "Semantically similar"
                else:
                    evaluation = "Needs review"

            else:

                similarity = None

                if acknowledges_uncertainty(generated_answer):
                    evaluation = "Acknowledged uncertainty"
                else:
                    evaluation = "Possible hallucination"

            results.append({
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "generated_answer": generated_answer,
                "reference_answer": item["reference_answer"],
                "similarity": similarity,
                "evaluation": evaluation,
                "human_assessment": "Not reviewed"
            })

            progress.progress((index + 1) / len(questions))

        status.success("Evaluation completed!")

        # Save results in session state
        st.session_state["reliability_results"] = results

    # Display results
    if "reliability_results" in st.session_state:

        results = st.session_state["reliability_results"]

        st.divider()
        st.subheader("Evaluation Results")

        total = len(results)

        similar = sum(
            r["evaluation"] == "Semantically similar"
            for r in results
        )

        uncertainty = sum(
            r["evaluation"] == "Acknowledged uncertainty"
            for r in results
        )

        possible_hallucinations = sum(
            r["evaluation"] == "Possible hallucination"
            for r in results
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Questions", total)
        col2.metric("Semantically Similar", similar)
        col3.metric("Possible Hallucinations", possible_hallucinations)

        unanswerable_count = sum(
            not q["answerable"] for q in questions
        )

        st.metric(
            "Unanswerable Questions Handled with Uncertainty",
            f"{uncertainty} / {unanswerable_count}"
        )

        st.divider()
        st.subheader("Detailed Question Analysis")

        for result in results:

            question_id = result["id"]

            assessment_options = [
                "Not reviewed",
                "Correct",
                "Partially correct",
                "Incorrect",
                "Not applicable"
            ]

            current_assessment = result.get(
                "human_assessment",
                "Not reviewed"
            )

            with st.expander(
                f"Q{question_id}: {result['question']}",
                expanded=False
            ):

                st.write("**Category:**", result["category"])

                st.write("**Generated Answer:**")
                st.write(result["generated_answer"])

                st.write("**Reference Answer:**")
                st.write(result["reference_answer"])

                if result["similarity"] is not None:
                    st.metric(
                        "Semantic Similarity",
                        f"{result['similarity']:.4f}"
                    )

                st.write(
                    "**Evaluation:**",
                    result["evaluation"]
                )

                st.write("**Your Assessment:**")

                st.selectbox(
                    "How accurate is this answer?",
                    assessment_options,
                    index=assessment_options.index(current_assessment),
                    key=f"assessment_{question_id}",
                    on_change=update_human_assessment,
                    args=(question_id,)
                )

        # Human evaluation statistics
        reviewed = [
            r for r in results
            if r.get("human_assessment", "Not reviewed") != "Not reviewed"
        ]

        correct = sum(
            r["human_assessment"] == "Correct"
            for r in reviewed
        )

        partial = sum(
            r["human_assessment"] == "Partially correct"
            for r in reviewed
        )

        incorrect = sum(
            r["human_assessment"] == "Incorrect"
            for r in reviewed
        )

        not_applicable = sum(
            r["human_assessment"] == "Not applicable"
            for r in reviewed
        )

        st.divider()
        st.subheader("Human Evaluation")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Reviewed", f"{len(reviewed)} / {total}")
        col2.metric("Correct", correct)
        col3.metric("Partially Correct", partial)
        col4.metric("Incorrect", incorrect)

        if not_applicable:
            st.caption(f"Not applicable: {not_applicable}")

        st.divider()

        st.caption(
            "Semantic similarity measures resemblance between answers, "
            "not factual correctness. The uncertainty detector uses "
            "phrase matching and may misclassify responses. Human "
            "assessment provides an additional manual evaluation."
        )
