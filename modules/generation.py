
import streamlit as st
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM


# Load GPT-2 only once
@st.cache_resource
def load_generation_model():

    model_name = "gpt2"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForCausalLM.from_pretrained(model_name)

    model.eval()

    return tokenizer, model


def generate_text(
    tokenizer,
    model,
    prompt,
    max_tokens,
    strategy,
    temperature,
    top_p
):

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    generation_args = {
        "max_new_tokens": max_tokens,
        "pad_token_id": tokenizer.eos_token_id
    }

    if strategy == "Greedy":

        generation_args["do_sample"] = False

    else:

        generation_args.update({
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": 0
        })

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            **generation_args
        )

    # Remove the original prompt from the output
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    generated_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return generated_text, len(generated_tokens)


def render_generation_lab():

    st.header("✍️ Text Generation Playground")

    st.write(
        "Experiment with autoregressive text generation "
        "and different decoding strategies."
    )

    tokenizer, model = load_generation_model()

    with st.form("generation_form"):

        st.subheader("Enter your prompt")

        prompt = st.text_area(
            "Prompt",
            value="Artificial intelligence is transforming the way",
            height=220
        )

        st.subheader("Generation Settings")

        strategy = st.selectbox(
            "Decoding Strategy",
            ["Greedy", "Sampling"]
        )

        col1, col2 = st.columns(2)

        with col1:

            max_tokens = st.slider(
                "Maximum New Tokens",
                min_value=10,
                max_value=150,
                value=50
            )

            temperature = st.slider(
                "Temperature",
                min_value=0.1,
                max_value=2.0,
                value=0.7,
                step=0.1
            )

        with col2:

            top_p = st.slider(
                "Top-p",
                min_value=0.1,
                max_value=1.0,
                value=0.9,
                step=0.05
            )

            st.caption(
                "Temperature and top-p apply only when Sampling is selected."
            )

        generate_button = st.form_submit_button(
            "Generate Text",
            type="primary"
        )

    if generate_button:

        if not prompt.strip():

            st.warning("Please enter a prompt.")

            return

        with st.spinner("Generating text..."):

            generated_text, generated_token_count = generate_text(
                tokenizer,
                model,
                prompt,
                max_tokens,
                strategy,
                temperature,
                top_p
            )

        st.divider()

        st.subheader("Generated Output")

        st.write(prompt + generated_text)

        st.caption(
            f"Strategy: {strategy} | "
            f"New tokens requested: {max_tokens}"
        )

        st.subheader("Generation Information")

        st.write(
            f"Prompt tokens: "
            f"{len(tokenizer.encode(prompt))}"
        )

        st.write(
            f"Generated tokens: "
            f"{generated_token_count}"
        )
