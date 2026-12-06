# 🧠 LLM Playground

An interactive, hands-on laboratory for exploring the fundamental concepts behind Large Language Models (LLMs), from tokenization and embeddings to text generation and model reliability.

Built using Python, Streamlit, Hugging Face Transformers, and Sentence Transformers.

**🚀 [Live Demo](https://llm-playground-sim.streamlit.app/)** | **📂 [GitHub Repository](https://github.com/pleasantprograms/LLM-Playground)**

## 🚀 Overview

LLM Playground is an interactive application designed to make core LLM concepts easier to understand through practical experimentation.

Instead of treating language models as black boxes, the application provides four independent labs that demonstrate how text is processed, represented, generated, and evaluated.

## 📸 Application Screenshots

### Tokenizer Lab

![Tokenizer Lab](screenshots/tokenizer.png)

### Embedding Lab

![Embedding Lab](screenshots/embeddings.png)

![Similarity Matrix](screenshots/similarity-matrix.png)

### Generation Lab

![Generation Lab](screenshots/generation.png)

### Reliability Lab

![Evaluation Dataset](screenshots/reliability-dataset.png)

![Evaluation Results](screenshots/reliability-results.png)

## ✨ Features

### 1. 🔤 Tokenization Explorer

Explore how different tokenizers break text into smaller units called tokens.

- Compare GPT-2's Byte-level BPE tokenizer with BERT's WordPiece tokenizer.
- View individual tokens and their corresponding token IDs.
- Compare token counts, vocabulary sizes, and maximum sequence lengths.

**Models:** `gpt2`, `bert-base-uncased`

### 2. 🧬 Embedding Explorer

Convert sentences into numerical vector representations and investigate their semantic relationships.

- Generate sentence embeddings using Sentence Transformers.
- Explore 384-dimensional embedding vectors.
- Calculate pairwise cosine similarity.
- Visualize semantic relationships through an interactive similarity heatmap.
- Identify the most semantically similar sentence pair.

**Model:** `all-MiniLM-L6-v2`

### 3. ✍️ Text Generation Playground

Experiment with autoregressive text generation and understand how decoding strategies influence model output.

- Generate text using GPT-2.
- Compare Greedy Decoding and Sampling.
- Adjust temperature to control generation randomness.
- Experiment with Top-p (nucleus) sampling.
- Inspect prompt and generated token counts.

**Model:** `gpt2`

### 4. 🛡️ LLM Reliability Lab

Experiment with model responses, semantic similarity, and uncertainty handling.

- Evaluate FLAN-T5-base on a custom dataset of 10 questions.
- Compare generated answers against reference answers using sentence embeddings and cosine similarity.
- Test whether the model acknowledges uncertainty on unanswerable questions.
- Manually assess responses as correct, partially correct, incorrect, or not applicable.
- View automated evaluation and human assessment statistics.

**Models:** `google/flan-t5-base`, `all-MiniLM-L6-v2`

**Note:** Semantic similarity does not establish factual correctness. Uncertainty detection uses phrase matching and is heuristic-based. The evaluation is a small experimental exercise, not a comprehensive benchmark or a definitive hallucination detector.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Hugging Face Transformers | Tokenization and language models |
| Sentence Transformers | Sentence embeddings |
| PyTorch | Model inference |
| Scikit-learn | Cosine similarity calculations |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Plotly | Interactive similarity visualization |

## 📁 Project Structure

```text
LLM-Playground/
│
├── app.py
│
├── modules/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── embeddings.py
│   ├── generation.py
│   └── reliability.py
│
├── data/
│   └── evaluation_questions.json
│
├── screenshots/
│   ├── tokenizer.png
│   ├── embeddings.png
│   ├── similarity-matrix.png
│   ├── generation.png
│   ├── reliability-dataset.png
│   └── reliability-results.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or later (a compatible Python environment is required for the installed dependencies).
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/pleasantprograms/LLM-Playground.git
cd LLM-Playground
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

The required Hugging Face models are downloaded automatically the first time their respective labs are used.

## 🧠 Concepts Explored

Through the four labs, this project explores:

- Subword tokenization: Byte-level BPE and WordPiece.
- Token IDs and embedding representations.
- Sentence embeddings and cosine similarity.
- Autoregressive next-token prediction.
- Logits, probability distributions, and temperature.
- Greedy decoding and nucleus sampling.
- Generative question answering.
- Semantic evaluation and uncertainty handling.
- Human-in-the-loop evaluation.

## ⚠️ Limitations

- The application uses relatively small pretrained models, so generated answers may be inaccurate.
- GPT-2 is a base language model and is not specifically instruction-tuned.
- Semantic similarity is not a reliable standalone measure of factual correctness.
- The Reliability Lab uses a small, manually curated dataset.
- Phrase-based uncertainty detection can produce false positives and false negatives.
- Model inference and initial downloads may take time depending on available hardware and internet speed.

## 🔮 Future Improvements

- Expand the reliability evaluation dataset.
- Explore more robust factuality and hallucination evaluation methods.
- Compare different language models and decoding strategies.
- Add retrieval-augmented generation (RAG) for context-grounded question answering.
- Introduce additional evaluation metrics.

## 👨‍💻 Author

**Priyanshu Nanda**

Bachelor of Technology in Electrical Engineering  
National Institute of Technology, Rourkela

[GitHub](https://github.com/pleasantprograms)

---

*Built as a hands-on project to understand the foundations of Large Language Models through experimentation.*