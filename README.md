# Generative AI Experiments

A collection of notebooks and Python examples for fine-tuning language models, parameter-efficient training, and retrieval-augmented generation (RAG).

## Contents

| File | Description |
| --- | --- |
| `Fine-Tune_an_LLM_from_hf.ipynb` | Fine-tunes a Hugging Face language model. |
| `LoRA.ipynb` | Demonstrates Low-Rank Adaptation (LoRA). |
| `PEFT_LoRA.ipynb` | Applies LoRA through the Hugging Face PEFT library. |
| `PEFT_QLoRA.ipynb` | Demonstrates QLoRA with quantized model weights and LoRA adapters. |
| `rag_pipeline.ipynb` | Builds a RAG pipeline in a Jupyter notebook. |
| `RAG_System_with_LangChain_and_LangGraph.py` | Beginner RAG workflow using LangChain and LangGraph. |
| `Advanced_RAG_with_LangChain_and_LangGraph.py` | Advanced RAG workflow with adaptive retrieval, evidence grading, citation verification, retries, and fallback behavior. |
| `knowledge_base.json` | Sample incident and runbook data used by the advanced RAG script. |

## Requirements

- Python 3.10 or newer
- Jupyter Notebook or JupyterLab
- An OpenAI API key for the RAG scripts
- A CUDA-enabled GPU is recommended for model fine-tuning and quantized training

Create a virtual environment and activate it:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies needed for the notebooks and scripts:

```bash
python -m pip install -U jupyter notebook
python -m pip install -U torch transformers datasets accelerate peft bitsandbytes
python -m pip install -U langchain-core langchain-openai langchain-text-splitters langgraph pydantic networkx matplotlib
```

GPU support may require an additional PyTorch installation appropriate for your CUDA version.

## OpenAI Configuration

Set the API key in your shell before running either RAG script:

```bash
export OPENAI_API_KEY="your-api-key"
```

Do not commit API keys or add them directly to source files.

Optional model overrides are supported by the advanced RAG script:

```bash
export CHAT_MODEL="gpt-4.1-mini"
export EMBEDDING_MODEL="text-embedding-3-small"
```

## Running the RAG Examples

### Beginner RAG

The beginner script requires `knowledge_base.json` in the project root:

```bash
python RAG_System_with_LangChain_and_LangGraph.py
```

Enter a question at the prompt. Type `exit`, `quit`, or `stop` to end the session.

### Advanced RAG

The advanced script includes adaptive retrieval and bounded verification loops:

```bash
python Advanced_RAG_with_LangChain_and_LangGraph.py
```

It reads the sample documents from `knowledge_base.json` and writes the compiled LangGraph workflow to `workflow.mmd`.

Example questions:

- How can I investigate a payment service HTTP 503?
- What was the historical cause in INC-001?
- What is our production database password?

The final question should be rejected as insufficient evidence rather than inventing a secret.

## Running the Notebooks

Start Jupyter from the project directory:

```bash
jupyter notebook
```

Open a notebook and run its cells in order. Some notebooks may require:

- A Hugging Face model or dataset
- Authentication for gated models
- A GPU and sufficient memory
- Additional packages listed in the relevant notebook

## Project Structure

```text
.
├── Fine-Tune_an_LLM_from_hf.ipynb
├── LoRA.ipynb
├── PEFT_LoRA.ipynb
├── PEFT_QLoRA.ipynb
├── rag_pipeline.ipynb
├── RAG_System_with_LangChain_and_LangGraph.py
├── Advanced_RAG_with_LangChain_and_LangGraph.py
├── knowledge_base.json
└── README.md
```

## Notes

- The included knowledge base is fictional demonstration data.
- Historical incidents are examples, not proof of a live system's root cause.
- RAG model answers should be treated as draft evidence that requires verification.
- Fine-tuning examples can consume significant disk space and GPU memory.
