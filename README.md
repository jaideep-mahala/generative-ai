# Generative AI Learning Repository

A hands-on learning lab for generative AI and agentic systems: explore Hugging
Face model fine-tuning with supervised learning, PEFT, LoRA, and QLoRA; build
RAG workflows with LangChain, LangGraph, and LlamaIndex; and experiment with
CrewAI agents, MCP, A2A concepts, and n8n automation. Runnable Python lessons
and notebooks also demonstrate AI app and API deployment with Gradio,
Streamlit, and FastAPI, plus integrations with OpenAI and Gemini.

This repository is a learning lab, not one integrated application or a
production-ready platform. The numbered Python lessons favor deterministic
local examples by default; some also offer optional framework or hosted-model
modes. The notebooks and root-level RAG applications may download datasets or
models, contact external services, need credentials, or require substantial
compute. Read each lesson and its configuration requirements before enabling
those features.

## What You Can Learn

- **Agent fundamentals:** agent loops, traditional versus agentic systems,
  architectures, memory, agent-to-agent (A2A) concepts, and MCP.
- **CrewAI:** crews and roles, tools, memory, embeddings, collaboration,
  knowledge sources, planning, flows, CLI usage, and a synthetic fraud-review
  exercise.
- **Automation and deployment:** agentic RAG, LlamaIndex, n8n webhook concepts,
  email classification, Gradio and Streamlit user interfaces, and a FastAPI
  model endpoint.
- **Generative AI and model adaptation:** RAG with LangChain and LangGraph,
  Hugging Face model fine-tuning, LoRA, QLoRA, and PEFT.

## Repository Layout

```text
.
├── 01_agents/                 # Agent concepts and MCP examples (lessons 01–07)
├── 02_crewai/                 # CrewAI concepts and examples (lessons 08–18)
│   └── transactions.csv       # Synthetic transactions for lesson 18
├── 03_automation/             # RAG, n8n, UI, and API examples (lessons 19–25)
│   └── notes/                 # Local sample documents for CrewAI tools lesson
├── Advanced_RAG_with_LangChain_and_LangGraph.py
├── RAG_System_with_LangChain_and_LangGraph.py
├── knowledge_base.json        # Sample incident/runbook documents for root RAG
├── Fine-Tune_an_LLM_from_hf.ipynb
├── LoRA.ipynb
├── PEFT_LoRA.ipynb
├── PEFT_QLoRA.ipynb
├── rag_pipeline.ipynb
├── requirements.txt           # Small set of shared runtime dependencies
├── requirements-full.txt      # Dependencies for the numbered lessons
├── check.sh                   # Runs the numbered Python lessons' default modes
└── README.md
```

### Root-level notebooks and applications

| File | What it demonstrates |
| --- | --- |
| `RAG_System_with_LangChain_and_LangGraph.py` | Interactive LangGraph RAG workflow with document retrieval, answer generation, and a graph visualization. Uses `knowledge_base.json`. |
| `Advanced_RAG_with_LangChain_and_LangGraph.py` | Evidence-aware RAG with query classification, adaptive retrieval, evidence grading, bounded retries, citation checking, answer verification, and an insufficient-evidence fallback. Writes `workflow.mmd`. |
| `rag_pipeline.ipynb` | Notebook RAG pipeline that loads web content, splits text, uses hosted Hugging Face embeddings and a language model, and retrieves through Chroma. |
| `Fine-Tune_an_LLM_from_hf.ipynb` | Fine-tunes a Hugging Face DistilBERT classifier using the Yelp polarity dataset. |
| `LoRA.ipynb` | Fine-tunes a text classifier with LoRA and the Hugging Face Trainer. |
| `PEFT_LoRA.ipynb` | Applies PEFT LoRA adapters to a Hugging Face text-classification model. |
| `PEFT_QLoRA.ipynb` | Demonstrates quantized model loading with LoRA/PEFT. Hardware and bitsandbytes support vary by operating system and accelerator. |

### Numbered lessons

All commands below are run from the repository root. Unless a row says
otherwise, the command runs the lesson's default, local demonstration. See
[Setup](#setup) first.

#### `01_agents/` — Agent fundamentals

| Lesson | Topic | Run |
| --- | --- | --- |
| 01 | Agent loop, queue observation, and scaling decision | `python 01_agents/01_introduction_to_agentic_ai.py` |
| 02 | Agentic versus traditional decision flow | `python 01_agents/02_agentic_ai_vs_traditional_ai.py` |
| 03 | Agent architecture: perception, planning, tools, and verification | `python 01_agents/03_agent_architectures.py` |
| 04 | Bounded conversation memory and persistent facts with SQLite | `python 01_agents/04_ai_agent_memory.py` |
| 05 | Local simulation of A2A discovery, tasks, and artifact delivery | `python 01_agents/05_agent_to_agent_communication.py` |
| 06 | Function-based routing and a LangGraph state graph | `python 01_agents/06_ai_agent_frameworks.py`; add `--graph` to run the graph path |
| 07 | Read-only local CPU/RAM metrics exposed through MCP | `python 01_agents/07_model_context_protocol_mcp.py`; add `--client` to launch a local MCP client/server round trip |

Lesson 05 is a simplified simulation: it does not implement network transport,
authentication, or a full A2A protocol. Lesson 07's normal command prints local
metrics; `--client` requires the `mcp` package.

#### `02_crewai/` — CrewAI

Lessons 08–18 use local rules by default where noted in the scripts. The
`--live` variants construct CrewAI agents and can call an OpenAI model, which
may incur API charges.

| Lesson | Topic | Run |
| --- | --- | --- |
| 08 | Crew roles and a multi-step meetup plan | `python 02_crewai/08_introduction_to_crewai.py`; optional live mode: add `--live` |
| 09 | Read a local note with Python or CrewAI's file-reading tool | `python 02_crewai/09_crewai_tools.py`; add `--tools` to inspect installed tool options |
| 10 | Safe, typed custom arithmetic tool | `python 02_crewai/10_creating_custom_tools_for_crewai.py`; optional live mode: add `--live` |
| 11 | Passing story context and using CrewAI memory | `python 02_crewai/11_memory_in_crewai.py`; optional live mode: add `--live` |
| 12 | Local similarity ranking and CrewAI embedding configuration | `python 02_crewai/12_crewai_embeddings.py`; optional live mode: add `--live` |
| 13 | Sequential handoffs and manager-led collaboration | `python 02_crewai/13_crewai_collaboration.py`; live manager mode: `python 02_crewai/13_crewai_collaboration.py --live --manager` |
| 14 | Answering from a product knowledge source and handling unknowns | `python 02_crewai/14_crewai_knowledge.py`; optional live mode: add `--live` |
| 15 | Planning a workshop with prerequisite checks | `python 02_crewai/15_crewai_planning_and_reasoning.py`; live mode: add `--live`; live basic comparison: add `--live --basic` |
| 16 | Safe CrewAI CLI exploration | `python 02_crewai/16_crewai_cli.py`; add `--help-cli` to invoke the installed CLI's help |
| 17 | Event-driven CrewAI Flow | `python 02_crewai/17_crewai_flow.py`; add `--flow` to run the CrewAI flow |
| 18 | Synthetic transaction anomaly flags for human review | `python 02_crewai/18_fraud_detection_using_crewai.py`; optional live mode: add `--live` |

The local CrewAI modes do not require an API key. Live modes require
`OPENAI_API_KEY`; the scripts use `OPENAI_MODEL` when set and otherwise default
to `gpt-4o-mini`. Lesson 13's `--manager` and lesson 15's `--basic` modify the
live CrewAI process. Lesson 18 reads the included synthetic
`02_crewai/transactions.csv`; its heuristic flags are educational and cannot
establish that a transaction is fraudulent.

#### `03_automation/` — RAG, automation, and deployment

| Lesson | Topic | Run |
| --- | --- | --- |
| 19 | Local agentic retrieval, one expanded-query retry, cited evidence, and abstention | `python 03_automation/19_agentic_rag.py` |
| 20 | Route arithmetic or document questions to tools and a local LlamaIndex keyword index | `python 03_automation/20_agentic_rag_with_llamaindex.py`; add `--index` to run the index path |
| 21 | Local webhook workflow rehearsal and conditional routing | `python 03_automation/21_introduction_to_n8n.py`; optional POST: add `--post` |
| 22 | Rule-based email classification and draft n8n-style actions | `python 03_automation/22_automated_email_classifier_with_n8n.py` |
| 23 | Tabbed Gradio demo: text classification, synthetic housing regression, and optional summarization | `python 03_automation/23_ai_deployment_with_gradio.py`; add `--serve` to start the UI |
| 24 | Streamlit chat with a local glossary or optional Gemini response | `python -m streamlit run 03_automation/24_ai_deployment_with_streamlit.py --server.address 127.0.0.1 -- --ui` |
| 25 | Iris classifier exposed through a validated FastAPI endpoint | `python 03_automation/25_deploying_ml_models_with_fastapi.py`; add `--serve` to start the API |

Lesson 21's `--post` sends its synthetic sample payload to
`http://localhost:5678/webhook-test/queue`; first start n8n, create a **POST
Webhook** node with path `queue`, and click **Listen for test event**. Without
`--post`, it only runs locally. Lesson 22 only creates sample classifications
and draft actions; it does not send email or create calendar events.

Lesson 23's live summarization tab needs `OPENAI_API_KEY` and uses
`OPENAI_MODEL` or `gpt-4o-mini`. Lesson 24 works with a local glossary when
`GEMINI_API_KEY` is absent; the optional Gemini path uses `GEMINI_MODEL` or
`gemini-2.5-flash`. Lesson 25 serves locally at `127.0.0.1:8010`; its
interactive API documentation is at `http://127.0.0.1:8010/docs`.

## Setup

### 1. Clone the repository

Replace `<repository-url>` with the clone URL for this repository:

```bash
git clone <repository-url>
cd generative-ai
```

Run lesson commands from this `generative-ai` directory so relative sample
paths resolve as expected.

### 2. Create and activate a virtual environment

Python 3.10 or newer is recommended.

**macOS / Linux / WSL (Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows PowerShell:**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell prevents activation, either follow your organization's
PowerShell policy or use Command Prompt:

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
```

Using a virtual environment keeps this project's packages separate from other
Python projects. The `.venv/` directory is ignored by Git.

### 3. Install dependencies

Choose the installation that matches the examples you intend to run.

**Numbered lessons (CrewAI, MCP, interfaces, API, and local ML demos):**

```bash
python -m pip install -r requirements-full.txt
```

**Root-level LangChain/LangGraph RAG scripts:**

The full requirements file includes LangGraph and OpenAI, but the root scripts
also need the following LangChain and visualization packages:

```bash
python -m pip install langchain-core langchain-openai langchain-text-splitters langgraph pydantic matplotlib networkx typing-extensions
```

**Jupyter notebooks:**

```bash
python -m pip install jupyter notebook ipykernel
```

For the fine-tuning and LoRA notebooks, install the model-training stack:

```bash
python -m pip install torch transformers datasets accelerate peft
```

`PEFT_QLoRA.ipynb` additionally uses bitsandbytes quantization:

```bash
python -m pip install bitsandbytes
```

PyTorch and bitsandbytes accelerator support depends on your operating system,
Python version, hardware, and CUDA setup. For GPU use, install the PyTorch build
that matches your system by following the official PyTorch installation
instructions; a GPU is not necessary for every notebook, but CPU training can
be slow and memory-intensive.

For `rag_pipeline.ipynb`, install its separate RAG dependencies:

```bash
python -m pip install langchain-community langchain-huggingface langchain-classic langchain-text-splitters chromadb
```

This notebook uses hosted Hugging Face endpoints and requires a Hugging Face
access token. Set `HUGGINGFACEHUB_API_TOKEN` in the environment or provide the
token when prompted by the notebook.

You can install more than one group into the same environment, but the
fine-tuning stack, CrewAI, and fast-moving integrations may have incompatible
version constraints. If package resolution fails, create a separate virtual
environment for the notebook or application stack instead of forcing
incompatible versions together.

### What the requirements files contain

- `requirements.txt` is a small shared set: `psutil`, `scikit-learn`,
  `fastapi`, and `httpx`.
- `requirements-full.txt` supplies the main numbered-lesson stack, including
  CrewAI, LlamaIndex core, LangGraph, Gradio, Streamlit, Google GenAI, FastAPI,
  Uvicorn, MCP, OpenAI, scikit-learn, and supporting packages.
- Neither file installs Jupyter, PyTorch, Transformers, PEFT, bitsandbytes, or
  every optional LangChain package used by the root scripts and RAG notebook.
  Install those using the commands above when needed.

## Configuration and API Keys

Most numbered lessons run without credentials. A key is only needed when
choosing a mode that calls a hosted model.

**macOS / Linux / WSL (Bash):**

```bash
export OPENAI_API_KEY="your-openai-api-key"
export OPENAI_MODEL="gpt-4o-mini"
export CHAT_MODEL="gpt-4.1-mini"
export EMBEDDING_MODEL="text-embedding-3-small"
export GEMINI_API_KEY="your-gemini-api-key"
export GEMINI_MODEL="gemini-2.5-flash"
export HUGGINGFACEHUB_API_TOKEN="your-hugging-face-token"
```

**Windows PowerShell:**

```powershell
$env:OPENAI_API_KEY = "your-openai-api-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
$env:CHAT_MODEL = "gpt-4.1-mini"
$env:EMBEDDING_MODEL = "text-embedding-3-small"
$env:GEMINI_API_KEY = "your-gemini-api-key"
$env:GEMINI_MODEL = "gemini-2.5-flash"
$env:HUGGINGFACEHUB_API_TOKEN = "your-hugging-face-token"
```

These shell variables apply to processes started from that shell. The Python
scripts read environment variables directly; they do not automatically load a
`.env` file. Do not put credentials in source code, notebooks, commits, or
screenshots. Hosted model calls can incur charges and send the submitted prompt
or conversation to that provider.

| Variable | Used by | Default / purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | Root RAG scripts, CrewAI `--live` lessons, Gradio summarization | Required for OpenAI calls |
| `OPENAI_MODEL` | CrewAI live examples and Gradio summarization | `gpt-4o-mini` |
| `CHAT_MODEL` | Advanced root RAG script | `gpt-4.1-mini` |
| `EMBEDDING_MODEL` | Advanced root RAG script | `text-embedding-3-small` |
| `GEMINI_API_KEY` | Streamlit lesson 24 | If absent, the local glossary is used |
| `GEMINI_MODEL` | Streamlit lesson 24 | `gemini-2.5-flash` |
| `HUGGINGFACEHUB_API_TOKEN` | `rag_pipeline.ipynb` | Token for hosted Hugging Face endpoints |

The beginner root RAG script currently uses `gpt-4.1` and
`text-embedding-3-large` in its code. The advanced RAG script uses the
`CHAT_MODEL` and `EMBEDDING_MODEL` variables shown above.

## Running the Root RAG Applications

### Beginner LangChain and LangGraph RAG

Install the root RAG dependencies, set `OPENAI_API_KEY`, then run:

```bash
python RAG_System_with_LangChain_and_LangGraph.py
```

Enter questions at the prompt. Type `exit`, `quit`, or `stop` to end the
session. The script loads `knowledge_base.json`, creates an in-memory vector
store, visualizes its workflow, and calls OpenAI for embeddings and answers.

### Advanced evidence-aware RAG

After installing the same dependencies and setting `OPENAI_API_KEY`, run:

```bash
python Advanced_RAG_with_LangChain_and_LangGraph.py
```

Ask questions about the sample runbooks and historical incidents. The graph
classifies intent, retrieves and evaluates evidence, retries with a revised
query when appropriate, checks citations, and can abstain if evidence is
insufficient. Type `exit`, `quit`, or `stop` to leave. The script writes the
workflow visualization to `workflow.mmd` in the repository root.

The included knowledge base is example data, not a live operational source.
Historical incidents do not prove the cause of a current incident, and the
sample does not contain real credentials.

## Running the Notebooks

From the activated environment at the repository root:

```bash
jupyter notebook
```

Alternatively:

```bash
jupyter lab
```

Open a notebook in the browser and run its cells in order. The fine-tuning
notebooks download public Hugging Face models and datasets; allow time and disk
space for those downloads. Dataset access, gated-model access, hardware
requirements, package versions, and cell ordering can affect whether a
particular notebook runs unchanged.

`rag_pipeline.ipynb` also fetches web documents and uses hosted Hugging Face
embedding and text-generation endpoints, so it needs internet access and an
appropriate Hugging Face token. Treat fetched content and generated answers as
untrusted until independently verified.

## Running the Web Interfaces and API

Start each service from the repository root in an activated environment.

**Gradio:**

```bash
python 03_automation/23_ai_deployment_with_gradio.py --serve
```

Open the local address printed by Gradio. The classifier and housing example
are small teaching demos, not validated models. The summarization tab requires
`OPENAI_API_KEY`.

**Streamlit:**

```bash
python -m streamlit run 03_automation/24_ai_deployment_with_streamlit.py --server.address 127.0.0.1 -- --ui
```

Open the local URL printed by Streamlit. Without `GEMINI_API_KEY`, chat uses a
small local glossary. With the key, submitted conversation history is sent to
Gemini.

**FastAPI:**

```bash
python 03_automation/25_deploying_ml_models_with_fastapi.py --serve
```

Visit `http://127.0.0.1:8010/docs` to try the `/predict` endpoint. The app
trains a Gaussian Naive Bayes classifier on the built-in Iris dataset when it
starts. It listens on the loopback interface by default, rather than exposing
the service to the public network.

## Validation and Troubleshooting

Run the local default mode of every numbered Python lesson from Bash:

```bash
bash check.sh
```

`check.sh` iterates through `01_agents/`, `02_crewai/`, and `03_automation/`
Python files and executes them with `python`. It is a smoke-run helper, not a
unit-test suite; it does not run optional flags such as `--live`, `--serve`,
`--post`, or `--index`. Run it in an activated environment with
`requirements-full.txt` installed. It requires Bash (available in WSL, Git
Bash, and macOS/Linux terminals).

Common issues:

- **`ModuleNotFoundError`:** activate the intended virtual environment and
  install the dependency group for that lesson. The two requirements files do
  not cover every notebook or root RAG dependency.
- **API authentication or quota errors:** check the relevant environment
  variable, account access, network connectivity, and provider billing limits.
  A local mode may be available instead of a live mode.
- **Slow model or dataset download:** notebooks may fetch large artifacts on
  first run. Confirm available disk space and internet access.
- **GPU / bitsandbytes errors:** install a PyTorch and bitsandbytes build
  compatible with your operating system, Python, and CUDA setup, or run a
  non-quantized example on supported hardware.
- **n8n connection refused:** start n8n, configure the local test webhook
  described in lesson 21, and only then use `--post`.
- **Port already in use:** stop the other local service or configure its port
  using that framework's supported options.

## Safety and Usage Notes

- These examples are for education and experimentation; validate outputs
  before using them to make decisions.
- Agent and automation examples are mostly simulations. Lesson 22 does not
  send messages, and lesson 21 only sends a payload when explicitly run with
  `--post`.
- Live LLM options make external requests. Review prompts and data before
  sending them, protect credentials, and account for provider costs.
- The fraud-review, sentiment, housing, and Iris examples are demonstrations,
  not production models or professional advice.
- Do not expose local demo servers to untrusted networks without adding
  appropriate authentication, authorization, input controls, and deployment
  safeguards.
- Generated local artifacts such as `workflow.mmd`, model caches, and
  framework working directories are not source data and may be regenerated.

## Contributing

Keep examples self-contained and runnable from the repository root where
practical. Update this README and the relevant dependency instructions when
adding or changing a lesson, its command-line options, sample data, or
environment variables. Never commit API keys, personal data, or downloaded
model artifacts.
