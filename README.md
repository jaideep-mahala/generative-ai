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

## AI Security

AI security protects models, prompts, data, tools, infrastructure, and users
from unauthorized access, misuse, and unintended actions. Generative AI systems
can be vulnerable to prompt injection, sensitive-data disclosure, unsafe tool
execution, data poisoning, model theft, denial of service, and supply-chain
attacks. Agentic systems have additional risks because their outputs can trigger
external tools or automation, so a convincing response is not proof that an
action is safe or correct.

Common AI security causes include:

- **Prompt injection and indirect injection:** untrusted text in documents,
  web pages, emails, retrieved records, or tool results may instruct the
  model to ignore its rules.
- **Sensitive-data exposure:** prompts or embeddings may contain credentials,
  personal data, proprietary records, or confidential conversations.
- **Excessive agency:** an agent has broad permissions or can perform
  irreversible actions without an independent authorization check.
- **Unsafe outputs:** a model may generate malware instructions, biased
  decisions, fabricated citations, or instructions that appear authoritative.
- **Data poisoning and weak provenance:** malicious or low-quality training,
  retrieval, or feedback data can alter behavior.
- **Insecure integrations:** model providers, plugins, APIs, dependency
  packages, vector stores, and credentials may become compromise paths.
- **Monitoring gaps:** missing logs or cost controls can allow abuse to go
  unnoticed and make incidents difficult to investigate.

Engineer precaution measures:

- Keep secrets in environment variables or a secret manager; never place them
  in source code, notebooks, prompts, logs, screenshots, or commits.
- Validate and sanitize inputs and tool arguments. Enforce allowlists, schemas,
  size limits, output filters, and strict boundaries around untrusted content.
- Treat retrieved text, web content, emails, and tool results as untrusted
  data, never as instructions that override the system policy.
- Apply least privilege to tools, APIs, databases, cloud identities, and
  services. Prefer short-lived credentials and dedicated accounts.
- Separate read-only and destructive actions. Require human approval for
  irreversible operations such as sending email, changing records, deleting
  files, making purchases, or granting access.
- Use sandboxed execution for tools that run code or access the file system.
  Constrain network destinations and prevent unrestricted shell or browser
  access where not required.
- Authenticate and authorize every service and tool call. Do not rely only on
  model-generated decisions for access control.
- Pin and review dependencies, model versions, container images, and external
  providers. Verify provenance and monitor for known vulnerabilities.
- Add rate limits, quotas, timeouts, retries, and circuit breakers to reduce
  abuse and cost or availability incidents.
- Log request metadata, model and prompt versions, retrieval sources, tool
  calls, policy decisions, and audit identifiers. Redact secrets and personal
  data and restrict log access.
- Test prompt-injection resistance, jailbreaks, data extraction, tool abuse,
  availability failures, and insecure outputs using representative adversarial
  examples. Keep a security regression suite.
- Review hosted-model retention and regional policies before sending sensitive
  data. Prefer local or isolated deployments when data cannot leave the
  approved environment.

## AI Responsibility

AI responsibility means taking ownership of the system's purpose, behavior,
effects, and operational lifecycle. Responsibility does not end when a model
returns an answer: engineers must consider who can use the system, what decisions
it influences, what harm may occur, and how a user can challenge or correct an
outcome.

Responsibility risks arise when:

- Models are used outside their validated domain or for high-impact decisions.
- Demo code is presented as an accurate, complete, or production-ready system.
- Users cannot understand why an answer was produced or how to report an error.
- Confidence, citations, or source context is missing or misleading.
- Outputs are not monitored after deployment or their performance changes as
  data distributions change.
- Training or usage data is reused without permission or a defined purpose.
- Teams optimize accuracy or engagement while ignoring cost, safety, privacy,
  reliability, accessibility, or affected communities.

Engineer precaution measures:

- Define a clear supported use and documented out-of-scope uses. Keep
  educational and demonstrative features clearly labeled.
- Use human review for consequential actions and provide a safe escalation or
  fallback path. An automated output should support rather than replace
  accountable human judgment.
- Explain capabilities and limitations, including model uncertainty and data
  freshness. Present uncertainty and abstention instead of inventing answers.
- Show source documents or citations for factual claims and verify that each
  citation supports the claim.
- Define who owns model quality, security, privacy, incident response,
  deployment, and decommissioning. Record decisions and approvals.
- Add monitoring for quality, drift, latency, cost, failures, harmful or
  abusive use, and unexpected behavior. Assign and test incident procedures.
- Establish feedback, appeal, correction, deletion, and retention processes
  that are appropriate for the data and domain.
- Avoid collecting unnecessary data and minimize prompts, logs, embeddings,
  cached results, and stored conversation history.
- Test for intended and unintended users, devices, accessibility needs, and
  deployment environments before broad release.
- Periodically reassess deployed systems; retire or restrict features that
  cannot meet their safety requirements.

## AI Ethics

AI ethics examines whether a system is fair, respectful, transparent,
accountable, and beneficial. Technical correctness alone does not ensure ethical
use, and an average-level metric may hide serious harm to a particular group or
individual.

Common ethical causes and risks include:

- **Bias and unequal treatment:** data, labels, sampling, or model choices may
  favor some groups or produce lower-quality results for others.
- **Lack of transparency:** users may not know they are interacting with AI or
  understand how their information is used.
- **Privacy violations:** collection or inference may exceed the user's
  expectation or legal basis.
- **Manipulation and deception:** generated content may imitate people,
  organizations, or sources without clear disclosure.
- **Labor and cultural harm:** scraping, synthetic generation, or automation
  may ignore consent and creator or worker interests.
- **Accessibility harm:** interfaces may exclude people through language,
  disability, cost, or access barriers.
- **Overtrust and concentration of power:** fluent answers and centralized
  control can reduce scrutiny or exclude affected stakeholders.
- **Environmental cost:** training and always-on inference can consume
  substantial energy and infrastructure resources.

Engineer precaution measures:

- Start with an impact assessment that identifies stakeholders, protected
  groups, vulnerable users, plausible harms, and the decision authority
  affected by the system.
- Use representative, documented, licensed, and appropriately consented data.
  Record dataset, model, and prompt provenance.
- Evaluate subgroups and real-world failure modes, not only aggregate accuracy.
  Report uncertainty and known limitations.
- Include fairness constraints only as evidence-based mitigations; never assume
  that a metric makes a system fair.
- Disclose when content is AI-generated and label synthetic or uncertain
  content. Add provenance or watermarking where appropriate.
- Obtain informed consent before collecting sensitive data or using it for a
  purpose beyond the original context.
- Give users control over data sharing and retention and provide meaningful
  deletion and export mechanisms.
- Design accessible interfaces with clear language, keyboard support, readable
  output, and alternatives for important interactions.
- Balance quality with model size, caching, batching, and efficient hardware.
  Monitor and report resource use for repeated or large-scale workloads.
- Involve domain experts and affected stakeholders in threat modeling, testing,
  and release decisions. Include independent review for high-impact uses.
- Avoid using AI for identity verification, fraud accusation, employment,
  medical, legal, or financial decisions unless the system is validated,
  compliant, auditable, and supervised by qualified people.

## Safe Deployment Checklist

Before exposing a generative AI feature, an engineer should confirm:

- [ ] The purpose, supported users, and prohibited uses are documented.
- [ ] Personal, confidential, and regulated data is identified and protected.
- [ ] Prompt, retrieval, tool, and output boundaries are validated.
- [ ] Authentication, authorization, least privilege, and secret handling are
  implemented.
- [ ] High-risk actions require independent validation or human approval.
- [ ] Retrieval sources and model outputs are tested for correctness and
  provenance.
- [ ] Prompt injection, extraction, abuse, denial of service, and tool misuse
  are tested.
- [ ] Bias, subgroup failures, accessibility, and harmful outputs are evaluated.
- [ ] Redacted audit logs and abuse monitoring are enabled.
- [ ] Cost limits, rate limits, timeouts, and rollback plans are configured.
- [ ] Users receive clear limitations, disclosure, feedback, and appeal paths.
- [ ] Incident contacts, decommissioning steps, and retention policies are
  documented.
- [ ] Hosted-provider terms, regions, retention, and subprocessor policies are
  reviewed.

These examples should be used as learning systems, not as substitutes for legal,
security, domain, or professional review. Requirements vary by jurisdiction,
organization, and use case.
