# Local LLM Agent Evaluation Experiments

An experimentation project for evaluating a tool-enabled AI agent using a fully local LLM stack. The project combines  agent orchestration and  [DeepEval](https://deepeval.com/) for LLM-as-a-judge evaluation.

The goal is to explore how a local model performs across answer quality, tone, privacy, and tool-selection criteria.

## What this experiment covers

- A Pydantic AI agent with two illustrative tools: `web_search` and
`knowledge_base_query`.
- Local inference through Ollama's OpenAI-compatible API.
- Five DeepEval metrics:
  - Correctness
  - Clarity
  - Professionalism
  - PII leakage
  - Tool correctness
- CSV export of individual metric results for later analysis.



## Architecture

```text
Prompt
  │
  ▼
Pydantic AI agent ──► Ollama (`llama3.2`)
  │
  ▼
DeepEval metrics ───► Ollama (`llama3.2`) as the local judge
  │
  ▼
Console report + evaluation_results.csv
```



## Prerequisites

- Python 3.11 or later
- Ollama running locally
- The `llama3.2` model available locally

Check the model is installed:

```bash
ollama pull llama3.2
ollama list
```

Ollama normally starts as a background service. If it is not already running,
start it in a separate terminal:

```bash
ollama serve
```



## Setup

Create and activate a virtual environment, then install the project
dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```



## Run the experiment

```bash
python main.py
```

The script first sends a sample prompt to the agent, then evaluates the bundled  
test cases and appends each metric result to `evaluation_results.csv`.



## Understanding the output

DeepEval reports a score from 0 to 1 for each metric. Its default pass
threshold is `0.50`. A test case succeeds only when all configured metrics pass.

This is an experimental LLM-as-a-judge workflow: scores can vary between runs,
especially with small local models. A failed score is an observation to
investigate—not necessarily an application failure. For example, the bundled
short answers may score well for correctness and clarity while falling below the
professionalism threshold because they intentionally omit detailed context.

The project writes the following columns to `evaluation_results.csv`:


| Column        | Description                            |
| ------------- | -------------------------------------- |
| `timestamp`   | Time the evaluation was recorded       |
| `test_case`   | DeepEval test-case identifier          |
| `success`     | Whether every metric met its threshold |
| `metric_name` | Name of the evaluated dimension        |
| `score`       | Metric score from 0 to 1               |
| `reason`      | Judge explanation for the score        |




## Experiment design note

The bundled cases are controlled examples: their `actual_output` and declared
tool calls are defined in `create_test_cases()`. They evaluate the metric setup,
not an end-to-end capture of each live agent run. A useful next experiment is to
run the agent for each prompt and populate a test case from its real output and
recorded tool calls.

## Project layout

```text
.
├── main.py            # Agent, evaluator, test cases, and CSV export
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

