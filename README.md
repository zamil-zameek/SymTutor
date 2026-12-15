# MathSet: a multi-agent maths practice-set generator

AI Engineering (IC00BD87) final project, University of Oulu, 2026.

A tutor types a request such as *"6 IGCSE questions on quadratic equations, mixed
difficulty"*. A team of agents built with **Google ADK** plans the set, writes the questions
in parallel, **checks every answer with SymPy**, fixes the ones that fail, and asks the
tutor to approve the set before exporting a worksheet and an answer key.

## Architecture

```
SequentialAgent  mathset_pipeline
├─ 1. guardrail          LlmAgent (GPT OSS Safeguard 20B) + deterministic pre-check
├─ 2. planner            LlmAgent (Gemma4 31B)            -> state["plan"]
├─ 3. writer_team        ParallelAgent                    (concurrent fan-out)
│     ├─ writer_1        LlmAgent  exam-style questions
│     ├─ writer_2        LlmAgent  real-world context questions
│     └─ writer_3        LlmAgent  multi-step questions
├─ 4. verification_loop  LoopAgent (max 4 rounds)         (fan-in + maker-checker)
│     ├─ verifier        LlmAgent + tool verify_answer (SymPy)
│     ├─ quality_gate    BaseAgent: stops the loop when nothing fails
│     └─ fixer           LlmAgent: rewrites failed questions
└─ 5. exporter           LlmAgent + tools ask_human_approval, export_worksheet
```

Agents share data through ADK session state (`plan`, `questions`, `verification`, ...).

## Setup

Lehmus AI works only from the University network, so connect to the **University VPN** first.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # macOS/Linux: cp .env.example .env
# open .env and paste the Lehmus API key from Moodle
python check_lehmus.py        # every model should print [OK]
```

## Run

```bash
python main.py --topic "quadratic equations" --level IGCSE --count 6
python main.py --request "8 IB Maths AA SL questions on differentiation, mixed difficulty"
python main.py --topic "fractions" --level GCSE --count 5 --auto-approve   # no approval prompt
```

The worksheet, answer key and a JSON trace of the run are written to `output/`.

## Tests and evaluation

```bash
python -m pytest tests -q     # offline: SymPy tool + whole pipeline with a scripted fake LLM
python eval/run_eval.py       # online: 12 cases (8 generation, 4 should be blocked) -> eval/results.csv
```

## Project layout

| Path | Contents | Owner |
|---|---|---|
| `mathset/config.py` | env settings, Lehmus model factory | A |
| `mathset/agents/guardrail.py`, `planner.py`, `exporter.py` | guardrail, planner, exporter agents | A |
| `mathset/pipeline.py`, `main.py` | orchestration and CLI | A |
| `mathset/agents/writers.py` | three parallel writer agents | B |
| `eval/` | evaluation cases and script | B |
| `mathset/agents/verifier.py` | verifier, quality gate, fixer, loop | C |
| `mathset/tools/sympy_check.py`, `tests/` | SymPy tool and tests | C |
| `mathset/tools/export_tools.py` | human approval and export tools | A |
