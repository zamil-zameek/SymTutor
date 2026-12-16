# SymTutor: a multi-agent maths practice-set generator

Type a request such as *"6 IGCSE questions on quadratic equations, mixed difficulty"*. A team of
agents built with **Google ADK** plans the set, writes the questions in parallel, **checks every
answer with SymPy**, fixes the ones that fail, and asks you to approve the set before exporting a
worksheet and an answer key.

Built because LLMs write practice questions quickly but get the maths wrong often enough that an
answer key can't be trusted. Here, nothing is exported unless a computer algebra system agrees
with the answer.

## Architecture

```
SequentialAgent  mathset_pipeline
├─ 1. guardrail          LlmAgent (safety classifier) + deterministic pre-check
├─ 2. planner            LlmAgent                         -> state["plan"]
├─ 3. writer_team        ParallelAgent                    (concurrent fan-out)
│     ├─ writer_1        exam-style questions
│     ├─ writer_2        real-world context questions
│     └─ writer_3        multi-step questions
├─ 4. verification_loop  LoopAgent (max 4 rounds)         (fan-in + generator/verifier loop)
│     ├─ verifier        LlmAgent + tool verify_answer (SymPy)
│     ├─ quality_gate    BaseAgent: stops the loop when nothing fails
│     └─ fixer           LlmAgent: rewrites failed questions
└─ 5. exporter           LlmAgent + tools ask_human_approval, export_worksheet
```

Agents share data through ADK session state (`plan`, `questions`, `verification`, ...).
The verifier translates each question into a SymPy check on its own, so it never trusts the
writer's working. SymPy input is allowlisted before parsing.

Supported question types: equations (including simultaneous linear equations), numerical
evaluation, simplify / expand / factorise, differentiation and integration.

## Setup

The Python package is called `mathset`.

Works with any OpenAI-compatible LLM server (vLLM, Ollama, LM Studio or a hosted API).
Tested with Gemma 4 31B for the main agents and GPT OSS Safeguard 20B for the guardrail.

```bash
git clone https://github.com/zamil-zameek/SymTutor.git
cd SymTutor
conda create -n symtutor python=3.12 -y
conda activate symtutor
pip install -r requirements.txt
cp .env.example .env          # Windows: copy .env.example .env
# edit .env: server URL, key and model names
python check_connection.py    # every model should print [OK]
```

## Run

```bash
python main.py --topic "quadratic equations" --level IGCSE --count 6
python main.py --request "8 IB Maths AA SL questions on differentiation, mixed difficulty"
python main.py --topic "fractions" --level GCSE --count 5 --auto-approve   # no approval prompt
```

The worksheet, answer key and a JSON trace of the run are written to `output/`.
An example run is in `docs/`.

## Tests and evaluation

```bash
python -m pytest tests -q     # offline: SymPy tool + whole pipeline with a scripted fake LLM
python eval/run_eval.py       # 12 cases (8 generation, 4 that should be blocked) -> eval/results.csv
```

| Metric | Result |
|---|---|
| Guardrail decisions correct | 12/12 |
| Planned questions verified by SymPy | 42/43 (98%) |
| Valid requests exported | 8/8 |
| Mean run time per request | ~90 s |

## Project layout

| Path | Contents |
|---|---|
| `mathset/config.py` | settings and model factory |
| `mathset/agents/` | guardrail, planner, writers, verifier loop, exporter |
| `mathset/tools/sympy_check.py` | SymPy verification tool |
| `mathset/tools/export_tools.py` | human approval and export tools |
| `mathset/pipeline.py`, `main.py` | orchestration and command-line interface |
| `eval/` | evaluation cases, script and results |
| `tests/` | unit tests and offline pipeline test |
