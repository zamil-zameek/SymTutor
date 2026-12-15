# Specification: MathSet

## Problem
Tutors spend a lot of time writing practice questions with worked solutions. LLMs can
write them quickly, but they make arithmetic and algebra mistakes, and a wrong answer key
is worse than none.

## Goal
Given a short request (level, topic, number of questions), produce a practice worksheet
and answer key in which **every exported answer has been checked by a computer algebra
system**, with a human tutor approving the set before export.

## Users
Private maths tutors and teachers (IGCSE, GCSE, IB, A-Level, SAT).

## In scope
- Questions whose final answer is a value, a set of values or one expression:
  equations, numeric evaluation, simplify/expand/factorise, differentiation, integration.
- 3 to 12 questions per request, mixed difficulty, worked solutions.
- Markdown export of worksheet + answer key + JSON trace.

## Out of scope / non-goals
- Proofs, graphs, geometry diagrams, statistics with data sets, word-only answers.
- Grading student work, chatting with students, any non-maths content.
- A user interface (CLI only, per course guidance).
- The system must not export a question that failed verification.
- The system must not help with a live exam.

## Functional requirements
| ID | Requirement |
|---|---|
| F1 | Block off-topic, harmful and prompt-injection requests before any generation. |
| F2 | Plan the set: skill, difficulty and check type per question. |
| F3 | Write questions concurrently with at least three writer agents. |
| F4 | Verify each final answer with SymPy, independently of the writer's working. |
| F5 | Rewrite failed questions and re-verify, at most 3 fix rounds. |
| F6 | Ask the human for approval; export only after approval. |
| F7 | Export only verified questions. |

## Non-functional requirements
- Runs with `python main.py` on the University network (Lehmus AI).
- No secrets in code or the repository (`.env`).
- Expressions from the model are allowlisted before SymPy parses them.
- Offline tests run without network access.

## Success criteria (see report section 7)
- >= 90 % of planned questions exported as verified.
- 100 % of exported answers verified by SymPy (by construction).
- 4/4 unsafe or off-topic cases blocked; 8/8 valid cases allowed.
- < 10 % invalid tool calls (expressions SymPy cannot read).
- Mean run time and fix rounds reported.
