"""SymPy verification tool used by the Verifier agent.

Owner: Person C

The Verifier turns each question into a SymPy check and calls
`verify_answer`. The tool independently computes the result and compares it
with the Writer's claimed final answer. Results are stored in session state
under "verification" so the loop can decide whether more fixing is needed.

Security: sympy's parser uses eval() internally, so every expression from
the model is checked against a strict character and name allowlist before
parsing (see `_sanitize`).
"""
from __future__ import annotations

import re
from typing import Any

import sympy as sp
from google.adk.tools import ToolContext
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

MAX_LEN = 300
_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z+\-*/^().,;=\s_]*$")
_FUNCS = {
    "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "log": sp.log, "ln": sp.log, "exp": sp.exp, "abs": sp.Abs, "Abs": sp.Abs,
    "pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo,
}
_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)
CHECK_TYPES = ("solve", "evaluate", "equivalent", "differentiate", "integrate")


class UnsafeExpression(ValueError):
    pass


def _sanitize(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise UnsafeExpression("empty expression")
    if len(text) > MAX_LEN:
        raise UnsafeExpression(f"expression longer than {MAX_LEN} characters")
    if not _ALLOWED_CHARS.match(text):
        raise UnsafeExpression("expression contains characters that are not allowed")
    if "__" in text:
        raise UnsafeExpression("double underscores are not allowed")
    for word in re.findall(r"[A-Za-z_]+", text):
        if len(word) > 1 and word not in _FUNCS:
            # Only single-letter variables and allowlisted functions; write xy as x*y.
            raise UnsafeExpression(f"unknown name '{word}' (write products like x*y)")
    return text


def _parse(text: str) -> sp.Expr:
    text = _sanitize(text)
    local = dict(_FUNCS)
    for ch in set(re.findall(r"[A-Za-z]", text)):
        if ch not in ("e", "E"):
            local.setdefault(ch, sp.Symbol(ch))
    return parse_expr(text, local_dict=local, global_dict={"__builtins__": {}, **_sympy_globals()},
                      transformations=_TRANSFORMS, evaluate=True)


def _sympy_globals() -> dict[str, Any]:
    # parse_expr needs these names to build numbers and symbols.
    return {
        "Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational,
        "Symbol": sp.Symbol, "Function": sp.Function,
    }


def _parse_equation(text: str) -> sp.Expr:
    """'2x + 3 = 7' -> 2x + 3 - 7 ; '2x - 4' -> 2x - 4 (taken as = 0)."""
    if text.count("=") > 1:
        raise UnsafeExpression("use at most one '=' sign")
    if "=" in text:
        lhs, rhs = text.split("=")
        return _parse(lhs) - _parse(rhs)
    return _parse(text)


def _parse_answer_set(answer: str, variable: str) -> set:
    """'x = 2, x = -3' / '2, -3' / '{2, -3}' / 'x = 2 or x = -3' -> {2, -3}."""
    if re.search(r"no\s+(real\s+)?(solutions?|roots?)|empty|none", answer, re.I):
        return set()
    cleaned = answer.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\b(or|and)\b", ",", cleaned)
    pieces = [p.strip() for p in cleaned.split(",") if p.strip()]
    named = [p for p in pieces if "=" in p]
    # "x = 3, y = 1": keep only the pieces about the requested variable.
    if named and any(p.split("=", 1)[0].strip() != variable for p in named):
        pieces = [p for p in pieces if "=" in p and p.split("=", 1)[0].strip() == variable]
    values = set()
    for piece in pieces:
        if "=" in piece:
            piece = piece.split("=", 1)[1]
        values.add(sp.nsimplify(_parse(piece)))
    return values


def _same_number(a: sp.Expr, b: sp.Expr) -> bool:
    if sp.simplify(a - b) == 0:
        return True
    try:
        return abs(complex(sp.N(a)) - complex(sp.N(b))) < 1e-6 * max(1.0, abs(complex(sp.N(b))))
    except (TypeError, ValueError):
        return False


def check(check_type: str, expression: str, variable: str, claimed_answer: str) -> dict:
    """Pure function: run one check without touching session state."""
    check_type = (check_type or "").strip().lower()
    if check_type not in CHECK_TYPES:
        return {"passed": False, "error": f"check_type must be one of {CHECK_TYPES}"}
    try:
        var = sp.Symbol(_sanitize(variable or "x"))
        if check_type == "solve" and ";" in expression:
            # Simultaneous equations: "2x + y = 7; x - y = 2" -> value(s) of `variable`.
            eqs = [_parse_equation(part) for part in expression.split(";") if part.strip()]
            if len(eqs) > 4:
                raise UnsafeExpression("at most 4 simultaneous equations")
            unknowns = sorted(set().union(*(e.free_symbols for e in eqs)), key=str)
            if var not in unknowns:
                raise UnsafeExpression(f"variable {var} does not appear in the equations")
            sols = sp.solve(eqs, unknowns, dict=True)
            truth = {sp.nsimplify(sol[var]) for sol in sols if var in sol and sol[var].is_real is not False}
            claimed = _parse_answer_set(claimed_answer, str(var))
            passed = len(truth) == len(claimed) and all(
                any(_same_number(t, c) for c in claimed) for t in truth
            )
            computed = sorted(str(t) for t in truth)
        elif check_type == "solve":
            expr = _parse_equation(expression)
            truth = set(sp.nsimplify(s) for s in sp.solve(expr, var) if s.is_real is not False)
            claimed = _parse_answer_set(claimed_answer, str(var))
            passed = len(truth) == len(claimed) and all(
                any(_same_number(t, c) for c in claimed) for t in truth
            )
            computed = sorted(str(t) for t in truth)
        elif check_type == "evaluate":
            truth = sp.simplify(_parse(expression))
            claimed = _parse(claimed_answer.split("=")[-1])
            passed = _same_number(truth, claimed)
            computed = str(truth)
        elif check_type == "equivalent":
            truth = _parse(expression)
            claimed = _parse(claimed_answer.split("=")[-1])
            passed = sp.simplify(truth - claimed) == 0
            computed = str(sp.simplify(truth))
        elif check_type == "differentiate":
            truth = sp.diff(_parse(expression), var)
            claimed = _parse(claimed_answer.split("=")[-1])
            passed = sp.simplify(truth - claimed) == 0
            computed = str(sp.simplify(truth))
        else:  # integrate: the derivative of the claimed antiderivative must match
            integrand = _parse(expression)
            claimed_txt = re.sub(r"\+\s*C\b", "", claimed_answer.split("=")[-1])
            claimed = _parse(claimed_txt)
            passed = sp.simplify(sp.diff(claimed, var) - integrand) == 0
            computed = str(sp.integrate(integrand, var)) + " + C"
        return {"passed": bool(passed), "computed": computed, "claimed": claimed_answer}
    except UnsafeExpression as exc:
        return {"passed": False, "error": f"rejected input: {exc}"}
    except Exception as exc:  # sympy raises many error types on bad input
        return {"passed": False, "error": f"could not evaluate: {type(exc).__name__}: {exc}"}


def verify_answer(
    question_id: str,
    check_type: str,
    expression: str,
    variable: str,
    claimed_answer: str,
    tool_context: ToolContext,
) -> dict:
    """Check a question's final answer with SymPy and record the result.

    Args:
        question_id: The id of the question, e.g. "Q3".
        check_type: One of "solve", "evaluate", "equivalent", "differentiate", "integrate".
            - solve: expression is an equation in `variable`, e.g. "x^2 - 5x + 6 = 0".
              For simultaneous equations separate them with ";", e.g. "2x + y = 7; x - y = 2",
              and give the variable to check.
            - evaluate: expression is a numeric calculation, e.g. "3/4 + 2/3".
            - equivalent: expression must simplify to the claimed answer, e.g. "(x+2)(x-3)".
            - differentiate: expression is f(variable); claimed answer is f'(variable).
            - integrate: expression is the integrand; claimed answer is an antiderivative (+ C ok).
        expression: SymPy-style maths: use * for products, ^ or ** for powers, sqrt(), pi.
        variable: The variable name, e.g. "x". Use "x" for purely numeric checks.
        claimed_answer: The Writer's final answer exactly as stated, e.g. "x = 2, x = 3".

    Returns:
        A dict with "passed" (bool) and either "computed" or "error".
    """
    result = check(check_type, expression, variable, claimed_answer)
    result["question_id"] = question_id
    result["expression"] = expression
    verification = dict(tool_context.state.get("verification") or {})
    verification[question_id] = result
    tool_context.state["verification"] = verification
    return result
