"""Unit tests for the SymPy verification tool (Person C)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mathset.tools.sympy_check import check


def test_solve_quadratic():
    assert check("solve", "x^2 - 5x + 6 = 0", "x", "x = 2, x = 3")["passed"]
    assert check("solve", "2x^2-5x-3=0", "x", "x = -1/2 or x = 3")["passed"]


def test_solve_wrong_and_partial_answers_fail():
    assert not check("solve", "2x + 3 = 11", "x", "x = 5")["passed"]
    assert not check("solve", "x^2 - 5x + 6 = 0", "x", "x = 2")["passed"]


def test_no_real_solutions():
    assert check("solve", "x^2 + 4 = 0", "x", "no real solutions")["passed"]


def test_evaluate_equivalent_calculus():
    assert check("evaluate", "3/4 + 2/3", "x", "17/12")["passed"]
    assert check("evaluate", "sqrt(50)", "x", "5sqrt(2)")["passed"]
    assert check("evaluate", "sin(pi/6)", "x", "0.5")["passed"]
    assert check("equivalent", "(x+2)(x-3)", "x", "x^2 - x - 6")["passed"]
    assert check("differentiate", "3x^2 + sin(x)", "x", "6x + cos(x)")["passed"]
    assert check("integrate", "2x", "x", "x^2 + C")["passed"]


def test_unsafe_input_is_rejected():
    for bad in ['__import__("os")', "open(1)", "exec(1)", "x" * 400, "lambda: 1"]:
        r = check("evaluate", bad, "x", "1")
        assert not r["passed"] and "rejected input" in r["error"], bad


def test_unknown_check_type():
    assert "error" in check("prove", "x", "x", "1")


def test_simultaneous_equations():
    assert check("solve", "2x + 3y = 12; x - y = 1", "x", "x = 3")["passed"]
    assert check("solve", "2x + 3y = 12; x - y = 1", "y", "y = 2")["passed"]
    assert check("solve", "2x + 3y = 12; x - y = 1", "x", "x = 3, y = 2")["passed"]
    assert not check("solve", "2x + 3y = 12; x - y = 1", "x", "x = 2")["passed"]
