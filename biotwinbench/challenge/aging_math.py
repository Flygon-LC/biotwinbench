"""Bounded arithmetic for submitted simulator equations. No Python code execution."""

import ast
import math
import operator

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {"abs": abs, "sqrt": math.sqrt, "exp": math.exp, "log": math.log}


def _number(value):
    if type(value) is not int and type(value) is not float:
        raise ValueError("expected a number")
    if not -1e12 <= value <= 1e12:
        raise ValueError("expected a finite number of magnitude at most 1e12")
    return float(value)


def _size(node, depth=0):
    # Include the Expression wrapper at depth zero, operators and name contexts.
    if depth > 20:
        raise ValueError("expression exceeds depth 20")
    return 1 + sum(_size(child, depth + 1) for child in ast.iter_child_nodes(node))


def _check_power(node):
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        node = node.operand
    if not (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 0 <= node.value <= 4
    ):
        raise ValueError("power requires a literal integer exponent from -4 to 4")


def _build(node, names):
    if isinstance(node, ast.Constant):
        value = _number(node.value)
        return lambda env: value
    if isinstance(node, ast.Name):
        name = node.id
        if name not in names:
            raise ValueError(f"unknown variable {name}")
        return lambda env: _number(env[name])
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        op = _UNARY[type(node.op)]
        operand = _build(node.operand, names)
        return lambda env: op(operand(env))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        if isinstance(node.op, ast.Pow):
            _check_power(node.right)
        op = _BINARY[type(node.op)]
        left = _build(node.left, names)
        right = _build(node.right, names)
        return lambda env: _number(op(left(env), right(env)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        name = node.func.id
        if name in _FUNCTIONS and len(node.args) == 1:
            fn = _FUNCTIONS[name]
            arg = _build(node.args[0], names)
            return lambda env: _number(fn(arg(env)))
        if name in ("min", "max") and 2 <= len(node.args) <= 6:
            fn = min if name == "min" else max
            args = [_build(arg, names) for arg in node.args]
            return lambda env: fn(arg(env) for arg in args)
        raise ValueError(f"unsupported function or argument count for {name}")
    raise ValueError("unsupported expression syntax")


def compile_expr(expr, names):
    """Compile a number or ASCII formula to a reusable function of a variable dict.

    Only variables in names may be referenced. Invalid formulas raise ValueError
    here. Invalid inputs, arithmetic and out-of-range results raise it at runtime.
    """
    if type(expr) is not str:
        value = _number(expr)
        return lambda env: value
    if len(expr) > 400 or not expr.isascii():
        raise ValueError("expected at most 400 ASCII characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid expression") from exc
    if _size(tree) > 128:
        raise ValueError("expression exceeds 128 AST nodes")
    compute = _build(tree.body, frozenset(names))

    def evaluate(env: dict[str, float]) -> float:
        try:
            return compute(env)
        except KeyError as exc:
            raise ValueError(f"missing variable {exc}") from exc
        except (ArithmeticError, TypeError) as exc:
            raise ValueError("invalid arithmetic in expression") from exc

    return evaluate
