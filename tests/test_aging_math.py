"""The simulator expression language accepts only bounded numeric operations."""

import math
import unittest

from biotwinbench.challenge.aging_math import compile_expr


class AgingMathTest(unittest.TestCase):
    def test_numbers_and_reusable_equations(self):
        for expr in (0, -3.5, 10**12, -1e12, " 1e-5 "):
            result = compile_expr(expr, [])({})
            self.assertIs(type(result), float)
            self.assertEqual(result, float(expr))
        equation = compile_expr("max(-1, min(1, x + y * 2 / 4))", ["x", "y"])
        self.assertEqual(equation({"x": 1, "y": -1}), 0.5)
        self.assertEqual(equation({"x": -3, "y": 2}), -1.0)
        self.assertEqual(equation({"x": 3, "y": 2}), 1.0)

    def test_functions_and_powers(self):
        for expr, expected in (
            ("sqrt(abs(-x)) + log(exp(+x))", 6),
            ("log(x)", math.log(4)),
            ("max(0, 1, 2, 3, x, -1) - min(2, x)", 2),
            ("-x**+4", -256),
            ("(-x)**-3", -1 / 64),
            ("x**-4", 1 / 256),
            ("x**0", 1),
        ):
            with self.subTest(expr=expr):
                result = compile_expr(expr, {"x"})({"x": 4})
                self.assertIs(type(result), float)
                self.assertAlmostEqual(result, expected)

    def test_size_boundaries(self):
        # Wrapper and max call use 4 nodes, five sums use 22 each, last sum 14.
        wide = "max(" + "1+1+1+1+1+1+1+1," * 5 + "x+1+1+1+1)"
        for expr, expected in (("1".ljust(400), 1), ("+" * 19 + "1", 1), (wide, 8)):
            self.assertEqual(compile_expr(expr, {"x"})({"x": 0}), expected)
        for expr in ("1".ljust(401), "+" * 20 + "1", wide.replace("1", "x", 1)):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                compile_expr(expr, {"x"})

    def test_reject_invalid_formulas_before_running(self):
        for expr in (
            None,
            False,
            [],
            {},
            b"2",
            math.inf,
            math.nan,
            10**500,
            "",
            "1 +",
            "1\0",
            "1 # é",
            "True",
            "1j",
            "'x'",
            "1e999",
            "1e13 - 1e13",
            "other",
            "x.attr",
            "x[0]",
            "(x := 1)",
            "lambda: x",
            "__import__('os')",
            "x()",
            "math.log(2)",
            "[x for x in ()]",
            "1 if x else 0",
            "x < 2",
            "not x",
            "x % 2",
            "x // 2",
            "x ^ 2",
            "~x",
            "x**x",
            "x**(1+1)",
            "x**--1",
            "x**5",
            "x**-5",
            "x**2.0",
            "x**True",
            "log(x, 2)",
            "abs()",
            "sqrt(x=x)",
            "min(*x)",
            "max(1)",
            "min(1,2,3,4,5,6,7)",
            "max(x, 0, key=abs)",
        ):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                compile_expr(expr, {"x"})

    def test_check_inputs_and_every_intermediate(self):
        equation = compile_expr("0 * x", {"x"})
        for value in (True, None, "3", math.nan, -math.inf, 10**12 + 1, 10**500):
            with self.subTest(value=value), self.assertRaises(ValueError):
                equation({"x": value})
        with self.assertRaisesRegex(ValueError, "missing variable"):
            equation({})
        for expr in (
            "1 / x",
            "x**-1",
            "sqrt(-1)",
            "log(x)",
            "exp(1000)",
            "1e-300**-4",
            "min(0, exp(30))",
            "(1e12 + 1) - 1",
            "1e12 * -2 / 2",
            "0 * (1e4**4)",
        ):
            equation = compile_expr(expr, {"x"})
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                equation({"x": 0})
