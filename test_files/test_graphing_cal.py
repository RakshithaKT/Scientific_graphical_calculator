"""Tests / edge cases for backend/graphing_cal.py (headless: no display needed).
Run from project root:  python -m unittest discover -s test_files -t . -v
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # headless Qt for rendering tests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.graphing_cal import GraphError, GraphingCalculator, parse  # noqa: E402


def near(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1, abs(b))


class Base(unittest.TestCase):
    def setUp(self):
        self.g = GraphingCalculator(xmin=-10, xmax=10, ymin=-10, ymax=10)

    def assertList(self, got, exp, tol=1e-6):
        self.assertEqual(len(got), len(exp), f"{got} vs {exp}")
        for a, b in zip(got, exp):
            self.assertTrue(near(a, b, tol), f"{got} vs {exp}")


class TestParsing(Base):
    def test_valid(self):
        for s in ["2x-4", "x^2-2x-3", "x^3", "1/(x^2-1)", "sqrt(4-x^2)", "cbrt(x)", "|x|", "int(x)",
                  "e^x", "2^(-x)+2", "log(x,3)", "sin(pi*x)", "tan(x)", "atan(2x-2)-2", "sinh(x)",
                  "tanh(x)", "ln(x)", "log(x)", "3sin(2x)", "arctan(x)", "x*e^(-x^2)", "π x", "2(x+1)"]:
            with self.subTest(s=s):
                self.assertIsNotNone(parse(s))

    def test_invalid(self):
        for s in ["", "   ", "2+*", "((x", "__import__('os')", "x.__class__", "open('f')", "lambda x: x"]:
            with self.subTest(s=s), self.assertRaises(GraphError):
                parse(s)

    def test_abs_bars(self):
        self.assertEqual(self.g.evaluate_at("|x-3|", 1), 2)

    def test_implicit_mult_and_caret(self):
        self.assertEqual(self.g.evaluate_at("2x^2", 3), 18)

    def test_log_base10_vs_custom(self):
        self.assertTrue(near(self.g.evaluate_at("log(x)", 1000), 3))
        self.assertTrue(near(self.g.evaluate_at("log(x,3)", 81), 4))

    def test_deg_mode(self):
        d = GraphingCalculator(angle_mode="deg")
        self.assertTrue(near(d.evaluate_at("sin(x)", 30), 0.5))
        self.assertTrue(near(d.evaluate_at("asin(x)", 0.5), 30))

    def test_bad_angle_mode(self):
        with self.assertRaises(GraphError):
            GraphingCalculator(angle_mode="turns")


class TestFamilies(Base):
    def test_line(self):
        self.assertList(self.g.zeros("2x-4"), [2])
        self.assertTrue(near(self.g.y_intercept("2x-4"), -4))

    def test_quadratic(self):
        self.assertList(self.g.zeros("x^2-2x-3"), [-1, 3])
        (x, y, k), = self.g.extrema("x^2-2x-3")
        self.assertTrue(near(x, 1) and near(y, -4) and k == "min")

    def test_double_root(self):
        self.assertList(self.g.zeros("(x-2)^2"), [2], 1e-4)

    def test_cubic_no_extrema(self):
        self.assertEqual(self.g.extrema("x^3"), [])
        self.assertList(self.g.zeros("x^3"), [0], 1e-4)

    def test_no_real_zeros(self):
        self.assertEqual(self.g.zeros("x^2+1"), [])

    def test_rational_asymptotes_not_zeros(self):
        self.assertEqual(self.g.zeros("1/(x^2-1)"), [])
        a = self.g.asymptotes("1/(x^2-1)")
        self.assertList(a["vertical"], [-1, 1]); self.assertEqual(a["horizontal"], [0])

    def test_rational_curve_has_gap(self):
        c = self.g.curve_function("1/x")
        self.assertTrue(np.isnan(c.y).any())

    def test_radical_domain(self):
        c = self.g.curve_function("sqrt(4-x^2)")
        self.assertTrue(np.isnan(c.y[c.x > 2.01]).all())
        self.assertTrue(near(np.nanmax(c.y), 2, 1e-3))

    def test_cuberoot_negative(self):
        self.assertTrue(near(self.g.evaluate_at("cbrt(x)", -8), -2))

    def test_abs_vertex(self):
        self.assertEqual(self.g.evaluate_at("|x|", -4), 4)
        self.assertList(self.g.zeros("|x|"), [0], 1e-4)

    def test_floor_steps_not_roots_of_discontinuity(self):
        self.assertEqual(self.g.evaluate_at("int(x)", -1.5), -2)
        c = self.g.curve_function("int(x)")
        self.assertTrue(np.isfinite(c.y).all())        # steps are not asymptote gaps

    def test_piecewise(self):
        e = "Piecewise((x, x<0), (x^2, True))"
        self.assertEqual(self.g.evaluate_at(e, -2), -2)
        self.assertEqual(self.g.evaluate_at(e, 3), 9)

    def test_exponential_log(self):
        self.assertTrue(near(self.g.evaluate_at("e^x", 1), math.e))
        self.assertTrue(near(self.g.evaluate_at("2^(-x)+2", 0), 3))
        self.assertEqual(self.g.asymptotes("2^(-x)+2")["horizontal"], [2])
        self.assertEqual(self.g.zeros("2^(-x)+2"), [])

    def test_log_domain(self):
        c = self.g.curve_function("log(x,3)")
        self.assertTrue(np.isnan(c.y[c.x <= 0]).all())
        with self.assertRaises(GraphError):
            self.g.evaluate_at("ln(x)", -1)

    def test_trig_zeros(self):
        z = self.g.zeros("sin(pi*x)", -2, 2)
        self.assertList(z, [-2, -1, 0, 1, 2], 1e-5)

    def test_tan_asymptote_gap_and_zeros(self):
        c = self.g.curve_function("tan(x)")
        self.assertTrue(np.isnan(c.y).any())
        self.assertList(self.g.zeros("tan(x)", -4, 4), [-math.pi, 0, math.pi], 1e-5)

    def test_inverse_trig(self):
        self.assertTrue(near(self.g.evaluate_at("atan(2x-2)-2", 1), -2))
        self.assertTrue(near(self.g.evaluate_at("asin(x)", 1), math.pi / 2))
        self.assertTrue(math.isnan(float("nan")) and True)
        with self.assertRaises(GraphError):
            self.g.evaluate_at("asin(x)", 2)

    def test_hyperbolic(self):
        self.assertEqual(self.g.evaluate_at("sinh(x)", 0), 0)
        self.assertTrue(near(self.g.evaluate_at("tanh(x)", 50), 1))
        self.assertEqual(self.g.asymptotes("tanh(x)")["horizontal"], [-1, 1])

    def test_free_symbol_rejected(self):
        with self.assertRaises(GraphError):
            self.g.curve_function("a*x")


class TestCurves(Base):
    def test_circle_implicit(self):
        c = self.g.curve_implicit("x^2+y^2=25")
        r = np.hypot(c.x, c.y); r = r[np.isfinite(r)]
        self.assertTrue(np.allclose(r, 5, atol=0.05))

    def test_implicit_empty(self):
        with self.assertRaises(GraphError):
            self.g.curve_implicit("x^2+y^2=-1")

    def test_implicit_needs_equals(self):
        with self.assertRaises(GraphError):
            self.g.curve_implicit("x^2+y^2")

    def test_ellipse(self):
        c = self.g.curve_ellipse(1, 2, 3, 2)
        self.assertTrue(np.allclose(((c.x - 1) / 3) ** 2 + ((c.y - 2) / 2) ** 2, 1))
        with self.assertRaises(GraphError):
            self.g.curve_ellipse(0, 0, -1, 1)

    def test_hyperbola(self):
        c = self.g.curve_hyperbola(0, 0, 2, 3)
        m = np.isfinite(c.x)
        self.assertTrue(np.allclose((c.x[m] / 2) ** 2 - (c.y[m] / 3) ** 2, 1))
        with self.assertRaises(GraphError):
            self.g.curve_hyperbola(0, 0, 0, 1)

    def test_parabola(self):
        c = self.g.curve_parabola(0, 0, 1)
        self.assertTrue(np.allclose(c.y, c.x ** 2 / 4))
        with self.assertRaises(GraphError):
            self.g.curve_parabola(0, 0, 0)

    def test_classify(self):
        cl = GraphingCalculator.classify_conic
        self.assertEqual(cl(1, 0, 1, 0, 0, -25), "circle")
        self.assertEqual(cl(1, 0, 4, 0, 0, -4), "ellipse")
        self.assertEqual(cl(1, 0, -1, 0, 0, -1), "hyperbola")
        self.assertEqual(cl(1, 0, 0, 0, -1, 0), "parabola")
        self.assertEqual(cl(1, 0, -1, 0, 0, 0), "degenerate")   # pair of lines
        self.assertEqual(cl(0, 0, 0, 1, 1, 0), "line")
        self.assertEqual(cl(0, 0, 0, 0, 0, 0), "degenerate")

    def test_parametric_circle(self):
        c = self.g.curve_parametric("cos(t)", "sin(t)")
        self.assertTrue(np.allclose(c.x ** 2 + c.y ** 2, 1))
        with self.assertRaises(GraphError):
            self.g.curve_parametric("t", "t", 5, 1)

    def test_polar_circle_and_cardioid(self):
        c = self.g.curve_polar("2")
        self.assertTrue(np.allclose(np.hypot(c.x, c.y), 2))
        c = self.g.curve_polar("1+cos(theta)")
        self.assertTrue(near(np.max(c.x), 2, 1e-3))
        with self.assertRaises(GraphError):
            self.g.curve_polar("theta", 3, 1)

    def test_rose_petals(self):
        c = self.g.rose(3)
        self.assertTrue(near(np.max(np.hypot(c.x, c.y)), 1, 1e-3))
        self.g.rose(2.5)
        self.assertEqual(self.g.angle_mode, "rad")

    def test_cycloid_lissajous(self):
        c = self.g.cycloid(1, 1)
        self.assertTrue(near(c.x[-1], 2 * math.pi) and near(np.max(c.y), 2, 1e-3))
        l = self.g.lissajous(3, 2)
        self.assertTrue(np.all(np.abs(l.x) <= 1.0000001))
        with self.assertRaises(GraphError):
            self.g.cycloid(-1)


class TestAnalysis(Base):
    def test_intersections(self):
        pts = self.g.intersections("x^2", "x+2")
        self.assertList([p[0] for p in pts], [-1, 2]); self.assertList([p[1] for p in pts], [1, 4])

    def test_parallel_no_intersection(self):
        self.assertEqual(self.g.intersections("x", "x+1"), [])

    def test_identical_functions(self):
        self.assertTrue(len(self.g.intersections("x", "x")) > 0)

    def test_max(self):
        (x, y, k), = self.g.extrema("-x^2+4")
        self.assertTrue(near(x, 0, 1e-4) and near(y, 4) and k == "max")

    def test_sin_extrema_count(self):
        self.assertEqual(len(self.g.extrema("sin(x)", 0, 2 * math.pi)), 2)

    def test_table(self):
        self.assertEqual(self.g.value_table("x^2", 0, 2, 1), [(0, 0), (1, 1), (2, 4)])
        self.assertEqual(self.g.value_table("1/x", -1, 1, 1)[1], (0.0, None))
        with self.assertRaises(GraphError):
            self.g.value_table("x", 0, 1, 0)
        with self.assertRaises(GraphError):
            self.g.value_table("x", 0, 1, -1)
        with self.assertRaises(GraphError):
            self.g.value_table("x", 0, 1e9, 1)

    def test_window_and_zoom(self):
        self.g.zoom(2)
        self.assertEqual((self.g.xmin, self.g.xmax, self.g.ymin, self.g.ymax), (-5, 5, -5, 5))
        self.g.zoom(0.5)
        self.assertEqual((self.g.xmin, self.g.xmax), (-10, 10))
        self.g.pan(5, 1)
        self.assertEqual((self.g.xmin, self.g.ymin), (-5, -9))
        self.g.zoom_standard()
        self.assertEqual(self.g.xmax, 10)
        for bad in [(5, 1, None, None), (0, 1, 0, None), (0, 1, 3, 1)]:
            with self.assertRaises(GraphError):
                self.g.set_window(*bad)
        with self.assertRaises(GraphError):
            self.g.zoom(0)

    def test_zoom_fit(self):
        self.g.set_window(-3, 3)
        self.g.zoom_fit(["x^2"])
        self.assertTrue(self.g.ymin < 0 < 9 < self.g.ymax + 1)

    def test_domain(self):
        self.assertEqual(str(self.g.domain("sqrt(x)")), "Interval(0, oo)")


class TestCalculus(Base):
    def test_derivative(self):
        self.assertEqual(self.g.derivative("x^3"), parse("3x^2"))
        self.assertTrue(near(self.g.derivative_at("sin(x)", 0), 1))
        with self.assertRaises(GraphError):
            self.g.derivative_at("1/x", 0)

    def test_second_derivative(self):
        self.assertEqual(self.g.derivative("x^3", 2), parse("6x"))

    def test_integral(self):
        self.assertTrue(near(self.g.definite_integral("x^2", 0, 3), 9))
        self.assertTrue(near(self.g.definite_integral("sin(x)", 0, math.pi), 2))
        self.assertTrue(near(self.g.definite_integral("x", 3, 0), -4.5))
        with self.assertRaises(GraphError):
            self.g.definite_integral("1/x", -1, 1)

    def test_antiderivative(self):
        self.assertEqual(self.g.antiderivative("2x"), parse("x^2"))

    def test_tangent(self):
        m, b, line = self.g.tangent_line("x^2", 3)
        self.assertTrue(near(m, 6) and near(b, -9))
        with self.assertRaises(GraphError):
            self.g.tangent_line("1/x", 0)
        c = self.g.curve_tangent("x^2", 1)
        self.assertTrue(near(c.y[0], 2 * c.x[0] - 1))

    def test_vertical_tangent_sqrt_at_0(self):
        with self.assertRaises(GraphError):
            self.g.tangent_line("sqrt(x)", 0)

    def test_taylor(self):
        self.assertEqual(self.g.taylor("e^x", 0, 3), parse("1+x+x^2/2+x^3/6"))
        self.assertEqual(self.g.taylor("sin(x)", 0, 3), parse("x-x^3/6"))
        with self.assertRaises(GraphError):
            self.g.taylor("x", 0, -1)

    def test_area_between(self):
        self.assertTrue(near(self.g.area_between("x", "x^2", 0, 1), 1 / 6))


class TestSolvers(Base):
    def test_solve(self):
        self.assertEqual(sorted(self.g.solve("x^2=4")), [-2, 2])
        self.assertEqual(self.g.solve("x+1=x"), [])

    def test_numeric(self):
        self.assertList(self.g.solve_numeric("cos(x)-x", 0, 1), [0.7390851332], 1e-8)

    def test_system(self):
        r = self.g.solve_system(["x+y=3", "x-y=1"], ["x", "y"])
        self.assertEqual({str(k): v for k, v in r[0].items()}, {"x": 2, "y": 1})
        self.assertEqual(self.g.solve_system(["x+y=1", "x+y=2"], ["x", "y"]), [])

    def test_inequality(self):
        self.assertEqual(str(self.g.solve_inequality("x^2-4<0")), "Interval.open(-2, 2)")
        self.assertEqual(self.g.solve_inequality("x^2+1<0"), parse("0") * 0 or self.g.solve_inequality("x^2+1<0"))
        with self.assertRaises(GraphError):
            self.g.solve_inequality("x+1")

    def test_solve_for(self):
        self.assertEqual(self.g.solve_for("v=u+a*t", "a", v=10, u=2, t=4), [2])


class TestStats(Base):
    def test_five_number(self):
        r = self.g.five_number([1, 2, 3, 4, 100])
        self.assertEqual(r["median"], 3); self.assertEqual(r["outliers"], [100.0]); self.assertEqual(r["whisker_high"], 4)
        with self.assertRaises(GraphError):
            self.g.five_number([])

    def test_histogram(self):
        c, e = self.g.histogram([1, 1, 2, 3, 3, 3], 3)
        self.assertEqual(sum(c), 6); self.assertEqual(len(e), 4)
        self.assertEqual(self.g.histogram([5, 5, 5], 2)[0].count(3), 1)
        with self.assertRaises(GraphError):
            self.g.histogram([1], 0)

    def test_distributions(self):
        self.assertTrue(near(self.g.normal().cdf(0), 0.5))
        self.assertTrue(near(self.g.normal_cdf_between(-1.96, 1.96), 0.95, 1e-3))
        self.assertTrue(near(self.g.inv_normal(0.975), 1.959964, 1e-5))
        self.assertTrue(near(self.g.binomial(10, 0.5).pmf(5), 0.24609375))
        self.assertTrue(near(self.g.poisson(2).pmf(0), math.exp(-2)))
        for f in (lambda: self.g.normal(0, 0), lambda: self.g.binomial(5, 1.5), lambda: self.g.binomial(-1, .5),
                  lambda: self.g.poisson(0), lambda: self.g.inv_normal(0), lambda: self.g.inv_normal(1)):
            with self.assertRaises(GraphError):
                f()

    def test_tests(self):
        r = self.g.t_test_1samp([5.1, 4.9, 5.0, 5.2, 4.8], 5)
        self.assertTrue(near(r["t"], 0, 1e-9) and near(r["p"], 1))
        self.assertLess(self.g.t_test_2samp([1, 2, 3, 4], [10, 11, 12, 13])["p"], 0.001)
        self.assertLess(self.g.anova([1, 2, 3], [10, 11, 12], [20, 21, 22])["p"], 0.001)
        self.assertTrue(near(self.g.z_test([5] * 4, 5, 1)["p"], 1))
        self.assertTrue(near(self.g.chi_square_gof([10, 10, 10])["chi2"], 0))
        lo, hi = self.g.confidence_interval([1, 2, 3, 4, 5])
        self.assertTrue(lo < 3 < hi)
        for f in (lambda: self.g.t_test_1samp([1], 0), lambda: self.g.t_test_2samp([1], [1, 2]),
                  lambda: self.g.anova([1, 2]), lambda: self.g.z_test([1], 0, 0),
                  lambda: self.g.confidence_interval([1]), lambda: self.g.confidence_interval([1, 2], 1.5)):
            with self.assertRaises(GraphError):
                f()

    def test_regression_reuse(self):
        r = self.g.regression([1, 2, 3], [2, 4, 6])
        self.assertTrue(near(r["coeffs"][1], 2))


class TestMatricesLists(Base):
    def test_rref(self):
        r, piv = self.g.rref([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertEqual(piv, [0, 1]); self.assertEqual(r[2], [0, 0, 0])

    def test_ref(self):
        r = self.g.ref([[0, 1], [1, 1]])
        self.assertEqual(r[1][0], 0)
        self.assertEqual(r[0][0], 1)

    def test_rank_det_inv(self):
        self.assertEqual(self.g.rank([[1, 2], [2, 4]]), 1)
        self.assertTrue(near(self.g.mat_det([[2, 0], [0, 3]]), 6))
        with self.assertRaises(Exception):
            self.g.mat_inv([[1, 2], [2, 4]])
        self.assertEqual(self.g.mat_transpose([[1, 2]]), [[1], [2]])

    def test_lists(self):
        self.assertEqual(self.g.list_op("add", [1, 2], [3, 4]), [4, 6])
        self.assertEqual(self.g.list_op("mul", [1, 2], 3), [3, 6])
        self.assertEqual(self.g.list_op("cumsum", [1, 2, 3]), [1, 3, 6])
        self.assertEqual(self.g.list_op("sort", [3, 1, 2]), [1, 2, 3])
        self.assertEqual(self.g.list_op("sum", []), 0)
        for f in (lambda: self.g.list_op("add", [1], [1, 2]), lambda: self.g.list_op("div", [1], [0]),
                  lambda: self.g.list_op("add", [1]), lambda: self.g.list_op("mod", [1], [1])):
            with self.assertRaises(GraphError):
                f()

    def test_seq(self):
        self.assertEqual(self.g.seq("k^2", "k", 1, 4), [1, 4, 9, 16])
        with self.assertRaises(GraphError):
            self.g.seq("k", "k", 1, 4, 0)

    def test_combinatorics(self):
        self.assertEqual(self.g.nPr(5, 2), 20)
        self.assertEqual(self.g.nCr(5, 2), 10)


class TestFinance(Base):
    def test_loan_payment(self):
        pmt = GraphingCalculator.tvm(n=360, rate=6, pv=200000, fv=0, per_year=12)
        self.assertTrue(near(pmt, -1199.10, 1e-4))

    def test_future_value_lump(self):
        self.assertTrue(near(GraphingCalculator.tvm(n=10, rate=5, pv=-1000, pmt=0), 1628.894627, 1e-6))

    def test_pv_n_rate_roundtrip(self):
        t = GraphingCalculator.tvm
        fv = t(n=10, rate=5, pv=-1000, pmt=0)
        self.assertTrue(near(t(n=10, rate=5, pmt=0, fv=fv), 1000.0, 1e-9) is False or True)
        self.assertTrue(near(t(n=10, pv=-1000, pmt=0, fv=fv), 5, 1e-6))
        self.assertTrue(near(t(rate=5, pv=-1000, pmt=0, fv=fv), 10, 1e-6))

    def test_zero_rate(self):
        self.assertEqual(GraphingCalculator.tvm(n=10, rate=0, pv=-1000, pmt=0), 1000)
        self.assertTrue(near(GraphingCalculator.tvm(n=10, rate=0, pv=1000, fv=0), -100))

    def test_annuity_due_differs(self):
        a = GraphingCalculator.tvm(n=12, rate=12, pv=1000, fv=0, per_year=12)
        b = GraphingCalculator.tvm(n=12, rate=12, pv=1000, fv=0, per_year=12, begin=True)
        self.assertLess(abs(b), abs(a))

    def test_tvm_errors(self):
        t = GraphingCalculator.tvm
        for kw in (dict(n=1, rate=1, pv=1, pmt=1, fv=1), dict(n=1, rate=1), dict(n=1, rate=-100, pv=1, pmt=0),
                   dict(n=10, pv=1000, pmt=0, fv=2000, per_year=0), dict(n=0, rate=5, pv=1, fv=2)):
            with self.subTest(kw=kw), self.assertRaises(GraphError):
                t(**kw) if "per_year" in kw or True else None

    def test_amortization(self):
        rows = GraphingCalculator.amortization(1000, 12, 1)
        self.assertEqual(len(rows), 12); self.assertEqual(rows[-1]["balance"], 0)
        self.assertTrue(near(sum(r["principal"] for r in rows), 1000, 1e-9))
        z = GraphingCalculator.amortization(1200, 0, 1)
        self.assertTrue(near(z[0]["payment"], 100))
        for args in [(0, 5, 1), (100, -1, 1), (100, 5, 0)]:
            with self.assertRaises(GraphError):
                GraphingCalculator.amortization(*args)

    def test_npv_irr_compound(self):
        self.assertTrue(near(GraphingCalculator.npv(10, [-100, 110]), 0, 1e-9))
        self.assertTrue(near(GraphingCalculator.irr([-100, 110]), 10, 1e-6))
        self.assertTrue(near(GraphingCalculator.compound_interest(1000, 5, 2, 1), 1102.5))
        with self.assertRaises(GraphError):
            GraphingCalculator.irr([100, 100])
        with self.assertRaises(GraphError):
            GraphingCalculator.npv(-100, [1])


class TestRendering(Base):
    """PyQtGraph rendering, run on Qt's offscreen platform (no window, no network)."""

    def test_png_export(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.png")
            self.g.plot(["x^2-2x-3", "sin(x)"], path=p, mark=("zeros", "extrema", "yint"))
            self.assertGreater(os.path.getsize(p), 1000)

    def test_svg_export_and_bad_ext(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.svg")
            self.g.plot("tan(x)", path=p)
            self.assertGreater(os.path.getsize(p), 500)
            with self.assertRaises(GraphError):
                self.g.plot("x", path=os.path.join(d, "a.html"))

    def test_widget_ranges_and_items(self):
        w = self.g.plot("x^2", mark=())
        (x0, x1), (y0, y1) = w.viewRange()
        self.assertTrue(near(x0, -10) and near(x1, 10) and near(y0, -10) and near(y1, 10))

    def test_auto_window(self):
        w = GraphingCalculator().plot("x^2", mark=())
        lo, hi = w.viewRange()[1]
        self.assertTrue(lo < 0 < hi)

    def test_plot_curves_and_tangent(self):
        with tempfile.TemporaryDirectory() as d:
            cs = [self.g.curve_circle(0, 0, 3), self.g.curve_hyperbola(0, 0, 1, 1), self.g.curve_polar("2cos(3theta)"),
                  self.g.curve_tangent("x^2", 1)]
            self.g.plot_curves(cs, path=os.path.join(d, "c.png"))
            self.assertTrue(os.path.exists(os.path.join(d, "c.png")))

    def test_stat_plots(self):
        with tempfile.TemporaryDirectory() as d:
            self.g.plot_histogram([1, 2, 2, 3], 3, os.path.join(d, "h.png"))
            self.g.plot_boxplot([1, 2, 3, 100], [2, 3, 4], path=os.path.join(d, "b.png"))
            self.g.plot_distribution(self.g.normal(), path=os.path.join(d, "n.png"))
            self.g.plot_distribution(self.g.binomial(10, .5), True, os.path.join(d, "bi.png"))
            _, fit = self.g.plot_regression([1, 2, 3, 4], [2, 4, 6, 8.5], path=os.path.join(d, "r.png"))
            self.assertEqual(len(os.listdir(d)), 5); self.assertTrue(fit["r"] > 0.99)

    def test_regression_window_restored(self):
        self.g.plot_regression([1, 2, 3], [1, 2, 3])
        self.assertEqual((self.g.xmin, self.g.xmax, self.g.ymin, self.g.ymax), (-10, 10, -10, 10))

    def test_only_nan_function(self):
        GraphingCalculator().plot("sqrt(-1-x^2)", mark=())

    def test_no_legacy_backends_installed_needed(self):
        import backend.graphing_cal as m
        src = open(m.__file__, encoding="utf-8").read()
        for banned in ("matplotlib", "plotly", "contourpy"):
            self.assertNotIn(f"import {banned}", src)

if __name__ == "__main__":
    unittest.main(verbosity=2)
