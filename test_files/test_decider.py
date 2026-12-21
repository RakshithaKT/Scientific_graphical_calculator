"""Tests for backend/decider.py (text split, ast validation, routing) and the GUI layout."""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.decider import DecideError, Decider, split_text, validate_expression  # noqa: E402


class TestSplit(unittest.TestCase):
    def test_words_and_math(self):
        e = split_text("plot y = x^2 - 4 and find zeros")
        self.assertEqual([s for _, s in e.spans], ["y = x^2 - 4"])
        self.assertIn("find", e.words)
        self.assertEqual([n for _, n in e.intents], ["plot", "zeros"])

    def test_two_expressions(self):
        e = split_text("intersection of y = x^2 and y = x + 2")
        self.assertEqual([s for _, s in e.spans], ["y = x^2", "y = x + 2"])

    def test_range_point_lists(self):
        e = split_text("integrate x^2 from -1 to 3 at x = 2 of [1, 2, 3]")
        self.assertEqual(e.window, (-1.0, 3.0)); self.assertEqual(e.at, 2.0); self.assertEqual(e.lists, [[1, 2, 3]])

    def test_function_commas_stay(self):
        self.assertEqual([s for _, s in split_text("what is nCr(5,2)?").spans], ["nCr(5,2)"])

    def test_bare_names_ignored(self):
        self.assertEqual(split_text("solve for x").spans, [])

    def test_angle_word(self):
        self.assertEqual(split_text("sin(30) in radians").angle, "rad")

    def test_bare_function_arguments(self):
        self.assertEqual([s for _, s in split_text("plot y= sin x").spans], ["y= sin(x)"])
        self.assertEqual([s for _, s in split_text("sqrt 9 + 1").spans], ["sqrt(9) + 1"])
        self.assertTrue(Decider().process("plot y = sin 2x + cos x").ok)

    def test_empty_and_bad_list(self):
        for t in ("", "   ", None):
            with self.assertRaises(DecideError):
                split_text(t)
        with self.assertRaises(DecideError):
            split_text("mean of [1, a, 3]")


class TestValidate(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(validate_expression("2+3")[0], "const")
        self.assertEqual(validate_expression("x^2-4")[0], "function")
        self.assertEqual(validate_expression("y = 2x")[0], "equation")
        self.assertEqual(validate_expression("x^2 < 4")[0], "inequality")
        self.assertEqual(validate_expression("Piecewise((x, x<0), (x^2, True))")[0], "function")
        self.assertEqual(validate_expression("|x| + 1")[0], "function")

    def test_rejects(self):
        for bad in ("2+*3", "(2+3", "__import__('os')", "x.real", "foo(3)", "2 = 3 = 4", "a+1", "'abc'", "lambda: 1", "x = "):
            with self.subTest(bad=bad), self.assertRaises(DecideError):
                validate_expression(bad)


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.d = Decider()

    def test_scientific_only(self):
        r = self.d.process("what is sin(30) + 2^3")
        self.assertTrue(r.ok); self.assertIn("8.5", r.answer); self.assertEqual(r.calculators, ["scientific"])
        self.assertEqual(r.curves, [])

    def test_plot_and_zeros(self):
        r = self.d.process("plot y = x^2 - 4 and find zeros")
        self.assertTrue(r.ok); self.assertIn("-2", r.answer); self.assertIn("2", r.answer)
        self.assertTrue(len(r.curves) >= 2)

    def test_both_calculators_with_ans(self):
        r = self.d.process("calculate 2 + 3 then plot y = x + Ans")
        self.assertTrue(r.ok); self.assertEqual(r.calculators, ["graphing", "scientific"])
        self.assertTrue(r.steps.index(next(s for s in r.steps if s.startswith("Scientific"))) <
                        r.steps.index(next(s for s in r.steps if s.startswith("Plot"))))
        c = r.curves[0]
        self.assertAlmostEqual(float(c.y[len(c.y) // 2] - c.x[len(c.x) // 2]), 5, places=6)

    def test_sci_runs_first_even_if_written_last(self):
        r = self.d.process("plot y = x + Ans after computing 4*4")
        self.assertTrue(r.ok)
        c = r.curves[0]; self.assertAlmostEqual(float(c.y[10] - c.x[10]), 16, places=6)

    def test_ans_persists_between_questions(self):
        self.d.process("6*7")
        self.assertIn("43", self.d.process("Ans + 1").answer)

    def test_derivative_integral_tangent(self):
        self.assertIn("3*x^2", self.d.process("derivative of x^3").answer)
        self.assertIn("9", self.d.process("integrate x^2 from 0 to 3").answer)
        self.assertIn("2*x - 1", self.d.process("tangent to y = x^2 at x = 1").answer)
        self.assertIn("12", self.d.process("derivative of x^3 at x = 2").answer)

    def test_solve_variants(self):
        self.assertIn("-2", self.d.process("solve x^2 = 4").answer)
        self.assertIn("x = 2", self.d.process("solve x + y = 3 and x - y = 1").answer)
        self.assertIn("(-2, 2)", self.d.process("solve x^2 - 4 < 0").answer)

    def test_intersections_extrema(self):
        self.assertIn("(-1, 1)", self.d.process("intersection of y = x^2 and y = x + 2").answer)
        self.assertIn("min", self.d.process("minimum of y = x^2 - 2x - 3").answer)

    def test_implicit_circle(self):
        r = self.d.process("graph x^2 + y^2 = 25")
        self.assertTrue(r.ok and r.equal_aspect and r.curves)

    def test_statistics(self):
        self.assertIn("3", self.d.process("mean of [1, 2, 3, 4, 5]").answer)
        self.assertIn("Sample", self.d.process("standard deviation of [2, 4, 4, 5]").answer)
        r = self.d.process("regression of [1,2,3,4] and [2,4,6,8]")
        self.assertTrue(r.ok and len(r.curves) == 2)
        self.assertTrue(self.d.process("histogram of [1,2,2,3,3,3]").curves)

    def test_table_and_taylor(self):
        self.assertIn("x =", self.d.process("table of x^2 from 0 to 2").answer)
        self.assertIn("x**2/2".replace("**", "^"), self.d.process("taylor series of e^x order 3").answer)

    def test_errors_are_responses_not_exceptions(self):
        for text in ("hello there", "", "1/0", "plot y = ", "tangent to y = x^2", "zeros of 5", "mean of 3",
                     "2+*3", "plot __import__('os')", "solve", "asin(2)"):
            with self.subTest(text=text):
                r = self.d.process(text)
                self.assertFalse(r.ok); self.assertTrue(r.error)

    def test_bracketed_equation_and_transcendental_solve(self):
        for q in ("Solve (e^x = 4 - x^2) to three decimal places.", "Solve e^x = 4 - x^2 to three decimal places."):
            r = self.d.process(q)
            self.assertTrue(r.ok, r.error)
            self.assertIn("-1.965", r.answer); self.assertIn("1.058", r.answer)
        self.assertIn("-1.414, 1.414", self.d.process("solve x^2 = 2 to 3 decimal places").answer)
        self.assertIn("-2, 2", self.d.process("solve (x^2 = 4)").answer)

    def test_angle_mode_words(self):
        self.assertIn("0.5", self.d.process("sin(30) degrees").answer)
        self.assertIn("-0.988", self.d.process("sin(30) radians").answer)


class TestGui(unittest.TestCase):
    def test_angle_dropdown_drives_calculation_and_graph(self):
        w = self.win
        w.angle_box.setCurrentIndex(w.angle_box.findData("deg"))
        w.input.setPlainText("sin(90)"); w.calculate()
        self.assertIn("= 1", w.answer.text())
        w.angle_box.setCurrentIndex(w.angle_box.findData("rad"))      # triggers recalculation
        self.assertIn("0.893", w.answer.text())
        w.angle_box.setCurrentIndex(w.angle_box.findData("grad"))
        self.assertNotIn("= 1\n", w.answer.text() + "\n")             # sin(90 grad) != 1
        self.assertIn("0.987", w.answer.text())
        w.input.setPlainText("plot y = sin(x)"); w.angle_box.setCurrentIndex(w.angle_box.findData("deg"))
        (x0, x1), _ = w.plot.viewRange()
        self.assertAlmostEqual(x1, 360, delta=1)
        c = w.plot.getPlotItem().listDataItems()[0]
        xs, ys = c.getData()
        import numpy as np
        self.assertAlmostEqual(float(np.max(ys)), 1, places=3)
        i = int(np.argmin(abs(xs - 90))); self.assertAlmostEqual(float(ys[i]), 1, places=2)
        w.input.setPlainText("sin(30) in radians"); w.calculate()
        self.assertEqual(w.angle_box.currentData(), "rad")
        w.angle_box.setCurrentIndex(w.angle_box.findData("deg"))

    @classmethod
    def setUpClass(cls):
        import pyqtgraph as pg
        cls.app = pg.mkQApp("t")
        from frontend.gui import CalculatorWindow
        cls.win = CalculatorWindow(); cls.win.show(); cls.app.processEvents()

    def test_layout_top_split_equal_bottom_full_width(self):
        w = self.win
        g = lambda b: b.mapTo(w, b.rect().topLeft())
        left, right, sol = w.input.parentWidget(), w.answer.parentWidget(), w.solution.parentWidget()
        self.assertLess(g(left).x(), g(right).x())
        self.assertAlmostEqual(left.width(), right.width(), delta=25)
        self.assertGreater(g(sol).y(), g(left).y() + left.height() - 5)
        self.assertGreaterEqual(sol.width(), left.width() + right.width())

    def test_calculate_updates_boxes(self):
        w = self.win
        w.input.setPlainText("plot y = x^2 - 4 and find zeros"); w.calculate(); self.app.processEvents()
        self.assertIn("Zeros", w.answer.text()); self.assertIsNotNone(w.plot)
        self.assertIn("Validated", w.solution.toPlainText())
        w.input.setPlainText("2+3"); w.calculate()
        self.assertIsNone(w.plot); self.assertIn("5", w.answer.text())
        w.input.setPlainText("2+*3"); w.calculate()
        self.assertIn("Error", w.answer.text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
