"""The 54-question bank, run through Decider.process (the same path the GUI uses).
Each entry: (number, question, [substrings that must appear in the answer], expects_curves)
A substring starting with '!' means: the question lacks data, so the app must ASK for it (ok == False).
"""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.decider import Decider  # noqa: E402

BANK = [
    (1, "Solve x² − 5x + 6 = 0.", ["2", "3"], False),
    (2, "Find the vertex and x-intercepts of y = x² − 4x + 3.", ["min at (2, -1)", "1, 3"], False),
    (3, "Solve 2x + 3y = 12 and x − y = 1.", ["x = 3", "y = 2"], False),
    (4, "Complete the square for x² + 6x + 5.", ["(x + 3)^2 - 4"], False),
    (5, "Plot y = x² − 4x + 3 and identify where it intersects the x-axis.", ["Zeros", "1, 3"], True),
    (6, "Solve the system: x + y + z = 6, 2x − y + z = 3, and x + 2y − z = 2.", ["x = 1", "y = 2", "z = 3"], False),
    (7, "Compare the graphs of y = x² and y = 2x + 3, and find their intersection points.", ["(-1, 1)", "(3, 9)"], True),
    (8, "Find the slope and equation of the line passing through (2, 3) and (4, 7).", ["m = 2", "y = 2*x - 1"], False),
    (9, "Find the midpoint and distance between (3, 4) and (7, 9).", ["(5, 13/2)", "sqrt(41)", "6.403"], False),
    (10, "Find the equation of a line parallel to 2x + 3y = 6 and passing through (1, 2).", ["2x + 3y = 8"], False),
    (11, "Plot two perpendicular lines and verify their intersection point.", ["perpendicular ✓", "Intersection"], True),
    (12, "Find the intersection of y = x² and y = 2x + 3.", ["(-1, 1)", "(3, 9)"], False),
    (13, "Find the center and radius of x² + y² − 6x + 4y − 12 = 0.", ["(3, -2)", "Radius = 5"], False),
    (14, "Plot a circle and a line, and identify their intersection points.", ["Intersection points", "Circle"], True),
    (15, "Find the equation of a circle passing through three given points.", ["!three points"], False),
    (16, "Evaluate f(3) for f(x) = 2x² + 3x − 5.", ["f(3) = 22"], False),
    (17, "Find the inverse of f(x) = 3x + 5.", ["(x - 5)/3"], False),
    (18, "Plot f(x) = x², g(x) = 2x + 1, and h(x) = x³ on the same graph.", ["Plotted 3"], True),
    (19, "Solve 2ˣ = 32.", ["5"], False),
    (20, "Calculate log base 2 of 64.", ["= 6"], False),
    (21, "Plot y = 2ˣ and y = log₂(x), and compare their graphs.", ["Plotted 2"], True),
    (22, "An investment of ₹10,000 grows at 8% annually. Calculate its value after 5 years.", ["14,693.28"], False),
    (23, "Plot exponential growth and decay functions and compare their behavior.", ["Plotted"], True),
    (24, "Find the domain and range of f(x) = √(x − 2) using its graph.", ["[2, oo)", "[0, oo)"], True),
    (25, "Find the determinant of the matrix [[3, 4], [2, 5]].", ["= 7"], False),
    (26, "Calculate the inverse of a 2 × 2 matrix.", ["!give the matrix"], False),
    (27, "Find the determinant of a 3 × 3 matrix.", ["!give the matrix"], False),
    (28, "Solve a system of three linear equations using the inverse matrix method.", ["!equations"], False),
    (29, "Find the LCM and GCF of 48 and 72.", ["GCF = 24", "LCM = 144"], False),
    (30, "Find the prime factorization of 360.", ["2^3 × 3^2 × 5"], False),
    (31, "Calculate 125 mod 9.", ["= 8"], False),
    (32, "Simplify 24/36 + 15/45.", ["= 1"], False),
    (33, "Divide 7/8 by 14/15.", ["15/16"], False),
    (34, "Calculate (3 + 4i) + (2 − 5i).", ["5-1i"], False),
    (35, "Multiply (2 + 3i)(4 − i).", ["11+10i"], False),
    (36, "Convert 3 + 4i into polar form.", ["5∠53.13"], False),
    (37, "Convert the polar coordinates (5, 60°) into rectangular coordinates.", ["x = 2.5", "y = 4.330"], False),
    (38, "Calculate sin 30° + cos 60°.", ["= 1"], False),
    (39, "Plot y = sin(x), y = cos(x), and y = tan(x).", ["Plotted 3"], True),
    (40, "Compare the graphs of y = sin(x) and y = 2sin(x).", ["Plotted 2"], True),
    (41, "Calculate the number of ways to arrange 5 students in a row.", ["120"], False),
    (42, "Find the number of ways to select 3 students from a group of 10.", ["120"], False),
    (43, "Expand (x + 2)⁴ using the binomial theorem.", ["x^4 + 8*x^3 + 24*x^2 + 32*x + 16"], False),
    (44, "Find the sum of the first 20 terms of an arithmetic progression with first term 3 and common difference 4.", ["820"], False),
    (45, "Differentiate f(x) = x³ − 3x² + 2x.", ["3*x^2 - 6*x + 2"], False),
    (46, "Plot f(x) = x³ − 3x² + 2x and identify its local maxima and minima.", ["max at", "min at"], True),
    (47, "Calculate the definite integral of x² + 1 from 0 to 2.", ["4.66666"], False),
    (48, "Plot y = x² and estimate the area under the curve between x = 0 and x = 3.", ["= 9"], True),
    (49, "Calculate the square root of 256 and the cube root of 729.", ["= 16", "= 9"], False),
    (50, "Calculate 18% of 4,500.", ["= 810"], False),
    (51, "Round 45.67892 to 3 significant figures.", ["45.7"], False),
    (52, "Convert 255 from decimal to binary and hexadecimal.", ["0b11111111", "0xFF"], False),
    (53, "Convert 98.6°F to Celsius.", ["= 37"], False),
    (54, "Calculate the mean and standard deviation of 12, 15, 18, 20, and 25.", ["Mean = 18", "4.427", "4.949"], False),
]


class TestQuestionBank(unittest.TestCase):
    def test_all_questions(self):
        for num, q, expect, curves in BANK:
            with self.subTest(n=num, q=q):
                d = Decider()
                r = d.process(q)
                asks = any(e.startswith("!") for e in expect)
                if asks:
                    self.assertFalse(r.ok, r.answer)
                    for e in expect:
                        self.assertIn(e[1:], r.error)
                    continue
                self.assertTrue(r.ok, f"{r.error}")
                for e in expect:
                    self.assertIn(e, r.answer, f"answer was: {r.answer!r}")
                if curves:
                    self.assertTrue(r.curves, "expected something to plot")

    def test_matrix_questions_with_data(self):
        d = Decider()
        self.assertIn("= 1", d.process("Find the determinant of [[1, 2, 3], [0, 1, 4], [5, 6, 0]]").answer)
        self.assertIn("[[-2, 1], [3/2, -1/2]]", d.process("Calculate the inverse of the matrix [[1, 2], [3, 4]]").answer)
        r = d.process("Solve x + y + z = 6, 2x - y + z = 3, x + 2y - z = 2 using the inverse matrix method")
        self.assertIn("x = 1", r.answer); self.assertIn("A⁻¹", " ".join(r.steps))

    def test_circle_through_points_with_data(self):
        r = Decider().process("Find the equation of the circle passing through (0, 0), (4, 0) and (0, 2)")
        self.assertTrue(r.ok); self.assertIn("Centre (2, 1)", r.answer)

    def test_variants(self):
        d = Decider()
        self.assertIn("2x - 3y = -4", d.process("Find the line perpendicular to 3x + 2y = 6 through (1, 2)").answer)
        self.assertIn("= 30", d.process("Find the number of ways to arrange 2 of 6 students").answer)
        self.assertIn("= 30", d.process("arrangements of the word LEVEL").answer)
        self.assertIn("a_10 = 39", d.process("Find the 10th term of an arithmetic progression with first term 3 and common difference 4").answer)
        self.assertIn("37", d.process("Convert 98.6 F to C").answer)
        self.assertIn("1000", d.process("Convert 1 km to m").answer)

if __name__ == "__main__":
    unittest.main(verbosity=2)
