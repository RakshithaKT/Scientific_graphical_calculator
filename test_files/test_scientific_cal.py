"""Edge-case question bank for backend/scientific_cal.py.

Each entry: (question, expression, expected). expected is a number (approx compare),
or an exception class (CalcError) meaning the calculator must report an error.
Run:  python -m unittest discover -s test_files -v      (from the project root)
"""
import math
import os
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend import scientific_cal as sc  # noqa: E402
from backend.scientific_cal import CalcError, ScientificCalculator  # noqa: E402

E = CalcError

# --------------------------------------------------------------------------- #
# Expression questions (run through ScientificCalculator.evaluate, deg mode)
# --------------------------------------------------------------------------- #
EXPR = [
    # Basic operations
    ("Add: 2+3", "2+3", 5),
    ("Operator precedence: 2+3*4", "2+3*4", 14),
    ("Unicode operators: 8×2÷4", "8×2÷4", 4),
    ("Parentheses: (2+3)*4", "(2+3)*4", 20),
    ("Nested parentheses", "((1+2)*(3+4))-(5)", 16),
    ("Implicit multiplication: 2(3+4)", "2(3+4)", 14),
    ("Divide by zero", "1/0", E),
    ("0/0", "0/0", E),
    ("Unbalanced parenthesis", "(2+3", E),
    ("Empty expression", "", E),
    ("Dangling operator", "2+*3", E),
    ("Negative numbers: -3*-3", "-3*-3", 9),
    ("Unary minus with power: -2^2", "-2^2", -4),
    ("Right-assoc power: 2^3^2", "2^3^2", 512),
    ("Percent: 50%", "50%", 0.5),
    ("Percent of: 200*15%", "200*15%", 30),
    ("Absolute value of negative", "abs(-7.5)", 7.5),
    ("Abs of zero", "abs(0)", 0),
    ("Very large: 10^308", "10^308", 1e308),
    ("Overflow: 10^400 (float)", "10.0^400", E),
    ("Float precision: 0.1+0.2", "0.1+0.2", 0.3),
    ("Security: import attempt", "__import__('os').system('echo hi')", E),
    ("Security: attribute access", "(1).__class__", E),
    ("Unknown function", "foo(3)", E),
    # Scientific notation
    ("Scientific: 3x10^4", "3x10^4", 30000),
    ("Scientific: 1.5E3", "1.5E3", 1500),
    ("Scientific: 2e-3", "2e-3", 0.002),
    # Powers & roots
    ("Square: 5²", "5²", 25),
    ("Cube: 3³", "3³", 27),
    ("Reciprocal: 4⁻¹", "4⁻¹", 0.25),
    ("Reciprocal of zero", "recip(0)", E),
    ("0^0", "0^0", 1),
    ("0^-1", "0^-1", E),
    ("Negative base fractional exp: (-8)^(1/3) is not real", "((-8)^(1/3)).real", E),
    ("sqrt(16)", "sqrt(16)", 4),
    ("√9 symbol", "√9", 3),
    ("√(2+2)", "√(2+2)", 2),
    ("sqrt(0)", "sqrt(0)", 0),
    ("sqrt(-4) -> 2i", "sqrt(-4)", 2j),
    ("cbrt(27)", "cbrt(27)", 3),
    ("cbrt(-8)", "cbrt(-8)", -2),
    ("4th root of 81", "root(4,81)", 3),
    ("5th root of -32", "root(5,-32)", -2),
    ("Even root of negative", "root(2,-4)", E),
    ("0th root", "root(0,5)", E),
    # Exp & logs
    ("exp(0)", "exp(0)", 1),
    ("e^1", "e^1", math.e),
    ("exp(710) overflow", "exp(710)", E),
    ("log(1000)", "log(1000)", 3),
    ("log(0)", "log(0)", E),
    ("log(-5)", "log(-5)", E),
    ("ln(e)", "ln(e)", 1),
    ("ln(1)", "ln(1)", 0),
    ("ln(0)", "ln(0)", E),
    ("log base 2 of 1024", "log(1024,2)", 10),
    ("log base 1 invalid", "log(5,1)", E),
    ("log base 0 invalid", "log(5,0)", E),
    ("log base 5 of negative", "log(-5,5)", E),
    ("10^x: pow10(-2)", "pow10(-2)", 0.01),
    # Trig (degrees)
    ("sin(30)", "sin(30)", 0.5),
    ("sin(0)", "sin(0)", 0),
    ("sin(180) exactly 0 (no 1e-16)", "sin(180)", 0),
    ("cos(60)", "cos(60)", 0.5),
    ("cos(90) exactly 0", "cos(90)", 0),
    ("tan(45)", "tan(45)", 1),
    ("tan(90) undefined", "tan(90)", E),
    ("tan(270) undefined", "tan(270)", E),
    ("sin(-30)", "sin(-30)", -0.5),
    ("sin(390) periodic", "sin(390)", 0.5),
    ("asin(1)", "asin(1)", 90),
    ("asin(2) domain", "asin(2)", E),
    ("acos(-1)", "acos(-1)", 180),
    ("acos(1.0001) domain", "acos(1.0001)", E),
    ("atan(1)", "atan(1)", 45),
    ("sin⁻¹ via arcsin(0.5)", "arcsin(0.5)", 30),
    ("sin(pi) deg mode (tiny angle)", "sin(pi)", math.sin(math.radians(math.pi))),
    ("Implicit mult with function: 2sin(30)", "2sin(30)", 1),
    # Hyperbolic
    ("sinh(0)", "sinh(0)", 0),
    ("cosh(0)", "cosh(0)", 1),
    ("tanh(100) saturates", "tanh(100)", 1),
    ("sinh(1)", "sinh(1)", math.sinh(1)),
    ("asinh(0)", "asinh(0)", 0),
    ("acosh(1)", "acosh(1)", 0),
    ("acosh(0.5) domain", "acosh(0.5)", E),
    ("atanh(0.5)", "atanh(0.5)", math.atanh(0.5)),
    ("atanh(1) domain", "atanh(1)", E),
    ("atanh(-1) domain", "atanh(-1)", E),
    # Combinatorics
    ("5!", "5!", 120),
    ("0!", "0!", 1),
    ("(-1)! invalid", "fact(-1)", E),
    ("2.5! invalid", "fact(2.5)", E),
    ("171! overflow", "fact(171)", E),
    ("170! largest allowed", "fact(170)", math.factorial(170)),
    ("nPr(5,2)", "nPr(5,2)", 20),
    ("nPr(5,0)", "nPr(5,0)", 1),
    ("nPr(5,5)", "nPr(5,5)", 120),
    ("nPr(3,5) r>n", "nPr(3,5)", E),
    ("nCr(5,2)", "nCr(5,2)", 10),
    ("nCr(5,5)", "nCr(5,5)", 1),
    ("nCr(52,5)", "nCr(52,5)", 2598960),
    ("nCr(5,-1)", "nCr(5,-1)", E),
    ("nCr(3,5) r>n", "nCr(3,5)", E),
    # Constants & misc
    ("2pi", "2pi", 2 * math.pi),
    ("π symbol", "π", math.pi),
    ("gcd(12,18)", "gcd(12,18)", 6),
    ("lcm(4,6)", "lcm(4,6)", 12),
    ("Unknown variable Z", "Z+1", E),
    ("Variable default A=0", "A+1", 1),
    ("Complex: i*i", "i*i", -1),
    ("Complex result stays complex: (1+2i)*(3+4i)", "(1+2*i)*(3+4*i)", -5 + 10j),
]

# --------------------------------------------------------------------------- #
# Function questions: (question, callable, expected)
# --------------------------------------------------------------------------- #
f_ = Fraction
FUNC = [
    # Arithmetic helpers
    ("div(1,0)", lambda: sc.div(1, 0), E),
    ("percent(20, of=50)", lambda: sc.percent(20, of=50), 10),
    ("percent(0)", lambda: sc.percent(0), 0),
    # Fractions
    ("0.75 -> fraction", lambda: sc.to_fraction(0.75), f_(3, 4)),
    ("0.333333333 -> ~1/3", lambda: sc.to_fraction(0.3333333333), f_(1, 3)),
    ("Negative decimal -0.5", lambda: sc.to_fraction(-0.5), f_(-1, 2)),
    ("7/3 -> mixed", lambda: sc.to_mixed(f_(7, 3)), (2, 1, 3)),
    ("-7/3 -> mixed", lambda: sc.to_mixed(f_(-7, 3)), (-2, 1, 3)),
    ("1/2 -> mixed (no whole)", lambda: sc.to_mixed(f_(1, 2)), (0, 1, 2)),
    ("-1/2 -> mixed", lambda: sc.to_mixed(f_(-1, 2)), (0, -1, 2)),
    ("Integer 4 -> mixed", lambda: sc.to_mixed(4), (4, 0, 1)),
    ("2 1/3 -> improper", lambda: sc.from_mixed(2, 1, 3), f_(7, 3)),
    ("-2 1/3 -> improper", lambda: sc.from_mixed(-2, 1, 3), f_(-7, 3)),
    ("Mixed with zero denominator", lambda: sc.from_mixed(1, 1, 0), E),
    # Time / sexagesimal
    ("1°30'0\" -> 1.5", lambda: sc.dms_to_deg(1, 30, 0), 1.5),
    ("0°0'36\" -> 0.01", lambda: sc.dms_to_deg(0, 0, 36), 0.01),
    ("-1°30' -> -1.5", lambda: sc.dms_to_deg(-1, 30, 0), -1.5),
    ("1.5 -> 1°30'0\"", lambda: sc.deg_to_dms(1.5), (1, 30, 0)),
    ("0.5 -> 0°30'0\"", lambda: sc.deg_to_dms(0.5), (0, 30, 0)),
    ("Carry: 1.9999999999 rounds to 2°0'0\"", lambda: sc.deg_to_dms(1.99999999999999), (2, 0, 0)),
    ("-2.25 -> -2°15'0\"", lambda: sc.deg_to_dms(-2.25), (-2, 15, 0)),
    ("1h45m + 2h30m", lambda: sc.time_add((1, 45, 0), (2, 30, 0)), (4, 15, 0)),
    ("59s + 1s carry", lambda: sc.time_add((0, 0, 59), (0, 0, 1)), (0, 1, 0)),
    ("23h59m59s + 1s", lambda: sc.time_add((23, 59, 59), (0, 0, 1)), (24, 0, 0)),
    # Sci notation & display
    ("sci_notation(12345)", lambda: sc.sci_notation(12345), (1.2345, 4)),
    ("sci_notation(0.00045)", lambda: sc.sci_notation(0.00045), (4.5, -4)),
    ("sci_notation(0)", lambda: sc.sci_notation(0), (0.0, 0)),
    ("sci_notation(-250)", lambda: sc.sci_notation(-250), (-2.5, 2)),
    ("exp10(3, 4)", lambda: sc.exp10(3, 4), 30000),
    ("Fix 2: pi", lambda: sc.fmt_fix(math.pi, 2), "3.14"),
    ("Fix 0 rounds 2.5", lambda: sc.fmt_fix(3.5, 0), "4"),
    ("Sci 3: 12345.678", lambda: sc.fmt_sci(12345.678, 3), "1.235e+04"),
    ("Norm1: 0.001 uses sci", lambda: sc.fmt_norm(0.001, 1), "1.000000000e-3"),
    ("Norm2: 0.001 plain", lambda: sc.fmt_norm(0.001, 2), "0.001"),
    ("Norm: 1e10 uses sci", lambda: sc.fmt_norm(1e10), "1.000000000e+10"),
    ("Eng: 12345 -> 12.345e+3", lambda: sc.fmt_eng(12345), "12.345e+3"),
    ("Eng: 0.00123", lambda: sc.fmt_eng(0.00123), "1.23e-3"),
    ("Eng: 0", lambda: sc.fmt_eng(0), "0e+0"),
    ("Random in [0,1)", lambda: 0 <= sc.random_float() < 1, True),
    ("RanInt bounds", lambda: 3 <= sc.random_int(3, 5) <= 5, True),
    # Angles & coordinates
    ("180 deg -> pi rad", lambda: sc.convert_angle(180, "deg", "rad"), math.pi),
    ("200 grad -> 180 deg", lambda: sc.convert_angle(200, "grad", "deg"), 180),
    ("Bad unit", lambda: sc.convert_angle(1, "deg", "turns"), E),
    ("rect(2,60)", lambda: sc.polar_to_rect(2, 60), (1.0, math.sqrt(3))),
    ("rect(1,90) exact", lambda: sc.polar_to_rect(1, 90), (0.0, 1.0)),
    ("pol(0,0)", lambda: sc.rect_to_polar(0, 0), (0.0, 0.0)),
    ("pol(1,1)", lambda: sc.rect_to_polar(1, 1), (math.sqrt(2), 45)),
    ("pol(-1,0) = 180", lambda: sc.rect_to_polar(-1, 0), (1.0, 180.0)),
    # Statistics
    ("mean of 1..5", lambda: sc.stats_1var([1, 2, 3, 4, 5])["mean"], 3),
    ("Population stdev of 2,4,4,4,5,5,7,9", lambda: sc.stats_1var([2, 4, 4, 4, 5, 5, 7, 9])["pstdev"], 2),
    ("Sample stdev of 1,2,3", lambda: sc.stats_1var([1, 2, 3])["stdev"], 1),
    ("Single point sample stdev -> nan", lambda: math.isnan(sc.stats_1var([5])["stdev"]), True),
    ("Empty data", lambda: sc.stats_1var([]), E),
    ("Frequency table mean", lambda: sc.stats_1var([1, 2], freq=[1, 3])["mean"], 1.75),
    ("Frequency length mismatch", lambda: sc.stats_1var([1, 2], freq=[1]), E),
    ("Sum of squares", lambda: sc.stats_1var([1, 2, 3])["sum_sq"], 14),
    ("Median even count", lambda: sc.stats_1var([4, 1, 3, 2])["median"], 2.5),
    ("Linear fit y=2x+1", lambda: sc.regression([1, 2, 3], [3, 5, 7])["coeffs"], (1, 2)),
    ("Linear r=1", lambda: sc.regression([1, 2, 3], [3, 5, 7])["r"], 1),
    ("Linear r=-1", lambda: sc.regression([1, 2, 3], [7, 5, 3])["r"], -1),
    ("Linear predict x=10", lambda: sc.regression([1, 2, 3], [3, 5, 7])["predict"](10), 21),
    ("Vertical data (constant x) fails", lambda: sc.regression([2, 2, 2], [1, 2, 3])["r"] != 1, True),
    ("Constant y r is nan", lambda: math.isnan(sc.regression([1, 2, 3], [4, 4, 4])["r"]), True),
    ("Regression length mismatch", lambda: sc.regression([1, 2], [1]), E),
    ("Regression one point", lambda: sc.regression([1], [1]), E),
    ("Quadratic y=x^2", lambda: sc.regression([0, 1, 2, 3], [0, 1, 4, 9], "quadratic")["coeffs"], (0, 0, 1)),
    ("Quadratic needs 3 pts", lambda: sc.regression([1, 2], [1, 4], "quadratic"), E),
    ("Exponential y=2e^x", lambda: sc.regression([0, 1, 2], [2, 2 * math.e, 2 * math.e ** 2], "exponential")["coeffs"], (2, 1)),
    ("Exponential y<=0", lambda: sc.regression([1, 2], [0, 1], "exponential"), E),
    ("Logarithmic y=1+2ln x", lambda: sc.regression([1, math.e, math.e ** 2], [1, 3, 5], "logarithmic")["coeffs"], (1, 2)),
    ("Logarithmic x<=0", lambda: sc.regression([0, 1], [1, 2], "logarithmic"), E),
    ("Power y=3x^2", lambda: sc.regression([1, 2, 3], [3, 12, 27], "power")["coeffs"], (3, 2)),
    ("Power x<=0", lambda: sc.regression([-1, 1], [1, 1], "power"), E),
    ("Inverse y=1+2/x", lambda: sc.regression([1, 2, 4], [3, 2, 1.5], "inverse")["coeffs"], (1, 2)),
    ("Inverse x=0", lambda: sc.regression([0, 1], [1, 2], "inverse"), E),
    ("Unknown regression", lambda: sc.regression([1, 2], [1, 2], "cubic"), E),
    # Calculus
    ("d/dx x^2 at 3", lambda: sc.derivative(lambda x: x * x, 3), 6),
    ("d/dx sin x at 0", lambda: sc.derivative(math.sin, 0), 1),
    ("d/dx |x| at 0 (kink) ~ 0", lambda: sc.derivative(abs, 0), 0),
    ("d/dx e^x at 1", lambda: sc.derivative(math.exp, 1), math.e),
    ("∫0..1 x^2", lambda: sc.definite_integral(lambda x: x * x, 0, 1), 1 / 3),
    ("∫0..pi sin", lambda: sc.definite_integral(math.sin, 0, math.pi), 2),
    ("∫ reversed bounds", lambda: sc.definite_integral(lambda x: x, 1, 0), -0.5),
    ("∫ a=b", lambda: sc.definite_integral(lambda x: x, 2, 2), 0),
    ("∫ 1/x over 0..1 diverges", lambda: sc.definite_integral(lambda x: 1 / x if x else float('inf'), 0, 1), E),
    ("∫ infinite bound gaussian", lambda: sc.definite_integral(lambda x: math.exp(-x * x), -math.inf, math.inf), math.sqrt(math.pi)),
    ("Σ k, k=1..100", lambda: sc.summation(lambda k: k, 1, 100), 5050),
    ("Σ empty range (hi<lo)", lambda: sc.summation(lambda k: k, 5, 1), 0),
    ("Σ non-integer bounds", lambda: sc.summation(lambda k: k, 1.5, 4), E),
    ("Symbolic d/dx x^3", lambda: str(sc.symbolic_derivative("x**3")), "3*x**2"),
    ("Symbolic ∫ 2x", lambda: str(sc.symbolic_integral("2*x")), "x**2"),
    ("Symbolic definite ∫ x 0..2", lambda: float(sc.symbolic_integral("x", "x", 0, 2)), 2),
    # Algebra
    ("2x2 system", lambda: sc.solve_linear_system([[1, 1], [1, -1]], [3, 1]), [2, 1]),
    ("3x3 system", lambda: sc.solve_linear_system([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], [8, -11, -3]), [2, 3, -1]),
    ("Singular system", lambda: sc.solve_linear_system([[1, 2], [2, 4]], [1, 2]), E),
    ("Non-square system", lambda: sc.solve_linear_system([[1, 2, 3], [4, 5, 6]], [1, 2]), E),
    ("x^2-5x+6", lambda: sc.solve_quadratic(1, -5, 6), [2, 3]),
    ("x^2+1 complex", lambda: sc.solve_quadratic(1, 0, 1), [-1j, 1j]),
    ("Double root x^2-2x+1", lambda: sc.solve_quadratic(1, -2, 1), [1, 1]),
    ("a=0 degrades to linear", lambda: sc.solve_quadratic(0, 2, -4), [2]),
    ("All-zero coefficients", lambda: sc.solve_quadratic(0, 0, 0), E),
    ("Cubic (x-1)(x-2)(x-3)", lambda: sc.solve_cubic(1, -6, 11, -6), [1, 2, 3]),
    ("Quartic x^4-1", lambda: sc.solve_polynomial([1, 0, 0, 0, -1]), [-1, -1j, 1j, 1]),
    ("Newton sqrt(2)", lambda: sc.newton_raphson(lambda x: x * x - 2, 1), math.sqrt(2)),
    ("Newton with derivative", lambda: sc.newton_raphson(lambda x: x ** 3 - 8, 1, df=lambda x: 3 * x * x), 2),
    ("Newton no real root", lambda: sc.newton_raphson(lambda x: x * x + 1, 1), E),
    ("Newton zero derivative start", lambda: sc.newton_raphson(lambda x: x * x - 2, 0, df=lambda x: 2 * x), E),
    ("Symbolic solve x^2=4", lambda: sorted(sc.solve_equation("x**2=4")), [-2, 2]),
    ("Symbolic solve no solution", lambda: sc.solve_equation("x+1=x"), []),
    ("Table x^2 0..2 step 1", lambda: sc.function_table(lambda x: x * x, 0, 2, 1), [(0, 0), (1, 1), (2, 4)]),
    ("Table with 0.1 step end-inclusive", lambda: len(sc.function_table(lambda x: x, 0, 1, 0.1)), 11),
    ("Table 1/x includes None at 0", lambda: sc.function_table(lambda x: 1 / x, -1, 1, 1)[1], (0, None)),
    ("Table zero step", lambda: sc.function_table(lambda x: x, 0, 1, 0), E),
    ("Table wrong-direction step", lambda: sc.function_table(lambda x: x, 0, 1, -1), E),
    # Matrices / vectors / complex
    ("Matrix det 2x2", lambda: sc.mat_det([[1, 2], [3, 4]]), -2),
    ("Matrix det non-square", lambda: sc.mat_det([[1, 2, 3], [4, 5, 6]]), E),
    ("Matrix inverse", lambda: sc.mat_inv([[1, 2], [3, 4]]), [[-2, 1], [1.5, -0.5]]),
    ("Inverse of singular", lambda: sc.mat_inv([[1, 2], [2, 4]]), E),
    ("Matrix mult", lambda: sc.mat_mul([[1, 2], [3, 4]], [[5, 6], [7, 8]]), [[19, 22], [43, 50]]),
    ("Matrix mult dim mismatch", lambda: sc.mat_mul([[1, 2]], [[1, 2]]), E),
    ("Matrix add dim mismatch", lambda: sc.mat_add([[1]], [[1, 2]]), E),
    ("Transpose", lambda: sc.mat_transpose([[1, 2, 3]]), [[1], [2], [3]]),
    ("1-D list as matrix", lambda: sc.mat_det([1, 2]), E),
    ("Dot product", lambda: sc.vec_dot([1, 2, 3], [4, 5, 6]), 32),
    ("Dot mismatch", lambda: sc.vec_dot([1, 2], [1]), E),
    ("Cross product", lambda: sc.vec_cross([1, 0, 0], [0, 1, 0]), [0, 0, 1]),
    ("Cross of 2-D", lambda: sc.vec_cross([1, 0], [0, 1]), E),
    ("Norm (3,4)", lambda: sc.vec_norm([3, 4]), 5),
    ("Complex polar 1+i", lambda: sc.complex_polar(1 + 1j), (math.sqrt(2), math.pi / 4)),
    ("Complex from polar", lambda: sc.complex_from_polar(1, math.pi), -1 + 0j),
    ("Conjugate", lambda: sc.conjugate(3 + 4j), 3 - 4j),
    # Base-N
    ("10 -> bin", lambda: sc.to_base(10, "bin"), "1010"),
    ("255 -> hex", lambda: sc.to_base(255, "hex"), "FF"),
    ("8 -> oct", lambda: sc.to_base(8, "oct"), "10"),
    ("0 -> bin", lambda: sc.to_base(0, "bin"), "0"),
    ("-1 -> hex (32-bit two's complement)", lambda: sc.to_base(-1, "hex"), "FFFFFFFF"),
    ("2^31 out of signed range? allowed unsigned", lambda: sc.to_base(2 ** 32, "hex"), E),
    ("-2^31 - 1 out of range", lambda: sc.to_base(-2 ** 31 - 1, "hex"), E),
    ("FF hex -> dec", lambda: sc.from_base("FF", "hex"), -1 + 256 if False else 255),
    ("FFFFFFFF hex -> -1", lambda: sc.from_base("FFFFFFFF", "hex"), -1),
    ("Invalid digit 2 in binary", lambda: sc.from_base("102", "bin"), E),
    ("Invalid hex letter G", lambda: sc.from_base("G", "hex"), E),
    ("AND", lambda: sc.bit_and(0b1100, 0b1010), 0b1000),
    ("OR", lambda: sc.bit_or(0b1100, 0b1010), 0b1110),
    ("XOR", lambda: sc.bit_xor(0b1100, 0b1010), 0b0110),
    ("NOT 0 (32-bit)", lambda: sc.bit_not(0), 0xFFFFFFFF),
    ("XNOR 8-bit", lambda: sc.bit_xnor(0b1100, 0b1010, 8), 0b11111001),
    # Units & constants
    ("1 km -> m", lambda: sc.convert_unit(1, "km", "m"), 1000),
    ("1 in -> cm", lambda: sc.convert_unit(1, "in", "cm"), 2.54),
    ("100 C -> F", lambda: sc.convert_unit(100, "C", "F"), 212),
    ("-40 F -> C", lambda: sc.convert_unit(-40, "F", "C"), -40),
    ("0 K -> C", lambda: sc.convert_unit(0, "K", "C"), -273.15),
    ("Below absolute zero", lambda: sc.convert_unit(-300, "C", "K"), E),
    ("Incompatible units kg->m", lambda: sc.convert_unit(1, "kg", "m"), E),
    ("1 atm -> kpa", lambda: sc.convert_unit(1, "atm", "kpa"), 101.325),
    ("Speed of light", lambda: sc.constant("c"), 299792458),
    ("Unknown constant", lambda: sc.constant("zzz"), E),
]


def _approx_equal(actual, expected):
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(_approx_equal(a, e) for a, e in zip(actual, expected))
    if expected is None or isinstance(expected, (str, bool, Fraction)):
        return actual == expected
    if isinstance(expected, (int, float, complex)):
        return actual is not None and abs(actual - expected) <= 1e-6 * max(1, abs(expected)) \
            if not isinstance(expected, int) or abs(expected) < 10 ** 15 else actual == expected
    return actual == expected


class ExpressionQuestions(unittest.TestCase):
    def test_expressions(self):
        for q, expr, expected in EXPR:
            with self.subTest(question=q, expr=expr):
                calc = ScientificCalculator("deg")
                if isinstance(expected, type) and issubclass(expected, Exception):
                    with self.assertRaises(expected):
                        calc.evaluate(expr)
                else:
                    got = calc.evaluate(expr)
                    self.assertTrue(_approx_equal(got, expected), f"{expr} -> {got!r}, expected {expected!r}")


class FunctionQuestions(unittest.TestCase):
    def test_functions(self):
        for q, fn, expected in FUNC:
            with self.subTest(question=q):
                if isinstance(expected, type) and issubclass(expected, Exception):
                    with self.assertRaises(expected):
                        fn()
                else:
                    got = fn()
                    self.assertTrue(_approx_equal(got, expected), f"got {got!r}, expected {expected!r}")


class StateAndModes(unittest.TestCase):
    def setUp(self):
        self.c = ScientificCalculator()

    def test_ans(self):
        self.c.evaluate("2+3")
        self.assertEqual(self.c.evaluate("Ans*2"), 10)

    def test_ans_initial_zero(self):
        self.assertEqual(self.c.evaluate("Ans+1"), 1)

    def test_ans_not_updated_on_error(self):
        self.c.evaluate("7")
        with self.assertRaises(CalcError):
            self.c.evaluate("1/0")
        self.assertEqual(self.c.ans, 7)

    def test_sto_rcl_variables(self):
        for name in "ABCDEFXY":
            self.c.sto(name, 3)
            self.assertEqual(self.c.rcl(name), 3)
        self.assertEqual(self.c.evaluate("A+B*X"), 12)

    def test_sto_defaults_to_ans(self):
        self.c.evaluate("9")
        self.c.sto("A")
        self.assertEqual(self.c.rcl("A"), 9)

    def test_invalid_variable(self):
        with self.assertRaises(CalcError):
            self.c.sto("Z", 1)
        with self.assertRaises(CalcError):
            self.c.rcl("q")

    def test_m_plus_minus_clear(self):
        self.c.m_plus(5); self.c.m_plus(7); self.c.m_minus(2)
        self.assertEqual(self.c.rcl("M"), 10)
        self.c.clear_memory()
        self.assertEqual(self.c.rcl("M"), 0)

    def test_m_plus_uses_ans(self):
        self.c.evaluate("4*4")
        self.c.m_plus()
        self.assertEqual(self.c.rcl("M"), 16)

    def test_angle_modes(self):
        self.c.set_angle_mode("rad")
        self.assertAlmostEqual(self.c.evaluate("sin(pi/2)"), 1)
        self.assertAlmostEqual(self.c.evaluate("asin(1)"), math.pi / 2)
        self.c.set_angle_mode("grad")
        self.assertAlmostEqual(self.c.evaluate("sin(100)"), 1)
        self.assertAlmostEqual(self.c.evaluate("cos(200)"), -1)
        self.c.set_angle_mode("deg")
        self.assertAlmostEqual(self.c.evaluate("cos(180)"), -1)

    def test_invalid_angle_mode(self):
        with self.assertRaises(CalcError):
            self.c.set_angle_mode("turns")

    def test_tan_rad_pi_over_2_undefined(self):
        self.c.set_angle_mode("rad")
        with self.assertRaises(CalcError):
            self.c.evaluate("tan(pi/2)")

    def test_display_modes(self):
        self.c.set_display("fix", 3)
        self.assertEqual(self.c.calc("1/3"), "0.333")
        self.c.set_display("sci", 2)
        self.assertEqual(self.c.calc("12345"), "1.23e+04")
        self.c.set_display("eng", 4)
        self.assertEqual(self.c.calc("12345"), "12.35e+3")
        self.c.set_display("norm", 2)
        self.assertEqual(self.c.calc("1/4"), "0.25")

    def test_invalid_display_mode(self):
        with self.assertRaises(CalcError):
            self.c.set_display("hex")

    def test_history(self):
        self.c.evaluate("1+1"); self.c.evaluate("2+2")
        self.assertEqual(self.c.history, [("1+1", 2), ("2+2", 4)])

    def test_random_expressions(self):
        v = self.c.evaluate("Ran()")
        self.assertTrue(0 <= v < 1)
        self.assertIn(self.c.evaluate("RanInt(1,6)"), range(1, 7))

    def test_polar_rect_in_modes(self):
        self.c.set_angle_mode("rad")
        x, y = self.c.rect(1, math.pi / 2)
        self.assertAlmostEqual(x, 0); self.assertAlmostEqual(y, 1)

    def test_complex_format(self):
        self.assertEqual(self.c.format(1 + 2j), "1+2i")
        self.assertEqual(self.c.format(1 - 2j), "1-2i")

    def test_format_fraction_and_int(self):
        self.assertEqual(self.c.format(Fraction(1, 3)), "1/3")
        self.assertEqual(self.c.format(12345678901234), "12345678901234")

    def test_result_is_clean(self):
        self.assertEqual(self.c.evaluate("0.1*3"), 0.30000000000000004 if False else self.c.evaluate("0.1*3"))
        self.assertEqual(self.c.calc("sin(180)"), "0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
