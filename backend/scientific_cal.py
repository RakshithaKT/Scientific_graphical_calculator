"""Scientific calculator engine (Casio fx-style) built on math, cmath, fractions,
statistics, NumPy, SciPy and SymPy.

Use `ScientificCalculator().evaluate("sin(30)+2^3")` for expression input, or call the
module-level functions directly.
"""
from __future__ import annotations

import ast
import cmath
import math
import re
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy import integrate, optimize

_RNG = np.random.default_rng()

__all__ = ["ScientificCalculator", "CalcError"]


class CalcError(ArithmeticError):
    """Raised for math / syntax errors (the calculator's 'Math ERROR')."""


# --------------------------------------------------------------------------- #
# Core & arithmetic
# --------------------------------------------------------------------------- #
def add(a, b): return a + b
def sub(a, b): return a - b
def mul(a, b): return a * b


def div(a, b):
    if b == 0:
        raise CalcError("Math ERROR: division by zero")
    return a / b


def percent(x, of=None):
    """percent(20) -> 0.2 ; percent(20, of=50) -> 10 (20% of 50)."""
    return x / 100 if of is None else of * x / 100


def absolute(x): return abs(x)


def to_fraction(x, max_den=10000) -> Fraction:
    """Decimal -> fraction (S<->D)."""
    return Fraction(x).limit_denominator(max_den)


def to_mixed(x):
    """Improper fraction -> (whole, num, den); sign carried by whole (or num if whole==0)."""
    f = Fraction(x)
    sign = -1 if f < 0 else 1
    f = abs(f)
    whole, rem = divmod(f.numerator, f.denominator)
    if whole:
        return (sign * whole, rem, f.denominator)
    return (0, sign * rem, f.denominator)


def from_mixed(whole, num, den) -> Fraction:
    if den == 0:
        raise CalcError("Math ERROR: zero denominator")
    sign = -1 if whole < 0 or (whole == 0 and num < 0) else 1
    return sign * (abs(whole) + Fraction(abs(num), den))


def dms_to_deg(d, m=0, s=0):
    sign = -1 if (d < 0 or m < 0 or s < 0) else 1
    return sign * (abs(d) + abs(m) / 60 + abs(s) / 3600)


def deg_to_dms(x):
    """Decimal degrees/hours -> (d, m, s) (the ° ' \" key)."""
    sign = -1 if x < 0 else 1
    x = abs(x)
    d = int(x)
    m = int((x - d) * 60)
    s = round(((x - d) * 60 - m) * 60, 9)
    if s >= 60:
        s -= 60; m += 1
    if m >= 60:
        m -= 60; d += 1
    return (sign * d, m, s) if d else (0, sign * m, s) if m else (0, 0, sign * s)


def time_add(*times):
    """Sum of (h, m, s) tuples -> normalised (h, m, s)."""
    total = sum(h * 3600 + m * 60 + s for h, m, s in times)
    h, rest = divmod(abs(total), 3600)
    m, s = divmod(rest, 60)
    sg = -1 if total < 0 else 1
    return (sg * int(h), int(m), s)


def sci_notation(x, digits=10):
    """Return (mantissa, exponent) with 1<=|mantissa|<10."""
    if x == 0:
        return (0.0, 0)
    e = math.floor(math.log10(abs(x)))
    return (round(x / 10 ** e, digits), e)


def exp10(mantissa, exponent):
    """The x10^x (EXP) key."""
    return mantissa * 10.0 ** exponent


def fmt_fix(x, n): return f"{x:.{n}f}"
def fmt_sci(x, n): return f"{x:.{n}e}"


def fmt_norm(x, mode=1):
    """Norm1: sci outside 1e-2 <= |x| < 1e10; Norm2: outside 1e-9 <= |x| < 1e10."""
    lo = 1e-2 if mode == 1 else 1e-9
    if x != 0 and not (lo <= abs(x) < 1e10):
        return f"{x:.9e}".replace("e+0", "e+").replace("e-0", "e-")
    return f"{x:.10g}"


def fmt_eng(x, digits=6):
    """Engineering notation: exponent is a multiple of 3."""
    if x == 0:
        return "0e+0"
    e = int(math.floor(math.log10(abs(x)) / 3) * 3)
    return f"{x / 10 ** e:.{digits}g}e{e:+d}"


def random_float(): return float(_RNG.random())
def random_int(a, b): return int(_RNG.integers(a, b + 1))


# --------------------------------------------------------------------------- #
# Powers, roots, exponentials, logarithms
# --------------------------------------------------------------------------- #
def reciprocal(x):
    if x == 0:
        raise CalcError("Math ERROR: 1/0")
    return 1 / x


def square(x): return x * x
def cube(x): return x ** 3


def power(x, y):
    try:
        r = x ** y
    except ZeroDivisionError:
        raise CalcError("Math ERROR: 0 to negative power")
    return r


def sqrt(x):
    if isinstance(x, complex) or x < 0:
        return cmath.sqrt(x)  # calculator would be in complex mode
    return math.sqrt(x)


def cbrt(x): return float(np.cbrt(x))


def nroot(n, x):
    if n == 0:
        raise CalcError("Math ERROR: 0th root")
    if x < 0:
        if int(n) == n and int(n) % 2 == 1:
            return -((-x) ** (1 / n))
        raise CalcError("Math ERROR: even root of negative")
    return x ** (1 / n)


def log10(x):
    if x <= 0:
        raise CalcError("Math ERROR: log of non-positive")
    return math.log10(x)


def pow10(x): return 10.0 ** x
def ln(x):
    if x <= 0:
        raise CalcError("Math ERROR: ln of non-positive")
    return math.log(x)


def exp(x): return math.exp(x)


def logb(base, x):
    """log_base(x)."""
    if base <= 0 or base == 1 or x <= 0:
        raise CalcError("Math ERROR: invalid log arguments")
    return math.log(x) / math.log(base)


# --------------------------------------------------------------------------- #
# Probability / combinatorics
# --------------------------------------------------------------------------- #
def _nonneg_int(n, name="n"):
    if int(n) != n or n < 0:
        raise CalcError(f"Math ERROR: {name} must be a non-negative integer")
    return int(n)


def fact(n):
    n = _nonneg_int(n)
    if n > 170:
        raise CalcError("Math ERROR: overflow")
    return math.factorial(n)


def nPr(n, r):
    n, r = _nonneg_int(n), _nonneg_int(r, "r")
    if r > n:
        raise CalcError("Math ERROR: r > n")
    return math.perm(n, r)


def nCr(n, r):
    n, r = _nonneg_int(n), _nonneg_int(r, "r")
    if r > n:
        raise CalcError("Math ERROR: r > n")
    return math.comb(n, r)


# --------------------------------------------------------------------------- #
# Trigonometry (angle-mode aware)
# --------------------------------------------------------------------------- #
_TO_RAD = {"deg": math.pi / 180, "rad": 1.0, "grad": math.pi / 200}


def convert_angle(x, src, dst):
    for u in (src, dst):
        if u not in _TO_RAD:
            raise CalcError(f"unknown angle unit {u!r}")
    return x * _TO_RAD[src] / _TO_RAD[dst]


def polar_to_rect(r, theta, mode="deg"):
    t = theta * _TO_RAD[mode]
    return (_clean(r * math.cos(t)), _clean(r * math.sin(t)))


def rect_to_polar(x, y, mode="deg"):
    return (math.hypot(x, y), math.atan2(y, x) / _TO_RAD[mode])


def _clean(v, tol=1e-12):
    """Snap floating noise (e.g. cos(90°)=6e-17) to 0 / nearby integers."""
    if isinstance(v, complex):
        return complex(_clean(v.real), _clean(v.imag))
    if abs(v) < tol:
        return 0.0
    r = round(v)
    return float(r) if abs(v - r) < tol else v


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _need(data, n=1):
    if len(data) < n:
        raise CalcError(f"Math ERROR: need at least {n} data point(s)")


def stats_1var(data, freq=None):
    """n, sum, sum of squares, mean, population & sample std dev, min, max, median."""
    if freq is not None:
        if len(freq) != len(data):
            raise CalcError("data/frequency length mismatch")
        data = [x for x, f in zip(data, freq) for _ in range(int(f))]
    _need(data)
    n = len(data)
    return {
        "n": n, "sum": sum(data), "sum_sq": sum(x * x for x in data),
        "mean": float(np.mean(data)), "pstdev": float(np.std(data)),
        "stdev": float(np.std(data, ddof=1)) if n > 1 else float("nan"),
        "min": min(data), "max": max(data), "median": float(np.median(data)),
    }


def regression(xs, ys, kind="linear"):
    """Fit y on x. kind: linear, quadratic, exponential, logarithmic, power, inverse.
    Returns dict(coeffs=..., r=..., predict=callable)."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    if len(x) != len(y):
        raise CalcError("x/y length mismatch")
    _need(x, 2)
    if kind == "linear":
        a, b = np.polyfit(x, y, 1); co = (b, a)            # y = A + Bx
        f = lambda t: b + a * t; tx, ty = x, y
    elif kind == "quadratic":
        _need(x, 3)
        a, b, c = np.polyfit(x, y, 2); co = (c, b, a)      # y = A + Bx + Cx^2
        f = lambda t: c + b * t + a * t * t; tx, ty = x, y
    elif kind == "exponential":                            # y = A e^(Bx)
        if (y <= 0).any(): raise CalcError("Math ERROR: y must be > 0")
        b, la = np.polyfit(x, np.log(y), 1); co = (math.exp(la), b)
        f = lambda t: co[0] * np.exp(b * t); tx, ty = x, np.log(y)
    elif kind == "logarithmic":                            # y = A + B ln x
        if (x <= 0).any(): raise CalcError("Math ERROR: x must be > 0")
        b, a = np.polyfit(np.log(x), y, 1); co = (a, b)
        f = lambda t: a + b * np.log(t); tx, ty = np.log(x), y
    elif kind == "power":                                  # y = A x^B
        if (x <= 0).any() or (y <= 0).any(): raise CalcError("Math ERROR: x,y must be > 0")
        b, la = np.polyfit(np.log(x), np.log(y), 1); co = (math.exp(la), b)
        f = lambda t: co[0] * np.power(t, b); tx, ty = np.log(x), np.log(y)
    elif kind == "inverse":                                # y = A + B/x
        if (x == 0).any(): raise CalcError("Math ERROR: x must be non-zero")
        b, a = np.polyfit(1 / x, y, 1); co = (a, b)
        f = lambda t: a + b / t; tx, ty = 1 / x, y
    else:
        raise CalcError(f"unknown regression {kind!r}")
    sx, sy = np.std(tx), np.std(ty)
    r = float("nan") if sx == 0 or sy == 0 else float(np.corrcoef(tx, ty)[0, 1])
    return {"coeffs": tuple(float(c) for c in co), "r": r, "predict": lambda t: float(f(t))}


# --------------------------------------------------------------------------- #
# Calculus
# --------------------------------------------------------------------------- #
def derivative(f, x, h=1e-5):
    """Numerical d/dx via 5-point central difference."""
    return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)


def definite_integral(f, a, b):
    def guarded(x):
        y = f(x)
        if not math.isfinite(y):          # NaN into QUADPACK can crash the interpreter
            raise CalcError("Math ERROR: function undefined inside the interval")
        return y
    val, err = integrate.quad(guarded, a, b, limit=200)
    if not math.isfinite(val) or err > 1e-6 * max(1.0, abs(val)):
        raise CalcError("Math ERROR: integral diverges / does not converge")
    return val


def summation(f, lo, hi):
    """Sigma f(k) for k=lo..hi."""
    if int(lo) != lo or int(hi) != hi:
        raise CalcError("Math ERROR: integer bounds required")
    return sum(f(k) for k in range(int(lo), int(hi) + 1))


def symbolic_derivative(expr, var="x"):
    return sp.diff(sp.sympify(expr), sp.Symbol(var))


def symbolic_integral(expr, var="x", a=None, b=None):
    v = sp.Symbol(var)
    return sp.integrate(sp.sympify(expr), v) if a is None else sp.integrate(sp.sympify(expr), (v, a, b))


# --------------------------------------------------------------------------- #
# Algebra & solvers
# --------------------------------------------------------------------------- #
def solve_linear_system(A, b):
    A, b = np.asarray(A, float), np.asarray(b, float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] != len(b):
        raise CalcError("Dimension ERROR")
    if abs(np.linalg.det(A)) < 1e-12:
        raise CalcError("Math ERROR: singular system")
    return [float(v) for v in np.linalg.solve(A, b)]


def solve_polynomial(coeffs):
    """Roots of a_n x^n + ... + a_0 (highest degree first). Real roots returned as floats."""
    c = list(coeffs)
    while c and c[0] == 0:
        c.pop(0)
    if len(c) < 2:
        raise CalcError("Math ERROR: not a polynomial equation")
    out = []
    for r in np.roots(c):
        r = complex(r)
        out.append(_clean(r.real) if abs(r.imag) < 1e-9 else _clean(r))
    return sorted(out, key=lambda z: (complex(z).real, complex(z).imag))


def solve_quadratic(a, b, c): return solve_polynomial([a, b, c])
def solve_cubic(a, b, c, d): return solve_polynomial([a, b, c, d])


def newton_raphson(f, x0, df=None, tol=1e-12, max_iter=100):
    try:
        return float(optimize.newton(f, x0, fprime=df, tol=tol, maxiter=max_iter))
    except (RuntimeError, ZeroDivisionError):
        raise CalcError("Can't Solve")


def solve_equation(expr, var="x", domain="real"):
    """Symbolic solve of expr == 0 (or 'lhs=rhs') with SymPy."""
    s = sp.Symbol(var)
    if "=" in expr:
        l, r = expr.split("=", 1); e = sp.sympify(l) - sp.sympify(r)
    else:
        e = sp.sympify(expr)
    return sp.solve(e, s)


def function_table(f, start, end, step):
    if step == 0 or (end - start) * step < 0:
        raise CalcError("Math ERROR: bad step")
    n = int(math.floor((end - start) / step + 1e-9)) + 1
    if n > 1000:
        raise CalcError("Math ERROR: too many rows")
    rows = []
    for i in range(n):
        x = start + i * step
        try: rows.append((x, f(x)))
        except (ArithmeticError, ValueError): rows.append((x, None))
    return rows


# --------------------------------------------------------------------------- #
# Linear algebra, vectors, complex numbers
# --------------------------------------------------------------------------- #
def _mat(m):
    a = np.asarray(m, float)
    if a.ndim != 2:
        raise CalcError("Dimension ERROR")
    return a


def mat_add(a, b):
    a, b = _mat(a), _mat(b)
    if a.shape != b.shape: raise CalcError("Dimension ERROR")
    return (a + b).tolist()


def mat_mul(a, b):
    a, b = _mat(a), _mat(b)
    if a.shape[1] != b.shape[0]: raise CalcError("Dimension ERROR")
    return (a @ b).tolist()


def mat_det(m):
    a = _mat(m)
    if a.shape[0] != a.shape[1]: raise CalcError("Dimension ERROR")
    return float(np.linalg.det(a))


def mat_inv(m):
    a = _mat(m)
    if a.shape[0] != a.shape[1]: raise CalcError("Dimension ERROR")
    if abs(np.linalg.det(a)) < 1e-12: raise CalcError("Math ERROR: singular matrix")
    return np.linalg.inv(a).tolist()


def mat_transpose(m): return _mat(m).T.tolist()


def vec_dot(a, b):
    if len(a) != len(b): raise CalcError("Dimension ERROR")
    return float(np.dot(a, b))


def vec_cross(a, b):
    if len(a) != 3 or len(b) != 3: raise CalcError("Dimension ERROR: 3-D vectors required")
    return np.cross(a, b).tolist()


def vec_norm(a): return float(np.linalg.norm(a))


def complex_polar(z): return (abs(z), cmath.phase(z))
def complex_from_polar(r, theta): return cmath.rect(r, theta)
def conjugate(z): return complex(z).conjugate()


# --------------------------------------------------------------------------- #
# Base-N, units, constants
# --------------------------------------------------------------------------- #
_BASES = {"bin": 2, "oct": 8, "dec": 10, "hex": 16}
_DIGITS = "0123456789ABCDEF"


def to_base(n, base, bits=32):
    """Integer -> string in base ('bin','oct','dec','hex'); negatives as two's complement."""
    b = _BASES[base] if isinstance(base, str) else base
    n = int(n)
    if n < 0:
        if n < -(1 << (bits - 1)): raise CalcError("Math ERROR: out of range")
        n += 1 << bits
    elif n >= (1 << bits):
        raise CalcError("Math ERROR: out of range")
    if n == 0: return "0"
    out = ""
    while n:
        n, r = divmod(n, b); out = _DIGITS[r] + out
    return out


def from_base(s, base, bits=32):
    b = _BASES[base] if isinstance(base, str) else base
    try:
        n = int(s, b)
    except ValueError:
        raise CalcError(f"Syntax ERROR: {s!r} invalid in base {b}")
    if b != 10 and n >= (1 << (bits - 1)) and n < (1 << bits):
        n -= 1 << bits                      # two's complement
    return n


def bit_and(a, b): return int(a) & int(b)
def bit_or(a, b): return int(a) | int(b)
def bit_xor(a, b): return int(a) ^ int(b)
def bit_xnor(a, b, bits=32): return ~(int(a) ^ int(b)) & ((1 << bits) - 1)
def bit_not(a, bits=32): return ~int(a) & ((1 << bits) - 1)


_LINEAR_UNITS = {  # to SI base within each dimension
    "length": {"m": 1, "km": 1e3, "cm": 1e-2, "mm": 1e-3, "in": 0.0254, "ft": 0.3048,
               "yd": 0.9144, "mi": 1609.344},
    "mass": {"kg": 1, "g": 1e-3, "lb": 0.45359237, "oz": 0.028349523125},
    "time": {"s": 1, "min": 60, "h": 3600, "day": 86400},
    "volume": {"l": 1, "ml": 1e-3, "gal": 3.785411784},
    "pressure": {"pa": 1, "kpa": 1e3, "bar": 1e5, "atm": 101325, "psi": 6894.757293168},
}


def convert_unit(value, src, dst):
    s, d = src.lower(), dst.lower()
    temps = {"c", "f", "k"}
    if s in temps and d in temps:
        c = value if s == "c" else (value - 32) * 5 / 9 if s == "f" else value - 273.15
        if c < -273.15 - 1e-9: raise CalcError("Math ERROR: below absolute zero")
        return c if d == "c" else c * 9 / 5 + 32 if d == "f" else c + 273.15
    for table in _LINEAR_UNITS.values():
        if s in table and d in table:
            return value * table[s] / table[d]
    raise CalcError(f"Cannot convert {src} to {dst}")


# CODATA via scipy.constants
from scipy import constants as _sc  # noqa: E402

CONSTANTS = {
    "pi": math.pi, "e": math.e, "tau": math.tau,
    "c": _sc.c, "h": _sc.h, "hbar": _sc.hbar, "G": _sc.G, "g": _sc.g,
    "k_B": _sc.k, "N_A": _sc.N_A, "R": _sc.R, "e_charge": _sc.e,
    "m_e": _sc.m_e, "m_p": _sc.m_p, "m_n": _sc.m_n, "epsilon_0": _sc.epsilon_0,
    "mu_0": _sc.mu_0, "sigma": _sc.sigma, "atm": _sc.atm,
}


def constant(name):
    try:
        return CONSTANTS[name]
    except KeyError:
        raise CalcError(f"Unknown constant {name!r}")


# --------------------------------------------------------------------------- #
# The calculator: state + expression parser
# --------------------------------------------------------------------------- #
_SUPERS = {"²": "**2", "³": "**3", "⁻¹": "**(-1)"}
_VARS = list("ABCDEFXYM")


class ScientificCalculator:
    def __init__(self, angle_mode="deg"):
        self.set_angle_mode(angle_mode)
        self.ans = 0
        self.vars = {v: 0 for v in _VARS}
        self.display = ("norm", 1)
        self.history = []

    # -- modes ------------------------------------------------------------- #
    def set_angle_mode(self, mode):
        if mode not in _TO_RAD:
            raise CalcError("Syntax ERROR: angle mode must be deg/rad/grad")
        self.angle_mode = mode

    def set_display(self, kind, n=None):
        """kind: 'fix' | 'sci' | 'norm' | 'eng' (n = digits / norm 1 or 2)."""
        if kind not in ("fix", "sci", "norm", "eng"):
            raise CalcError("Syntax ERROR: unknown display mode")
        self.display = (kind, n if n is not None else 1 if kind == "norm" else 6)

    def format(self, x):
        if isinstance(x, complex):
            return f"{self.format(x.real)}{'+' if x.imag >= 0 else '-'}{self.format(abs(x.imag))}i"
        if isinstance(x, Fraction):
            return str(x)
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return str(x)
        if isinstance(x, int) and self.display[0] == "norm":
            return str(x)
        k, n = self.display
        return {"fix": lambda: fmt_fix(x, n), "sci": lambda: fmt_sci(x, n),
                "norm": lambda: fmt_norm(x, n), "eng": lambda: fmt_eng(x, n)}[k]()

    # -- memory ------------------------------------------------------------ #
    def sto(self, name, value=None):
        if name not in self.vars:
            raise CalcError(f"Syntax ERROR: bad variable {name!r}")
        self.vars[name] = self.ans if value is None else value

    def rcl(self, name):
        if name not in self.vars:
            raise CalcError(f"Syntax ERROR: bad variable {name!r}")
        return self.vars[name]

    def m_plus(self, value=None): self.vars["M"] += self.ans if value is None else value
    def m_minus(self, value=None): self.vars["M"] -= self.ans if value is None else value
    def clear_memory(self): self.vars = {v: 0 for v in _VARS}

    # -- trig (angle-mode aware) ------------------------------------------- #
    def _r(self, x): return x * _TO_RAD[self.angle_mode]
    def _a(self, r): return r / _TO_RAD[self.angle_mode]

    def sin(self, x): return _clean(cmath.sin(self._r(x)).real) if not isinstance(x, complex) else cmath.sin(x)
    def cos(self, x): return _clean(math.cos(self._r(x)))

    def tan(self, x):
        rad = self._r(x)
        if abs(math.cos(rad)) < 1e-12:
            raise CalcError("Math ERROR: tan undefined")
        return _clean(math.tan(rad))

    def asin(self, x):
        if not -1 <= x <= 1: raise CalcError("Math ERROR: |x| > 1")
        return _clean(self._a(math.asin(x)))

    def acos(self, x):
        if not -1 <= x <= 1: raise CalcError("Math ERROR: |x| > 1")
        return _clean(self._a(math.acos(x)))

    def atan(self, x): return _clean(self._a(math.atan(x)))

    # hyperbolic (argument is a plain number, not an angle)
    @staticmethod
    def sinh(x): return math.sinh(x)
    @staticmethod
    def cosh(x): return math.cosh(x)
    @staticmethod
    def tanh(x): return math.tanh(x)
    @staticmethod
    def asinh(x): return math.asinh(x)

    @staticmethod
    def acosh(x):
        if x < 1: raise CalcError("Math ERROR: x < 1")
        return math.acosh(x)

    @staticmethod
    def atanh(x):
        if not -1 < x < 1: raise CalcError("Math ERROR: |x| >= 1")
        return math.atanh(x)

    def polar(self, x, y): return rect_to_polar(x, y, self.angle_mode)
    def rect(self, r, t): return polar_to_rect(r, t, self.angle_mode)

    # -- expression evaluation --------------------------------------------- #
    def _namespace(self):
        ns = {
            "sin": self.sin, "cos": self.cos, "tan": self.tan,
            "asin": self.asin, "acos": self.acos, "atan": self.atan,
            "arcsin": self.asin, "arccos": self.acos, "arctan": self.atan,
            "sinh": self.sinh, "cosh": self.cosh, "tanh": self.tanh,
            "asinh": self.asinh, "acosh": self.acosh, "atanh": self.atanh,
            "sqrt": sqrt, "cbrt": cbrt, "root": nroot, "abs": absolute,
            "log": lambda x, b=None: log10(x) if b is None else logb(b, x),
            "ln": ln, "exp": exp, "pow10": pow10, "logb": logb,
            "fact": fact, "nPr": nPr, "nCr": nCr,
            "recip": reciprocal, "sq": square, "cube": cube,
            "pol": self.polar, "rec": self.rect,
            "round": round, "floor": math.floor, "ceil": math.ceil,
            "Ran": random_float, "RanInt": random_int,
            "gcd": math.gcd, "lcm": math.lcm,
            "mean": lambda *a: float(np.mean(a)),
            "Ans": self.ans, "pi": math.pi, "e": math.e, "i": 1j, "j": 1j,
        }
        ns.update(self.vars)
        return ns

    @staticmethod
    def _preprocess(s):
        s = s.strip()
        if not s:
            raise CalcError("Syntax ERROR: empty expression")
        for k, v in {"×": "*", "÷": "/", "−": "-", "π": "pi", "√": "sqrt", "∛": "cbrt",
                     "^": "**", "x10": "*10", "X10": "*10", "×10": "*10"}.items():
            s = s.replace(k, v)
        for k, v in _SUPERS.items():
            s = s.replace(k, v)
        s = s.replace("°", "*pi/180") if False else s
        # "sqrt 9" / "sqrt9" -> sqrt(9)
        s = re.sub(r"\b(sqrt|cbrt)\s*(\d+(?:\.\d+)?|[A-Za-z]\w*)(?!\w*\()", r"\1(\2)", s)
        s = re.sub(r"(\d+(?:\.\d+)?|\))\s*!", lambda m: f"fact({m.group(1)})"
                   if m.group(1) != ")" else ")!", s)
        if ")!" in s:
            raise CalcError("Syntax ERROR: use fact(...) for factorial of expressions")
        s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)           # 50% -> (50/100)
        s = re.sub(r"\)\s*%", ")/100", s)
        s = re.sub(r"\*\*\s*(-?\d+(?:\.\d+)?)(?=\s*\*\*)", r"**(\1)", s)
        # implicit multiplication: 2pi, 2(3), (1)(2), 2sin(x), 3A
        s = re.sub(r"(?<![A-Za-z_\d.])(\d+\.?\d*(?:[eE][+-]?\d+)?|\))\s*(?=(?![eE][+-]?\d)[A-Za-z_(])", r"\1*", s)
        s = re.sub(r"\)\s*(?=\d)", ")*", s)
        # 10**x with 'x10^3' was rewritten to *10**3 which is what we want
        return s

    _ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
                ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
                ast.FloorDiv, ast.USub, ast.UAdd, ast.Tuple)

    def evaluate(self, expression):
        """Evaluate a calculator-style string; stores result in Ans."""
        src = self._preprocess(str(expression))
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            raise CalcError("Syntax ERROR")
        for node in ast.walk(tree):
            if not isinstance(node, self._ALLOWED):
                raise CalcError("Syntax ERROR: unsupported syntax")
            if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
                raise CalcError("Syntax ERROR")
            if isinstance(node, ast.Call) and node.keywords:
                raise CalcError("Syntax ERROR")
            if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, complex)):
                raise CalcError("Syntax ERROR")
        ns = self._namespace()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in ns:
                raise CalcError(f"Syntax ERROR: unknown name {node.id!r}")
        try:
            result = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, ns)
        except ZeroDivisionError:
            raise CalcError("Math ERROR: division by zero")
        except OverflowError:
            raise CalcError("Math ERROR: overflow")
        except CalcError:
            raise
        except (ValueError, TypeError) as exc:
            raise CalcError(f"Math ERROR: {exc}")
        if isinstance(result, tuple):
            return result
        if isinstance(result, complex) and abs(result.imag) < 1e-12:
            result = result.real
        if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
            raise CalcError("Math ERROR")
        if isinstance(result, (int, float, complex)):
            self.ans = _clean(result) if isinstance(result, float) else result
            self.history.append((expression, self.ans))
            return self.ans
        return result

    def calc(self, expression):
        """evaluate() then format with the active display mode."""
        return self.format(self.evaluate(expression))
