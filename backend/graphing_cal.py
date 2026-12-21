"""Graphing calculator engine.

Math: SymPy (parsing, symbolic calculus/solving) + NumPy/SciPy (fast numerics).
Rendering: PyQtGraph only (offline, native, interactive; PNG/SVG export via its exporters).
Numerics shared with scientific_cal.py (integrals, regression, matrices, nPr/nCr) are
imported from there rather than re-implemented.
Every plot is first turned into backend-neutral `Curve` objects, so analysis and tests
never need a display; PyQtGraph is imported lazily when something is drawn.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy import optimize, stats as sst
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                         parse_expr, standard_transformations)

from backend import scientific_cal as sci

__all__ = ["GraphError", "Curve", "GraphingCalculator", "parse"]


class GraphError(ValueError):
    """Bad expression / unsupported request."""


_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def _pg():
    import pyqtgraph
    return pyqtgraph


def _app():
    """Return the QApplication, creating it if needed. Set QT_QPA_PLATFORM=offscreen for headless use."""
    pg = _pg()
    return pg.mkQApp("Graphing Calculator")


def _dash():
    return _pg().QtCore.Qt.PenStyle.DashLine


def _solid():
    return _pg().QtCore.Qt.PenStyle.SolidLine


@dataclass
class Curve:
    label: str
    x: np.ndarray
    y: np.ndarray
    kind: str = "line"          # line | points | vline | hline
    style: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
X, Y, T, TH = sp.symbols("x y t theta", real=True)
_TRANSFORMS = standard_transformations + (convert_xor, implicit_multiplication_application)
_FORBIDDEN = re.compile(r"__|\b(import|exec|eval|open|lambda|getattr|globals|locals|compile|os|sys)\b")


def _env(angle_mode="rad"):
    k = {"rad": 1, "deg": sp.pi / 180, "grad": sp.pi / 200}[angle_mode]
    inv = 1 / k
    env = {
        "x": X, "y": Y, "t": T, "theta": TH, "e": sp.E, "pi": sp.pi, "E": sp.E, "I": sp.I,
        "sin": lambda a: sp.sin(a * k), "cos": lambda a: sp.cos(a * k), "tan": lambda a: sp.tan(a * k),
        "sec": lambda a: sp.sec(a * k), "csc": lambda a: sp.csc(a * k), "cot": lambda a: sp.cot(a * k),
        "asin": lambda a: sp.asin(a) * inv, "acos": lambda a: sp.acos(a) * inv, "atan": lambda a: sp.atan(a) * inv,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh,
        "sqrt": sp.sqrt, "cbrt": lambda a: sp.real_root(a, 3), "root": lambda n, a: sp.real_root(a, n),
        "abs": sp.Abs, "Abs": sp.Abs, "exp": sp.exp, "ln": sp.log,
        "log": lambda a, b=None: sp.log(a, 10) if b is None else sp.log(a, b),
        "int": sp.floor, "floor": sp.floor, "ceil": sp.ceiling, "sign": sp.sign,
        "Piecewise": sp.Piecewise, "Heaviside": sp.Heaviside, "Min": sp.Min, "Max": sp.Max,
        "fact": sp.factorial,
    }
    for a, b in (("arcsin", "asin"), ("arccos", "acos"), ("arctan", "atan")):
        env[a] = env[b]
    return env


def parse(expr, angle_mode="rad", extra=None):
    """String -> SymPy expression. Supports ^, |x|, implicit multiplication, θ, π."""
    if isinstance(expr, sp.Basic):
        return expr
    if isinstance(expr, (int, float)):
        return sp.sympify(expr)
    s = str(expr).strip()
    if not s:
        raise GraphError("empty expression")
    if _FORBIDDEN.search(s):
        raise GraphError("forbidden token in expression")
    s = s.replace("θ", "theta").replace("π", "pi").replace("√", "sqrt").replace("−", "-")
    s = s.replace("×", "*").replace("÷", "/")
    s = re.sub(r"\|([^|]+)\|", r"abs(\1)", s)
    env = _env(angle_mode)
    if extra:
        env.update(extra)
    try:
        return parse_expr(s, local_dict=env, global_dict={"Integer": sp.Integer, "Float": sp.Float,
                          "Rational": sp.Rational, "Symbol": sp.Symbol},
                          transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:  # sympy raises many types
        raise GraphError(f"cannot parse {expr!r}: {exc}") from None


def _to_np(expr, var=X):
    """Vectorised, NaN-safe callable."""
    f = sp.lambdify(var, expr, modules=["numpy", {"Heaviside": lambda a, b=0.5: np.heaviside(a, b),
                                                  "sign": np.sign, "floor": np.floor, "ceiling": np.ceil,
                                                  "Abs": np.abs,
                                                  "real_root": lambda a, n=3: np.sign(a) * np.abs(a) ** (1.0 / n)}])

    def g(a):
        a = np.asarray(a, float)
        with np.errstate(all="ignore"):
            try:
                v = np.asarray(f(a))
            except (ZeroDivisionError, TypeError, ValueError):
                return np.full(a.shape, np.nan)
        if v.shape != a.shape:
            v = np.full(a.shape, float(v)) if v.size == 1 else np.full(a.shape, np.nan)
        if np.iscomplexobj(v):
            v = np.where(np.abs(v.imag) < 1e-9 * (1 + np.abs(v.real)), v.real, np.nan)
        v = v.astype(float)
        v[~np.isfinite(v)] = np.nan
        return v
    return g


# --------------------------------------------------------------------------- #
class GraphingCalculator:
    def __init__(self, angle_mode="rad", xmin=-10, xmax=10, ymin=None, ymax=None, samples=2000):
        if angle_mode not in ("rad", "deg", "grad"):
            raise GraphError("angle_mode must be rad/deg/grad")
        self.angle_mode = angle_mode
        self.samples = samples
        self.set_window(xmin, xmax, ymin, ymax)
        self.functions: dict[str, sp.Expr] = {}     # Y1, Y2 ... slots

    # -- window / zoom ------------------------------------------------------ #
    def set_window(self, xmin, xmax, ymin=None, ymax=None):
        if not xmin < xmax:
            raise GraphError("xmin must be < xmax")
        if (ymin is None) != (ymax is None) or (ymin is not None and not ymin < ymax):
            raise GraphError("invalid y window")
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax

    def zoom(self, factor):
        """factor>1 zooms in about the centre; <1 zooms out."""
        if factor <= 0:
            raise GraphError("zoom factor must be positive")
        cx, hx = (self.xmin + self.xmax) / 2, (self.xmax - self.xmin) / 2 / factor
        ymin, ymax = self.ymin, self.ymax
        if ymin is not None:
            cy, hy = (ymin + ymax) / 2, (ymax - ymin) / 2 / factor
            ymin, ymax = cy - hy, cy + hy
        self.set_window(cx - hx, cx + hx, ymin, ymax)

    def pan(self, dx=0, dy=0):
        self.xmin += dx; self.xmax += dx
        if self.ymin is not None:
            self.ymin += dy; self.ymax += dy

    def zoom_standard(self):
        self.set_window(-10, 10, -10, 10)

    def zoom_fit(self, exprs):
        """ZoomFit: choose y-window from function values over the x-window."""
        ys = np.concatenate([self._sample(parse(e, self.angle_mode))[1] for e in exprs])
        ys = ys[np.isfinite(ys)]
        if ys.size == 0:
            raise GraphError("nothing to fit")
        lo, hi = np.percentile(ys, [2, 98])
        pad = (hi - lo) * 0.1 or 1.0
        self.ymin, self.ymax = float(lo - pad), float(hi + pad)

    def store(self, slot, expr):
        self.functions[slot] = parse(expr, self.angle_mode)

    # -- sampling ----------------------------------------------------------- #
    def _sample(self, expr, lo=None, hi=None, n=None, var=X):
        lo = self.xmin if lo is None else lo
        hi = self.xmax if hi is None else hi
        xs = np.linspace(lo, hi, n or self.samples)
        ys = _to_np(expr, var)(xs)
        return xs, self._break_asymptotes(xs, ys)

    def _break_asymptotes(self, xs, ys):
        """Insert NaN across vertical asymptotes (tan, 1/x) but not across real steps."""
        ys = ys.copy()
        finite = ys[np.isfinite(ys)]
        if finite.size < 3:
            return ys
        if self.ymin is not None:
            scale = self.ymax - self.ymin
        else:
            lo, hi = np.percentile(finite, [5, 95])
            scale = max(hi - lo, 1.0)
        d = np.diff(ys)
        bad = (np.abs(d) > 4 * scale) & (np.sign(ys[:-1]) != np.sign(ys[1:]))
        bad &= (np.abs(ys[:-1]) > scale) | (np.abs(ys[1:]) > scale)
        ys[np.where(bad)[0]] = np.nan
        ys[np.abs(ys) > 1e8] = np.nan
        return ys

    # -- curve builders ----------------------------------------------------- #
    def curve_function(self, expr, label=None, lo=None, hi=None):
        e = parse(expr, self.angle_mode)
        if e.free_symbols - {X}:
            raise GraphError(f"free symbols besides x: {e.free_symbols - {X}}")
        xs, ys = self._sample(e, lo, hi)
        return Curve(label or f"y = {expr}", xs, ys)

    def curve_parametric(self, xexpr, yexpr, t0=0, t1=2 * math.pi, label=None):
        if not t0 < t1:
            raise GraphError("t0 must be < t1")
        ex, ey = parse(xexpr, self.angle_mode), parse(yexpr, self.angle_mode)
        ts = np.linspace(t0, t1, self.samples)
        return Curve(label or f"({xexpr}, {yexpr})", _to_np(ex, T)(ts), _to_np(ey, T)(ts))

    def curve_polar(self, rexpr, t0=0, t1=2 * math.pi, label=None):
        """theta range in radians; trig in rexpr follows the angle mode."""
        if not t0 < t1:
            raise GraphError("theta0 must be < theta1")
        er = parse(rexpr, self.angle_mode)
        th = np.linspace(t0, t1, self.samples)
        scale = {"rad": 1, "deg": 180 / math.pi, "grad": 200 / math.pi}[self.angle_mode]
        r = _to_np(er, TH)(th * scale)
        return Curve(label or f"r = {rexpr}", r * np.cos(th), r * np.sin(th))

    def curve_implicit(self, lhs_rhs, label=None, n=600):
        """Curves such as 'x^2+y^2=25' (any conic or implicit relation)."""
        if "=" not in lhs_rhs:
            raise GraphError("implicit equation needs '='")
        l, r = lhs_rhs.split("=", 1)
        e = parse(l, self.angle_mode) - parse(r, self.angle_mode)
        ylo, yhi = (self.ymin, self.ymax) if self.ymin is not None else (self.xmin, self.xmax)
        gx, gy = np.meshgrid(np.linspace(self.xmin, self.xmax, n), np.linspace(ylo, yhi, n), indexing="ij")
        f = sp.lambdify((X, Y), e, "numpy")
        with np.errstate(all="ignore"):
            z = np.asarray(f(gx, gy), float) * np.ones_like(gx)
        z = np.where(np.isfinite(z), z, 1e30)
        # marching squares from pyqtgraph (pure NumPy, offline)
        lines = _pg().functions.isocurve(z, 0.0, connected=True)
        if not lines:
            raise GraphError("no points of the relation in the window")
        sx, sy = (self.xmax - self.xmin) / (n - 1), (yhi - ylo) / (n - 1)
        xs, ys = [], []
        for ln_ in lines:
            a = np.asarray(ln_, float)
            xs.extend(list(self.xmin + a[:, 0] * sx) + [np.nan]); ys.extend(list(ylo + a[:, 1] * sy) + [np.nan])
        return Curve(label or lhs_rhs, np.array(xs), np.array(ys))

    # conics ---------------------------------------------------------------- #
    def curve_circle(self, h, k, r):
        if r <= 0: raise GraphError("radius must be positive")
        return self.curve_ellipse(h, k, r, r, "circle")

    def curve_ellipse(self, h, k, a, b, label="ellipse"):
        if a <= 0 or b <= 0: raise GraphError("semi-axes must be positive")
        t = np.linspace(0, 2 * math.pi, self.samples)
        return Curve(label, h + a * np.cos(t), k + b * np.sin(t))

    def curve_hyperbola(self, h, k, a, b, horizontal=True):
        if a <= 0 or b <= 0: raise GraphError("a, b must be positive")
        t = np.linspace(-3, 3, self.samples)
        if horizontal:
            x1, y1 = h + a * np.cosh(t), k + b * np.sinh(t)
        else:
            y1, x1 = k + a * np.cosh(t), h + b * np.sinh(t)
        x = np.concatenate([x1, [np.nan], 2 * h - x1]); y = np.concatenate([y1, [np.nan], 2 * k - y1])
        return Curve("hyperbola", x, y)

    def curve_parabola(self, h, k, p, vertical=True):
        """Vertex (h,k), focal length p != 0."""
        if p == 0: raise GraphError("p must be non-zero")
        t = np.linspace(-10, 10, self.samples)
        return Curve("parabola", h + t, k + t * t / (4 * p)) if vertical else \
            Curve("parabola", h + t * t / (4 * p), k + t)

    @staticmethod
    def classify_conic(A, B, C, D=0, E=0, F=0):
        """Ax²+Bxy+Cy²+Dx+Ey+F=0 -> circle/ellipse/parabola/hyperbola/line/degenerate."""
        if A == B == C == 0:
            return "line" if (D or E) else "degenerate"
        M = np.array([[A, B / 2, D / 2], [B / 2, C, E / 2], [D / 2, E / 2, F]], float)
        if abs(np.linalg.det(M)) < 1e-9:
            return "degenerate"
        disc = B * B - 4 * A * C
        if abs(disc) < 1e-12:
            return "parabola"
        if disc < 0:
            return "circle" if (A == C and B == 0) else "ellipse"
        return "hyperbola"

    def lissajous(self, a, b, delta=math.pi / 2, A=1, B=1):
        t = np.linspace(0, 2 * math.pi, self.samples)
        return Curve(f"lissajous {a}:{b}", A * np.sin(a * t + delta), B * np.sin(b * t))

    def cycloid(self, r=1, turns=2):
        if r <= 0 or turns <= 0: raise GraphError("r and turns must be positive")
        t = np.linspace(0, 2 * math.pi * turns, self.samples)
        return Curve("cycloid", r * (t - np.sin(t)), r * (1 - np.cos(t)))

    def rose(self, k, a=1):
        """r = a cos(k theta); closes after 2*pi*q for rational k = p/q."""
        q = sp.Rational(k).limit_denominator(100).q
        old = self.angle_mode
        self.angle_mode = "rad"
        try:
            return self.curve_polar(f"{a}*cos({k}*theta)", 0, 2 * math.pi * q, label=f"rose k={k}")
        finally:
            self.angle_mode = old

    # -- analysis ----------------------------------------------------------- #
    def value_table(self, expr, start, end, step):
        e = parse(expr, self.angle_mode)
        if step == 0 or (end - start) * step < 0:
            raise GraphError("bad step")
        n = int(math.floor((end - start) / step + 1e-9)) + 1
        if n > 5000:
            raise GraphError("too many rows")
        xs = start + step * np.arange(n)
        ys = _to_np(e)(xs)
        return [(float(a), None if np.isnan(b) else float(b)) for a, b in zip(xs, ys)]

    def evaluate_at(self, expr, x0):
        v = _to_np(parse(expr, self.angle_mode))(np.array([x0]))[0]
        if np.isnan(v):
            raise GraphError(f"undefined at x={x0}")
        return float(v)

    def _roots(self, g, lo, hi, n=4000):
        xs = np.linspace(lo, hi, n)
        ys = g(xs)
        scalar = lambda v: float(g(np.array([v]))[0])
        roots = []
        for i in np.where(np.isfinite(ys[:-1]) & np.isfinite(ys[1:]) & (ys[:-1] * ys[1:] <= 0))[0]:
            a, b = xs[i], xs[i + 1]
            if ys[i] == 0:
                r = a
            elif ys[i + 1] == 0:
                r = b
            else:
                try:
                    r = optimize.brentq(scalar, a, b, xtol=1e-13)
                except (ValueError, RuntimeError):
                    continue
            scale = max(1.0, abs(ys[i]), abs(ys[i + 1]))
            val = scalar(r)
            if np.isfinite(val) and abs(val) < 1e-6 * scale:   # rejects asymptotes / jumps
                roots.append(float(r))
        a = np.abs(ys)                                         # touching (double) roots
        for i in range(1, n - 1):
            if np.isfinite(a[i - 1:i + 2]).all() and a[i] < a[i - 1] and a[i] <= a[i + 1] and a[i] < 0.05:
                r = optimize.minimize_scalar(lambda v: abs(scalar(v)), bounds=(xs[i - 1], xs[i + 1]),
                                             method="bounded", options={"xatol": 1e-12}).x
                if abs(scalar(r)) < 1e-7:
                    roots.append(float(r))
        for j in (0, n - 1):                                   # roots sitting on the window edge
            if np.isfinite(ys[j]) and abs(ys[j]) < 1e-9:
                roots.append(float(xs[j]))
        out = []
        for r in sorted(roots):
            if out and abs(r - out[-1]) <= 1e-6 * max(1, abs(r)):
                if abs(scalar(r)) < abs(scalar(out[-1])):      # duplicates: keep the more accurate root
                    out[-1] = r
            else:
                out.append(r)
        return [0.0 if abs(r) < 1e-12 else r for r in out]

    def zeros(self, expr, lo=None, hi=None):
        g = _to_np(parse(expr, self.angle_mode))
        return self._roots(g, self.xmin if lo is None else lo, self.xmax if hi is None else hi)

    def intersections(self, expr1, expr2, lo=None, hi=None):
        p1, p2 = parse(expr1, self.angle_mode), parse(expr2, self.angle_mode)
        f1 = _to_np(p1)
        xs = self._roots(_to_np(p1 - p2), self.xmin if lo is None else lo, self.xmax if hi is None else hi)
        return [(x, float(f1(np.array([x]))[0])) for x in xs]

    def y_intercept(self, expr):
        return self.evaluate_at(expr, 0)

    def extrema(self, expr, lo=None, hi=None):
        """Local minima/maxima: list of (x, y, 'min'|'max')."""
        e = parse(expr, self.angle_mode)
        lo = self.xmin if lo is None else lo
        hi = self.xmax if hi is None else hi
        f = _to_np(e)
        d = _to_np(sp.diff(e, X))
        out = []
        for r in self._roots(d, lo, hi):
            h = 1e-3 * max(1, abs(r))
            l, c, rr = f(np.array([r - h, r, r + h]))
            if not np.isfinite([l, c, rr]).all():
                continue
            if c < l and c < rr:
                out.append((r, float(c), "min"))
            elif c > l and c > rr:
                out.append((r, float(c), "max"))
        return out

    def asymptotes(self, expr):
        e = parse(expr, self.angle_mode)
        vert = []
        try:
            for r in sp.solve(sp.denom(sp.together(e)), X):
                if r.is_real and (sp.limit(e, X, r, "+") in (sp.oo, -sp.oo) or
                                  sp.limit(e, X, r, "-") in (sp.oo, -sp.oo)):
                    vert.append(float(r))
        except (NotImplementedError, TypeError, ValueError):
            pass
        horiz = []
        for pt in (sp.oo, -sp.oo):
            try:
                l = sp.limit(e, X, pt)
                if l.is_finite and l.is_real:
                    horiz.append(float(l))
            except (NotImplementedError, ValueError, TypeError):
                pass
        return {"vertical": sorted(set(vert)), "horizontal": sorted(set(horiz))}

    def domain(self, expr):
        from sympy.calculus.util import continuous_domain
        return continuous_domain(parse(expr, self.angle_mode), X, sp.S.Reals)

    # -- calculus helpers --------------------------------------------------- #
    def derivative_at(self, expr, x0):
        v = sp.diff(parse(expr, self.angle_mode), X).subs(X, x0)
        if not v.is_finite:
            raise GraphError("not differentiable at that point")
        return float(v)

    def derivative(self, expr, order=1):
        return sp.diff(parse(expr, self.angle_mode), X, order)

    def definite_integral(self, expr, a, b):
        f = _to_np(parse(expr, self.angle_mode))
        try:                                   # single implementation lives in scientific_cal
            return sci.definite_integral(lambda t: float(f(np.array([t]))[0]), a, b)
        except sci.CalcError as exc:
            raise GraphError(str(exc)) from None

    def antiderivative(self, expr):
        return sp.integrate(parse(expr, self.angle_mode), X)

    def tangent_line(self, expr, x0):
        """Returns (slope, intercept, sympy expression)."""
        e = parse(expr, self.angle_mode)
        y0 = e.subs(X, x0)
        m = sp.diff(e, X).subs(X, x0)
        if not (y0.is_finite and m.is_finite):
            raise GraphError("not differentiable at that point")
        line = sp.simplify(m * (X - x0) + y0)
        return float(m), float(y0 - m * x0), line

    def curve_tangent(self, expr, x0):
        m, b, _ = self.tangent_line(expr, x0)
        xs = np.array([self.xmin, self.xmax])
        return Curve(f"tangent at x={x0}", xs, m * xs + b, style={"dash": True})

    def taylor(self, expr, x0=0, n=5):
        if n < 0: raise GraphError("n must be >= 0")
        return sp.series(parse(expr, self.angle_mode), X, x0, n + 1).removeO()

    def area_between(self, e1, e2, a, b):
        return self.definite_integral(f"abs(({e1})-({e2}))", a, b)

    # -- solvers ------------------------------------------------------------ #
    def solve(self, equation, var="x"):
        if "=" in equation:
            l, r = equation.split("=", 1)
            e = parse(l, self.angle_mode) - parse(r, self.angle_mode)
        else:
            e = parse(equation, self.angle_mode)
        v = X if var == "x" else sp.Symbol(var)
        try:
            return sp.solve(e, v)
        except NotImplementedError:
            # transcendental mix such as e^x = 4 - x^2: no closed form -> numeric real roots
            if var != "x":
                raise GraphError("no closed form; solve numerically for x instead") from None
            roots = self._roots(_to_np(e), self.xmin, self.xmax)
            return [float(r) for r in roots]

    def solve_numeric(self, expr, lo, hi):
        return self.zeros(expr, lo, hi)

    def solve_system(self, equations, variables):
        syms = {v: sp.Symbol(v) for v in variables}
        eqs = []
        for q in equations:
            l, r = q.split("=", 1) if "=" in q else (q, "0")
            eqs.append(sp.Eq(parse(l, extra=syms), parse(r, extra=syms)))
        return sp.solve(eqs, list(syms.values()), dict=True)

    def solve_inequality(self, ineq):
        for op in ("<=", ">=", "<", ">"):
            if op in ineq:
                l, r = ineq.split(op, 1)
                break
        else:
            raise GraphError("no inequality operator")
        a, b = parse(l, self.angle_mode), parse(r, self.angle_mode)
        rel = {"<=": sp.Le, ">=": sp.Ge, "<": sp.Lt, ">": sp.Gt}[op](a, b)
        return sp.solve_univariate_inequality(rel, X, relational=False)

    def solve_for(self, equation, target, **known):
        """Interactive-solver style: solve 'equation' for one variable given others."""
        if "=" not in equation:
            raise GraphError("need '='")
        names = {n: sp.Symbol(n) for n in [target, *known]}
        l, r = equation.split("=", 1)
        e = (parse(l, extra=names) - parse(r, extra=names)).subs({names[k]: v for k, v in known.items()})
        return sp.solve(e, names[target])

    # -- statistics ---------------------------------------------------------- #
    stats_1var = staticmethod(sci.stats_1var)
    regression = staticmethod(sci.regression)

    @staticmethod
    def five_number(data):
        d = np.asarray(data, float)
        if d.size == 0: raise GraphError("empty data")
        q1, med, q3 = np.percentile(d, [25, 50, 75])
        iqr = q3 - q1
        lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inside = d[(d >= lo_f) & (d <= hi_f)]
        return {"min": float(d.min()), "q1": float(q1), "median": float(med), "q3": float(q3),
                "max": float(d.max()), "whisker_low": float(inside.min()), "whisker_high": float(inside.max()),
                "outliers": sorted(float(v) for v in d[(d < lo_f) | (d > hi_f)])}

    @staticmethod
    def histogram(data, bins=10):
        d = np.asarray(data, float)
        if d.size == 0: raise GraphError("empty data")
        if bins < 1: raise GraphError("bins must be >= 1")
        counts, edges = np.histogram(d, bins=bins)
        return counts.tolist(), edges.tolist()

    @staticmethod
    def normal(mu=0, sigma=1):
        if sigma <= 0: raise GraphError("sigma must be > 0")
        return sst.norm(mu, sigma)

    @staticmethod
    def binomial(n, p):
        if n < 0 or int(n) != n or not 0 <= p <= 1: raise GraphError("invalid binomial parameters")
        return sst.binom(int(n), p)

    @staticmethod
    def poisson(lam):
        if lam <= 0: raise GraphError("lambda must be > 0")
        return sst.poisson(lam)

    @staticmethod
    def normal_cdf_between(a, b, mu=0, sigma=1):
        if sigma <= 0: raise GraphError("sigma must be > 0")
        return float(sst.norm.cdf(b, mu, sigma) - sst.norm.cdf(a, mu, sigma))

    @staticmethod
    def inv_normal(p, mu=0, sigma=1):
        if not 0 < p < 1: raise GraphError("p must be in (0,1)")
        return float(sst.norm.ppf(p, mu, sigma))

    @staticmethod
    def t_test_1samp(data, mu0):
        if len(data) < 2: raise GraphError("need >= 2 observations")
        r = sst.ttest_1samp(data, mu0)
        return {"t": float(r.statistic), "p": float(r.pvalue), "df": len(data) - 1}

    @staticmethod
    def t_test_2samp(a, b, equal_var=False):
        if len(a) < 2 or len(b) < 2: raise GraphError("need >= 2 observations per group")
        r = sst.ttest_ind(a, b, equal_var=equal_var)
        return {"t": float(r.statistic), "p": float(r.pvalue)}

    @staticmethod
    def z_test(data, mu0, sigma):
        if sigma <= 0 or len(data) < 1: raise GraphError("invalid input")
        z = (np.mean(data) - mu0) / (sigma / math.sqrt(len(data)))
        return {"z": float(z), "p": float(2 * sst.norm.sf(abs(z)))}

    @staticmethod
    def chi_square_gof(observed, expected=None):
        r = sst.chisquare(observed, expected)
        return {"chi2": float(r.statistic), "p": float(r.pvalue)}

    @staticmethod
    def anova(*groups):
        if len(groups) < 2 or any(len(g) < 2 for g in groups):
            raise GraphError("need >= 2 groups with >= 2 values")
        r = sst.f_oneway(*groups)
        return {"F": float(r.statistic), "p": float(r.pvalue)}

    @staticmethod
    def confidence_interval(data, level=0.95):
        d = np.asarray(data, float)
        if d.size < 2 or not 0 < level < 1: raise GraphError("invalid input")
        lo, hi = sst.t.interval(level, d.size - 1, loc=d.mean(), scale=sst.sem(d))
        return float(lo), float(hi)

    # -- matrices & lists ---------------------------------------------------- #
    mat_det = staticmethod(sci.mat_det)
    mat_inv = staticmethod(sci.mat_inv)
    mat_transpose = staticmethod(sci.mat_transpose)
    mat_mul = staticmethod(sci.mat_mul)
    mat_add = staticmethod(sci.mat_add)

    @staticmethod
    def rref(m):
        r, piv = sp.Matrix(m).rref()
        return r.tolist(), list(piv)

    @staticmethod
    def ref(m):
        """Row-echelon form (non-reduced) via Gaussian elimination."""
        M = sp.Matrix(m).as_mutable()
        rows, cols = M.shape
        r = 0
        for c in range(cols):
            if r >= rows: break
            p = next((i for i in range(r, rows) if M[i, c] != 0), None)
            if p is None: continue
            M.row_swap(r, p)
            for i in range(r + 1, rows):
                M[i, :] = M[i, :] - (M[i, c] / M[r, c]) * M[r, :]
            r += 1
        return M.tolist()

    @staticmethod
    def rank(m): return sp.Matrix(m).rank()

    @staticmethod
    def list_op(op, a, b=None):
        """List math: add/sub/mul/div/pow (list or scalar b); cumsum/sort/sum/prod/diff."""
        A = np.asarray(a, float)
        if op in ("cumsum", "sort", "sum", "prod", "diff"):
            r = {"cumsum": np.cumsum, "sort": np.sort, "sum": np.sum, "prod": np.prod, "diff": np.diff}[op](A)
            return r.tolist() if isinstance(r, np.ndarray) else float(r)
        if b is None: raise GraphError("second operand required")
        B = np.asarray(b, float)
        if B.ndim and B.shape != A.shape: raise GraphError("list dimension mismatch")
        if op == "div" and np.any(B == 0): raise GraphError("division by zero")
        fn = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "pow": np.power}.get(op)
        if fn is None: raise GraphError(f"unknown op {op!r}")
        return fn(A, B).tolist()

    @staticmethod
    def seq(expr, var, start, end, step=1):
        if step == 0: raise GraphError("step must be non-zero")
        s = sp.Symbol(var)
        e = parse(expr, extra={var: s})
        return [float(e.subs(s, v)) for v in np.arange(start, end + step / 2, step)]

    # -- combinatorics & finance --------------------------------------------- #
    nPr = staticmethod(sci.nPr)
    nCr = staticmethod(sci.nCr)

    @staticmethod
    def tvm(n=None, rate=None, pv=None, pmt=None, fv=None, per_year=1, begin=False):
        """Time-value of money. Leave exactly one of n/rate/pv/pmt/fv as None.
        rate is annual percent (5 means 5%). Money paid out is negative.
        pv(1+i)^n + pmt(1+i*w)((1+i)^n-1)/i + fv = 0, w=1 for payments at period start."""
        vals = dict(n=n, rate=rate, pv=pv, pmt=pmt, fv=fv)
        missing = [k for k, v in vals.items() if v is None]
        if len(missing) != 1:
            raise GraphError("leave exactly one of n, rate, pv, pmt, fv as None")
        if per_year <= 0: raise GraphError("per_year must be positive")
        w = 1 if begin else 0

        def eq(n_, i, pv_, pmt_, fv_):
            if abs(i) < 1e-14:
                return pv_ + pmt_ * n_ + fv_
            g = (1 + i) ** n_
            return pv_ * g + pmt_ * (1 + i * w) * (g - 1) / i + fv_

        m = missing[0]
        i = None if rate is None else rate / 100 / per_year
        if m != "rate" and i <= -1:
            raise GraphError("rate must be > -100%")
        if m == "fv":
            return -eq(n, i, pv, pmt, 0)
        if m == "pv":
            return -eq(n, i, 0, pmt, fv) / (1 + i) ** n
        if m == "pmt":
            if n == 0: raise GraphError("n must be non-zero")
            f = n if abs(i) < 1e-14 else (1 + i * w) * ((1 + i) ** n - 1) / i
            return -eq(n, i, pv, 0, fv) / f
        if m == "n":
            if abs(i) < 1e-14:
                if pmt == 0: raise GraphError("no solution")
                return -(pv + fv) / pmt
            k = pmt * (1 + i * w) / i
            num, den = k - fv, k + pv
            if den == 0 or num / den <= 0:
                raise GraphError("no solution for n")
            return math.log(num / den) / math.log(1 + i)
        f = lambda r: eq(n, r, pv, pmt, fv)
        grid = np.concatenate([np.linspace(-0.99, -1e-4, 400), [0.0], np.geomspace(1e-6, 5, 600)])
        v = [f(r) for r in grid]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], v[:-1], v[1:]):
            if np.isfinite(fa) and np.isfinite(fb) and fa * fb <= 0:
                return optimize.brentq(f, a, b, xtol=1e-14) * 100 * per_year
        raise GraphError("no solution for rate")

    @staticmethod
    def amortization(principal, annual_rate, years, per_year=12):
        if principal <= 0 or years <= 0 or per_year <= 0 or annual_rate < 0:
            raise GraphError("invalid loan parameters")
        n = int(round(years * per_year))
        i = annual_rate / 100 / per_year
        pay = principal / n if i == 0 else principal * i / (1 - (1 + i) ** -n)
        bal, rows = principal, []
        for k in range(1, n + 1):
            interest = bal * i
            princ = pay - interest
            bal = max(bal - princ, 0.0) if k < n else 0.0
            rows.append({"period": k, "payment": pay, "interest": interest, "principal": princ, "balance": bal})
        return rows

    @staticmethod
    def compound_interest(principal, annual_rate, years, per_year=1):
        if principal < 0 or years < 0 or per_year <= 0: raise GraphError("invalid input")
        return principal * (1 + annual_rate / 100 / per_year) ** (per_year * years)

    @staticmethod
    def npv(rate, cashflows):
        if rate <= -100: raise GraphError("rate must be > -100%")
        return sum(c / (1 + rate / 100) ** k for k, c in enumerate(cashflows))

    @staticmethod
    def irr(cashflows):
        cf = list(cashflows)
        if not (any(c > 0 for c in cf) and any(c < 0 for c in cf)):
            raise GraphError("IRR needs both positive and negative cash flows")
        f = lambda r: sum(c / (1 + r) ** k for k, c in enumerate(cf))
        grid = np.linspace(-0.99, 10, 2000)
        v = [f(r) for r in grid]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], v[:-1], v[1:]):
            if fa * fb <= 0:
                return optimize.brentq(f, a, b) * 100
        raise GraphError("no IRR found")

    # -- rendering (PyQtGraph: offline, native desktop, interactive pan/zoom) -- #
    def _view(self, curves):
        if self.ymin is not None:
            return (self.xmin, self.xmax, self.ymin, self.ymax)
        parts = [c.y[np.isfinite(c.y)] for c in curves if c.kind == "line"]
        ys = np.concatenate(parts) if parts else np.array([])
        if ys.size == 0:
            return (self.xmin, self.xmax, -10, 10)
        lo, hi = np.percentile(ys, [1, 99]); pad = (hi - lo) * 0.1 or 1
        return (self.xmin, self.xmax, float(lo - pad), float(hi + pad))

    def to_widget(self, curves, title="", equal_aspect=False):
        """Build an interactive pyqtgraph PlotWidget (mouse wheel = zoom, drag = pan)."""
        _app()
        pg = _pg()
        w = pg.PlotWidget(title=title or None)
        w.setBackground("w")
        w.showGrid(x=True, y=True, alpha=0.3)
        w.addLegend(offset=(10, 10))
        x0, x1, y0, y1 = self._view(curves)
        axis_pen = pg.mkPen("k", width=1)
        w.addItem(pg.InfiniteLine(pos=0, angle=90, pen=axis_pen))
        w.addItem(pg.InfiniteLine(pos=0, angle=0, pen=axis_pen))
        for i, c in enumerate(curves):
            color = _PALETTE[i % len(_PALETTE)]
            if c.kind == "points":
                w.plot(c.x, c.y, pen=None, symbol="o", symbolSize=8, symbolBrush=color, name=c.label)
            elif c.kind == "vline":
                w.addItem(pg.InfiniteLine(pos=float(c.x[0]), angle=90, pen=pg.mkPen("gray", style=_dash())))
            elif c.kind == "hline":
                w.addItem(pg.InfiniteLine(pos=float(c.y[0]), angle=0, pen=pg.mkPen("gray", style=_dash())))
            else:
                pen = pg.mkPen(color, width=2, style=_dash() if c.style.get("dash") else _solid())
                # split at NaN (gaps/asymptotes); separate items also keep SVG export working
                ok = np.isfinite(c.x) & np.isfinite(c.y)
                cuts = np.flatnonzero(np.diff(ok.astype(int)) != 0) + 1
                first = True
                for seg in np.split(np.arange(len(ok)), cuts):
                    if seg.size > 1 and ok[seg[0]]:
                        w.plot(c.x[seg], c.y[seg], pen=pen, name=c.label if first else None)
                        first = False
        w.setXRange(x0, x1, padding=0)
        w.setYRange(y0, y1, padding=0)
        if equal_aspect:
            w.setAspectLocked(True)
        return w

    @staticmethod
    def export_image(widget, path, width=900):
        """Save a widget to .png / .jpg (raster) or .svg (vector). Fully offline."""
        _app()
        import pyqtgraph.exporters as ex
        item = widget.plotItem
        ext = os.path.splitext(path)[1].lower()
        if ext == ".svg":      # Qt's own SVG generator (pyqtgraph's SVGExporter is broken on recent Qt)
            from PyQt6.QtCore import QSize
            from PyQt6.QtGui import QPainter
            from PyQt6.QtSvg import QSvgGenerator
            widget.resize(width, int(width * 0.72))
            gen = QSvgGenerator(); gen.setFileName(path); gen.setSize(QSize(widget.width(), widget.height()))
            gen.setViewBox(widget.rect())
            painter = QPainter(gen); widget.render(painter); painter.end()
        elif ext in (".png", ".jpg", ".jpeg", ".bmp"):
            e = ex.ImageExporter(item); e.parameters()["width"] = width; e.export(path)
        else:
            raise GraphError("path must end with .png, .jpg, .bmp or .svg")
        return path

    @staticmethod
    def show(widget, title="Graphing Calculator"):
        """Open a window (blocks until closed)."""
        app = _app()
        widget.setWindowTitle(title); widget.resize(900, 650); widget.show()
        return app.exec()

    def _finish(self, widget, path, show):
        if path:
            self.export_image(widget, path)
        if show:
            self.show(widget)
        return widget

    def plot(self, exprs, path=None, title="", mark=("zeros",), show=False):
        """Plot y=f(x) expressions. mark: any of 'zeros', 'extrema', 'yint'.
        Returns the PlotWidget; saves it if `path` is given; opens a window if show=True."""
        if isinstance(exprs, str):
            exprs = [exprs]
        curves = [self.curve_function(e) for e in exprs]
        for e in exprs:
            pts = []
            if "zeros" in mark: pts += [(z, 0.0) for z in self.zeros(e)]
            if "extrema" in mark: pts += [(x, y) for x, y, _ in self.extrema(e)]
            if "yint" in mark:
                try: pts.append((0.0, self.y_intercept(e)))
                except GraphError: pass
            if pts:
                a = np.array(pts)
                curves.append(Curve(f"marks of {e}", a[:, 0], a[:, 1], kind="points"))
        return self._finish(self.to_widget(curves, title), path, show)

    def plot_curves(self, curves, path=None, title="", equal_aspect=True, show=False):
        return self._finish(self.to_widget(curves, title, equal_aspect), path, show)

    def plot_histogram(self, data, bins=10, path=None, show=False):
        counts, edges = self.histogram(data, bins)
        pg = _pg(); _app()
        w = pg.PlotWidget(); w.setBackground("w")
        e = np.asarray(edges)
        w.addItem(pg.BarGraphItem(x=(e[:-1] + e[1:]) / 2, height=counts, width=np.diff(e) * 0.95, brush="steelblue"))
        return self._finish(w, path, show)

    def plot_boxplot(self, *datasets, path=None, show=False):
        pg = _pg(); _app()
        w = pg.PlotWidget(); w.setBackground("w")
        pen = pg.mkPen("k", width=2)
        for i, d in enumerate(datasets, start=1):
            f = self.five_number(d)
            w.addItem(pg.PlotCurveItem([i - .3, i + .3, i + .3, i - .3, i - .3], [f["q1"], f["q1"], f["q3"], f["q3"], f["q1"]], pen=pen))
            w.addItem(pg.PlotCurveItem([i - .3, i + .3], [f["median"]] * 2, pen=pg.mkPen("r", width=2)))
            w.addItem(pg.PlotCurveItem([i, i], [f["q3"], f["whisker_high"]], pen=pen))
            w.addItem(pg.PlotCurveItem([i, i], [f["q1"], f["whisker_low"]], pen=pen))
            if f["outliers"]:
                w.plot([i] * len(f["outliers"]), f["outliers"], pen=None, symbol="o", symbolBrush="k")
        return self._finish(w, path, show)

    def plot_distribution(self, dist, discrete=False, path=None, show=False):
        pg = _pg(); _app()
        w = pg.PlotWidget(); w.setBackground("w")
        if discrete:
            k = np.arange(int(dist.ppf(0.0001)), int(dist.ppf(0.9999)) + 1)
            w.addItem(pg.BarGraphItem(x=k, height=dist.pmf(k), width=0.8, brush="steelblue"))
        else:
            xs = np.linspace(dist.ppf(0.0005), dist.ppf(0.9995), 400)
            w.plot(xs, dist.pdf(xs), pen=pg.mkPen("b", width=2))
        return self._finish(w, path, show)

    def plot_regression(self, xs, ys, kind="linear", path=None, show=False):
        fit = sci.regression(xs, ys, kind)
        gx = np.linspace(min(xs), max(xs), 300)
        curves = [Curve("data", np.asarray(xs, float), np.asarray(ys, float), kind="points"),
                  Curve(f"{kind} fit, r={fit['r']:.4f}", gx, np.array([fit["predict"](v) for v in gx]))]
        saved = (self.xmin, self.xmax, self.ymin, self.ymax)
        self.xmin, self.xmax = float(min(xs)), float(max(xs)) if min(xs) != max(xs) else float(min(xs)) + 1
        self.ymin = self.ymax = None
        try:
            w = self.to_widget(curves)
        finally:
            self.xmin, self.xmax, self.ymin, self.ymax = saved
        return self._finish(w, path, show), fit
