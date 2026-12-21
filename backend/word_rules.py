"""Word-problem rules: sentences such as "Find the midpoint and distance between (3, 4) and (7, 9)"
or "Calculate 125 mod 9" that are not plain expressions.

`normalize_text` cleans typography (x², 2ˣ, log₂, −, ₹10,000 ...). `apply_rules` then tries each rule
in order; a rule returns None when its keywords/data are absent, a Response when it answers, or raises
DecideError when the question matches but data is missing (so the user is told what to add).
Everything not caught here falls through to the general pipeline in decider.py.
"""
from __future__ import annotations

import ast
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

import numpy as np
import sympy as sp

from backend import scientific_cal as sci
from backend.decider import DecideError, Response, _body, _pretty, split_text
from backend.graphing_cal import Curve, GraphingCalculator, X, Y
from backend.graphing_cal import parse as gparse

NUM = r"[-+]?\d+(?:\.\d+)?"

# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #
_SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-"))
_SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"))


def _strip_thousands(t):
    out, last = [], 0
    for m in re.finditer(r"\b\d{1,3}(?:,\d{3})+\b", t):
        before = t[:m.start()]
        depth = before.count("[") - before.count("]") + before.count("(") - before.count(")")
        out.append(t[last:m.start()])
        out.append(m.group(0) if depth > 0 else m.group(0).replace(",", ""))
        last = m.end()
    out.append(t[last:])
    return "".join(out)


def normalize_text(t: str) -> str:
    for a, b in (("−", "-"), ("–", "-"), ("×", "*"), ("÷", "/"), ("·", "*"), ("ˣ", "^x"),
                 ("₹", ""), ("$", ""), ("€", ""), ("£", ""), ("“", '"'), ("”", '"'), ("’", "'")):
        t = t.replace(a, b)
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^" + "".join(_SUP[c] for c in m.group()), t)
    t = re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+", lambda m: "_" + "".join(_SUB[c] for c in m.group()), t)
    t = re.sub(r"\blog_(\d+)\s*\(([^()]*)\)", r"log(\2,\1)", t)          # log_2(x) -> log(x,2)
    t = re.sub(r"\blog_(\d+)\s+([A-Za-z0-9.]+)", r"log(\2,\1)", t)
    return _strip_thousands(t)


def fx_to_y(t: str) -> str:
    """'f(x) = ...' -> 'y = ...' so function definitions plot like y-equations."""
    return re.sub(r"\b[a-hA-H]\(\s*x\s*\)\s*=", "y =", t)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _ok(d, answer, steps, calcs=("scientific",), curves=None, window=None, equal=False):
    return Response(True, answer, list(steps), curves or [], equal, window, "", sorted(set(calcs)))


def _pts(t):
    return [(sp.nsimplify(a), sp.nsimplify(b)) for a, b in re.findall(rf"\(\s*({NUM})\s*,\s*({NUM})\s*\)", t)]


def _num(s):
    v = sp.nsimplify(s)
    return v


def _snap(v):
    return int(round(v)) if abs(v - round(v)) < 1e-9 else v


def _spans(t):
    return [s for _, s in split_text(fx_to_y(t)).spans]


def _sym(v):
    return _pretty(sp.simplify(v))


def _decimal(v, d):
    return d._fmt(float(v))


def _line_str(a, b, c):
    """a x + b y = c  (pretty)."""
    parts = []
    for coef, var in ((a, "x"), (b, "y")):
        if coef == 0:
            continue
        sign = "-" if coef < 0 else "+"
        mag = abs(coef)
        term = var if mag == 1 else f"{_pretty(mag)}{var}"
        parts.append((sign, term))
    s = ""
    for i, (sign, term) in enumerate(parts):
        s += (("-" if sign == "-" else "") if i == 0 else f" {sign} ") + term
    return f"{s} = {_pretty(c)}"


def _poly_xy(span):
    """'lhs = rhs' -> (A, B, C0, expr) coefficients of Ax + By + C0 (linear) via SymPy."""
    l, r = span.split("=", 1)
    e = sp.expand(gparse(l) - gparse(r))
    return e


# --------------------------------------------------------------------------- #
# algebra / geometry
# --------------------------------------------------------------------------- #
def r_complete_square(t, d):
    if not re.search(r"complete the square", t, re.I):
        return None
    sp_ = _spans(t)
    if not sp_:
        raise DecideError("Give the quadratic, e.g. 'Complete the square for x^2 + 6x + 5'.")
    s = sp_[0].split("=")[0]
    e = sp.expand(gparse(s))
    poly = sp.Poly(e, X)
    if poly.degree() != 2:
        raise DecideError("Completing the square needs a quadratic in x.")
    a, b, c = poly.all_coeffs()
    h, k = sp.nsimplify(b / (2 * a)), sp.nsimplify(c - b ** 2 / (4 * a))
    lead = "" if a == 1 else "-" if a == -1 else f"{_pretty(a)}*"
    core = "x^2" if h == 0 else f"(x {'+' if h > 0 else '-'} {_pretty(abs(h))})^2"
    const = "" if k == 0 else f" {'+' if k > 0 else '-'} {_pretty(abs(k))}"
    res = f"{lead}{core}{const}"
    return _ok(d, f"{_pretty(e)} = {res}\nVertex: ({_pretty(-h)}, {_pretty(k)})",
               [f"a = {a}, b = {b}, c = {c}", f"h = b/(2a) = {h};  k = c - b²/(4a) = {k}", f"a(x + h)² + k = {res}"])


def r_line_points(t, d):
    lt, p = t.lower(), _pts(t)
    if len(p) < 2 or not re.search(r"\b(line|slope|gradient)\b", lt) or \
            re.search(r"parallel|perpendicular|circle|midpoint|distance|polar|rectangular", lt):
        return None
    (x1, y1), (x2, y2) = p[0], p[1]
    if x1 == x2:
        return _ok(d, f"Vertical line: x = {_pretty(x1)}\nSlope is undefined", [f"x1 = x2 = {x1}"])
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    eq = sp.simplify(m * X + b)
    return _ok(d, f"Slope m = {_pretty(m)}\nEquation: y = {_pretty(eq)}",
               [f"m = (y2 - y1)/(x2 - x1) = ({y2} - {y1})/({x2} - {x1}) = {_pretty(m)}",
                f"y - {y1} = {_pretty(m)}(x - {x1})  →  y = {_pretty(eq)}"])


def r_midpoint_distance(t, d):
    p = _pts(t)
    if len(p) < 2 or not re.search(r"midpoint|distance", t, re.I):
        return None
    (x1, y1), (x2, y2) = p[:2]
    mid = ((x1 + x2) / 2, (y1 + y2) / 2)
    dist = sp.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    out = []
    if re.search(r"midpoint", t, re.I): out.append(f"Midpoint = ({_pretty(mid[0])}, {_pretty(mid[1])})")
    if re.search(r"distance", t, re.I): out.append(f"Distance = {_pretty(dist)} ≈ {d._fmt(float(dist))}")
    return _ok(d, "\n".join(out), ["Midpoint = ((x1+x2)/2, (y1+y2)/2)", "Distance = √((x2-x1)² + (y2-y1)²)"])


def r_parallel_perp(t, d):
    m = re.search(r"\b(parallel|perpendicular)\s+to\s+(.+?)\s*(?:and\s+)?(?:passing\s+)?through", t, re.I)
    p = _pts(t)
    if not m or not p:
        return None
    kind = m.group(1).lower()
    seg = fx_to_y(m.group(2))
    sps = [s for _, s in split_text(seg).spans if "=" in s]
    if not sps:
        raise DecideError("Give the original line as an equation, e.g. 2x + 3y = 6.")
    e = _poly_xy(sps[0])
    a, b, c0 = e.coeff(X), e.coeff(Y), e.subs({X: 0, Y: 0})
    (px, py) = p[-1]
    if kind == "parallel":
        A, B = a, b
    else:
        A, B = b, -a
    C = A * px + B * py
    res = _line_str(A, B, C)
    ysol = sp.solve(sp.Eq(A * X + B * Y, C), Y)
    extra = f"\nSlope-intercept: y = {_pretty(sp.simplify(ysol[0]))}" if ysol else ""
    return _ok(d, f"Line {kind} to {sps[0]} through ({px}, {py}): {res}{extra}",
               [f"Original: {_line_str(a, b, -c0)}",
                "Parallel lines share (A, B); perpendicular lines use (B, -A)",
                f"Substitute the point: C = A·{px} + B·{py} = {C}"])


def r_perpendicular_plot(t, d):
    if not re.search(r"perpendicular", t, re.I) or not re.search(r"\b(plot|graph|draw)\b", t, re.I) or \
            re.search(r"through", t, re.I):
        return None
    funcs = [_body(s) for s in _spans(t) if "=" in s and _body(s)]
    note = ""
    if len(funcs) < 2:
        funcs = ["2x + 1", "-x/2 + 3"]
        note = "(no lines given - using the example y = 2x + 1 and y = -x/2 + 3)\n"
    f1, f2 = (gparse(funcs[0]), gparse(funcs[1]))
    m1, m2 = sp.diff(f1, X), sp.diff(f2, X)
    sol = sp.solve(sp.Eq(f1, f2), X)
    if not sol:
        raise DecideError("The lines are parallel: they never intersect.")
    x0 = sol[0]
    y0 = f1.subs(X, x0)
    perp = sp.simplify(m1 * m2) == -1
    g = GraphingCalculator(angle_mode=d.angle_mode)
    curves = [g.curve_function(funcs[0]), g.curve_function(funcs[1]),
              Curve("intersection", np.array([float(x0)]), np.array([float(y0)]), kind="points")]
    ans = (f"{note}Intersection: ({_pretty(x0)}, {_pretty(y0)})\n"
           f"Slopes {_pretty(m1)} and {_pretty(m2)}: product = {_pretty(sp.simplify(m1 * m2))} → "
           f"{'perpendicular ✓' if perp else 'NOT perpendicular'}")
    return _ok(d, ans, ["Solve f1(x) = f2(x) for the intersection", "Perpendicular lines have slope product -1"],
               ("graphing",), curves, (g.xmin, g.xmax, g.ymin, g.ymax))


def _circle_params(span):
    e = sp.expand(gparse(span.split("=")[0]) - gparse(span.split("=")[1]))
    A, B = e.coeff(X, 2), e.coeff(Y, 2)
    if A == 0 or A != B:
        raise DecideError("This is not a circle: x² and y² must have the same non-zero coefficient.")
    e = sp.expand(e / A)
    D, E, F = e.coeff(X, 1), e.coeff(Y, 1), e.subs({X: 0, Y: 0})
    h, k = -D / 2, -E / 2
    r2 = h ** 2 + k ** 2 - F
    if r2 <= 0:
        raise DecideError("No real circle: radius² is not positive.")
    return h, k, sp.sqrt(r2)


def r_circle_center(t, d):
    if not re.search(r"cent(?:er|re)|radius", t, re.I) or re.search(r"\bplot|graph|through", t, re.I):
        return None
    eqs = [s for s in _spans(t) if "=" in s and re.search(r"x\^2", s) and re.search(r"y\^2", s)]
    if not eqs:
        raise DecideError("Give the circle equation, e.g. x^2 + y^2 - 6x + 4y - 12 = 0.")
    h, k, r = _circle_params(eqs[0])
    return _ok(d, f"Centre = ({_pretty(h)}, {_pretty(k)})\nRadius = {_pretty(r)}",
               ["Divide by the x² coefficient, then complete the square in x and y",
                f"(x - {h})² + (y - {k})² = {_pretty(r ** 2)}"])


def r_circle_line_plot(t, d):
    if not (re.search(r"circle", t, re.I) and re.search(r"\bline\b", t, re.I) and re.search(r"plot|graph|draw|intersect", t, re.I)):
        return None
    sps = _spans(t)
    circ = next((s for s in sps if "=" in s and "x^2" in s and "y^2" in s), None)
    line = next((s for s in sps if "=" in s and s != circ and "y" in s), None)
    note = ""
    if circ is None or line is None:
        circ, line = "x^2 + y^2 = 25", "y = x + 1"
        note = "(no equations given - using the example circle x² + y² = 25 and line y = x + 1)\n"
    h, k, r = _circle_params(circ)
    lbody = _body(line) or str(sp.solve(sp.Eq(gparse(line.split("=")[0]), gparse(line.split("=")[1])), Y)[0])
    sols = sp.solve([sp.Eq(gparse(circ.split("=")[0]), gparse(circ.split("=")[1])), sp.Eq(Y, gparse(lbody))], [X, Y], dict=True)
    pts = [(complex(s[X]), complex(s[Y])) for s in sols]
    pts = [(a.real, b.real) for a, b in pts if abs(a.imag) < 1e-9 and abs(b.imag) < 1e-9]
    g = GraphingCalculator(angle_mode=d.angle_mode, xmin=float(h - r) - 3, xmax=float(h + r) + 3,
                           ymin=float(k - r) - 3, ymax=float(k + r) + 3)
    curves = [g.curve_implicit(circ), g.curve_function(lbody)]
    if pts:
        curves.append(Curve("intersections", np.array([p[0] for p in pts]), np.array([p[1] for p in pts]), kind="points"))
    txt = "; ".join(f"({d._fmt(x)}, {d._fmt(y)})" for x, y in pts) or "none (the line misses the circle)"
    return _ok(d, f"{note}Circle: centre ({_pretty(h)}, {_pretty(k)}), radius {_pretty(r)}\nIntersection points: {txt}",
               ["Substitute the line into the circle equation and solve the quadratic"], ("graphing",),
               curves, (g.xmin, g.xmax, g.ymin, g.ymax), True)


def r_circle_three_points(t, d):
    if not re.search(r"circle", t, re.I) or re.search(r"cent(?:er|re)|radius|\bplot|\bgraph|\bline\b", t, re.I):
        return None
    p = _pts(t)
    if len(p) < 3 and not re.search(r"pass|through|three", t, re.I):
        return None
    if len(p) < 3:
        raise DecideError("Please give the three points, e.g. 'circle through (1,2), (3,4) and (5,0)'.")
    Dd, Ee, Ff = sp.symbols("D E F")
    eqs = [sp.Eq(x ** 2 + y ** 2 + Dd * x + Ee * y + Ff, 0) for x, y in p[:3]]
    sol = sp.solve(eqs, [Dd, Ee, Ff], dict=True)
    if not sol:
        raise DecideError("The three points are collinear: no circle passes through them.")
    D_, E_, F_ = sol[0][Dd], sol[0][Ee], sol[0][Ff]
    h, k = -D_ / 2, -E_ / 2
    r = sp.sqrt(h ** 2 + k ** 2 - F_)
    return _ok(d, f"x² + y² + ({_pretty(D_)})x + ({_pretty(E_)})y + ({_pretty(F_)}) = 0\n"
                  f"(x - {_pretty(h)})² + (y - {_pretty(k)})² = {_pretty(r ** 2)}\nCentre ({_pretty(h)}, {_pretty(k)}), radius {_pretty(r)}",
               ["Substitute each point into x² + y² + Dx + Ey + F = 0", "Solve the 3×3 linear system for D, E, F"])


# --------------------------------------------------------------------------- #
# functions, logs, finance
# --------------------------------------------------------------------------- #
def _fdef(t):
    m = re.search(r"\b([fgh])\(\s*x\s*\)\s*=\s*([^\n]+?)[\s.]*$", t, re.I)
    return (m.group(1), m.group(2), m.start()) if m else None


def r_eval_function(t, d):
    fd = _fdef(t)
    if not fd or not re.search(r"\b(evaluate|calculate|compute|find|value)\b", t, re.I) or re.search(r"inverse|domain|plot|graph|differentiate|derivative|integral", t, re.I):
        return None
    name, body, pos = fd
    m = re.search(rf"\b{name}\(\s*({NUM})\s*\)", t[:pos], re.I)
    if not m:
        return None
    a = sp.nsimplify(m.group(1))
    v = sp.simplify(gparse(body).subs(X, a))
    return _ok(d, f"{name}({a}) = {_pretty(v)}", [f"{name}(x) = {body}", f"Substitute x = {a}"])


def r_inverse_function(t, d):
    fd = _fdef(t)
    if not fd or not re.search(r"inverse", t, re.I):
        return None
    name, body, _ = fd
    sol = sp.solve(sp.Eq(Y, gparse(body)), X)
    if not sol:
        raise DecideError("This function has no algebraic inverse.")
    res = [_pretty(sp.together(sp.simplify(s.subs(Y, X)))) for s in sol]
    note = "" if len(res) == 1 else "\n(not one-to-one: the inverse has several branches)"
    return _ok(d, f"{name}^-1(x) = " + "  or  ".join(res) + note,
               [f"Write y = {body}", "Swap roles: solve for x in terms of y", "Rename y as x"])


def r_log_base(t, d):
    m = re.search(rf"\blog(?:arithm)?\s*(?:to\s+the\s+)?base\s*({NUM})\s*(?:of\s*)?({NUM})", t, re.I)
    if not m:
        return None
    b, x = float(m.group(1)), float(m.group(2))
    v = _snap(sci.logb(b, x))
    return _ok(d, f"log_{m.group(1)}({m.group(2)}) = {d._fmt(v)}", [f"log_b(x) = ln(x)/ln(b) = ln {m.group(2)} / ln {m.group(1)}"])


def r_exp_growth_decay(t, d):
    if not re.search(r"exponential", t, re.I) or not re.search(r"growth|decay", t, re.I) or \
            not re.search(r"\b(plot|graph|draw|compare)", t, re.I) or _spans(t):
        return None
    g = GraphingCalculator(angle_mode=d.angle_mode, xmin=-4, xmax=4)
    fs = [("e^x", "growth: y = e^x"), ("e^(-x)", "decay: y = e^(-x)"), ("2^x", "growth: y = 2^x"), ("0.5^x", "decay: y = 0.5^x")]
    curves = [g.curve_function(f, label=lab) for f, lab in fs]
    return _ok(d, "Plotted 4 exponential curves (examples: e^x, e^(-x), 2^x, 0.5^x)\n"
                  "Growth (base > 1): rises, passes (0, 1), y → 0 as x → -∞\n"
                  "Decay (0 < base < 1): falls, passes (0, 1), y → 0 as x → +∞",
               ["No functions given - using example curves"], ("graphing",), curves, (g.xmin, g.xmax, g.ymin, g.ymax))


def r_interest(t, d):
    lt = t.lower()
    if not re.search(r"invest|interest|principal|deposit|loan|grows?", lt):
        return None
    rate = re.search(rf"({NUM})\s*%", t)
    yrs = re.search(rf"({NUM})\s*(years?|yrs?|months?)", lt)
    if not rate or not yrs:
        return None
    rest = t.replace(rate.group(0), " ").replace(yrs.group(0), " ")
    pm = re.search(NUM, rest)
    if not pm:
        raise DecideError("Give the starting amount, e.g. 'An investment of 10000 grows at 8% annually for 5 years'.")
    P, r, n = float(pm.group(0)), float(rate.group(1)), float(yrs.group(1))
    if yrs.group(2).startswith("month"):
        n /= 12
    per = {"monthly": 12, "quarterly": 4, "semi": 2, "half": 2, "daily": 365, "weekly": 52}
    k = next((v for w, v in per.items() if w in lt), 1)
    if "simple" in lt:
        A = P * (1 + r / 100 * n); how = f"simple interest: A = P(1 + rt)"
    elif "continuous" in lt:
        A = P * math.exp(r / 100 * n); how = "continuous: A = P·e^(rt)"
    else:
        A = GraphingCalculator.compound_interest(P, r, n, k); how = f"compound ({k}×/year): A = P(1 + r/{k})^({k}t)"
    return _ok(d, f"Value after {n:g} years = {A:,.2f}\nInterest earned = {A - P:,.2f}", [how, f"P = {P:,.2f}, r = {r}%, t = {n:g}"])


def _set(S):
    """Interval(2, oo) -> [2, oo)"""
    if isinstance(S, sp.Interval):
        return f"{'(' if S.left_open else '['}{_pretty(S.start)}, {_pretty(S.end)}{')' if S.right_open else ']'}"
    return str(S)


def r_domain_range(t, d):
    if not re.search(r"\bdomain\b", t, re.I) or not re.search(r"\brange\b", t, re.I):
        return None
    sps = [s for s in _spans(t)]
    body = next((_body(s) if "=" in s else s for s in sps), None)
    if not body:
        raise DecideError("Give a function, e.g. f(x) = sqrt(x - 2).")
    e = gparse(body)
    g = GraphingCalculator(angle_mode=d.angle_mode)
    dom = g.domain(body)
    try:
        from sympy.calculus.util import function_range
        rng = function_range(e, X, dom)
    except Exception:                                  # noqa: BLE001 - fall back to sampling
        ys = g._sample(e)[1]; ys = ys[np.isfinite(ys)]
        rng = f"approximately [{ys.min():.4g}, {ys.max():.4g}] on the window"
    curves = [g.curve_function(body)]
    return _ok(d, f"Domain: {_set(dom)}\nRange: {_set(rng) if not isinstance(rng, str) else rng}", ["Domain from where the expression is real/continuous",
               "Range from the image of the domain (SymPy), confirmed on the graph"], ("graphing",), curves,
               (g.xmin, g.xmax, g.ymin, g.ymax))


# --------------------------------------------------------------------------- #
# matrices
# --------------------------------------------------------------------------- #
_MAT_RE = re.compile(r"\[\s*\[[^\]]*\](?:\s*,\s*\[[^\]]*\])*\s*\]")


def r_matrix(t, d):
    lt = t.lower()
    mats = [ast.literal_eval(m.group(0)) for m in _MAT_RE.finditer(t)]
    eqs = [] if mats else [s for s in _spans(t) if "=" in s]
    if not mats and re.search(r"inverse matrix|matrix method|using matri", lt) and len(eqs) >= 2:
        exprs = [gparse(s.split("=")[0]) - gparse(s.split("=")[1]) for s in eqs]
        names = sorted({v for e in exprs for v in e.free_symbols}, key=str)
        A, b = sp.linear_eq_to_matrix(exprs, names)
        if A.shape[0] != A.shape[1] or A.det() == 0:
            raise DecideError("The coefficient matrix is not invertible.")
        sol = A.inv() * b
        return _ok(d, "Solution: " + ", ".join(f"{n} = {_pretty(v)}" for n, v in zip(names, sol)),
                   [f"A = {A.tolist()}, b = {b.tolist()}", f"det(A) = {A.det()}", f"A⁻¹ = {A.inv().tolist()}", "x = A⁻¹ b"])
    if not mats:
        if re.search(r"matri(?:x|ces)|determinant", lt):
            raise DecideError("Please give the matrix, e.g. 'determinant of [[1, 2], [3, 4]]' "
                              "(for a system: list the equations, e.g. x + y + z = 6, 2x - y + z = 3, x + 2y - z = 2).")
        return None
    M = sp.Matrix(mats[0])
    if len(mats) >= 2 and re.search(r"multipl|product|times|\*", lt):
        res = M * sp.Matrix(mats[1]); label = "Product"
    elif len(mats) >= 2 and re.search(r"\badd|\bsum|plus", lt):
        res = M + sp.Matrix(mats[1]); label = "Sum"
    elif re.search(r"inverse", lt):
        if M.shape[0] != M.shape[1] or M.det() == 0:
            raise DecideError("The matrix is not invertible (not square, or determinant is 0).")
        res = M.inv(); label = "Inverse"
    elif re.search(r"transpose", lt):
        res, label = M.T, "Transpose"
    elif re.search(r"\brank\b", lt):
        res, label = M.rank(), "Rank"
    elif re.search(r"determinant|\bdet\b", lt):
        if M.shape[0] != M.shape[1]:
            raise DecideError("Determinant needs a square matrix.")
        res, label = M.det(), "Determinant"
    else:
        raise DecideError("Say what to do with the matrix: determinant, inverse, transpose, rank, multiply ...")
    shown = res.tolist() if hasattr(res, "tolist") else res
    return _ok(d, f"{label} = {shown}", [f"Matrix = {M.tolist()}", "Computed exactly with SymPy"])


# --------------------------------------------------------------------------- #
# number theory, fractions
# --------------------------------------------------------------------------- #
def r_gcd_lcm(t, d):
    if not re.search(r"\b(lcm|gcf|gcd|hcf|lowest common multiple|least common multiple|highest common factor|greatest common (?:factor|divisor))\b", t, re.I):
        return None
    ns = [int(x) for x in re.findall(r"\b\d+\b", t)]
    if len(ns) < 2:
        raise DecideError("Give at least two whole numbers, e.g. 'LCM and GCF of 48 and 72'.")
    g = math.gcd(*ns); l = math.lcm(*ns)
    steps = [f"{n} = " + " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in sp.factorint(n).items()) for n in ns]
    return _ok(d, f"GCF = {g}\nLCM = {l}", steps + ["GCF = product of common primes (lowest powers); LCM = highest powers"])


def r_prime_factors(t, d):
    if not re.search(r"prime factor", t, re.I):
        return None
    m = re.search(r"\b\d+\b", t)
    if not m or int(m.group(0)) < 2:
        raise DecideError("Give a whole number greater than 1.")
    n = int(m.group(0))
    f = sp.factorint(n)
    s = " × ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in f.items())
    return _ok(d, f"{n} = {s}", ["Divide repeatedly by the smallest prime factor"])


def r_mod(t, d):
    m = re.search(r"(-?\d+)\s*(?:mod(?:ulo)?)\s*(\d+)", t, re.I) or \
        re.search(r"remainder\s+(?:when|of)\s+(-?\d+)\s+(?:is\s+)?divided\s+by\s+(\d+)", t, re.I)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    if b == 0:
        raise DecideError("Cannot take a number modulo 0.")
    return _ok(d, f"{a} mod {b} = {a % b}", [f"{a} = {a // b}×{b} + {a % b}"])


def _is_fraction_expr(s):
    return bool(re.fullmatch(r"[\d\s+\-*/().]+", s)) and bool(re.search(r"\d\s*/\s*\d", s))


def _frac_report(d, expr, v):
    v = sp.nsimplify(v)
    mixed = ""
    if isinstance(v, sp.Rational) and v.q != 1 and abs(v) > 1:
        w, n, dd = sci.to_mixed(Fraction(int(v.p), int(v.q)))
        mixed = f" = {w} {n}/{dd}"
    return f"{expr} = {_pretty(v)}{mixed}  (≈ {d._fmt(float(v))})"


def r_fractions(t, d):
    m = re.search(r"\b(divide|multiply)\s+(\d+(?:/\d+)?)\s+(?:by|and|with)\s+(\d+(?:/\d+)?)", t, re.I)
    if m:
        a, b = sp.Rational(m.group(2)), sp.Rational(m.group(3))
        if m.group(1).lower() == "divide":
            if b == 0:
                raise DecideError("Division by zero.")
            v, op = a / b, "÷"
        else:
            v, op = a * b, "×"
        return _ok(d, _frac_report(d, f"{m.group(2)} {op} {m.group(3)}", v),
                   [f"{op} by a fraction: " + ("multiply by its reciprocal" if op == "÷" else "multiply numerators and denominators")])
    if re.search(r"simplify|fraction", t, re.I):
        for s in _spans(t):
            if _is_fraction_expr(s):
                v = sp.sympify(s, rational=True)
                return _ok(d, _frac_report(d, s.strip(), v), ["Reduce each fraction, use a common denominator, add"])
    return None


# --------------------------------------------------------------------------- #
# complex numbers, polar
# --------------------------------------------------------------------------- #
def r_polar_rect(t, d):
    m = re.search(rf"\(\s*({NUM})\s*,\s*({NUM})\s*(°|deg\w*|rad\w*)?\s*\)", t, re.I)
    if not m or not re.search(r"polar|rectangular|cartesian", t, re.I):
        return None
    a, b, unit = float(m.group(1)), float(m.group(2)), (m.group(3) or "").lower()
    mode = "deg" if unit.startswith(("°", "deg")) else "rad" if unit.startswith("rad") else d.angle_mode
    to_polar = re.search(r"to\s+polar|into\s+polar|in(?:to)?\s+polar", t, re.I) and \
        not re.search(r"polar\s+coordinates?\s*\(", t, re.I)
    if to_polar or re.search(r"rectangular\s+coordinates?\s*\(|cartesian\s+coordinates?\s*\(", t, re.I):
        r, th = sci.rect_to_polar(a, b, d.angle_mode)
        return _ok(d, f"Polar form: r = {d._fmt(r)}, θ = {d._fmt(th)} {d.angle_mode}", ["r = √(x² + y²), θ = atan2(y, x)"])
    x, y = sci.polar_to_rect(a, b, mode)
    return _ok(d, f"Rectangular: x = {d._fmt(x)}, y = {d._fmt(y)}", [f"x = r cos θ, y = r sin θ with θ in {mode}"])


def r_complex(t, d):
    if not re.search(r"\d\s*i\b", t):
        return None
    cleaned = re.sub(r"(?<![\d.])\b(?!i\b)[A-Za-z]+\b", " § ", t)           # drop words, keep numbers and a lone i
    runs = [m.group(0).strip(" .") for m in re.finditer(r"[\d\s+\-*/().i^]{3,}", cleaned) if "i" in m.group(0)]
    if not runs:
        return None
    expr = max(runs, key=len)
    expr = re.sub(r"(\d)\s*i\b", r"\1*i", expr)
    expr = re.sub(r"\)\s*(?=[(\di])", ")*", expr)             # (a+bi)(c+di) -> (a+bi)*(c+di)
    z = d.sci.evaluate(expr)
    z = complex(z)
    if re.search(r"polar", t, re.I):
        r, th = sci.complex_polar(z)
        th = th * 180 / math.pi if d.angle_mode == "deg" else th * 200 / math.pi if d.angle_mode == "grad" else th
        u = {"deg": "°", "rad": " rad", "grad": " grad"}[d.angle_mode]
        return _ok(d, f"{d._fmt(z)} = {d._fmt(r)}∠{d._fmt(th)}{u}\n= {d._fmt(r)}(cos {d._fmt(th)} + i sin {d._fmt(th)})",
                   ["r = |z| = √(a² + b²)", "θ = atan2(b, a)"])
    return _ok(d, f"{expr.replace('*i', 'i')} = {d._fmt(z)}", ["Treat i as √-1 (i² = -1) and expand"])


# --------------------------------------------------------------------------- #
# counting, sequences, calculus-ish
# --------------------------------------------------------------------------- #
def r_counting(t, d):
    lt = t.lower()
    arr = re.search(r"\b(arrange\w*|permut\w*|seat\w*|line up)\b", lt)
    sel = re.search(r"\b(select\w*|choos\w*|pick\w*|combination\w*|committee)\b", lt)
    if not (arr or sel):
        return None
    word = re.search(r"\bword\s+['\"]?([A-Za-z]{2,})['\"]?", t)
    if arr and word:
        w = word.group(1).upper()
        from collections import Counter
        c = Counter(w)
        den = math.prod(math.factorial(v) for v in c.values())
        v = math.factorial(len(w)) // den
        return _ok(d, f"Arrangements of {w} = {v}", [f"{len(w)}! / (" + " × ".join(f"{x}!" for x in c.values()) + f") = {v}"])
    ints = [int(x) for x in re.findall(r"\b\d+\b", t)]
    if not ints:
        raise DecideError("Give the numbers, e.g. 'arrange 5 students' or 'select 3 from 10'.")
    if sel and not arr or (sel and arr and re.search(r"\bselect|choos|pick|committee|combination", lt)):
        if len(ints) < 2:
            raise DecideError("Give both numbers, e.g. 'select 3 students from 10'.")
        r, n = ints[0], ints[1]
        if r > n: r, n = n, r
        v = sci.nCr(n, r)
        return _ok(d, f"{n}C{r} = {v}", [f"nCr = n! / (r!(n-r)!) = {n}! / ({r}!·{n - r}!) = {v}"])
    if re.search(r"circular|round table", lt):
        n = ints[0]; v = math.factorial(n - 1)
        return _ok(d, f"Circular arrangements of {n} = {v}", [f"(n-1)! = {n - 1}! = {v}"])
    if len(ints) >= 2 and re.search(r"\b(of|out of|from|at a time)\b", lt):
        r, n = ints[0], ints[1]
        if r > n: r, n = n, r
        v = sci.nPr(n, r)
        return _ok(d, f"{n}P{r} = {v}", [f"nPr = n! / (n-r)! = {n}! / {n - r}! = {v}"])
    n = ints[0]
    v = sci.fact(n)
    return _ok(d, f"{n}! = {v}", [f"Arranging {n} distinct items in a row: n! = {v}"])


def r_expand(t, d):
    if not re.search(r"\bexpand\b", t, re.I):
        return None
    sps = _spans(t)
    if not sps:
        raise DecideError("Give an expression to expand, e.g. (x + 2)^4.")
    e = gparse(sps[0])
    steps = []
    m = re.fullmatch(r"\((.+)\)\s*\^\s*(\d+)", sps[0].strip())
    if m and re.search(r"binomial", t, re.I):
        n = int(m.group(2))
        steps.append(f"(a + b)^{n} = Σ C({n},k) a^({n}-k) b^k, with C({n},k) = " + ", ".join(str(math.comb(n, k)) for k in range(n + 1)))
    return _ok(d, f"{sps[0]} = {_pretty(sp.expand(e))}", steps or ["Expanded with SymPy"], ("graphing",))


def r_progression(t, d):
    lt = t.lower()
    if not re.search(r"progression|sequence|series|\bap\b|\bgp\b", lt):
        return None
    a = re.search(rf"first term\s*(?:is|=|of)?\s*({NUM})", lt)
    dd = re.search(rf"common difference\s*(?:is|=|of)?\s*({NUM})", lt)
    rr = re.search(rf"common ratio\s*(?:is|=|of)?\s*({NUM})", lt)
    n = re.search(r"first\s+(\d+)\s+terms?", lt) or re.search(r"(\d+)\s+terms?", lt)
    nth = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+term", lt)
    if not a or not (dd or rr) or not (n or nth):
        return None
    a0 = sp.nsimplify(a.group(1))
    if dd:
        c = sp.nsimplify(dd.group(1))
        term = lambda k: a0 + (k - 1) * c
        S = lambda k: sp.Rational(k, 2) * (2 * a0 + (k - 1) * c)
        fs, ft = "S_n = n/2 · (2a + (n-1)d)", "a_n = a + (n-1)d"
    else:
        c = sp.nsimplify(rr.group(1))
        term = lambda k: a0 * c ** (k - 1)
        S = lambda k: a0 * k if c == 1 else a0 * (c ** k - 1) / (c - 1)
        fs, ft = "S_n = a(r^n - 1)/(r - 1)", "a_n = a·r^(n-1)"
    out, st = [], []
    if n and re.search(r"\bsum\b", lt):
        k = int(n.group(1)); out.append(f"S_{k} = {_pretty(S(k))}"); st.append(fs)
    if nth or re.search(r"nth term|\d+(?:st|nd|rd|th) term", lt):
        k = int(nth.group(1)) if nth else int(n.group(1)); out.append(f"a_{k} = {_pretty(term(k))}"); st.append(ft)
    if not out:
        k = int(n.group(1)); out.append(f"S_{k} = {_pretty(S(k))}"); st.append(fs)
    return _ok(d, "\n".join(out), st)


# --------------------------------------------------------------------------- #
# utilities
# --------------------------------------------------------------------------- #
_ORD = {"square": 2, "cube": 3, "fourth": 4, "fifth": 5}


def r_roots(t, d):
    ms = list(re.finditer(rf"(square|cube|fourth|fifth|\d+(?:st|nd|rd|th)?)\s+root\s+of\s+({NUM})", t, re.I))
    if not ms:
        return None
    out = []
    for m in ms:
        n = _ORD.get(m.group(1).lower()) or int(re.sub(r"\D", "", m.group(1)))
        x = float(m.group(2))
        v = sci.sqrt(x) if n == 2 else sci.cbrt(x) if n == 3 else sci.nroot(n, x)
        out.append(f"{m.group(1)} root of {m.group(2)} = {d._fmt(_snap(v) if not isinstance(v, complex) else v)}")
    return _ok(d, "\n".join(out), ["x^(1/n) (real root; cube roots of negatives are allowed)"])


def r_percent(t, d):
    m = re.search(rf"({NUM})\s*(?:%|percent)\s*of\s*({NUM})", t, re.I)
    if not m:
        return None
    p, x = float(m.group(1)), float(m.group(2))
    return _ok(d, f"{m.group(1)}% of {m.group(2)} = {d._fmt(_snap(p * x / 100))}", [f"{p:g}/100 × {x:g}"])


def r_round(t, d):
    m = re.search(rf"\bround\w*\s+({NUM})\s+to\s+(\d+)\s+(significant\s+(?:figures?|digits?)|sig\.?\s*fig\w*|s\.?f\.?|decimal\s+places?|d\.?p\.?)", t, re.I)
    if not m:
        return None
    x, n, kind = Decimal(m.group(1)), int(m.group(2)), m.group(3).lower()
    if n < 1 and kind.startswith(("sig", "s")):
        raise DecideError("Significant figures must be at least 1.")
    if kind.startswith(("sig", "s")):
        if x == 0:
            return _ok(d, "0", ["zero"])
        q = Decimal(1).scaleb(x.adjusted() - n + 1)
        label = "significant figures"
    else:
        q = Decimal(1).scaleb(-n)
        label = "decimal places"
    r = x.quantize(q, rounding=ROUND_HALF_UP)
    return _ok(d, f"{m.group(1)} ≈ {format(r, 'f')}  ({n} {label})", ["Round half up at the requested digit"])


_BASES = {"decimal": "dec", "dec": "dec", "binary": "bin", "bin": "bin", "octal": "oct", "oct": "oct",
          "hexadecimal": "hex", "hex": "hex"}


def r_base(t, d):
    m = re.search(r"\b(?:convert|change|express|write)\s+([0-9A-Za-z]+)\s+from\s+(\w+)\s+(?:in)?to\s+(.+)", t, re.I)
    if not m or m.group(2).lower() not in _BASES:
        return None
    src = _BASES[m.group(2).lower()]
    tgts = [_BASES[w] for w in re.findall(r"[A-Za-z]+", m.group(3).lower()) if w in _BASES]
    if not tgts:
        raise DecideError("Say the target base: binary, octal, decimal or hexadecimal.")
    n = sci.from_base(m.group(1), src)
    pre = {"bin": "0b", "oct": "0o", "hex": "0x", "dec": ""}
    out = [f"{m.group(1)} ({src}) = {pre[b]}{sci.to_base(n, b)} ({b})" for b in tgts]
    return _ok(d, "\n".join(out), ["Repeated division by the target base"])


_UNIT_ALIAS = {"celsius": "c", "centigrade": "c", "fahrenheit": "f", "kelvin": "k", "kilometer": "km", "kilometre": "km",
               "meter": "m", "metre": "m", "centimeter": "cm", "centimetre": "cm", "millimeter": "mm", "millimetre": "mm",
               "inch": "in", "inches": "in", "foot": "ft", "feet": "ft", "yard": "yd", "mile": "mi", "kilogram": "kg",
               "gram": "g", "pound": "lb", "ounce": "oz", "liter": "l", "litre": "l", "milliliter": "ml", "gallon": "gal",
               "second": "s", "minute": "min", "hour": "h", "day": "day", "atmosphere": "atm", "pascal": "pa"}


def _unit(w):
    w = w.lower()
    return _UNIT_ALIAS.get(w) or _UNIT_ALIAS.get(w.rstrip("s")) or w


def r_units(t, d):
    m = re.search(rf"\bconvert\s+({NUM})\s*°?\s*([A-Za-z]+)\s+(?:in)?to\s+([A-Za-z]+)", t, re.I)
    if not m or re.search(r"\bfrom\b", t, re.I):
        return None
    v = float(m.group(1))
    try:
        r = sci.convert_unit(v, _unit(m.group(2)), _unit(m.group(3)))
    except sci.CalcError as exc:
        raise DecideError(str(exc)) from None
    deg = "°" if _unit(m.group(2)) in ("c", "f") else " "
    degt = "°" if _unit(m.group(3)) in ("c", "f") else " "
    return _ok(d, f"{m.group(1)}{deg}{m.group(2).upper() if len(m.group(2)) == 1 else m.group(2)} = {d._fmt(r)}{degt}{m.group(3)}",
               ["Unit conversion via SI base units (temperature via Celsius)"])


def r_stats_numbers(t, d):
    lt = t.lower()
    want_mean = re.search(r"\b(mean|average)\b", lt)
    want_med = re.search(r"\bmedian\b", lt)
    want_sd = re.search(r"standard deviation|\bstd(?:ev)?\b|variance", lt)
    if "[" in t or not (want_mean or want_med or want_sd):
        return None
    nums = [float(x) for x in re.findall(NUM, t)]
    if len(nums) < 2:
        return None
    s = sci.stats_1var(nums)
    out = []
    if want_mean: out.append(f"Mean = {d._fmt(s['mean'])}")
    if want_med: out.append(f"Median = {d._fmt(s['median'])}")
    if want_sd:
        out.append(f"Population σ = {d._fmt(s['pstdev'])}   (variance {d._fmt(s['pstdev'] ** 2)})")
        out.append(f"Sample s = {d._fmt(s['stdev'])}   (variance {d._fmt(s['stdev'] ** 2)})")
    return _ok(d, "\n".join(out), [f"Data: {nums}", f"n = {s['n']}, Σx = {s['sum']:g}"])


RULES = [r_complete_square, r_circle_three_points, r_circle_center, r_circle_line_plot, r_perpendicular_plot,
         r_exp_growth_decay,
         r_parallel_perp, r_midpoint_distance, r_line_points, r_polar_rect, r_inverse_function, r_eval_function,
         r_log_base, r_interest, r_domain_range, r_matrix, r_gcd_lcm, r_prime_factors, r_mod, r_fractions,
         r_complex, r_counting, r_expand, r_progression, r_roots, r_percent, r_round, r_base, r_units,
         r_stats_numbers]


def apply_rules(t: str, d, original: str):
    """Return a Response from the first matching rule, or None."""
    for rule in RULES:
        res = rule(t, d)
        if res is not None:
            res.steps = [f"Input: {original.strip()}", f"Rule: {rule.__name__[2:].replace('_', ' ')}"] + res.steps
            return res
    return None
