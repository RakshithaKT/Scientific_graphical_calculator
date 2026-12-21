"""Decider: turns one line of user text into the right calculator calls.

Pipeline (offline: plain `re` + `ast`, no NLTK data downloads needed):
    1. extract   - pull ranges ("from -3 to 3"), points ("at x = 2"), data lists ([1,2,3]) and
                   intent keywords out of the text; what is left splits into WORDS and MATH SPANS.
    2. validate  - every math span is checked with `ast` against a whitelist (no attribute access,
                   imports, unknown names ...). Bad input never reaches a calculator.
    3. decide    - keywords + the kind of each expression (constant / f(x) / equation / inequality)
                   pick the calculator(s) and the steps.
    4. execute   - steps run in dependency order using a temporary `Scratch` store:
                       scientific (feeds `Ans`) -> analysis steps in sentence order -> plot last.
    5. respond   - a `Response` with the answer, the worked solution lines and curves to draw.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from backend import scientific_cal as sci
from backend.graphing_cal import Curve, GraphError, GraphingCalculator, _env
from backend.graphing_cal import parse as graph_parse

__all__ = ["Decider", "Response", "DecideError", "validate_expression", "split_text"]


class DecideError(ValueError):
    """Input could not be understood / validated."""


# --------------------------------------------------------------------------- #
# Vocabulary
# --------------------------------------------------------------------------- #
_SCI_NAMES = set(sci.ScientificCalculator()._namespace())
ALLOWED_NAMES = _SCI_NAMES | set(_env()) | {"x", "y", "z", "t", "theta", "True", "False"}
# names that count as "math" while scanning free text (drop ambiguous English-like letters)
MATH_WORDS = ({n for n in ALLOWED_NAMES if len(n) > 1 or n in ("x", "y", "z", "t", "e")} - {"i", "j", "I", "E"}) | {"π", "Ans"}
CONSTANT_NAMES = {"pi", "π", "e", "Ans"}
FREE_VARS = {"x", "y", "z", "t", "theta"}

INTENTS = {   # intent -> regex; first match position gives the sentence order
    "plot": r"\b(?:plot|graphs?|draw|sketch|visuali[sz]e|chart|compare)\b",
    "zeros": r"\b(?:zeros?|x[- ]?intercepts?)\b|(?<!square )(?<!cube )(?<!nth )\broots?\b|\bx[- ]axis\b",
    "extrema": r"\b(?:maxima|maximum|minima|minimum|extrema|extremum|turning points?|vertex)\b",
    "intersect": r"\b(?:intersect\w*|meets?)\b",
    "tangent": r"\btangent\b",
    "derivative": r"\b(?:derivative|differentiate|slope|gradient)\b|\bd/dx\b",
    "integral": r"\b(?:integral|integrate|area under|antiderivative)\b",
    "asymptote": r"\basymptotes?\b",
    "domain": r"\bdomain\b",
    "table": r"\b(?:table|tabulate)\b",
    "taylor": r"\b(?:taylor|maclaurin|series)\b",
    "solve": r"\b(?:solve|solution|simultaneous|system of)\b",
    "simplify": r"\b(?:simplify|expand|factor(?:ise|ize)?)\b",
    "mean": r"\b(?:mean|average)\b",
    "median": r"\bmedian\b",
    "std": r"\b(?:standard deviation|std(?:ev)?|variance)\b",
    "regression": r"\b(?:regression|best fit|line of fit|fit)\b",
    "histogram": r"\bhistogram\b",
    "boxplot": r"\bbox ?plot\b",
}
_NUM = r"[-+]?\d+(?:\.\d+)?"
_RANGE_RE = re.compile(rf"\b(?:from|between|over|on|for)\s+(?:x\s*=\s*)?({_NUM})\s*(?:to|and|,)\s*(?:x\s*=\s*)?({_NUM})", re.I)
_AT_RE = re.compile(rf"\b(?:at|about|around)\s+(?:x\s*=\s*)?({_NUM})", re.I)
_STEP_RE = re.compile(rf"\bstep\s+({_NUM})", re.I)
_ORDER_RE = re.compile(r"\b(?:order|degree|n\s*=)\s*(\d+)", re.I)
_LIST_RE = re.compile(r"\[([^\[\]]*)\]")
_WORDNUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_DP_RE = re.compile(r"\b(?:to|correct to|up to)\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:decimal\s+places?|d\.?p\.?)", re.I)
_ANGLE_RE = re.compile(r"\b(degrees?|radians?|gradians?|grads?)\b", re.I)
_TOKEN_RE = re.compile(r"\s+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[^\W\d]\w*|.", re.U)
_MATH_PUNCT = set("+-*/^=<>()|!%.,√×÷−²³")
_OP_CHARS = set("+-*/^=<>()|!%√×÷−²³")


# --------------------------------------------------------------------------- #
# Step 1: split text into words and math spans
# --------------------------------------------------------------------------- #
@dataclass
class Extracted:
    words: list = field(default_factory=list)
    spans: list = field(default_factory=list)       # (position, expression)
    intents: list = field(default_factory=list)     # (position, intent) sorted
    window: tuple | None = None
    at: float | None = None
    step: float | None = None
    order: int | None = None
    decimals: int | None = None
    lists: list = field(default_factory=list)
    angle: str | None = None


def _clean_span(tokens):
    s = "".join(tokens).strip()
    s = s.rstrip("+-*/^=<>.,×÷−").lstrip("*/^=<>.,×÷").strip()
    while len(s) > 2 and s[0] == "(" and s[-1] == ")" and _wraps_whole(s):   # "(e^x = 4)" -> "e^x = 4"
        s = s[1:-1].strip()
    return s


def _wraps_whole(s):
    depth = 0
    for i, c in enumerate(s):
        depth += c == "("
        depth -= c == ")"
        if depth == 0 and i < len(s) - 1:
            return False
    return True


FUNC_NAMES = sorted((n for n in ALLOWED_NAMES if len(n) > 1 and n not in
                     {"theta", "pi", "True", "False", "Ans"}), key=len, reverse=True)
_BARE_CALL_RE = re.compile(
    r"\b(" + "|".join(FUNC_NAMES) + r")\s+(\d+(?:\.\d+)?\s*[xyt]?\b|[A-Za-z_]\w*\b)(?!\s*\()")


def normalize_calls(s: str) -> str:
    """'sin x' -> 'sin(x)', 'sqrt 9' -> 'sqrt(9)' (calculator-style bare arguments)."""
    return _BARE_CALL_RE.sub(lambda m: f"{m.group(1)}({m.group(2).strip()})", s)


def _meaningful(s):
    return bool(s) and (any(c.isdigit() for c in s) or any(c in _OP_CHARS for c in s) or s in CONSTANT_NAMES)


def split_text(text: str) -> Extracted:
    """Separate English words from mathematical expressions."""
    if not isinstance(text, str) or not text.strip():
        raise DecideError("Please type a question or an expression.")
    work = text
    ex = Extracted()
    # 'intersects the x-axis' means zeros, not an intersection of two curves
    work = re.sub(r"\b(?:intersect\w*|cross\w*|meets?|touch\w*)\s+(?:the\s+)?x[- ]?axis", " zeros ", work, flags=re.I)

    def grab(rx, handler):
        nonlocal work
        m = rx.search(work)
        if m:
            handler(m)
            work = work[:m.start()] + " § " + work[m.end():]

    grab(_RANGE_RE, lambda m: setattr(ex, "window", (float(m.group(1)), float(m.group(2)))))
    grab(_AT_RE, lambda m: setattr(ex, "at", int(float(m.group(1))) if float(m.group(1)).is_integer() else float(m.group(1))))
    grab(_STEP_RE, lambda m: setattr(ex, "step", float(m.group(1))))
    grab(_ORDER_RE, lambda m: setattr(ex, "order", int(m.group(1))))
    grab(_DP_RE, lambda m: setattr(ex, "decimals", _WORDNUM.get(m.group(1).lower()) if not m.group(1).isdigit() else int(m.group(1))))
    while True:                                           # data lists
        m = _LIST_RE.search(work)
        if not m:
            break
        try:
            ex.lists.append([float(v) for v in m.group(1).replace(";", ",").split(",") if v.strip()])
        except ValueError:
            raise DecideError(f"List {m.group(0)!r} must contain only numbers.") from None
        work = work[:m.start()] + " § " + work[m.end():]
    m = _ANGLE_RE.search(work)
    if m:
        ex.angle = {"d": "deg", "r": "rad", "g": "grad"}[m.group(1)[0].lower()]
    lowered = work.lower()
    for name, rx in INTENTS.items():
        m = re.search(rx, lowered)
        if m:
            ex.intents.append((m.start(), name))
    for rx in INTENTS.values():                           # keywords are not math
        work = re.sub(rx, " § ", work, flags=re.I)
    work = _ANGLE_RE.sub(" § ", work)
    ex.intents.sort()

    cur, depth, spans, words = [], 0, [], []
    start = 0

    def flush():
        nonlocal cur
        s = normalize_calls(_clean_span(cur))
        if _meaningful(s):
            spans.append((start, s))
        cur = []

    for m in _TOKEN_RE.finditer(work):
        tok, pos = m.group(0), m.start()
        if tok.isspace():
            if cur:
                cur.append(" ")
        elif tok[0].isdigit() or tok in MATH_WORDS:
            if not cur: start = pos
            cur.append(tok)
        elif re.fullmatch(r"[^\W\d]\w*", tok):            # an English word
            flush(); words.append(tok); depth = 0
        elif tok in _MATH_PUNCT and (tok != "," or depth > 0):
            if not cur: start = pos
            depth += tok == "("
            depth -= (tok == ")" and depth > 0)
            cur.append(tok)
        else:                                             # ? : ; § etc. end a span
            flush(); depth = 0
    flush()
    ex.spans, ex.words = spans, words
    return ex


# --------------------------------------------------------------------------- #
# Step 2: validation with ast
# --------------------------------------------------------------------------- #
_OK_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load,
             ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd,
             ast.Tuple, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_REL_RE = re.compile(r"<=|>=|==|=|<|>")


def _split_top_level(expr):
    """Split on relation operators outside brackets -> (parts, operators)."""
    parts, ops, depth, cur, i = [], [], 0, "", 0
    while i < len(expr):
        c = expr[i]
        depth += c in "(["
        depth -= c in ")]"
        m = _REL_RE.match(expr, i) if depth == 0 else None
        if m:
            parts.append(cur); ops.append(m.group(0)); cur = ""; i = m.end()
            continue
        cur += c; i += 1
    parts.append(cur)
    return parts, ops


def _check_side(side, original):
    side = re.sub(r"\|([^|]+)\|", r"abs(\1)", side.strip())
    if not side:
        raise DecideError(f"Incomplete expression: {original!r}")
    try:
        tree = ast.parse(sci.ScientificCalculator._preprocess(side), mode="eval")
    except (SyntaxError, sci.CalcError):
        raise DecideError(f"Syntax error in {original!r} (check brackets and operators).") from None
    for node in ast.walk(tree):
        if not isinstance(node, _OK_NODES):
            raise DecideError(f"Unsupported syntax in {original!r}.")
        if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Name) or node.keywords):
            raise DecideError(f"Unsupported function call in {original!r}.")
        if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES:
            raise DecideError(f"Unknown name {node.id!r} in {original!r}.")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise DecideError(f"Unsupported value in {original!r}.")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def validate_expression(expr: str):
    """ast-validate. Returns (kind, free_variables); kind in const|function|equation|inequality."""
    parts, ops = _split_top_level(expr)
    if len(parts) > 2:
        raise DecideError(f"Only one relation (=, <, >) is allowed in {expr!r}.")
    names = set()
    for p in parts:
        names |= _check_side(p, expr)
    free = names & FREE_VARS
    if not ops:
        return ("function" if free else "const"), free
    return ("equation" if ops[0] == "=" else "inequality"), free


# --------------------------------------------------------------------------- #
# Steps 3-5: plan, execute, respond
# --------------------------------------------------------------------------- #
@dataclass
class Response:
    ok: bool
    answer: str = ""
    steps: list = field(default_factory=list)
    curves: list = field(default_factory=list)
    equal_aspect: bool = False
    window: tuple | None = None
    error: str = ""
    calculators: list = field(default_factory=list)


@dataclass
class Scratch:
    """Temporary storage for ONE question; discarded once it is answered."""
    funcs: list = field(default_factory=list)       # bodies in x, e.g. "x^2-4"
    implicit: list = field(default_factory=list)    # relations in x and y
    eqs: list = field(default_factory=list)         # equations / inequalities (strings)
    vars: set = field(default_factory=set)          # variables appearing in equations
    marks: list = field(default_factory=list)       # (label, x, y) points to draw
    extra: list = field(default_factory=list)       # extra curves (derivative, tangent, data ...)
    answers: list = field(default_factory=list)
    log: list = field(default_factory=list)
    used: list = field(default_factory=list)
    curves: list = field(default_factory=list)


def _pretty(e):
    return str(e).replace("**", "^") if isinstance(e, sp.Basic) else str(e)


def _body(expr):
    """'y = x^2' / 'f(x)=x^2' -> 'x^2'; other equations -> None."""
    l, r = [s.strip() for s in expr.split("=", 1)]
    if l in ("y", "f(x)"): return r
    if r in ("y", "f(x)"): return l
    return None


class Decider:
    def __init__(self):
        self.sci = sci.ScientificCalculator()           # persistent: Ans / memory survive questions
        self.angle_mode = "deg"

    def set_angle_mode(self, mode: str):
        if mode not in ("deg", "rad", "grad"):
            raise DecideError("Angle mode must be deg, rad or grad.")
        self.angle_mode = mode
        self.sci.set_angle_mode(mode)

    def process(self, text: str) -> Response:
        try:
            if not isinstance(text, str) or not text.strip():
                return self._process(text)
            from backend import word_rules                   # imported late: word_rules imports this module
            t = word_rules.normalize_text(text)
            hit = word_rules.apply_rules(t, self, text)      # word problems: midpoint, LCM, 5 students ...
            if hit:
                return hit
            if "°" in t:                                     # a degree sign fixes the unit for this question
                self.set_angle_mode("deg")
                t = t.replace("°", "")
            return self._process(word_rules.fx_to_y(t), original=text)
        except (DecideError, sci.CalcError, GraphError) as exc:
            return Response(False, error=str(exc), answer=f"Error: {exc}", steps=[f"✗ {exc}"])

    # -- pipeline ---------------------------------------------------------- #
    def _process(self, text, original=None):
        ex = split_text(text)
        if ex.angle:
            self.angle_mode = ex.angle
            self.sci.set_angle_mode(ex.angle)
        steps = [f"Input: {(original or text).strip()}",
                 f"Text part: {' '.join(ex.words) if ex.words else '(none)'}",
                 f"Angle mode: {self.angle_mode}"]
        if not ex.spans and not ex.lists:
            raise DecideError("No mathematical expression found in the input.")

        sc, consts = Scratch(), []
        for pos, s in ex.spans:                         # validate each span with ast
            kind, free = validate_expression(s)
            steps.append(f"Validated with ast ({kind}): {s}")
            if kind == "const":
                consts.append(s)
            elif kind == "function":
                sc.funcs.append(s)
            elif kind == "equation":
                sc.vars |= free
                body = _body(s)
                if body is not None and not re.search(r"\by\b", body):
                    sc.funcs.append(body)
                elif "y" in free:
                    sc.implicit.append(s)
                sc.eqs.append(s)
            else:
                sc.vars |= free
                sc.eqs.append(s)

        intents = [n for _, n in ex.intents]
        if not intents:
            if sc.funcs or sc.implicit:
                intents = ["plot"]
            elif sc.eqs:
                intents = ["solve"]
        if any(i in ("regression", "histogram") for i in intents) and "plot" not in intents:
            intents.append("plot")
        plan = [("evaluate", s) for s in consts]        # scientific first: results feed `Ans`
        plan += [(i, None) for i in intents if i != "plot"]
        if "plot" in intents:
            plan.append(("plot", None))                 # rendering consumes everything: last
        if not plan:
            raise DecideError("I found data but no operation (mean, median, regression ...).")
        calcs = ["scientific" if n in ("evaluate", "mean", "median", "std", "regression") else "graphing" for n, _ in plan]
        steps.append("Plan: " + " → ".join(n for n, _ in plan) + f"   [{' + '.join(dict.fromkeys(calcs))}]")

        g = GraphingCalculator(angle_mode=self.angle_mode)
        if ex.window and not {"integral", "table", "zeros"} & set(intents):
            g.set_window(*ex.window)
        elif self.angle_mode != "rad" and re.search(r"\b(?:sin|cos|tan|sec|csc|cot)\b", " ".join(s for _, s in ex.spans)) \
                and not ex.window:      # trig in degrees/gradians: show whole periods on the x axis
            span = 360 if self.angle_mode == "deg" else 400
            g.set_window(-span, span)
        ctx = dict(ex=ex, g=g, sc=sc)
        for name, arg in plan:
            getattr(self, f"_do_{name}")(ctx, arg)
        steps += sc.log
        if not sc.answers and sc.curves:
            sc.answers.append(f"Plotted {len(sc.curves)} item(s).")
        return Response(True, "\n".join(sc.answers) or "Done.", steps, sc.curves,
                        equal_aspect=bool(sc.implicit), window=(g.xmin, g.xmax, g.ymin, g.ymax),
                        calculators=sorted(set(sc.used)))

    # -- helpers ----------------------------------------------------------- #
    def _fmt(self, v):
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(self._fmt(i) for i in v) + "]"
        if isinstance(v, sp.Basic):
            return _pretty(v)
        return self.sci.format(v)

    @staticmethod
    def _num(v, dp=None):
        """Format one solution; `dp` = decimal places requested by the user."""
        if isinstance(v, sp.Basic):
            if dp is not None and v.is_real:
                return f"{float(v):.{dp}f}"
            return _pretty(v)
        if isinstance(v, (int, float)) and dp is not None:
            return f"{v:.{dp}f}"
        return f"{v:.10g}" if isinstance(v, float) else str(v)

    def _sub_ans(self, s):
        return re.sub(r"\bAns\b", f"({self.sci.ans})", s)

    def _funcs(self, ctx):
        sc = ctx["sc"]
        f = [self._sub_ans(b) for b in sc.funcs]
        if not f:      # equations purely in x: use lhs - rhs
            f = [f"({l.strip()})-({r.strip()})" for l, r in
                 (e.split("=", 1) for e in sc.eqs if "=" in e and not re.search(r"<|>", e))]
        if not f:
            raise DecideError("This request needs a function of x, e.g. y = x^2 - 4.")
        return f

    @staticmethod
    def _say(ctx, line, answer=None, calc="graphing"):
        sc = ctx["sc"]
        sc.log.append(line); sc.used.append(calc)
        if answer is not None:
            sc.answers.append(answer)

    # -- executors (one per intent) ---------------------------------------- #
    def _do_evaluate(self, ctx, expr):
        v = self.sci.evaluate(expr)
        self._say(ctx, f"Scientific: {expr} = {self._fmt(v)}   (kept as Ans for later steps)",
                  f"{expr} = {self._fmt(v)}", "scientific")

    def _do_zeros(self, ctx, _):
        g, sc, ex = ctx["g"], ctx["sc"], ctx["ex"]
        lo, hi = ex.window or (None, None)
        for f in self._funcs(ctx):
            z = g.zeros(f, lo, hi)
            sc.marks += [("zero", x, 0.0) for x in z]
            self._say(ctx, f"Zeros of {f}: sign-change scan + Brent refinement → {self._fmt(z)}",
                      f"Zeros of {f}: " + (", ".join(self._fmt(x) for x in z) or "none in window"))

    def _do_extrema(self, ctx, _):
        g, sc = ctx["g"], ctx["sc"]
        for f in self._funcs(ctx):
            pts = g.extrema(f)
            sc.marks += [(k, x, y) for x, y, k in pts]
            txt = "; ".join(f"{k} at ({self._fmt(x)}, {self._fmt(y)})" for x, y, k in pts) or "none in window"
            self._say(ctx, f"Extrema of {f}: roots of f'(x) classified by neighbours → {txt}", f"Extrema of {f}: {txt}")

    def _do_intersect(self, ctx, _):
        g, sc = ctx["g"], ctx["sc"]
        f = self._funcs(ctx)
        if len(f) < 2:
            raise DecideError("Intersection needs two functions, e.g. y = x^2 and y = x + 2.")
        pts = g.intersections(f[0], f[1])
        sc.marks += [("intersection", x, y) for x, y in pts]
        txt = "; ".join(f"({self._fmt(x)}, {self._fmt(y)})" for x, y in pts) or "none in window"
        self._say(ctx, f"Intersections: zeros of ({f[0]}) - ({f[1]}) → {txt}", f"Intersections: {txt}")

    def _do_derivative(self, ctx, _):
        g, sc, ex = ctx["g"], ctx["sc"], ctx["ex"]
        for f in self._funcs(ctx):
            d = g.derivative(f)
            ans = f"d/dx [{f}] = {_pretty(d)}"
            if ex.at is not None:
                v = g.derivative_at(f, ex.at)
                ans += f"\nat x = {ex.at:g}: {self._fmt(v)}"
            xs, ys = g._sample(d)
            sc.extra.append(Curve(f"d/dx {f}", xs, ys, style={"dash": True}))
            self._say(ctx, "Symbolic differentiation (SymPy)", ans)

    def _do_tangent(self, ctx, _):
        g, sc, ex = ctx["g"], ctx["sc"], ctx["ex"]
        if ex.at is None:
            raise DecideError("Tangent needs a point, e.g. 'tangent to y = x^2 at x = 1'.")
        for f in self._funcs(ctx):
            m, b, line = g.tangent_line(f, ex.at)
            sc.extra.append(g.curve_tangent(f, ex.at))
            sc.marks.append(("tangent point", ex.at, g.evaluate_at(f, ex.at)))
            self._say(ctx, f"Tangent at x={ex.at:g}: slope {self._fmt(m)}, intercept {self._fmt(b)}",
                      f"Tangent: y = {_pretty(line)}")

    def _do_integral(self, ctx, _):
        g, ex = ctx["g"], ctx["ex"]
        for f in self._funcs(ctx):
            if ex.window:
                v = g.definite_integral(f, *ex.window)
                self.sci.ans = v
                self._say(ctx, f"Adaptive quadrature of {f} over [{ex.window[0]:g}, {ex.window[1]:g}]",
                          f"∫ {f} dx [{ex.window[0]:g}, {ex.window[1]:g}] = {self._fmt(v)}")
            else:
                F = g.antiderivative(f)
                self._say(ctx, f"Symbolic antiderivative of {f}", f"∫ {f} dx = {_pretty(F)} + C")

    def _do_asymptote(self, ctx, _):
        for f in self._funcs(ctx):
            a = ctx["g"].asymptotes(f)
            txt = f"vertical x = {self._fmt(a['vertical'])}, horizontal y = {self._fmt(a['horizontal'])}"
            self._say(ctx, f"Asymptotes via limits: {txt}", f"Asymptotes of {f}: {txt}")

    def _do_domain(self, ctx, _):
        for f in self._funcs(ctx):
            d = ctx["g"].domain(f)
            self._say(ctx, f"Domain of {f} via continuity analysis", f"Domain of {f}: {d}")

    def _do_table(self, ctx, _):
        g, ex = ctx["g"], ctx["ex"]
        lo, hi = ex.window or (-5.0, 5.0)
        for f in self._funcs(ctx):
            rows = g.value_table(f, lo, hi, ex.step or 1.0)
            txt = "\n".join(f"  x = {self._fmt(x):>8}   y = {'undefined' if y is None else self._fmt(y)}" for x, y in rows)
            self._say(ctx, f"Value table of {f} from {lo:g} to {hi:g}", f"Table of {f}:\n{txt}")

    def _do_taylor(self, ctx, _):
        g, ex = ctx["g"], ctx["ex"]
        for f in self._funcs(ctx):
            s = g.taylor(f, ex.at or 0, ex.order or 5)
            self._say(ctx, f"Taylor expansion about x={ex.at or 0:g}, order {ex.order or 5}", f"Taylor of {f}: {_pretty(s)}")

    def _do_solve(self, ctx, _):
        g, sc = ctx["g"], ctx["sc"]
        if not sc.eqs:
            raise DecideError("Nothing to solve: give an equation such as x^2 - 4 = 0.")
        ineq = [e for e in sc.eqs if re.search(r"<|>", e)]
        eq = [e for e in sc.eqs if e not in ineq]
        for e in ineq:
            r = g.solve_inequality(e)
            self._say(ctx, f"Inequality solved symbolically: {e}", f"{e}  ⇒  x ∈ {r}")
        if len(eq) >= 2 and len(sc.vars) >= 2:
            vs = sorted(sc.vars)
            r = g.solve_system(eq, vs)
            txt = "; ".join(", ".join(f"{k} = {_pretty(v)}" for k, v in s.items()) for s in r) or "no solution"
            self._say(ctx, f"Simultaneous system {eq}", f"Solution: {txt}")
        else:
            for e in eq:
                var = "y" if "y" in e and "x" not in e else "x"
                r = g.solve(e, var)
                numeric = any(isinstance(v, float) for v in r)
                shown = ", ".join(self._num(v, ctx["ex"].decimals) for v in r) or "no solution"
                how = "numerically (root scan + Brent) on [%g, %g]" % (g.xmin, g.xmax) if numeric else "with SymPy"
                self._say(ctx, f"Solved {e} for {var} {how}", f"{e}  ⇒  {var} = {shown}")

    def _do_simplify(self, ctx, _):
        for f in self._funcs(ctx):
            e = graph_parse(f)
            res = f"simplified {_pretty(sp.simplify(e))}; expanded {_pretty(sp.expand(e))}; factored {_pretty(sp.factor(e))}"
            self._say(ctx, f"Algebraic rewriting of {f}", f"{f}: {res}")

    # statistics ------------------------------------------------------------ #
    @staticmethod
    def _data(ctx, n=1):
        if len(ctx["ex"].lists) < n:
            raise DecideError(f"This request needs {n} data list(s) such as [1, 2, 3].")
        return ctx["ex"].lists

    def _do_mean(self, ctx, _):
        s = sci.stats_1var(self._data(ctx)[0])
        self._say(ctx, f"Mean = Σx / n = {s['sum']:g} / {s['n']}", f"Mean = {self._fmt(s['mean'])}", "scientific")

    def _do_median(self, ctx, _):
        s = sci.stats_1var(self._data(ctx)[0])
        self._say(ctx, "Median of the sorted data", f"Median = {self._fmt(s['median'])}", "scientific")

    def _do_std(self, ctx, _):
        s = sci.stats_1var(self._data(ctx)[0])
        self._say(ctx, f"Population σ and sample s (n={s['n']})",
                  f"Population σ = {self._fmt(s['pstdev'])}\nSample s = {self._fmt(s['stdev'])}", "scientific")

    def _do_regression(self, ctx, _):
        xs, ys = self._data(ctx, 2)[:2]
        fit = sci.regression(xs, ys, "linear")
        a, b = fit["coeffs"]
        gx = np.linspace(min(xs), max(xs), 100)
        ctx["sc"].extra += [Curve("data", np.array(xs), np.array(ys), kind="points"),
                            Curve("linear fit", gx, a + b * gx)]
        ctx["g"].set_window(min(xs) - 1, max(xs) + 1)
        self._say(ctx, "Least-squares line y = A + Bx",
                  f"y = {self._fmt(a)} + {self._fmt(b)}x,  r = {self._fmt(fit['r'])}", "scientific")

    def _do_histogram(self, ctx, _):
        data = self._data(ctx)[0]
        counts, edges = ctx["g"].histogram(data, max(2, int(np.sqrt(len(data)))))
        xs, ys = [], []
        for c, a, b in zip(counts, edges[:-1], edges[1:]):
            xs += [a, a, b, b]; ys += [0, c, c, 0]
        ctx["sc"].extra.append(Curve("histogram", np.array(xs), np.array(ys)))
        ctx["g"].set_window(min(data) - 1, max(data) + 1)
        self._say(ctx, f"Histogram with {len(counts)} bins", f"Bin counts: {counts}")

    def _do_boxplot(self, ctx, _):
        f = ctx["g"].five_number(self._data(ctx)[0])
        txt = ", ".join(f"{k}={self._fmt(v)}" for k, v in f.items() if k != "outliers")
        self._say(ctx, "Five-number summary", f"{txt}; outliers {f['outliers']}")

    # plot (always last) -------------------------------------------------- #
    def _do_plot(self, ctx, _):
        g, sc = ctx["g"], ctx["sc"]
        curves = []
        if sc.funcs or (sc.eqs and not sc.implicit and not sc.extra):
            curves += [g.curve_function(f) for f in self._funcs(ctx)]
        curves += [g.curve_implicit(self._sub_ans(r)) for r in sc.implicit]
        curves += sc.extra
        for label in dict.fromkeys(m[0] for m in sc.marks):
            pts = np.array([(x, y) for l, x, y in sc.marks if l == label])
            curves.append(Curve(label + "s", pts[:, 0], pts[:, 1], kind="points"))
        if not curves:
            raise DecideError("Nothing to plot: give a function such as y = sin(x).")
        sc.curves = curves
        self._say(ctx, f"Plot: {len(curves)} item(s) on x ∈ [{g.xmin:g}, {g.xmax:g}]")
