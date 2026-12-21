import sys


def selftest():
    """Headless smoke test used to verify the packaged exe: python main.py --selftest"""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from backend.decider import Decider
    from frontend.gui import CalculatorWindow
    import pyqtgraph as pg

    d = Decider()
    checks = [("sin(30) + 2^3", "8.5"), ("plot y = x^2 - 4 and find zeros", "2"),
              ("integrate x^2 from 0 to 3", "9"), ("Solve e^x = 4 - x^2 to three decimal places", "1.058"),
              ("Find the LCM and GCF of 48 and 72", "144"), ("Expand (x + 2)^4", "x^4"),
              ("graph x^2 + y^2 = 25", "Plotted")]
    ok = True
    for q, want in checks:
        r = d.process(q)
        good = r.ok and want in r.answer
        ok &= good
        print(("PASS " if good else "FAIL ") + q)
    app = pg.mkQApp("selftest")
    w = CalculatorWindow()
    w.input.setPlainText("plot y = sin x"); w.calculate()
    good = w.plot is not None
    ok &= good
    print(("PASS " if good else "FAIL ") + "GUI renders a plot")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    from frontend.gui import run
    sys.exit(run())
