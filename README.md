# Scientific and Graphing Calculator

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![GUI](https://img.shields.io/badge/GUI-PyQt6%20%2B%20pyqtgraph-green) ![Offline](https://img.shields.io/badge/runs-100%25%20offline-lightgrey)

An offline desktop calculator that understands typed questions such as *"plot y = x^2 - 4 and find zeros"* or *"Find the midpoint and distance between (3, 4) and (7, 9)"*. It checks the input, decides whether the scientific or the graphing calculator (or both) should answer, and shows the result, the plot and the worked solution in one window.

<!-- Add a screenshot or GIF here, e.g.  ![App screenshot](docs/screenshot.png) -->

## Features

- **Scientific calculator:** arithmetic with brackets, percentages and `abs`; powers, roots, `log`, `ln`, `e^x`; trigonometry, inverse and hyperbolic functions; factorials, `nPr`, `nCr`; fractions and mixed numbers; degrees-minutes-seconds; complex numbers and polar/rectangular conversion; base-N (bin, oct, dec, hex) with bitwise operations; unit conversion; physical constants; `Ans` and memory variables (A–F, X, Y, M).
- **Display modes:** Fix, Sci, Norm and Engineering formats; "to N decimal places" in a question.
- **Statistics:** mean, median, standard deviation, linear/quadratic/exponential/logarithmic/power/inverse regression, histograms, box-plot values, normal/binomial/Poisson distributions, t-tests, ANOVA.
- **Graphing:** plot several `y = f(x)` curves at once, plus polar, parametric, conics and implicit curves such as `x^2 + y^2 = 25`. Asymptotes appear as gaps. Interactive zoom and pan.
- **Graph analysis:** zeros, minima/maxima, intersections, y-intercept, asymptotes, domain and range, value tables.
- **Calculus and algebra:** derivatives, integrals (definite and indefinite), tangent lines, Taylor series, exact and numerical equation solving, inequalities, simultaneous systems (up to 3 variables), matrices (determinant, inverse, rank, row-reduction).
- **Word problems:** midpoint, distance, lines, circles, completing the square, LCM/GCF, prime factors, `mod`, fractions, arrangements and selections, arithmetic/geometric progressions, compound interest, rounding and conversions.
- **Angle unit drop-down:** Degrees, Radians or Gradians. Both calculations and graphs follow the selection.
- **Input safety:** every expression is validated with Python's `ast` against a whitelist before anything runs.
- **Fully offline:** no network calls at run time.

## Tech Stack / Requirements

| Need | Version / library |
|---|---|
| Language | Python 3.12 |
| GUI and plotting | PyQt6, pyqtgraph |
| Numerics | NumPy, SciPy |
| Symbolic maths | SymPy |
| OS | Developed and tested on Windows 10/11 (64-bit). The source should run on macOS/Linux, but this is untested. The packaged `.exe` is Windows-only. |

## Installation & Setup

```bash
git clone https://github.com/RakshithaKT/Scientific_graphical_calculator.git
cd Scientific_graphical_calculator
```

**Option A, with [uv](https://docs.astral.sh/uv/) (recommended, uses `uv.lock`):**

```bash
uv sync
```

**Option B, with pip (there is no `requirements.txt`; the dependencies are listed in `pyproject.toml`):**

```powershell
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install numpy scipy sympy pyqtgraph PyQt6
```

## Usage

```bash
python main.py            # or:  uv run python main.py
```

Type a question into the **Input** box and press **Calculate** (or `Ctrl+Enter`). The **Output** box on the right shows the answer and any plot. The **Solution** box underneath shows the steps the app took. Choose the angle unit with the drop-down above the input box.

| You type | You get |
|---|---|
| `sin(30) + 2^3` | `sin(30) + 2^3 = 8.5` (in degrees mode) |
| `plot y = x^2 - 4 and find zeros` | the parabola plotted, `Zeros of x^2 - 4: -2, 2`, zeros marked |
| `integrate x^2 from 0 to 3` | `∫ x^2 dx [0, 3] = 9` |
| `Solve e^x = 4 - x^2 to three decimal places` | `x = -1.965, 1.058` |
| `Solve 2x + 3y = 12 and x - y = 1` | `x = 3, y = 2` |
| `Find the LCM and GCF of 48 and 72` | `GCF = 24`, `LCM = 144` |
| `Find the number of ways to select 3 students from a group of 10` | `10C3 = 120` |
| `graph x^2 + y^2 = 25` | a circle of radius 5 |

If a question lacks data (for example "inverse of a 2 × 2 matrix" without the matrix), the app tells you what to add, such as `[[1, 2], [3, 4]]`.

Headless self-check (no window): `python main.py --selftest`

## Building an Executable (optional)

Build in a **clean virtual environment** that contains only the five dependencies plus PyInstaller. Building from a global Python that has unrelated packages is very slow and produces a much larger app.

```powershell
python -m venv .buildenv
.buildenv\Scripts\python.exe -m pip install numpy scipy sympy pyqtgraph PyQt6 pyinstaller
.buildenv\Scripts\python.exe -m PyInstaller --clean calculator.spec --noconfirm
```

The app is written to `dist/Calculator/` (about 200 MB, roughly 83 MB zipped). Share the **whole folder** (zip it); `Calculator.exe` needs the `_internal` folder next to it. Verify a build with `dist\Calculator\Calculator.exe --selftest`. The first launch on a new PC can take a while because Windows scans the new files.

## Project Structure

```text
.
├── main.py                  # entry point (GUI launcher, --selftest)
├── backend/
│   ├── decider.py           # text -> validation (ast) -> routing -> response
│   ├── word_rules.py        # word-problem rules (geometry, counting, fractions, units ...)
│   ├── scientific_cal.py    # scientific calculator engine
│   └── graphing_cal.py      # graphing engine and pyqtgraph rendering
├── frontend/
│   └── gui.py               # window: input, output and solution boxes
├── test_files/              # unit tests and the 54-question bank
├── calculator.spec          # PyInstaller build recipe
├── pyproject.toml           # dependencies
└── uv.lock
```

## Running Tests

```bash
python -m unittest discover -s test_files -t . -v
```

The tests run Qt in offscreen mode, so no window opens. All tests should pass before you submit a change.

## Contributing & Workflow

1. Create a feature branch from `main`: `git checkout -b feature/short-description`.
2. Make your change and add or update tests in `test_files/`.
3. Run the full test suite and make sure it passes.
4. Commit with a clear message and push the branch.
5. Open a pull request against `main` describing what changed and why.

To add a new kind of question, add a rule to `backend/word_rules.py` (or an intent in `backend/decider.py`) and a matching test.

## License

No license file has been added to this repository yet. Add a `LICENSE` file in the repository root and state it here, for example: `Released under the [MIT License](LICENSE).`
