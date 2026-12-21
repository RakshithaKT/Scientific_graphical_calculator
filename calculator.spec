# PyInstaller spec - build with:  pyinstaller calculator.spec --noconfirm
# Output: dist/Calculator/Calculator.exe  (zip the whole dist/Calculator folder to share it)
# Fully offline: nothing is downloaded at run time.
from PyInstaller.utils.hooks import collect_submodules

hidden = ["backend.word_rules", "backend.decider", "backend.scientific_cal", "backend.graphing_cal",
          "frontend.gui", "PyQt6.QtSvg"] + collect_submodules("pyqtgraph.exporters")

# Qt modules we never use (the biggest saving)
qt_unused = ["QtQml", "QtQuick", "QtQuickWidgets", "QtQuick3D", "QtDesigner", "QtMultimedia",
             "QtMultimediaWidgets", "QtWebEngineCore", "QtWebEngineWidgets", "QtWebChannel", "QtWebSockets",
             "QtSql", "QtNetwork", "QtPdf", "QtPdfWidgets", "QtBluetooth", "QtNfc", "QtSensors", "QtSerialPort",
             "QtPositioning", "QtLocation", "QtTest", "QtHelp", "QtDBus", "QtRemoteObjects", "QtCharts",
             "QtDataVisualization", "Qt3DCore", "Qt3DRender", "QtXml",
             "QtTextToSpeech", "QtStateMachine", "QtSpatialAudio", "QtSvgWidgets"]
excludes = ["PyQt6." + m for m in qt_unused] + [
    # modules of other GUI toolkits / plotting libraries
    "PyQt5", "PySide2", "PySide6", "tkinter", "matplotlib", "plotly", "pandas", "IPython", "jupyter",
    # (stdlib modules such as pydoc, unittest and test are NOT excluded: SciPy/NumPy import them at start-up)
    # SciPy parts that are never imported by the modules we use (integrate, optimize, stats, constants).
    # NOTE: be conservative - scipy.stats/optimize import spatial, interpolate, sparse, fft, signal internally.
    "scipy.io", "scipy.cluster", "scipy.odr", "scipy.misc", "scipy.datasets",
    # SymPy imports plotting/physics/testing at start-up, so they must stay.
]

a = Analysis(["main.py"], pathex=["."], hiddenimports=hidden, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Calculator", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Calculator")
