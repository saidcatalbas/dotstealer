# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for single-file standalone dotstealer.exe (zero external dependencies)."""

from pathlib import Path

ROOT = Path(SPECPATH)

EXCLUDES = [
    # Heavy unused Qt modules
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtConcurrent",
    "PySide6.QtDataVisualization",
    "PySide6.QtDBus",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtHttpServer",
    "PySide6.QtLocation",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNetwork",
    "PySide6.QtNetworkAuth",
    "PySide6.QtNfc",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtPrintSupport",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2",
    "PySide6.QtQuickWidgets",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtSensors",
    "PySide6.QtSerialBus",
    "PySide6.QtSerialPort",
    "PySide6.QtSpatialAudio",
    "PySide6.QtSql",
    "PySide6.QtStateMachine",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTest",
    "PySide6.QtTextToSpeech",
    "PySide6.QtUiTools",
    "PySide6.QtWebChannel",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "PySide6.QtXml",
    # Heavy unused Python dev packages (keep unittest because numpy.testing imports it!)
    "tkinter",
    "_tkinter",
    "pytest",
    "matplotlib",
    "IPython",
    "pandas",
]

# Optional Option-B AI models: automatically bundled whenever .onnx files are placed in assets/models/
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

MODEL_DIR = ROOT / "assets" / "models"
ONNX_MODELS = list(MODEL_DIR.glob("*.onnx")) if MODEL_DIR.exists() else []
EXTRA_DATAS = [(str(p), "assets/models") for p in ONNX_MODELS]
EXTRA_BINARIES = []
EXTRA_HIDDEN = []
if ONNX_MODELS:
    EXTRA_BINARIES += collect_dynamic_libs("onnxruntime")
    EXTRA_DATAS += collect_data_files("onnxruntime", includes=["capi/*.dll", "capi/*.pyd"])
    EXTRA_HIDDEN += ["onnxruntime", "onnxruntime.capi", "onnxruntime.capi._pybind_state"]
else:
    EXCLUDES.append("onnxruntime")

a = Analysis(
    [str(ROOT / "run_dotstealer.py")],
    pathex=[str(ROOT)],
    binaries=EXTRA_BINARIES,
    datas=[
        (str(ROOT / "assets" / "fonts"), "assets/fonts"),
        (str(ROOT / "assets" / "icon.ico"), "assets"),
        (str(ROOT / "assets" / "icon.png"), "assets"),
        (str(ROOT / "assets" / "arrow_down.png"), "assets"),
        (str(ROOT / "assets" / "arrow_up.png"), "assets"),
    ] + EXTRA_DATAS,
    hiddenimports=EXTRA_HIDDEN,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=1,
)

# Filter out extraneous Qt binaries & translation files to keep standalone .exe lean
DROP_BIN_PREFIXES = (
    "qt6qml",
    "qt6quick",
    "qt6network",
    "qt6sql",
    "qt6svg",
    "qt6pdf",
    "qt6printsupport",
    "qt6dbus",
    "qt6test",
    "qt6xml",
    "qt6concurrent",
    "vulkan",
)
a.binaries = [
    b for b in a.binaries
    if not Path(b[0]).name.lower().startswith(DROP_BIN_PREFIXES)
]
a.datas = [
    d for d in a.datas
    if "translations" not in d[0].lower()
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="dotstealer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "icon.ico"),
)
