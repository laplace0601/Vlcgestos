# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

# Ensure PyInstaller finds Tcl/Tk when invoked from a Python 3.13.0 virtualenv
_tcl_root = Path(sys.base_prefix) / 'tcl'
if _tcl_root.is_dir():
    for _env_name, _marker in (('TCL_LIBRARY', 'init.tcl'), ('TK_LIBRARY', 'tk.tcl')):
        if not os.environ.get(_env_name):
            _match = next(
                (p for p in sorted(_tcl_root.iterdir()) if p.is_dir() and (p / _marker).is_file()),
                None,
            )
            if _match is not None:
                os.environ[_env_name] = str(_match)

datas = [('models/gesture_recognizer.task', 'models')]
binaries = []
hiddenimports = ['tkinter', 'tkinter.ttk', 'tkinter.messagebox']
tmp_ret = collect_all('mediapipe')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['vlc_control.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='VLC_Gestos',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
