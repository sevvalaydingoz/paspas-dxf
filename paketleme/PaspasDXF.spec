# -*- mode: python ; coding: utf-8 -*-
# PyInstaller: pyinstaller paketleme/PaspasDXF.spec  (proje kok klasorunden, Windows'ta)
# Cikti: dist/PaspasDXF/PaspasDXF.exe (+ _internal). Python kurulumu gerektirmez.
import os
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

KOK = os.path.abspath(os.path.join(SPECPATH, ".."))
hidden = (collect_submodules("paspas_dxf") + collect_submodules("imagecodecs") + collect_submodules("skimage.color")
          + collect_submodules("skimage.morphology") + collect_submodules("skimage.measure") + ["tkinter", "tkinter.ttk"])
datas = [(os.path.join(KOK, "paspas_dxf", "data"), os.path.join("paspas_dxf", "data"))]
datas += collect_data_files("ezdxf") + collect_data_files("skimage")

a = Analysis([os.path.join(SPECPATH, "PaspasDXF.py")], pathex=[KOK], binaries=[], datas=datas,
             hiddenimports=hidden, hookspath=[], runtime_hooks=[], excludes=["matplotlib", "pytest", "IPython"],
             noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="PaspasDXF", debug=False, strip=False, upx=False,
          console=False, icon=None)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="PaspasDXF")
