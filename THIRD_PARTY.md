# Third-party software

Snooker Guide's MIT license covers the application code. The portable
Windows package also contains the components below, each under its own
terms. In the extracted folder, see `SOURCES.txt` for versions and source
downloads and `licenses/` for the accompanying license texts.

## Qt and Qt for Python

Snooker Guide uses Qt, PySide6 Essentials and Shiboken6 from The Qt Company
and contributors under the GNU Lesser General Public License, version 3.
The [LGPL](https://github.com/qt/qtbase/blob/v6.12.1/LICENSES/LGPL-3.0-only.txt)
and [GPL](https://github.com/qt/qtbase/blob/v6.12.1/LICENSES/GPL-3.0-only.txt)
texts are included in `licenses/Qt/` in the package. See also
[Qt's third-party notices](https://doc.qt.io/qt-6/licenses-used-in-qt.html).

The shared libraries are unmodified. You can replace them with compatible
builds and reverse engineer the application to debug your modifications.
Close Snooker Guide, keep a backup, and replace the corresponding DLLs,
Python extension modules and plugins under `_internal` using the same paths
and filenames. You can also run the application from source with your own
builds of the bindings. The Qt for Python source archive in `SOURCES.txt`
includes both PySide and Shiboken.

## Other components

| Component | Terms and additional notices |
| --- | --- |
| [CPython](https://www.python.org/) | Python Software Foundation license and bundled component notices |
| [MSS](https://github.com/BoboTiG/python-mss) | MIT |
| [OpenCV Python headless](https://github.com/opencv/opencv-python) | MIT bindings, Apache 2.0 OpenCV library and bundled component notices |
| [NumPy](https://numpy.org/) | BSD 3-Clause and additional licenses, including OpenBLAS and LAPACK |
| [PyInstaller bootloader](https://pyinstaller.org/) | GPL version 2 or later with the PyInstaller bootloader exception |

The Windows runtime DLLs supplied with these components are copyright
Microsoft Corporation and are subject to Microsoft's terms.
