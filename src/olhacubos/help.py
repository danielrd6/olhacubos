"""Help menu: quick reference, keyboard shortcuts and About.

The text lives here as Markdown, so the same content can be shown in the app
(QTextBrowser renders Markdown, tables included) and written to the repo with
`python -m olhacubos.help > docs/quick-reference.md`.

Hook it into the main window with one call at the end of `_build_menu`:

    from . import help as help_menu
    help_menu.install(self)
"""
from __future__ import annotations

import sys
from importlib import metadata

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

SHORTCUTS = """\
| Key | Action |
|---|---|
| Ctrl+O | Open a fit result (FITS) |
| Ctrl+H | Show FITS headers |
| Ctrl+I | Fit information for the selected spaxel |
| Ctrl+K | Contrast dialog (limits, transform, colormap, ×−1) |
| Ctrl+L | Choose spectrum curves |
| ← → | Select the previous / next spaxel in x |
| ↑ ↓ | Select the spaxel above / below (y + 1 / y − 1) |
| Esc | Cancel the zoom (magnifier) tool |
| Enter | Apply the value typed in a range or limit field |
| F1 | This quick reference |

On macOS, Ctrl means the ⌘ Command key.
"""

QUICK_REFERENCE = f"""\
# olhacubos quick reference

olhacubos shows IFSCube line-fit results: a parameter map on the left and the
spectrum of the selected spaxel on the right, with its model, components and
residuals. It only reads the output FITS file and never changes it.

## Opening a file

Start it with `olhacubos file.fits`, or use **File > Open fit result…**.
The file must be an IFSCube line-fit output (a multi-extension FITS with
`RESTWAVE`, `FITSPEC`, `MODEL`, `FITCONT`, `SOLUTION`, `PARNAMES` and `FEATWL`).
Anything else gives an error that names the missing extensions.

## The map

- **Map selector** (dropdown): flux and equivalent width (model and direct) of
  each line, every fitted parameter, reduced χ² and optimizer status.
- **Click** a spaxel to select it ("pin" it). The arrow keys move the selection.
- **Hover**: when this button is on, the spectrum follows the mouse over the
  map. Clicking still pins a spaxel, and moving off the map returns to the
  pinned one, which is marked with a dashed square.
- Masked or unfitted spaxels are blank. Selecting one shows
  "masked / not fitted".
- The readout under the map shows the spaxel under the mouse and its value.

## Contrast dialog (Ctrl+K)

- **Histogram**: the distribution of the map values, with bars coloured as they
  appear on the map. Drag the shaded region, or either edge, to set the limits.
- **Minimum / Maximum**: type values and press Enter or *Apply limits*.
  *Auto (1–99 %)* and *Min – max* reset them.
- **Transform**: Linear or Log. On a log scale, values ≤ 0 are blank and the
  histogram is drawn in log₁₀.
- **Multiply by −1**: shows the map with its sign flipped, for example to make
  emission-line equivalent widths positive so that log scale works.
- **Colormap**: magma or Spectral_r.
- Limits and ×−1 are remembered for each map. The transform and colormap
  apply to all maps.

## The spectrum

The spectrum is the observed data (grey), total model (white), FITCONT
continuum (dashed), stellar population (STELLAR, orange-red) and each line
component, with residuals below. Each component is drawn on the model's
baseline (the model minus all lines), so the components meet the model. The
title shows the reduced χ² and notes when that baseline is not just FITCONT.
Light shading marks the fit window, and amber shading marks the continuum
windows.

**Mouse**

| Action | Effect |
|---|---|
| Left-drag | Pan |
| Wheel | Zoom |
| Right-drag | Scale x and y separately |
| Drag on an axis | Pan (left button) or scale (right button) that axis only |
| Right-click | PyQtGraph menu (export, view options) |
| Magnifier button, then drag | Zoom to the dragged x range (one-shot; Esc cancels) |

**Toolbar**

- **x / y fields**: type a range and press Enter. They follow the view as you
  pan and zoom.
- **Auto y**: refits y to the visible part of the spectrum whenever the spaxel
  or x range changes. Typing a y range or zooming the y axis turns it off.
  Turn it off to compare spaxels on the same vertical scale.
- **Reset view**: zooms to the fit window and turns Auto y back on.
- The x zoom (and the y zoom when Auto y is off) is kept when you change
  spaxels.

## Curves dialog (Ctrl+L)

Tick which curves to show: data, model, continuum, stellar, each line,
residuals and the window shadings. *All*, *None* and *Lines only* set them all
at once. The legend lists only the curves that are shown, and the choice is
kept across spaxels and files.

## Fit information (Ctrl+I)

This shows everything about the fit of the selected spaxel, in four tabs:
**Summary** (χ², status, windows), **Parameters**, **Line measurements**
(flux and EW) and **Fit configuration**. It updates as you select other
spaxels, and *Copy all to clipboard* copies it as tab-separated text.

## FITS headers (Ctrl+H)

Pick any extension of the file to see its header. The filter box shows only
the cards that contain the text you type.

## Keyboard shortcuts

{SHORTCUTS}"""


def _version() -> str:
    try:
        return metadata.version("olhacubos")
    except metadata.PackageNotFoundError:
        return "development"


class HelpDialog(QtWidgets.QDialog):
    """Non-modal window that renders a Markdown page."""

    def __init__(self, title: str, markdown: str, size=(680, 720), parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(*size)
        view = QtWidgets.QTextBrowser()
        view.setOpenExternalLinks(True)
        view.setMarkdown(markdown)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(view)
        lay.addWidget(close, alignment=QtCore.Qt.AlignmentFlag.AlignRight)


def install(win: QtWidgets.QMainWindow) -> QtWidgets.QMenu:
    """Add a Help menu to `win` and return it."""
    menu = win.menuBar().addMenu("&Help")
    dialogs: dict[str, HelpDialog] = {}

    def show(key, title, text, size):
        dlg = dialogs.get(key)
        if dlg is None:
            dlg = dialogs[key] = HelpDialog(title, text, size, win)
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    ref = QtGui.QAction("&Quick reference", win)
    ref.setShortcut(QtGui.QKeySequence(QtCore.Qt.Key.Key_F1))
    ref.triggered.connect(lambda: show("ref", "olhacubos quick reference",
                                       QUICK_REFERENCE, (680, 720)))
    keys = QtGui.QAction("&Keyboard shortcuts", win)
    keys.triggered.connect(lambda: show(
        "keys", "Keyboard shortcuts", "## Keyboard shortcuts\n\n" + SHORTCUTS, (460, 420)))
    about = QtGui.QAction("&About olhacubos", win)  # macOS moves it to the app menu
    about.setMenuRole(QtGui.QAction.MenuRole.AboutRole)
    about.triggered.connect(lambda: QtWidgets.QMessageBox.about(
        win, "About olhacubos",
        f"<b>olhacubos</b> {_version()}<br>"
        "Standalone viewer for IFSCube line-fit results.<br><br>"
        "Reads IFSCube output FITS files only; it does not import or run IFSCube."))
    for a in (ref, keys):
        menu.addAction(a)
    menu.addSeparator()
    menu.addAction(about)
    win._help_dialogs = dialogs  # keep them alive with the window
    return menu


if __name__ == "__main__":  # python -m olhacubos.help > docs/quick-reference.md
    sys.stdout.write(QUICK_REFERENCE)
