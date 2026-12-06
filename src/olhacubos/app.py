"""Main window: parameter map on the left, spectrum + residuals on the right."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import adapter

BG, FG = "#14161a", "#c8ccd4"
COMPONENT_COLORS = ["#4cc9f0", "#f72585", "#b8f34a", "#ffb703", "#9d4edd", "#2ec4b6"]

pg.setConfigOptions(antialias=True, imageAxisOrder="row-major",
                    background=BG, foreground=FG)


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return "—" if not np.isfinite(v) else f"{v:.6g}"
    return str(v)


# ======================================================================
class FitInfoDialog(QtWidgets.QDialog):
    """Non-modal window with the complete fit information of one spaxel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fit information")
        self.resize(720, 560)
        self._text = ""

        self.t_summary = self._table(["Quantity", "Value"])
        self.t_params = self._table(["Component", "Parameter", "Value", "Unit"])
        self.t_lines = self._table(["Feature", "Rest λ (Å)", "Flux (model)",
                                    "Flux (direct)", "EW model (Å)", "EW direct (Å)"])
        self.t_config = self._table(["Key", "Value"])
        tabs = QtWidgets.QTabWidget()
        for t, name in ((self.t_summary, "Summary"), (self.t_params, "Parameters"),
                        (self.t_lines, "Line measurements"),
                        (self.t_config, "Fit configuration")):
            tabs.addTab(t, name)

        copy = QtWidgets.QPushButton("Copy all to clipboard")
        copy.clicked.connect(
            lambda: QtWidgets.QApplication.clipboard().setText(self._text))
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(copy)
        buttons.addStretch(1)
        buttons.addWidget(close)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addLayout(buttons)

    @staticmethod
    def _table(headers):
        t = QtWidgets.QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        t.verticalHeader().setVisible(False)
        t.horizontalHeader().setStretchLastSection(True)
        t.setAlternatingRowColors(True)
        return t

    @staticmethod
    def _fill(table, rows):
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                table.setItem(i, j, QtWidgets.QTableWidgetItem(_fmt(v)))
        table.resizeColumnsToContents()

    def update_info(self, info: dict):
        self.setWindowTitle(f"Fit information — {info['title']}")
        sections = [("Summary", self.t_summary, info["summary"]),
                    ("Parameters", self.t_params, info["parameters"]),
                    ("Line measurements", self.t_lines, info["lines"]),
                    ("Fit configuration", self.t_config, info["config"])]
        chunks = []
        for name, table, rows in sections:
            self._fill(table, rows)
            if rows:
                chunks.append(f"# {name}\n" + "\n".join(
                    "\t".join(_fmt(v) for v in r) for r in rows))
        self._text = "\n\n".join(chunks)


# ======================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, path: str | None = None):
        super().__init__()
        self.setWindowTitle("IFU fit viewer")
        self.resize(1400, 760)
        self.result: adapter.FitResult | None = None
        self.sel = (0, 0)  # (row, col)
        self._synced: dict[QtWidgets.QLineEdit, str] = {}
        self.info_dlg = FitInfoDialog(self)

        self._build_ui()
        self._build_menu()
        if path:
            self.open_file(path)

    # ------------------------------------------------------------ UI
    def _build_ui(self):
        # --- left: map ---
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(6, 6, 6, 6)
        self.map_combo = QtWidgets.QComboBox()
        self.map_combo.currentIndexChanged.connect(self._on_map_changed)
        lv.addWidget(self.map_combo)

        self.map_view = pg.GraphicsLayoutWidget()
        self.map_plot = self.map_view.addPlot()
        self.map_plot.setAspectLocked(True)
        self.map_plot.setLabel("bottom", "x (spaxel)")
        self.map_plot.setLabel("left", "y (spaxel)")
        self.img = pg.ImageItem()
        self.map_plot.addItem(self.img)
        self.cmap = pg.colormap.get("viridis")
        self.cbar = pg.ColorBarItem(colorMap=self.cmap, interactive=True,
                                    width=14, rounding=0)
        self.cbar.setImageItem(self.img, insert_in=self.map_plot)
        self.marker = pg.ScatterPlotItem(
            size=18, symbol="s", pen=pg.mkPen("#ffffff", width=2), brush=None)
        self.map_plot.addItem(self.marker)
        self.map_plot.scene().sigMouseClicked.connect(self._on_map_click)
        self.map_plot.scene().sigMouseMoved.connect(self._on_map_hover)
        lv.addWidget(self.map_view, 1)

        self.hover_label = QtWidgets.QLabel(" ")
        self.hover_label.setStyleSheet("color:#9aa3b2; font-family:monospace;")
        lv.addWidget(self.hover_label)

        # --- right: toolbar + spectrum + residuals ---
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(6, 6, 6, 6)
        rv.addLayout(self._build_toolbar())

        self.spec_view = pg.GraphicsLayoutWidget()
        self.p_spec = self.spec_view.addPlot(row=0, col=0)
        self.p_res = self.spec_view.addPlot(row=1, col=0)
        self.spec_view.ci.layout.setRowStretchFactor(0, 4)
        self.spec_view.ci.layout.setRowStretchFactor(1, 1)
        self.p_res.setXLink(self.p_spec)
        # residual y follows the visible x range; the spectrum's y is managed by us
        self.p_res.enableAutoRange(axis="y")
        self.p_res.vb.setAutoVisible(y=True)
        self.p_spec.disableAutoRange()
        self.p_spec.setLabel("left", "flux density")
        self.p_res.setLabel("left", "residual")
        self.p_res.setLabel("bottom", "rest wavelength (Å)")
        for p in (self.p_spec, self.p_res):
            p.showGrid(x=True, y=True, alpha=0.12)
            p.getAxis("bottom").enableAutoSIPrefix(False)
        self.p_spec.addLegend(offset=(-10, 10))

        self.fit_region = pg.LinearRegionItem(
            movable=False, brush=pg.mkBrush(255, 255, 255, 12),
            pen=pg.mkPen(None))
        self.fit_region.setZValue(-20)
        self.p_spec.addItem(self.fit_region, ignoreBounds=True)
        self.cont_regions: list[pg.LinearRegionItem] = []

        self.c_data = self.p_spec.plot(pen=pg.mkPen("#7d8590", width=1), name="data")
        self.c_cont = self.p_spec.plot(
            pen=pg.mkPen("#ffb703", width=1.2, style=QtCore.Qt.PenStyle.DashLine),
            name="continuum")
        self.c_model = self.p_spec.plot(pen=pg.mkPen("#ffffff", width=2), name="model")
        self.c_comps: list[pg.PlotDataItem] = []
        self.c_res = self.p_res.plot(pen=pg.mkPen("#7d8590", width=1))
        self.p_res.addItem(pg.InfiniteLine(
            pos=0, angle=0, pen=pg.mkPen("#ffffff55", width=1)))
        rv.addWidget(self.spec_view, 1)

        # keep the range fields in sync with the view; autoscale y when x changes
        self.p_spec.sigRangeChanged.connect(self._sync_fields)
        self.p_spec.vb.sigXRangeChanged.connect(self._on_x_range_changed)
        self.p_spec.vb.sigRangeChangedManually.connect(self._on_manual_range)

        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        self.setCentralWidget(splitter)
        self.status = self.statusBar()

    def _build_toolbar(self) -> QtWidgets.QHBoxLayout:
        def field(tip):
            e = QtWidgets.QLineEdit()
            e.setFixedWidth(86)
            e.setToolTip(tip + " (press Enter to apply)")
            return e

        self.x_lo, self.x_hi = field("x min (Å)"), field("x max (Å)")
        self.y_lo, self.y_hi = field("y min"), field("y max")
        for e in (self.x_lo, self.x_hi):
            e.editingFinished.connect(lambda: self._apply_range(0))
        for e in (self.y_lo, self.y_hi):
            e.editingFinished.connect(lambda: self._apply_range(1))

        self.auto_y = QtWidgets.QCheckBox("Auto y")
        self.auto_y.setChecked(True)
        self.auto_y.setToolTip(
            "On: y range is refitted to the spectrum whenever the spaxel or the\n"
            "x range changes. Off: the y range stays where you put it.\n"
            "Editing the y fields or zooming on the y axis turns it off.")
        self.auto_y.toggled.connect(self._on_auto_y_toggled)

        reset = QtWidgets.QPushButton("Reset view")
        reset.setToolTip("Zoom x to the fit window and re-enable auto y")
        reset.clicked.connect(self._reset_view)

        info = QtWidgets.QPushButton("Fit info…")
        info.setToolTip("Show all fit information for the selected spaxel (Ctrl+I)")
        info.clicked.connect(self._show_info)

        lay = QtWidgets.QHBoxLayout()
        lay.addWidget(QtWidgets.QLabel("x:"))
        lay.addWidget(self.x_lo)
        lay.addWidget(QtWidgets.QLabel("–"))
        lay.addWidget(self.x_hi)
        lay.addSpacing(12)
        lay.addWidget(QtWidgets.QLabel("y:"))
        lay.addWidget(self.y_lo)
        lay.addWidget(QtWidgets.QLabel("–"))
        lay.addWidget(self.y_hi)
        lay.addSpacing(12)
        lay.addWidget(self.auto_y)
        lay.addWidget(reset)
        lay.addStretch(1)
        lay.addWidget(info)
        return lay

    def _build_menu(self):
        act = QtGui.QAction("&Open fit result…", self)
        act.setShortcut("Ctrl+O")
        act.triggered.connect(self._open_dialog)
        self.menuBar().addMenu("&File").addAction(act)
        act2 = QtGui.QAction("&Fit information…", self)
        act2.setShortcut("Ctrl+I")
        act2.triggered.connect(self._show_info)
        self.menuBar().addMenu("&View").addAction(act2)

    # --------------------------------------------------------- loading
    def _open_dialog(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open IFSCube line-fit output", "", "FITS (*.fits *.fits.gz)")
        if fn:
            self.open_file(fn)

    def open_file(self, path: str):
        try:
            res = adapter.load(path)
        except Exception as exc:  # show any adapter problem to the user
            QtWidgets.QMessageBox.critical(self, "Could not open file", str(exc))
            return
        self.result = res
        self.setWindowTitle(f"IFU fit viewer — {res.object_name} ({Path(path).name})")

        # one curve per line component
        for c in self.c_comps:
            self.p_spec.removeItem(c)
            self.p_spec.legend.removeItem(c)
        self.c_comps = []
        for i, name in enumerate(res.features):
            col = COMPONENT_COLORS[i % len(COMPONENT_COLORS)]
            self.c_comps.append(self.p_spec.plot(
                pen=pg.mkPen(col, width=1.4), name=name, connect="finite"))

        for r in self.cont_regions:
            self.p_spec.removeItem(r)
        self.cont_regions = []
        for lo, hi in res.continuum_windows():
            r = pg.LinearRegionItem(
                (lo, hi), movable=False, pen=pg.mkPen(None),
                brush=pg.mkBrush(255, 183, 3, 28))
            r.setZValue(-10)
            self.p_spec.addItem(r, ignoreBounds=True)
            self.cont_regions.append(r)

        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        for m in res.maps:
            self.map_combo.addItem(m.label)
        self.map_combo.blockSignals(False)
        # default map: flux of the first line, if present
        pref = next((i for i, m in enumerate(res.maps) if "flux (model)" in m.label), 0)
        self.map_combo.setCurrentIndex(pref)
        self._on_map_changed(pref)

        # start on the brightest valid spaxel of the current map
        d = res.maps[pref].data
        if np.isfinite(d).any():
            self.sel = tuple(int(i) for i in np.unravel_index(np.nanargmax(d), d.shape))
        self._update_spectrum()
        self._reset_view()  # a new file gets a fresh view
        if res.warnings:
            self.status.showMessage("  |  ".join(res.warnings), 8000)

    # ------------------------------------------------------------ map
    def _on_map_changed(self, idx: int):
        if self.result is None or idx < 0:
            return
        m = self.result.maps[idx]
        d = m.data
        self.img.setImage(d, autoLevels=False)
        ny, nx = d.shape
        self.img.setRect(QtCore.QRectF(0, 0, nx, ny))  # pixel (col,row) -> [col,col+1]
        if np.isfinite(d).any():
            lo, hi = np.nanpercentile(d, [1, 99])
            if lo == hi:
                lo, hi = np.nanmin(d), np.nanmax(d) + 1e-30
            self.cbar.setLevels((lo, hi))
        self.map_plot.setTitle(f"{m.label}" + (f"  [{m.unit}]" if m.unit else ""))
        self.map_plot.setRange(xRange=(0, nx), yRange=(0, ny), padding=0.02)

    def _spaxel_at(self, scene_pos):
        vb = self.map_plot.vb
        if not self.map_plot.sceneBoundingRect().contains(scene_pos):
            return None
        p = vb.mapSceneToView(scene_pos)
        col, row = int(np.floor(p.x())), int(np.floor(p.y()))
        ny, nx = self.result.shape
        return (row, col) if 0 <= row < ny and 0 <= col < nx else None

    def _on_map_click(self, ev):
        if self.result is None or ev.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        sp = self._spaxel_at(ev.scenePos())
        if sp is not None:
            self.sel = sp
            self._update_spectrum()

    def _on_map_hover(self, pos):
        if self.result is None:
            return
        sp = self._spaxel_at(pos)
        if sp is None:
            self.hover_label.setText(" ")
            return
        row, col = sp
        v = self.result.maps[self.map_combo.currentIndex()].data[row, col]
        txt = "masked" if not np.isfinite(v) else f"{v:.4g}"
        self.hover_label.setText(f"x={col}  y={row}   value: {txt}")

    # ------------------------------------------------------- spectrum
    def _update_spectrum(self):
        """Redraw curves for the selected spaxel. The zoom is NOT touched,
        except for y when 'Auto y' is on."""
        res = self.result
        row, col = self.sel
        self.marker.setData([col + 0.5], [row + 0.5])
        w = res.wave
        if not res.is_valid(row, col):
            for c in (self.c_data, self.c_cont, self.c_model, self.c_res, *self.c_comps):
                c.setData([], [])
            self.p_spec.setTitle(f"spaxel (x={col}, y={row}): masked / not fitted")
            self._refresh_info()
            return

        s = res.spectrum(row, col)
        self.c_data.setData(w, s["data"])
        self.c_cont.setData(w, s["continuum"], connect="finite")
        self.c_model.setData(w, s["model"], connect="finite")
        self.c_res.setData(w, s["residual"], connect="finite")
        comps = res.components(row, col)
        window_mask = np.isfinite(s["model"])
        for curve, name in zip(self.c_comps, res.features):
            y = comps.get(name)
            if y is None:
                curve.setData([], [])
            else:
                curve.setData(w, np.where(window_mask, y, np.nan), connect="finite")

        win = res.fit_window(row, col)
        if win:
            self.fit_region.setRegion(win)
        if self.auto_y.isChecked():
            self._autoscale_y()

        chi = next((m.data[row, col] for m in res.maps if m.key == "RED_CHI"), np.nan)
        self.p_spec.setTitle(f"spaxel (x={col}, y={row})   reduced χ² = {chi:.3g}")
        self._refresh_info()

    # --------------------------------------------------- view control
    def _autoscale_y(self):
        """Fit y to the model (or data percentiles) inside the visible x range."""
        res = self.result
        if res is None:
            return
        row, col = self.sel
        if not res.is_valid(row, col):
            return
        s = res.spectrum(row, col)
        x0, x1 = self.p_spec.viewRange()[0]
        vis = (res.wave >= x0) & (res.wave <= x1)
        m = s["model"][vis]
        m = m[np.isfinite(m)]
        d = s["data"][vis]
        d = d[np.isfinite(d)]
        if m.size:
            top, bot = m.max(), m.min()
            if d.size:
                top = max(top, np.percentile(d, 99.5))
                bot = min(bot, np.percentile(d, 1))
        elif d.size:
            top, bot = np.percentile(d, 99), np.percentile(d, 1)
        else:
            return
        pad = 0.08 * (top - bot) if top > bot else (abs(top) or 1.0) * 0.1
        self.p_spec.setYRange(bot - pad, top + pad, padding=0)

    def _reset_view(self):
        if self.result is None:
            return
        win = self.result.fit_window(*self.sel)
        if win:
            self.p_spec.setXRange(win[0] - 20, win[1] + 20, padding=0)
        self.auto_y.setChecked(True)
        self._autoscale_y()

    def _on_auto_y_toggled(self, on: bool):
        if on:
            self._autoscale_y()

    def _on_x_range_changed(self, *_):
        if self.auto_y.isChecked():
            self._autoscale_y()

    def _on_manual_range(self, mask):
        # user zoomed/panned on the y axis only -> they want manual y
        try:
            if mask[1] and not mask[0]:
                self.auto_y.setChecked(False)
        except (TypeError, IndexError):
            pass

    def _sync_fields(self, *_, force: bool = False):
        (x0, x1), (y0, y1) = self.p_spec.viewRange()
        for e, v in ((self.x_lo, x0), (self.x_hi, x1), (self.y_lo, y0), (self.y_hi, y1)):
            if force or not e.hasFocus():
                t = f"{v:.6g}"
                e.setText(t)
                self._synced[e] = t

    def _apply_range(self, axis: int):
        lo_e, hi_e = (self.x_lo, self.x_hi) if axis == 0 else (self.y_lo, self.y_hi)
        if (lo_e.text() == self._synced.get(lo_e)
                and hi_e.text() == self._synced.get(hi_e)):
            return  # nothing was edited
        try:
            lo, hi = float(lo_e.text()), float(hi_e.text())
        except ValueError:
            lo = hi = float("nan")
        if not lo < hi:  # also catches NaN
            self._sync_fields(force=True)
            self.status.showMessage("Invalid range: need numbers with min < max.", 4000)
            return
        if axis == 0:
            self.p_spec.setXRange(lo, hi, padding=0)
        else:
            self.auto_y.setChecked(False)
            self.p_spec.setYRange(lo, hi, padding=0)
        self._sync_fields(force=True)

    # ------------------------------------------------------ fit info
    def _show_info(self):
        if self.result is None:
            return
        self._refresh_info(force=True)
        self.info_dlg.show()
        self.info_dlg.raise_()
        self.info_dlg.activateWindow()

    def _refresh_info(self, force: bool = False):
        if self.result is not None and (force or self.info_dlg.isVisible()):
            self.info_dlg.update_info(self.result.fit_info(*self.sel))


def main(argv: list[str] | None = None):
    argv = list(sys.argv if argv is None else argv)
    app = pg.mkQApp("IFU fit viewer")
    win = MainWindow(argv[1] if len(argv) > 1 else None)
    win.show()
    return app.exec()
