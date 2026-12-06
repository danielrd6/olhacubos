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


_SPECTRAL = ["#9e0142", "#d53e4f", "#f46d43", "#fdae61", "#fee08b", "#ffffbf",
             "#e6f598", "#abdda4", "#66c2a5", "#3288bd", "#5e4fa2"]  # ColorBrewer


def _colormaps() -> dict[str, pg.ColorMap]:
    """The selectable colormaps. 'Spectral_r' is built from the ColorBrewer
    anchors (identical to matplotlib's) so matplotlib is not required."""
    spectral_r = pg.ColorMap(
        np.linspace(0, 1, len(_SPECTRAL)),
        [pg.mkColor(c).getRgb() for c in reversed(_SPECTRAL)])
    return {"magma": pg.colormap.get("magma"), "Spectral_r": spectral_r}


# ======================================================================
class ContrastDialog(QtWidgets.QDialog):
    """Limits, transform and colormap of the parameter map (non-modal).

    The histogram shows the distribution of the map values (in log10 when the
    log transform is on). Drag the shaded region, or either edge, to set the
    limits interactively; bars are coloured as they will appear on the map."""

    NBINS = 40

    def __init__(self, win: "MainWindow"):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Contrast")
        self.setMinimumWidth(380)
        self._syncing = False   # we are moving the region programmatically
        self._dragging = False  # the region is being moved by the user
        self._hist_key = None
        self._hist = None
        self.bars = None

        self.title = QtWidgets.QLabel()
        self.title.setWordWrap(True)

        self.hist = pg.PlotWidget(background=BG)
        self.hist.setFixedHeight(150)
        pi = self.hist.getPlotItem()
        pi.hideAxis("left")
        pi.hideButtons()
        pi.setMenuEnabled(False)
        pi.setMouseEnabled(False, False)
        pi.getAxis("bottom").enableAutoSIPrefix(False)
        self.region = pg.LinearRegionItem(
            movable=True, brush=pg.mkBrush(255, 255, 255, 28),
            pen=pg.mkPen("#ffffff", width=1.5),
            hoverPen=pg.mkPen("#ffd166", width=2.5))
        self.region.setZValue(10)
        pi.addItem(self.region)
        self.region.sigRegionChanged.connect(self._on_region)
        hint = QtWidgets.QLabel("Drag the shaded region or its edges to set the limits.")
        hint.setStyleSheet("color:#7d8590;")

        self.lo, self.hi = QtWidgets.QLineEdit(), QtWidgets.QLineEdit()
        self.transform = QtWidgets.QComboBox()
        self.transform.addItems(["Linear", "Log"])
        self.cmap = QtWidgets.QComboBox()
        self.cmap.addItems(list(win.cmaps))
        self.msg = QtWidgets.QLabel()
        self.msg.setStyleSheet("color:#c0392b;")
        self.msg.setWordWrap(True)

        form = QtWidgets.QFormLayout()
        form.addRow("Minimum", self.lo)
        form.addRow("Maximum", self.hi)
        form.addRow("Transform", self.transform)
        form.addRow("Colormap", self.cmap)

        apply_ = QtWidgets.QPushButton("Apply limits")
        apply_.setDefault(True)  # Enter in a field applies
        auto = QtWidgets.QPushButton("Auto (1–99 %)")
        full = QtWidgets.QPushButton("Min – max")
        row = QtWidgets.QHBoxLayout()
        for btn in (apply_, auto, full):
            row.addWidget(btn)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.title)
        lay.addWidget(self.hist)
        lay.addWidget(hint)
        lay.addLayout(form)
        lay.addLayout(row)
        lay.addWidget(self.msg)

        apply_.clicked.connect(self._apply)
        auto.clicked.connect(lambda: win._reset_limits("auto"))
        full.clicked.connect(lambda: win._reset_limits("minmax"))
        self.transform.currentIndexChanged.connect(lambda i: win._set_log(i == 1))
        self.cmap.currentTextChanged.connect(win._set_cmap)

    # -------------------------------------------------------- input
    def _apply(self):
        try:
            lo, hi = float(self.lo.text()), float(self.hi.text())
        except ValueError:
            lo = hi = float("nan")
        self.msg.setText(self.win._set_limits(lo, hi) or "")

    def _on_region(self):
        if self._syncing:
            return
        a, b = self.region.getRegion()
        lo, hi = (10.0 ** a, 10.0 ** b) if self.win.log_scale else (a, b)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            return  # edges momentarily coincide: ignore until they separate
        self._dragging = True
        try:
            self.msg.setText(self.win._set_limits(lo, hi) or "")
        finally:
            self._dragging = False

    # ------------------------------------------------------- output
    def sync(self, m, lim, log: bool, cmap: str):
        """Show the state of map `m` (a MapSpec) with limits `lim` (data units)."""
        self.title.setText(f"<b>{m.label}</b>")
        widgets = (self.lo, self.hi, self.transform, self.cmap)
        for w in widgets:
            w.blockSignals(True)
        if lim is not None:
            self.lo.setText(f"{lim[0]:.6g}")
            self.hi.setText(f"{lim[1]:.6g}")
        self.transform.setCurrentIndex(1 if log else 0)
        self.cmap.setCurrentText(cmap)
        for w in widgets:
            w.blockSignals(False)
        self._update_hist(m, lim, log, cmap)

    def _update_hist(self, m, lim, log: bool, cmap: str):
        pi = self.hist.getPlotItem()
        pi.setLabel("bottom", "log₁₀(value)" if log else "value")
        if self.bars is not None:
            pi.removeItem(self.bars)
            self.bars = None
        v = m.data[np.isfinite(m.data)]
        if log:
            v = np.log10(v[v > 0])
        if v.size == 0:
            self.region.setVisible(False)
            return
        self.region.setVisible(True)

        key = (m.key, log)
        if key != self._hist_key:  # recompute only when the map or transform changes
            self._hist = np.histogram(v, bins=self.NBINS)
            self._hist_key = key
        counts, edges = self._hist
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]

        t_lim = None
        if lim is not None:
            t_lim = (np.log10(lim[0]), np.log10(lim[1])) if log else lim
            frac = np.clip((centers - t_lim[0]) / (t_lim[1] - t_lim[0]), 0, 1)
        else:
            frac = np.linspace(0, 1, centers.size)
        colors = self.win.cmaps[cmap].map(frac, mode="byte")
        self.bars = pg.BarGraphItem(
            x=centers, height=counts, width=width * 0.92,
            brushes=[pg.mkBrush(*c) for c in colors], pen=pg.mkPen(None))
        pi.addItem(self.bars)

        if self._dragging or t_lim is None:
            return  # don't fight the user's drag or move the view under them
        self._syncing = True
        try:
            self.region.setRegion(t_lim)
            x0, x1 = min(v.min(), t_lim[0]), max(v.max(), t_lim[1])
            pi.setXRange(x0, x1, padding=0.06)
            pi.setYRange(0, counts.max() * 1.1, padding=0)
        finally:
            self._syncing = False


def _magnifier_icon(color) -> QtGui.QIcon:
    """A magnifying-glass icon drawn in `color` (so it follows the Qt theme)."""
    pm = QtGui.QPixmap(48, 48)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    pen = QtGui.QPen(color, 5)
    pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawEllipse(QtCore.QRectF(6, 6, 26, 26))
    p.drawLine(QtCore.QPointF(29, 29), QtCore.QPointF(42, 42))
    p.end()
    return QtGui.QIcon(pm)


class SpectrumViewBox(pg.ViewBox):
    """ViewBox with an optional 'select an x range by dragging' mode.

    While `zoom_select` is True, a left-button drag draws a translucent band
    (live preview) and emits `sigXZoomed(lo, hi)` on release. Everything else
    (pan, wheel zoom, right-drag axis scaling) keeps the default behaviour."""

    sigXZoomed = QtCore.Signal(float, float)
    MIN_DRAG_PX = 4  # smaller drags count as a click and select nothing

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.zoom_select = False
        self._band = None

    def mouseDragEvent(self, ev, axis=None):
        if not (self.zoom_select and ev.button() == QtCore.Qt.MouseButton.LeftButton):
            return super().mouseDragEvent(ev, axis)
        ev.accept()
        x0 = self.mapToView(ev.buttonDownPos()).x()
        x1 = self.mapToView(ev.pos()).x()
        if ev.isStart():
            self._band = pg.LinearRegionItem(
                (x0, x1), movable=False, pen=pg.mkPen("#7aa2ff", width=1.5),
                brush=pg.mkBrush(122, 162, 255, 70))
            self._band.setZValue(100)
            self.addItem(self._band, ignoreBounds=True)
        if self._band is not None:
            self._band.setRegion((x0, x1))
        if ev.isFinish():
            moved = abs(ev.pos().x() - ev.buttonDownPos().x())
            self.cancel_selection()
            if moved >= self.MIN_DRAG_PX and x0 != x1:
                self.sigXZoomed.emit(min(x0, x1), max(x0, x1))

    def cancel_selection(self):
        if self._band is not None:
            self.removeItem(self._band)
            self._band = None


# ======================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, path: str | None = None):
        super().__init__()
        self.setWindowTitle("IFU fit viewer")
        self.resize(1400, 760)
        self.result: adapter.FitResult | None = None
        self.sel = (0, 0)     # (row, col) shown in the spectrum panel
        self.pinned = (0, 0)  # (row, col) last clicked; hover previews return to it
        self._synced: dict[QtWidgets.QLineEdit, str] = {}
        self.cmaps = _colormaps()
        self.cmap_name = "magma"
        self.log_scale = False
        self._limits: dict[str, tuple[float, float]] = {}  # manual limits per map
        self.info_dlg = FitInfoDialog(self)

        self._build_ui()
        self.contrast_dlg = ContrastDialog(self)
        self._build_menu()
        shortcut_cls = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
        self._esc = shortcut_cls(QtGui.QKeySequence("Esc"), self)
        self._esc.activated.connect(lambda: self.zoom_btn.setChecked(False))
        # Arrow keys step the selection (Up = +y, as the map is drawn with y upward).
        # Window-level shortcuts, so they work whatever widget has the focus (e.g. a
        # combo box that would otherwise change its item); text fields keep their own
        # arrow-key behaviour because they claim those keys first.
        self._arrows = []
        for key, step in (("Left", (0, -1)), ("Right", (0, 1)),
                          ("Up", (1, 0)), ("Down", (-1, 0))):
            sc = shortcut_cls(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda st=step: self._step_spaxel(*st))
            self._arrows.append(sc)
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
        self.hover_btn = QtWidgets.QPushButton("Hover")
        self.hover_btn.setCheckable(True)
        self.hover_btn.setToolTip(
            "Preview spectra by hovering over the map.\n"
            "Click a spaxel to pin it; moving off the map returns to the pinned one.")
        self.hover_btn.toggled.connect(self._on_hover_toggled)
        contrast_btn = QtWidgets.QPushButton("Contrast…")
        contrast_btn.setToolTip("Limits, log/linear transform and colormap (Ctrl+K)")
        contrast_btn.clicked.connect(self._show_contrast)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.map_combo, 1)
        top.addWidget(self.hover_btn)
        top.addWidget(contrast_btn)
        lv.addLayout(top)

        self.map_view = pg.GraphicsLayoutWidget()
        self.map_plot = self.map_view.addPlot()
        self.map_plot.setAspectLocked(True)
        self.map_plot.setLabel("bottom", "x (spaxel)")
        self.map_plot.setLabel("left", "y (spaxel)")
        self.img = pg.ImageItem()
        self.map_plot.addItem(self.img)
        # display-only: its built-in handles snap to a fixed step, which is useless
        # for fluxes ~1e-15; limits are set through the Contrast dialog instead
        self.cbar = pg.ColorBarItem(colorMap=self.cmaps[self.cmap_name],
                                    interactive=False, width=14)
        self.cbar.setImageItem(self.img, insert_in=self.map_plot)
        self.pin_marker = pg.ScatterPlotItem(  # pinned spaxel while previewing another
            size=18, symbol="s", brush=None,
            pen=pg.mkPen((255, 255, 255, 130), width=1.5,
                         style=QtCore.Qt.PenStyle.DashLine))
        self.map_plot.addItem(self.pin_marker)
        self.marker = pg.ScatterPlotItem(
            size=18, symbol="s", pen=pg.mkPen("#ffffff", width=2), brush=None)
        self.map_plot.addItem(self.marker)
        self.map_view.viewport().installEventFilter(self)  # to catch the mouse leaving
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
        self.p_spec = self.spec_view.addPlot(row=0, col=0, viewBox=SpectrumViewBox())
        self.p_res = self.spec_view.addPlot(row=1, col=0, viewBox=SpectrumViewBox())
        for p in (self.p_spec, self.p_res):
            p.vb.sigXZoomed.connect(self._on_zoom_selected)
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

        self.zoom_btn = QtWidgets.QToolButton()
        self.zoom_btn.setCheckable(True)
        self.zoom_btn.setIcon(_magnifier_icon(self.palette().buttonText().color()))
        self.zoom_btn.setIconSize(QtCore.QSize(18, 18))
        self.zoom_btn.setToolTip(
            "Zoom: click, then drag on the spectrum to choose an x range.\n"
            "Esc cancels. 'Reset view' restores the fit window.")
        self.zoom_btn.toggled.connect(self._on_zoom_toggled)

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
        lay.addWidget(self.zoom_btn)
        lay.addSpacing(8)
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
        view = self.menuBar().addMenu("&View")
        view.addAction(act2)
        act3 = QtGui.QAction("&Contrast…", self)
        act3.setShortcut("Ctrl+K")
        act3.triggered.connect(self._show_contrast)
        view.addAction(act3)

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
        self.pinned = self.sel
        self._update_spectrum()
        self._reset_view()  # a new file gets a fresh view
        if res.warnings:
            self.status.showMessage("  |  ".join(res.warnings), 8000)

    # ------------------------------------------------------------ map
    def _on_map_changed(self, idx: int):
        if self.result is None or idx < 0:
            return
        self._render_map()
        ny, nx = self.result.maps[idx].data.shape
        self.map_plot.setRange(xRange=(0, nx), yRange=(0, ny), padding=0.02)

    # ------------------------------------------------------- contrast
    def _current_map(self):
        if self.result is None:
            return None
        i = self.map_combo.currentIndex()
        return self.result.maps[i] if i >= 0 else None

    def _values(self, d: np.ndarray) -> np.ndarray:
        v = d[np.isfinite(d)]
        return v[v > 0] if self.log_scale else v

    def _span(self, lo: float, hi: float) -> tuple[float, float]:
        if lo < hi:
            return float(lo), float(hi)
        if self.log_scale:
            return lo / 2, hi * 2
        pad = abs(lo) * 0.1 or 1.0
        return lo - pad, hi + pad

    def _auto_limits(self, d: np.ndarray):
        v = self._values(d)
        if v.size == 0:
            return None
        lo, hi = np.percentile(v, [1, 99])
        if not lo < hi:
            lo, hi = v.min(), v.max()
        return self._span(lo, hi)

    def _current_limits(self, m: adapter.MapSpec):
        return self._limits.get(m.key) or self._auto_limits(m.data)

    def _render_map(self):
        m = self._current_map()
        if m is None:
            return
        d = m.data
        if self.log_scale:
            with np.errstate(invalid="ignore", divide="ignore"):
                disp = np.where(d > 0, np.log10(np.where(d > 0, d, 1.0)), np.nan)
        else:
            disp = d
        ny, nx = d.shape
        self.img.setImage(disp, autoLevels=False)
        self.img.setRect(QtCore.QRectF(0, 0, nx, ny))  # pixel (col,row) -> [col,col+1]

        lim = self._current_limits(m)
        self.cbar.axis.setLogMode(self.log_scale)  # ticks labelled in data units
        self.cbar.setColorMap(self.cmaps[self.cmap_name])
        if lim is not None:
            lv = (np.log10(lim[0]), np.log10(lim[1])) if self.log_scale else lim
            self.cbar.setLevels(lv)
        self.map_plot.setTitle(f"{m.label}" + (f"  [{m.unit}]" if m.unit else "")
                               + ("  (log)" if self.log_scale else ""))
        self.contrast_dlg.sync(m, lim, self.log_scale, self.cmap_name)

    def _set_limits(self, lo: float, hi: float) -> str | None:
        """Apply manual limits (data units). Returns an error message or None."""
        m = self._current_map()
        if m is None:
            return None
        if not (np.isfinite(lo) and np.isfinite(hi)):
            err = "Enter two numbers."
        elif not lo < hi:
            err = "Minimum must be smaller than maximum."
        elif self.log_scale and lo <= 0:
            err = "Log scale needs a positive minimum."
        else:
            self._limits[m.key] = (lo, hi)
            self._render_map()
            return None
        self.contrast_dlg.sync(m, self._current_limits(m),
                               self.log_scale, self.cmap_name)
        return err

    def _reset_limits(self, how: str):
        m = self._current_map()
        if m is None:
            return
        if how == "auto":
            self._limits.pop(m.key, None)
        else:
            v = self._values(m.data)
            if v.size:
                self._limits[m.key] = self._span(v.min(), v.max())
        self.contrast_dlg.msg.setText("")
        self._render_map()

    def _set_log(self, on: bool):
        self.log_scale = on
        if on:  # manual limits that make no sense on a log scale are dropped
            for k, (lo, hi) in list(self._limits.items()):
                if lo <= 0:
                    del self._limits[k]
        self.contrast_dlg.msg.setText("")
        self._render_map()

    def _set_cmap(self, name: str):
        if name in self.cmaps:
            self.cmap_name = name
            self._render_map()

    def _show_contrast(self):
        self._render_map()  # refresh the fields
        self.contrast_dlg.show()
        self.contrast_dlg.raise_()
        self.contrast_dlg.activateWindow()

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
            self.sel = self.pinned = sp
            self._update_spectrum()

    def _on_map_hover(self, pos):
        if self.result is None:
            return
        sp = self._spaxel_at(pos)
        if sp is None:
            self.hover_label.setText(" ")
        else:
            row, col = sp
            v = self.result.maps[self.map_combo.currentIndex()].data[row, col]
            txt = "masked" if not np.isfinite(v) else f"{v:.4g}"
            self.hover_label.setText(f"x={col}  y={row}   value: {txt}")
        if self.hover_btn.isChecked():
            self._preview(sp)

    def _preview(self, sp):
        """Show spaxel `sp` (None -> the pinned one) if it is not already shown."""
        target = sp if sp is not None else self.pinned
        if self.result is not None and target != self.sel:
            self.sel = target
            self._update_spectrum()
        else:
            self._update_markers()

    def _on_hover_toggled(self, on: bool):
        if on:
            self.status.showMessage(
                "Hover preview on: hover to preview, click to pin a spaxel.", 5000)
        self._preview(None)  # leaving hover mode returns to the pinned spaxel

    def eventFilter(self, obj, ev):
        if (obj is self.map_view.viewport() and self.hover_btn.isChecked()
                and ev.type() == QtCore.QEvent.Type.Leave):
            self.hover_label.setText(" ")
            self._preview(None)
        return super().eventFilter(obj, ev)

    def _step_spaxel(self, drow: int, dcol: int):
        """Move the selection one spaxel (from the one currently shown) and pin it."""
        if self.result is None:
            return
        ny, nx = self.result.shape
        row, col = self.sel
        new = (min(max(row + drow, 0), ny - 1), min(max(col + dcol, 0), nx - 1))
        self.sel = self.pinned = new
        self._ensure_map_visible(*new)
        self._update_spectrum()

    def _ensure_map_visible(self, row: int, col: int):
        """Pan the map if the spaxel has left the visible area."""
        (x0, x1), (y0, y1) = self.map_plot.viewRange()
        cx, cy = col + 0.5, row + 0.5
        dx = cx - (x1 - 0.5) if cx > x1 - 0.5 else cx - (x0 + 0.5) if cx < x0 + 0.5 else 0
        dy = cy - (y1 - 0.5) if cy > y1 - 0.5 else cy - (y0 + 0.5) if cy < y0 + 0.5 else 0
        if dx or dy:
            self.map_plot.vb.translateBy(x=dx, y=dy)

    def _update_markers(self):
        row, col = self.sel
        self.marker.setData([col + 0.5], [row + 0.5])
        if self.hover_btn.isChecked() and self.sel != self.pinned:
            prow, pcol = self.pinned
            self.pin_marker.setData([pcol + 0.5], [prow + 0.5])
        else:
            self.pin_marker.setData([], [])

    # ------------------------------------------------------- spectrum
    def _update_spectrum(self):
        """Redraw curves for the selected spaxel. The zoom is NOT touched,
        except for y when 'Auto y' is on."""
        res = self.result
        row, col = self.sel
        self._update_markers()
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

    def _on_zoom_toggled(self, on: bool):
        for p in (self.p_spec, self.p_res):
            p.vb.zoom_select = on
            if not on:
                p.vb.cancel_selection()
        if on:
            self.spec_view.setCursor(QtCore.Qt.CursorShape.CrossCursor)
            self.status.showMessage("Zoom: drag on the spectrum to select an x range "
                                    "(Esc to cancel)")
        else:
            self.spec_view.unsetCursor()
            self.status.clearMessage()

    def _on_zoom_selected(self, lo: float, hi: float):
        self.p_spec.setXRange(lo, hi, padding=0)  # auto-y follows via sigXRangeChanged
        self.zoom_btn.setChecked(False)  # one-shot, like a magnifier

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
