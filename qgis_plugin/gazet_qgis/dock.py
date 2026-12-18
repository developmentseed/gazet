"""The Gazet dock, zap style: a prompt at the top, the layers to use (query mode only), and below it what the model
decides, filled in step by step while a request runs. Every result is a layer or a selection, and Undo takes it back.
There is nothing to tune and nothing to edit: when the model cannot do it, doing it by hand in QGIS is better."""
from __future__ import annotations

import html
import traceback

from qgis.core import Qgis, QgsApplication, QgsMapLayerType, QgsMessageLog, QgsProject, QgsTask
from qgis.PyQt import sip
from qgis.PyQt.QtCore import Qt, QTimer, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QTabBar,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .runtime import LATEST

GEOCODE_HELP = (
    "Describe an area: countries, regions and smaller admin areas worldwide, and natural features (seas, rivers, "
    "lakes, ranges, basins), with buffers, unions, halves and relations such as “touches” or “inside”. "
    "Not addresses or points of interest."
)
SQL_HELP = (
    "Ask about the layers ticked below: filters, joins, distances, areas, counts and sums per group. The answer is "
    "a new layer, or a selection you can edit. A small model: check the result."
)
GEOCODE_EXAMPLE = "e.g. regions of Peru that touch the Pacific Ocean"
SQL_EXAMPLE = "e.g. countries crossed by the Danube"


def result_warnings(res) -> str:
    """Signs that a query ran but is probably wrong: no rows, or a number column that is all NaN or NULL."""
    if not res.rows:
        return "No rows came back: the names in the question may be spelled differently in the data."
    bad = []
    for i, (name, typ) in enumerate(res.columns):
        if typ.startswith(("DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "INTEGER", "HUGEINT")):
            if all(r[i] is None or r[i] != r[i] for r in res.rows):  # r != r: NaN
                bad.append(name)
    if bad:
        return f"{', '.join(bad)} is empty in every row, so the answer is probably wrong."
    return ""


class Dock(QDockWidget):
    log_line = pyqtSignal(str)  # downloads and model starts, from any thread
    step = pyqtSignal(str, str)  # (kind, text) from the pipeline, from the task thread

    def __init__(self, plugin, parent=None):
        super().__init__("Gazet", parent)
        self.plugin = plugin
        self.setObjectName("GazetDock")
        self.history: list[tuple[str, object]] = []  # (request, layer id or ("select", layer id, previous ids))
        self.busy = False
        self.log_line.connect(lambda line: self._say(line, "note"))
        self.step.connect(self._on_step)

        root = QWidget()
        lay = QVBoxLayout(root)
        self.mode = QTabBar()
        self.mode.addTab("Find an area")
        self.mode.addTab("Query layers")
        self.mode.setExpanding(True)
        self.mode.currentChanged.connect(self._mode_changed)
        lay.addWidget(self.mode)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setStyleSheet("color: palette(mid);")
        lay.addWidget(self.help)

        self.prompt = QPlainTextEdit()
        self.prompt.setMaximumHeight(64)
        lay.addWidget(self.prompt)
        row = QHBoxLayout()
        self.go = QPushButton("Zap")
        self.go.setDefault(True)
        self.go.clicked.connect(self.run)
        self.undo = QPushButton("Undo")
        self.undo.setToolTip("Take back the last result")
        self.undo.setEnabled(False)
        self.undo.clicked.connect(self.undo_last)
        row.addWidget(self.go, 1)
        row.addWidget(self.undo)
        lay.addLayout(row)

        # query mode only: which layers, and what to do with the answer
        self.query_box = QWidget()
        q = QVBoxLayout(self.query_box)
        q.setContentsMargins(0, 0, 0, 0)
        q.addWidget(QLabel("Layers to include"))
        self.layers = QListWidget()
        self.layers.setMaximumHeight(110)
        q.addWidget(self.layers)
        out = QHBoxLayout()
        out.addWidget(QLabel("Answer as"))
        self.output = QComboBox()
        out.addWidget(self.output, 1)
        q.addLayout(out)
        lay.addWidget(self.query_box)

        # what the model decided, shown once a request starts
        self.panel = QTextBrowser()
        self.panel.setVisible(False)
        lay.addWidget(self.panel, 1)
        self.hist = QListWidget()
        self.hist.setMaximumHeight(80)
        self.hist.setVisible(False)
        lay.addWidget(self.hist)
        lay.addStretch(0)
        self.setWidget(root)

        self.refresh_layers()
        QgsProject.instance().layersAdded.connect(self._on_layers_changed)
        QgsProject.instance().layersRemoved.connect(self._on_layers_changed)
        QgsApplication.instance().aboutToQuit.connect(self.cleanup)
        self._mode_changed(0)

    # ── layout ───────────────────────────────────────────────────────────────

    def _mode_changed(self, idx: int) -> None:
        self.help.setText(GEOCODE_HELP if idx == 0 else SQL_HELP)
        self.prompt.setPlaceholderText(GEOCODE_EXAMPLE if idx == 0 else SQL_EXAMPLE)
        self.query_box.setVisible(idx == 1)

    def _on_layers_changed(self, _=None) -> None:
        # Later, not now: during a removal (and when QGIS clears the project on exit) the layers are being deleted.
        QTimer.singleShot(0, self._refresh_if_alive)

    def _refresh_if_alive(self) -> None:
        if not sip.isdeleted(self) and not sip.isdeleted(self.layers):
            self.refresh_layers()

    def cleanup(self) -> None:
        """Disconnect from the project before the widgets go (QGIS outlives the plugin)."""
        for sig in (QgsProject.instance().layersAdded, QgsProject.instance().layersRemoved):
            try:
                sig.disconnect(self._on_layers_changed)
            except TypeError:
                pass

    def refresh_layers(self) -> None:
        checked = {self.layers.item(i).data(Qt.ItemDataRole.UserRole)
                   for i in range(self.layers.count())
                   if self.layers.item(i).checkState() == Qt.CheckState.Checked}
        current_out = self.output.currentData()
        self.layers.clear()
        self.output.clear()
        self.output.addItem("a new layer", None)
        for layer in QgsProject.instance().mapLayers().values():
            if layer.type() != QgsMapLayerType.VectorLayer:
                continue
            it = QListWidgetItem(layer.name())
            it.setToolTip(f"{layer.featureCount()} features, {layer.crs().authid()}")
            it.setData(Qt.ItemDataRole.UserRole, layer.id())
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if layer.id() in checked else Qt.CheckState.Unchecked)
            self.layers.addItem(it)
            if layer.isSpatial():
                self.output.addItem(f"a selection in {layer.name()}", layer.id())
        self.output.setCurrentIndex(max(self.output.findData(current_out), 0))

    # ── the panel ────────────────────────────────────────────────────────────

    def _say(self, text: str, style: str = "step") -> None:
        """Append one line to the panel. Styles: step, note (grey), code, done (bold), warn, error."""
        self.panel.setVisible(True)
        t = html.escape(text)
        self.panel.append({
            "step": f"<p>{t}</p>",
            "note": f"<p style='color:gray'>{t}</p>",
            "code": f"<pre style='background:rgba(127,127,127,0.12)'>{t}</pre>",
            "done": f"<p><b>{t}</b></p>",
            "warn": f"<p style='color:#b36b00'>{t}</p>",
            "error": f"<p style='color:#b00'>{t}</p>",
        }[style])
        QgsMessageLog.logMessage(text, "Gazet", Qgis.MessageLevel.Info)

    def _on_step(self, kind: str, text: str) -> None:
        if kind == "places":
            self._say(f"Places: {text}")
        elif kind == "plan":
            self._say(text, "done")
        elif kind == "geometry":
            self._say(text + "…", "note")
        elif kind == "sql":
            self._say("SQL:", "note")
            self._say(text, "code")
        elif kind == "error":
            self._say(f"DuckDB: {text}. The model is fixing the query…", "warn")
        elif kind == "repair":
            self._say(text, "code")

    # ── running ──────────────────────────────────────────────────────────────

    def _start(self, desc: str, fn, done) -> None:
        self.busy = True
        self.go.setEnabled(False)

        def finished(exception, result=None):
            self.busy = False
            self.go.setEnabled(True)
            if exception is not None:
                self._fail(exception)
                return
            try:
                done(result)
            except Exception as e:  # noqa: BLE001
                self._fail(e)

        task = QgsTask.fromFunction(desc, lambda task: fn(), on_finished=finished)
        self._task = task  # keep a reference while it runs
        QgsApplication.taskManager().addTask(task)

    def _fail(self, e: Exception) -> None:
        from .sqlmode import QueryFailed

        if isinstance(e, QueryFailed):
            self._say(f"The query still fails ({e}). This one is better done by hand.", "error")
        else:
            self._say(f"Failed: {e}", "error")
        QgsMessageLog.logMessage("".join(traceback.format_exception(e)), "Gazet", Qgis.MessageLevel.Warning)

    def run(self) -> None:
        text = self.prompt.toPlainText().strip()
        if not text or self.busy:
            return
        self.panel.clear()
        if self.mode.currentIndex() == 0:
            self._run_geocode(text)
        else:
            self._run_sql(text)

    def _run_geocode(self, query: str) -> None:
        self._say("Reading the request…", "note")

        def fn():
            p = self.plugin
            return p.geocoder().run(p.runtime.server(LATEST["geocode"]), query, on_step=self.step.emit)

        self._start(f"Gazet: {query}", fn, lambda r: self._geocode_done(r))

    def _geocode_done(self, r) -> None:
        from .qgis_io import add_layer, result_layer

        if not r.rows:
            self._say("The plan found no area. Try naming the place differently.", "warn")
            return
        cols = [(c, "VARCHAR") for c in r.columns] + [("geometry", "GEOMETRY")]
        layer = result_layer(r.query[:60], cols, r.rows, "geometry", "EPSG:4326")
        layer.setAttribution("© Overture Maps Foundation (ODbL), Natural Earth")
        add_layer(layer)
        self._remember(r.query, layer.id(), f"{len(r.rows)} features")
        canvas = self.plugin.iface.mapCanvas()
        canvas.setExtent(canvas.mapSettings().layerExtentToOutputExtent(layer, layer.extent()))
        canvas.refresh()
        self._say(f"Added “{layer.name()}” ({len(r.rows)} feature{'s' * (len(r.rows) != 1)}).", "done")

    def _checked_layers(self):
        out = []
        for i in range(self.layers.count()):
            it = self.layers.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                layer = QgsProject.instance().mapLayer(it.data(Qt.ItemDataRole.UserRole))
                if layer:
                    out.append(layer)
        return out

    def _run_sql(self, question: str) -> None:
        layers = self._checked_layers()
        if not layers:
            self._say("Tick the layers the question is about.", "warn")
            return
        select_in = self.output.currentData()
        self._say(f"Reading {', '.join(lyr.name() for lyr in layers)}…", "note")
        try:
            tables = [self.plugin.register_layer(layer) for layer in layers]  # main thread: reads features
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return
        eng = self.plugin.sql_engine()
        select_table = next((t.name for t in eng.tables.values() if t.layer_id == select_in), None)
        self._say("Writing SQL…", "note")

        def fn():
            p = self.plugin
            res = p.sql_engine().ask(p.runtime.server(LATEST["sql"]), [t.name for t in tables], question,
                                     on_step=self.step.emit)
            fids = p.sql_engine().matching_fids(res.sql, select_table) if select_table and res.rows else None
            return res, fids

        self._start(f"Gazet: {question[:40]}", fn, lambda r: self._sql_done(question, select_in, *r))

    def _sql_done(self, question: str, select_in, res, fids) -> None:
        from .qgis_io import add_layer, result_layer

        warn = result_warnings(res)
        if warn:
            self._say(warn, "warn")
        if not res.rows:
            return
        if select_in:
            layer = QgsProject.instance().mapLayer(select_in)
            before = layer.selectedFeatureIds()
            layer.selectByIds(fids or [])
            self._remember(question, ("select", layer.id(), before), f"selected {len(fids or [])} in {layer.name()}")
            self._say(f"Selected {len(fids or [])} features in “{layer.name()}”.", "done")
            return
        crs = res.crs
        if res.geom_col and not crs:
            crs = next(iter({t.crs for t in self.plugin.sql_engine().tables.values()}), "EPSG:4326")
        layer = result_layer(question[:60], res.columns, res.rows, res.geom_col, crs)
        add_layer(layer)
        kind = "features" if res.geom_col else "rows (a table: open its attribute table)"
        self._remember(question, layer.id(), f"{len(res.rows)} {kind.split(' ')[0]}")
        more = ", first 100,000" if res.truncated else ""
        self._say(f"Added “{layer.name()}” ({len(res.rows)} {kind}{more}).", "done")

    # ── history and undo ─────────────────────────────────────────────────────

    def _remember(self, request: str, what, summary: str) -> None:
        self.history.append((request, what))
        self.hist.insertItem(0, f"{request}  →  {summary}")
        self.hist.setVisible(True)
        self.undo.setEnabled(True)

    def undo_last(self) -> None:
        if not self.history:
            return
        request, what = self.history.pop()
        if isinstance(what, tuple):  # a selection: put the previous one back
            _, layer_id, before = what
            layer = QgsProject.instance().mapLayer(layer_id)
            if layer:
                layer.selectByIds(before)
        elif what and QgsProject.instance().mapLayer(what):
            QgsProject.instance().removeMapLayer(what)
        self.hist.takeItem(0)
        self.hist.setVisible(bool(self.history))
        self.undo.setEnabled(bool(self.history))
        self._say(f"Undid “{request}”.", "note")
