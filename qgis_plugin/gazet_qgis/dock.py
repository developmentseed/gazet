"""The Gazet dock: one prompt box, two modes (find an area / query layers), every decision shown, every result a layer."""
from __future__ import annotations

import html
import json
import traceback
from pathlib import Path

from qgis.core import Qgis, QgsApplication, QgsMapLayerType, QgsMessageLog, QgsProject, QgsTask
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .runtime import MODELS

GEOCODE_HELP = (
    "<b>Find an area</b> turns a description into an AOI polygon layer. It knows countries, regions and smaller admin "
    "areas worldwide (Overture divisions) and natural features (Natural Earth: seas, rivers, lakes, ranges, basins). "
    "It can buffer, merge, intersect, subtract, take halves, and filter by relations: "
    "<i>“10 km buffer around Odisha”</i>, <i>“regions of Peru that touch the Pacific Ocean”</i>, "
    "<i>“the part of Ecuador in the Amazon basin”</i>.<br>It does <b>not</b> know addresses, points of interest or "
    "roads, and works best with English place names. Check the candidates it picked: you can untick wrong ones and run again."
)
SQL_HELP = (
    "<b>Query layers</b> writes DuckDB spatial SQL over the layers you tick, runs it read-only and adds the result as a "
    "new layer, or selects the matching features in a layer so you can edit them with the normal QGIS tools. Good at "
    "filters, joins between layers, distances, areas, counts and sums per group, top-N.<br>It is a 0.6B model: about "
    "<b>half to two thirds</b> of answers are fully right on questions about tables it never saw. "
    "<b>Always read the SQL</b>; you can edit it and run it again. When a query fails, the model sees DuckDB's error "
    "and tries again (twice)."
)


def result_warnings(res) -> str:
    """Signs that a query ran but is probably wrong: no rows, or a number column that is all NaN or NULL."""
    if not res.rows:
        return "No rows: check the filter values in the SQL (names are often spelled differently in the data)."
    bad = []
    for i, (name, typ) in enumerate(res.columns):
        if typ.startswith(("DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "INTEGER", "HUGEINT")):
            vals = [r[i] for r in res.rows]
            if all(v is None or v != v for v in vals):  # v != v: NaN
                bad.append(name)
    if bad:
        return (f"{', '.join(bad)} is empty or NaN in every row. On layers in a projected CRS, spheroid functions "
                "(ST_Area_Spheroid, ST_Distance_Sphere) give NaN: use ST_Area / ST_Distance, which are in metres there.")
    return ""


class Dock(QDockWidget):
    log_line = pyqtSignal(str)

    def __init__(self, plugin, parent=None):
        super().__init__("Gazet", parent)
        self.plugin = plugin
        self.setObjectName("GazetDock")
        self.history: list[tuple[str, object]] = []  # (request, layer id or ("select", layer id, previous ids))
        self.busy = False
        self.last_geo = None
        self.log_line.connect(self._append_log)

        root = QWidget()
        lay = QVBoxLayout(root)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._geocode_tab(), "Find an area")
        self.tabs.addTab(self._sql_tab(), "Query layers")
        self.tabs.currentChanged.connect(self._mode_changed)
        lay.addWidget(self.tabs)

        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText("e.g. 10 km buffer around Odisha")
        self.prompt.setMaximumHeight(70)
        lay.addWidget(self.prompt)
        row = QHBoxLayout()
        self.go = QPushButton("Zap")
        self.go.setDefault(True)
        self.go.clicked.connect(self.run)
        self.undo = QPushButton("Undo")
        self.undo.setToolTip("Remove the layer the last request added")
        self.undo.clicked.connect(self.undo_last)
        row.addWidget(self.go, 1)
        row.addWidget(self.undo)
        lay.addLayout(row)

        lay.addWidget(QLabel("What the model decided"))
        self.steps = QTextBrowser()
        self.steps.setOpenExternalLinks(False)
        lay.addWidget(self.steps, 2)

        lay.addWidget(QLabel("History"))
        self.hist = QListWidget()
        self.hist.setMaximumHeight(90)
        lay.addWidget(self.hist)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.setWidget(root)
        self._mode_changed(0)

    # ── tabs ─────────────────────────────────────────────────────────────────

    def _model_box(self, task: str) -> QComboBox:
        box = QComboBox()
        for m in MODELS.values():
            if m.task == task:
                box.addItem(m.label, m.key)
        box.currentIndexChanged.connect(lambda _: self._mode_changed(self.tabs.currentIndex()))
        return box

    def _help(self, lay, text: str) -> QLabel:
        """A one-line summary with a toggle for the full text, so the decision panel keeps the room."""
        short = text.split("<br>")[0].split(". ")[0] + "."
        row = QHBoxLayout()
        label = QLabel(short)
        label.setWordWrap(True)
        toggle = QToolButton()
        toggle.setText("More")
        toggle.setCheckable(True)
        toggle.toggled.connect(lambda on: (label.setText(text if on else short), toggle.setText("Less" if on else "More")))
        row.addWidget(label, 1)
        row.addWidget(toggle, 0, Qt.AlignmentFlag.AlignTop)
        lay.addLayout(row)
        return label

    def _geocode_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.geo_model = self._model_box("geocode")
        lay.addWidget(self.geo_model)
        self.geo_help = self._help(lay, GEOCODE_HELP)
        lay.addWidget(QLabel("Candidates (untick wrong ones, then “Run again with these”)"))
        self.cands = QTableWidget(0, 5)
        self.cands.setHorizontalHeaderLabels(["use", "name", "type", "country", "source"])
        self.cands.setMaximumHeight(150)
        lay.addWidget(self.cands)
        self.rerun = QPushButton("Run again with these candidates")
        self.rerun.clicked.connect(lambda: self.run(reuse_candidates=True))
        self.rerun.setEnabled(False)
        lay.addWidget(self.rerun)
        lay.addWidget(QLabel("Plan (edit the JSON and run it, e.g. to swap an id or change a distance)"))
        self.plan_edit = QPlainTextEdit()
        self.plan_edit.setMaximumHeight(90)
        lay.addWidget(self.plan_edit)
        self.run_plan = QPushButton("Run this plan")
        self.run_plan.setEnabled(False)
        self.run_plan.clicked.connect(lambda: self.run(reuse_candidates=True, own_plan=True))
        lay.addWidget(self.run_plan)
        return w

    def _sql_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.sql_model = self._model_box("sql")
        lay.addWidget(self.sql_model)
        self.sql_help = self._help(lay, SQL_HELP)
        head = QHBoxLayout()
        head.addWidget(QLabel("Layers the model may use"))
        refresh = QPushButton("↻")
        refresh.setMaximumWidth(30)
        refresh.clicked.connect(self.refresh_layers)
        head.addWidget(refresh)
        lay.addLayout(head)
        self.layers = QListWidget()
        self.layers.setMaximumHeight(110)
        lay.addWidget(self.layers)
        out = QHBoxLayout()
        out.addWidget(QLabel("Result:"))
        self.output = QComboBox()
        self.output.addItem("New layer", None)
        out.addWidget(self.output, 1)
        lay.addLayout(out)
        self.use_hints = QCheckBox("Value hints (look up names from the question in the data)")
        self.use_hints.setChecked(True)
        lay.addWidget(self.use_hints)
        lay.addWidget(QLabel("SQL (edit and run again if it is wrong)"))
        self.sql_edit = QPlainTextEdit()
        self.sql_edit.setMaximumHeight(120)
        lay.addWidget(self.sql_edit)
        self.run_sql = QPushButton("Run this SQL")
        self.run_sql.clicked.connect(lambda: self.run(own_sql=True))
        lay.addWidget(self.run_sql)
        self.refresh_layers()
        QgsProject.instance().layersAdded.connect(self._on_layers_changed)
        QgsProject.instance().layersRemoved.connect(self._on_layers_changed)
        return w

    def _on_layers_changed(self, _=None) -> None:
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
        self.layers.clear()
        current_out = self.output.currentData()
        self.output.clear()
        self.output.addItem("New layer", None)
        for layer in QgsProject.instance().mapLayers().values():
            if layer.type() != QgsMapLayerType.VectorLayer:
                continue
            it = QListWidgetItem(f"{layer.name()}  ({layer.featureCount()} features, {layer.crs().authid()})")
            it.setData(Qt.ItemDataRole.UserRole, layer.id())
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if layer.id() in checked else Qt.CheckState.Unchecked)
            self.layers.addItem(it)
            if layer.isSpatial():
                self.output.addItem(f"Select features in {layer.name()}", layer.id())
        i = self.output.findData(current_out)
        self.output.setCurrentIndex(max(i, 0))

    def _mode_changed(self, idx: int) -> None:
        box = self.geo_model if idx == 0 else self.sql_model
        m = MODELS[box.currentData()]
        self.status.setText(f"<small>{html.escape(m.about)}</small>")
        self.prompt.setPlaceholderText(
            "e.g. 10 km buffer around Odisha" if idx == 0 else "e.g. districts with more than 3 schools within 1 km of a river")

    # ── running ──────────────────────────────────────────────────────────────

    def _append_log(self, line: str) -> None:
        self.status.setText(html.escape(line))
        QgsMessageLog.logMessage(line, "Gazet", Qgis.MessageLevel.Info)

    def _start(self, desc: str, fn, done) -> None:
        if self.busy:
            self.status.setText("Busy: wait for the current request to finish.")
            return
        self.busy = True
        self.go.setEnabled(False)

        def wrapped(task):
            return fn()

        def finished(exception, result=None):
            self.busy = False
            self.go.setEnabled(True)
            if exception is not None:
                self._show_error(exception)
            else:
                try:
                    done(result)
                except Exception as e:  # noqa: BLE001
                    self._show_error(e)

        task = QgsTask.fromFunction(desc, wrapped, on_finished=finished)
        self._task = task  # keep a reference while it runs
        QgsApplication.taskManager().addTask(task)

    def _show_error(self, e: Exception) -> None:
        from .sqlmode import QueryFailed

        if isinstance(e, QueryFailed):
            self._show_sql_steps(e.steps)
            self.sql_edit.setPlainText(e.sql)
        self.steps.append(f"<p style='color:#b00'><b>Failed:</b> {html.escape(str(e))}</p>")
        QgsMessageLog.logMessage("".join(traceback.format_exception(e)), "Gazet", Qgis.MessageLevel.Warning)
        self.status.setText("Failed: see the panel above (details in the Gazet log).")

    def run(self, reuse_candidates: bool = False, own_sql: bool = False, own_plan: bool = False) -> None:
        text = self.prompt.toPlainText().strip()
        if self.tabs.currentIndex() == 0:
            if not text:
                return
            self._run_geocode(text, reuse_candidates, own_plan)
        else:
            if not text and not own_sql:
                return
            self._run_sql(text, own_sql)

    # geocoder

    def _run_geocode(self, query: str, reuse: bool, own_plan: bool = False) -> None:
        from .vendor.plan import parse_plan

        key = self.geo_model.currentData()
        cands = plan = None
        if own_plan:
            try:
                plan = parse_plan(self.plan_edit.toPlainText())
            except ValueError as e:
                self.status.setText(f"Not a valid plan: {e}")
                return
        if reuse and self.last_geo:
            cands = [c for i, c in enumerate(self.last_geo.candidates)
                     if self.cands.item(i, 0).checkState() == Qt.CheckState.Checked]
            if not cands:
                self.status.setText("Tick at least one candidate.")
                return
        self.steps.clear()
        self.status.setText("Working…")

        def fn():
            p = self.plugin
            server = None if plan is not None else p.runtime.server(key)  # an edited plan needs no model
            return p.geocoder().run(server, query, candidates=cands, plan=plan)

        self._start(f"Gazet: {query}", fn, lambda r: self._geocode_done(r))

    def _geocode_done(self, r) -> None:
        from .qgis_io import add_layer, result_layer

        self.last_geo = r
        t = r.timings
        s = []
        if r.places:
            s.append(f"<p><b>Places</b> ({t.get('places', 0):.1f} s): {html.escape(', '.join(r.places))}</p>")
        how = (f"{t['plan']:.1f} s, constrained to the plan language and these candidates" if "plan" in t
               else "edited by you, no model call")
        s.append(f"<p><b>Plan</b> ({how}):<pre>{html.escape(json.dumps(r.plan, indent=1))}</pre></p>")
        s.append(f"<details><summary>SQL</summary><pre>{html.escape(r.sql)}</pre></details>")
        s.append(f"<p>Geometry {t.get('geometry', 0):.1f} s, SQL {t.get('sql', 0):.1f} s. {html.escape('; '.join(r.log))}</p>")
        self.steps.setHtml("".join(s))
        used = json.dumps(r.plan)
        self.cands.setRowCount(len(r.candidates))
        for i, c in enumerate(r.candidates):
            use = QTableWidgetItem()
            use.setFlags(use.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            use.setCheckState(Qt.CheckState.Checked)
            use.setToolTip("in the plan" if c["id"] in used else "not used by the plan")
            self.cands.setItem(i, 0, use)
            mark = "✔ " if c["id"] in used else ""
            for j, v in enumerate([mark + (c.get("name") or ""), c.get("subtype"), c.get("country"), c.get("source")], 1):
                self.cands.setItem(i, j, QTableWidgetItem("" if v is None else str(v)))
        self.cands.resizeColumnsToContents()
        self.rerun.setEnabled(True)
        self.plan_edit.setPlainText(json.dumps(r.plan))
        self.run_plan.setEnabled(True)
        if not r.rows:
            self.status.setText("The plan returned no geometry.")
            return
        cols = [(c, "VARCHAR") for c in r.columns] + [("geometry", "GEOMETRY")]
        layer = result_layer(r.query[:60], cols, r.rows, "geometry", "EPSG:4326")
        layer.setAttribution("© Overture Maps Foundation (ODbL), Natural Earth")
        add_layer(layer)
        self._remember(r.query + ("" if "plan" in t else " (edited plan)"), layer)
        self.plugin.iface.mapCanvas().setExtent(
            self.plugin.iface.mapCanvas().mapSettings().layerExtentToOutputExtent(layer, layer.extent()))
        self.plugin.iface.mapCanvas().refresh()
        self.status.setText(f"Added “{layer.name()}” ({len(r.rows)} features).")

    # SQL

    def _checked_layers(self):
        out = []
        for i in range(self.layers.count()):
            it = self.layers.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                layer = QgsProject.instance().mapLayer(it.data(Qt.ItemDataRole.UserRole))
                if layer:
                    out.append(layer)
        return out

    def _run_sql(self, question: str, own_sql: bool) -> None:
        layers = self._checked_layers()
        if not layers:
            self.status.setText("Tick at least one layer.")
            return
        key = self.sql_model.currentData()
        sql = self.sql_edit.toPlainText().strip() if own_sql else None
        select_in = self.output.currentData()
        use_hints = self.use_hints.isChecked()
        self.steps.clear()
        self.status.setText("Reading layers…")
        try:
            tables = [self.plugin.register_layer(layer) for layer in layers]  # main thread: reads features
        except Exception as e:  # noqa: BLE001
            self._show_error(e)
            return
        select_table = next((t.name for t in self.plugin.sql_engine().tables.values() if t.layer_id == select_in), None)
        self.status.setText("Working…")

        def fn():
            p = self.plugin
            server = None if own_sql else p.runtime.server(key)
            res = p.sql_engine().ask(server, [t.name for t in tables], question, use_hints, sql=sql)
            fids = p.sql_engine().matching_fids(res.sql, select_table) if select_table else None
            return res, fids

        self._start(f"Gazet SQL: {question[:40]}", fn, lambda r: self._sql_done(question or "SQL", select_in, *r))

    def _show_sql_steps(self, steps) -> None:
        s = []
        for st in steps:
            if st.kind == "prompt":
                s.append(f"<details><summary>Prompt sent to the model</summary><pre>{html.escape(st.text)}</pre></details>")
            elif st.kind in ("sql", "repair"):
                label = "SQL" if st.kind == "sql" else "Repaired SQL"
                s.append(f"<p><b>{label}</b> ({st.seconds:.1f} s)<pre>{html.escape(st.text)}</pre></p>")
            elif st.kind == "error":
                s.append(f"<p style='color:#b00'>DuckDB: {html.escape(st.text)}</p>")
            else:
                s.append(f"<p><b>Result</b>: {html.escape(st.text)} ({st.seconds:.2f} s)</p>")
        self.steps.setHtml("".join(s))

    def _sql_done(self, question: str, select_in, res, fids) -> None:
        from .qgis_io import add_layer, result_layer

        self._show_sql_steps(res.steps)
        self.sql_edit.setPlainText(res.sql)
        if select_in:
            layer = QgsProject.instance().mapLayer(select_in)
            before = layer.selectedFeatureIds()
            layer.selectByIds(fids)
            self.history.append((question, ("select", layer.id(), before)))
            self.hist.insertItem(0, f"{question}  →  selected {len(fids)} in {layer.name()}")
            self.status.setText(f"Selected {len(fids)} features in “{layer.name()}”.")
            return
        if not res.rows:  # nothing to add; the warning above says what to check
            self.status.setText(result_warnings(res))
            return
        crs = res.crs
        if res.geom_col and not crs:
            crs = next(iter({t.crs for t in self.plugin.sql_engine().tables.values()}), "EPSG:4326")
        layer = result_layer(question[:60], res.columns, res.rows, res.geom_col, crs)
        add_layer(layer)
        self._remember(question, layer)
        more = " (first 100,000 rows)" if res.truncated else ""
        warn = result_warnings(res)
        if warn:
            self.steps.append(f"<p style='color:#a60'><b>Check this:</b> {html.escape(warn)}</p>")
            more += " " + warn
        kind = "features" if res.geom_col else "rows, no geometry: open the attribute table"
        self.status.setText(f"Added “{layer.name()}” ({len(res.rows)} {kind}).{more}")

    # history / undo

    def _remember(self, request: str, layer) -> None:
        self.history.append((request, layer.id()))
        self.hist.insertItem(0, f"{request}  →  {layer.name()}")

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
        self.status.setText(f"Undid “{request}”.")
