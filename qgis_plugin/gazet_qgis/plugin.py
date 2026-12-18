"""Plugin entry: the dock, and the shared DuckDB connection, model runtime, geocoder and SQL engine (made lazily)."""
from __future__ import annotations

import threading
from pathlib import Path

from qgis.core import QgsApplication
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtWidgets import QAction


def data_dir() -> Path:
    """On disk in the QGIS profile (never /tmp: models are hundreds of MB, and /tmp may be RAM)."""
    return Path(QgsApplication.qgisSettingsDirPath()) / "gazet"


class GazetPlugin:
    def __init__(self, iface):
        self.iface = iface
        self.dock = None
        self.base = data_dir()
        self._con = self._geo = self._sql = self._runtime = None
        self._lock = threading.Lock()

    # shared state, created on first use (from a task thread for the slow parts)

    def log(self, msg: str) -> None:
        if self.dock:
            self.dock.log_line.emit(msg)

    def con(self):
        with self._lock:
            if self._con is None:
                from .deps import ensure_duckdb

                duckdb = ensure_duckdb(self.base, self.log)
                # Bounded so a heavy query cannot take QGIS down with it.
                self._con = duckdb.connect(config={"memory_limit": "2GB", "threads": 4})
                self._con.execute("INSTALL spatial")
                self._con.execute("LOAD spatial")
                self._con.execute("SET geometry_always_xy = true")
            return self._con

    @property
    def runtime(self):
        if self._runtime is None:
            from .runtime import Runtime

            self._runtime = Runtime(self.base, self.log)
        return self._runtime

    def geocoder(self):
        if self._geo is None:
            from .geocode import Geocoder

            self._geo = Geocoder(self.con(), self.base, self.log)
        return self._geo

    def sql_engine(self):
        if self._sql is None:
            from .sqlmode import SqlEngine

            self._sql = SqlEngine(self.con())
        return self._sql

    def register_layer(self, layer):
        """Export the layer and register it with the SQL engine (again only when it changed since last time)."""
        from .qgis_io import export_layer

        eng = self.sql_engine()
        key = (layer.featureCount(), layer.extent().toString(), layer.subsetString(), layer.isModified())
        cached = getattr(self, "_registered", {}).get(layer.id())
        if cached and cached[0] == key and cached[1].name in eng.tables:
            return cached[1]
        path = export_layer(layer, self.base / "layers")
        t = eng.register(str(path), layer.id(), layer.name(), layer.crs().authid(), layer.crs().isGeographic())
        self._registered = {**getattr(self, "_registered", {}), layer.id(): (key, t)}
        return t

    # QGIS hooks

    def initGui(self):  # noqa: N802
        from .dock import Dock

        self.dock = Dock(self, self.iface.mainWindow())
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.action = QAction("Gazet", self.iface.mainWindow())
        self.action.setCheckable(True)
        self.action.setChecked(True)
        self.action.toggled.connect(self.dock.setVisible)
        self.dock.visibilityChanged.connect(self.action.setChecked)
        self.iface.addPluginToMenu("Gazet", self.action)
        self.iface.addToolBarIcon(self.action)
        from .processing_provider import Provider

        self.provider = Provider(self)
        QgsApplication.processingRegistry().addProvider(self.provider)

    def unload(self):
        if getattr(self, "provider", None):
            QgsApplication.processingRegistry().removeProvider(self.provider)
        if self._runtime:
            self._runtime.stop()
        self.iface.removePluginMenu("Gazet", self.action)
        self.iface.removeToolBarIcon(self.action)
        if self.dock:
            self.dock.cleanup()
            self.iface.removeDockWidget(self.dock)
            self.dock.deleteLater()
        if self._con is not None:
            self._con.close()
