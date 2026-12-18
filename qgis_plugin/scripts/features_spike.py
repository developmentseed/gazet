"""Offscreen checks for plan editing, selection undo, result warnings and the Processing algorithms.

    python3 qgis_plugin/scripts/features_spike.py OUT_DIR   # after make_testdata.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path.home() / "repos/gazet-qgis/qgis_plugin"))
sys.path.insert(0, "/usr/share/qgis/python/plugins")  # Processing
from qgis.testing import start_app  # noqa: E402

app = start_app()
from qgis.core import QgsApplication, QgsProject, QgsVectorLayer  # noqa: E402
from qgis.gui import QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import Qt  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402
from qgis.testing.mocked import get_iface  # noqa: E402

import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

Processing.initialize()
iface = get_iface()
win = QMainWindow()
canvas = QgsMapCanvas()
iface.mainWindow.return_value = win
iface.mapCanvas.return_value = canvas

import gazet_qgis.plugin as gp  # noqa: E402

gp.data_dir = lambda: Path.home() / ".cache/gazet-qgis"
plugin = gp.GazetPlugin(iface)
plugin.base = gp.data_dir()
plugin.initGui()
dock = plugin.dock
dock.resize(460, 1100)
dock.show()
out = Path(sys.argv[1])


def wait():
    t = time.monotonic()
    app.processEvents()
    while dock.busy or QgsApplication.taskManager().countActiveTasks():
        app.processEvents()
        time.sleep(0.05)
        if time.monotonic() - t > 300:
            raise TimeoutError
    app.processEvents()
    return time.monotonic() - t


T = Path.home() / ".cache/gazet-qgis/testdata"
lyrs = {n: QgsVectorLayer(str(T / f"{n}.gpkg"), n, "ogr") for n in ["countries", "rivers", "uk_districts_bng"]}
for lyr in lyrs.values():
    QgsProject.instance().addMapLayer(lyr)

try:
    # 1. plan editing: the model gets Odisha wrong; fix the plan by hand
    dock.tabs.setCurrentIndex(0)
    dock.prompt.setPlainText("10 km buffer around Odisha")
    dock.run()
    print(f"geocode {wait():.1f} s:", dock.status.text(), "| plan:", dock.plan_edit.toPlainText())
    odisha = next(c["id"] for c in dock.last_geo.candidates if c["name"] == "Odisha")
    dock.plan_edit.setPlainText(json.dumps({"buffer": {"ids": [odisha]}, "m": 10000}))
    dock.run(reuse_candidates=True, own_plan=True)
    print(f"edited plan {wait():.1f} s:", dock.status.text())
    fixed = QgsProject.instance().mapLayer(dock.history[-1][1])
    print("  fixed layer:", [f["name"] for f in fixed.getFeatures()], f"area {fixed.extent().toString(2)}")
    dock.grab().save(str(out / "dock_plan_edit.png"))

    # 2. selection undo
    dock.tabs.setCurrentIndex(1)
    dock.refresh_layers()
    for i in range(dock.layers.count()):
        it = dock.layers.item(i)
        it.setCheckState(Qt.CheckState.Checked if it.text().startswith(("countries", "rivers")) else Qt.CheckState.Unchecked)
    lyrs["countries"].selectByIds([1, 2, 3])
    dock.output.setCurrentIndex(dock.output.findText("Select features in countries"))
    dock.prompt.setPlainText("Countries crossed by the Danube")
    dock.run()
    print(f"select {wait():.1f} s:", dock.status.text())
    dock.undo_last()
    print("  after undo, selection:", sorted(lyrs["countries"].selectedFeatureIds()), "(was [1, 2, 3])")

    # 3. warnings: projected layer, a NaN-producing query run as own SQL, and an empty result
    for i in range(dock.layers.count()):
        it = dock.layers.item(i)
        it.setCheckState(Qt.CheckState.Checked if it.text().startswith("uk_districts_bng") else Qt.CheckState.Unchecked)
    dock.output.setCurrentIndex(0)
    dock.prompt.setPlainText("Area of each district in km2")
    dock.sql_edit.setPlainText("SELECT district_name, ST_Area_Spheroid(geom::GEOMETRY) / 1e6 AS area_km2 FROM uk_districts_bng")
    dock.run(own_sql=True)
    print(f"nan check {wait():.1f} s:", dock.status.text()[:200])
    dock.sql_edit.setPlainText("SELECT * FROM uk_districts_bng WHERE district_name = 'Atlantis'")
    dock.run(own_sql=True)
    print(f"empty check {wait():.1f} s:", dock.status.text()[:200])
    dock.grab().save(str(out / "dock_warnings.png"))

    # 4. Processing
    print("algorithms:", [a.id() for a in QgsApplication.processingRegistry().providerById("gazet").algorithms()])
    t = time.monotonic()
    r = processing.run("gazet:geocodeaoi", {"QUERY": "the part of Ecuador in the Amazon basin", "OUTPUT": "memory:"})
    print(f"geocodeaoi {time.monotonic() - t:.1f} s:", r["OUTPUT"].featureCount(), "features; plan", r["PLAN"])
    t = time.monotonic()
    r = processing.run("gazet:texttosql", {"LAYERS": [lyrs["countries"], lyrs["rivers"]],
                                           "QUESTION": "Shapes of the countries the Rhine flows through", "OUTPUT": "memory:"})
    o = r["OUTPUT"]
    print(f"texttosql {time.monotonic() - t:.1f} s:", o.featureCount(), "features,", o.crs().authid(),
          [f.attributes()[:1] for f in o.getFeatures()], "| SQL:", r["SQL"])
finally:
    plugin.unload()
    print("unloaded")
