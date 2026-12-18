"""Offscreen UI smoke test: plugin initGui with a mock iface, one request per mode through the dock, screenshots.

    python3 qgis_plugin/scripts/ui_spike.py OUT_DIR   # writes dock_geocode.png and dock_sql.png
"""
import os
import sys
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path.home() / "repos/gazet-qgis/qgis_plugin"))
from qgis.testing import start_app  # noqa: E402

app = start_app()
from qgis.core import QgsApplication, QgsProject, QgsVectorLayer  # noqa: E402
from qgis.gui import QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import Qt  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402
from qgis.testing.mocked import get_iface  # noqa: E402

iface = get_iface()
win = QMainWindow()
canvas = QgsMapCanvas()
iface.mainWindow.return_value = win
iface.mapCanvas.return_value = canvas

import gazet_qgis.plugin as gp  # noqa: E402

gp.data_dir = lambda: Path.home() / ".cache/gazet-qgis"  # reuse the spike's downloads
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
for n in ["countries", "rivers"]:
    QgsProject.instance().addMapLayer(QgsVectorLayer(str(T / f"{n}.gpkg"), n, "ogr"))

try:
    # geocoder
    dock.tabs.setCurrentIndex(0)
    dock.prompt.setPlainText("regions of Peru that touch the Pacific Ocean")
    dock.run()
    print(f"geocode: {wait():.1f} s;", dock.status.text())
    dock.grab().save(str(out / "dock_geocode.png"))

    # SQL, selecting in countries
    dock.tabs.setCurrentIndex(1)
    dock.refresh_layers()
    for i in range(dock.layers.count()):
        dock.layers.item(i).setCheckState(Qt.CheckState.Checked)
    dock.output.setCurrentIndex(dock.output.findText("Select features in countries"))
    dock.prompt.setPlainText("Countries crossed by the Danube")
    dock.run()
    print(f"sql: {wait():.1f} s;", dock.status.text())
    dock.grab().save(str(out / "dock_sql.png"))
    print("layers:", [lyr.name() for lyr in QgsProject.instance().mapLayers().values()])
    print("history:", [dock.hist.item(i).text() for i in range(dock.hist.count())])
    dock.undo_last()
    dock.undo_last()
    print("after 2x undo:", [lyr.name() for lyr in QgsProject.instance().mapLayers().values()])
finally:
    plugin.unload()
    print("unloaded")
