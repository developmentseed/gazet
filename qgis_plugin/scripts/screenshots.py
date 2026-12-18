"""Screenshots for the README and PR: the dock in both modes, and map renders of the results.

    python3 qgis_plugin/scripts/screenshots.py qgis_plugin/docs   # after make_testdata.py
"""
import os
import sys
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path.home() / "repos/gazet-qgis/qgis_plugin"))
from qgis.testing import start_app  # noqa: E402

app = start_app()
from qgis.core import (  # noqa: E402
    QgsApplication,
    QgsFillSymbol,
    QgsLineSymbol,
    QgsMapRendererSequentialJob,
    QgsMapSettings,
    QgsProject,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.gui import QgsMapCanvas  # noqa: E402
from qgis.PyQt.QtCore import QSize, Qt  # noqa: E402
from qgis.PyQt.QtGui import QColor  # noqa: E402
from qgis.PyQt.QtWidgets import QMainWindow  # noqa: E402
from qgis.testing.mocked import get_iface  # noqa: E402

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
dock.resize(460, 1000)
dock.show()
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def wait():
    app.processEvents()
    while dock.busy or QgsApplication.taskManager().countActiveTasks():
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()


def render(layers, extent, path, size=(900, 600)):
    s = QgsMapSettings()
    s.setLayers(layers)
    s.setDestinationCrs(layers[-1].crs())
    s.setOutputSize(QSize(*size))
    s.setOutputDpi(144)
    s.setBackgroundColor(QColor("#eef3f7"))
    s.setExtent(extent)
    job = QgsMapRendererSequentialJob(s)
    job.start()
    job.waitForFinished()
    job.renderedImage().save(str(path))


T = Path.home() / ".cache/gazet-qgis/testdata"
countries = QgsVectorLayer(str(T / "countries.gpkg"), "countries", "ogr")
rivers = QgsVectorLayer(str(T / "rivers.gpkg"), "rivers", "ogr")
countries.renderer().setSymbol(QgsFillSymbol.createSimple({"color": "#f7f7f2", "outline_color": "#9a9a9a",
                                                           "outline_width": "0.2"}))
rivers.renderer().setSymbol(QgsLineSymbol.createSimple({"color": "#4a90c8", "width": "0.5"}))
for lyr in (countries, rivers):
    QgsProject.instance().addMapLayer(lyr)
aoi_style = {"color": "255,140,0,110", "outline_color": "#d35400", "outline_width": "0.5"}

try:
    dock.tabs.setCurrentIndex(0)
    dock.prompt.setPlainText("regions of Peru that touch the Pacific Ocean")
    dock.run()
    wait()
    dock.grab().save(str(out / "dock_geocode.png"))
    aoi = QgsProject.instance().mapLayer(dock.history[-1][1])
    aoi.renderer().setSymbol(QgsFillSymbol.createSimple(aoi_style))
    e = aoi.extent()
    e.scale(1.5)
    render([aoi, countries], e, out / "map_geocode.png")

    dock.tabs.setCurrentIndex(1)
    dock.refresh_layers()
    for i in range(dock.layers.count()):
        it = dock.layers.item(i)
        it.setCheckState(Qt.CheckState.Checked if it.text().startswith(("countries", "rivers")) else Qt.CheckState.Unchecked)
    dock.output.setCurrentIndex(dock.output.findText("Select features in countries"))
    dock.prompt.setPlainText("Countries crossed by the Danube")
    dock.run()
    wait()
    dock.grab().save(str(out / "dock_sql.png"))
    sel = QgsVectorLayer("Polygon?crs=EPSG:4326", "selected", "memory")
    sel.dataProvider().addAttributes(countries.fields())
    sel.updateFields()
    sel.dataProvider().addFeatures(list(countries.selectedFeatures()))
    sel.updateExtents()
    sel.renderer().setSymbol(QgsFillSymbol.createSimple(aoi_style))
    render([rivers, sel, countries], QgsRectangle(5, 40, 33, 52), out / "map_sql_selection.png")
finally:
    plugin.unload()
    print("done:", sorted(p.name for p in out.glob("*.png")))
