"""Drives a real QGIS window for the demo recording (run by record_demo.sh through `qgis --code`).

Open the plugin -> find an area -> query layers with the answer as a selection; a screenshot at each step into
$GAZET_DEMO_OUT, then $GAZET_DEMO_OUT/done and quit.
"""
import os
from pathlib import Path

from qgis.core import QgsApplication, QgsFillSymbol, QgsLineSymbol, QgsProject, QgsRectangle, QgsVectorLayer
from qgis.PyQt.QtCore import Qt, QTimer
from qgis.utils import iface, plugins, startPlugin, unloadPlugin

OUT = Path(os.environ["GAZET_DEMO_OUT"])
DATA = Path(os.environ["GAZET_DEMO_DATA"])
steps = []  # (delay ms, function) run in order
shot_n = [0]


def later(ms):
    def deco(fn):
        steps.append((ms, fn))
        return fn
    return deco


def shot(name):
    iface.messageBar().clearWidgets()  # start-up notices (fonts, news) are noise in the demo
    shot_n[0] += 1
    iface.mainWindow().grab().save(str(OUT / f"{shot_n[0]:02d}_{name}.png"))


def dock():
    return plugins["gazet_qgis"].dock


def type_text(text, then):
    box = dock().prompt
    box.clear()
    box.setFocus()

    def one(i=0):
        if i < len(text):
            box.insertPlainText(text[i])
            QTimer.singleShot(45, lambda: one(i + 1))
        else:
            QTimer.singleShot(600, then)
    one()


def when_done(then):
    def poll():
        if dock().busy or QgsApplication.taskManager().countActiveTasks():
            QTimer.singleShot(200, poll)
        else:
            QTimer.singleShot(1500, then)
    QTimer.singleShot(500, poll)


def run_steps(i=0):
    if i < len(steps):
        ms, fn = steps[i]
        QTimer.singleShot(ms, lambda: fn(lambda: run_steps(i + 1)))


@later(500)
def setup(next_):
    win = iface.mainWindow()
    win.setGeometry(QgsApplication.primaryScreen().geometry())  # no window manager in Xvfb: maximize does nothing
    win.show()
    countries = QgsVectorLayer(str(DATA / "countries.gpkg"), "countries", "ogr")
    rivers = QgsVectorLayer(str(DATA / "rivers.gpkg"), "rivers", "ogr")
    countries.renderer().setSymbol(QgsFillSymbol.createSimple(
        {"color": "#f4f1ea", "outline_color": "#9a9a9a", "outline_width": "0.2"}))
    rivers.renderer().setSymbol(QgsLineSymbol.createSimple({"color": "#4a90c8", "width": "0.45"}))
    QgsProject.instance().addMapLayer(countries)
    QgsProject.instance().addMapLayer(rivers)
    iface.mapCanvas().setExtent(QgsRectangle(-130, -50, 60, 70))
    iface.mapCanvas().refresh()
    startPlugin("gazet_qgis")
    dock().hide()
    iface.messageBar().clearWidgets()
    next_()


@later(2500)
def open_plugin(next_):
    shot("qgis_with_layers")
    plugins["gazet_qgis"].action.trigger()  # the Gazet toolbar button
    dock().setMinimumWidth(440)
    QTimer.singleShot(1200, lambda: (shot("plugin_open"), next_()))


@later(800)
def geocode(next_):
    def go():
        shot("geocode_query_typed")
        dock().go.click()
        QTimer.singleShot(2500, lambda: shot("geocode_working"))
        when_done(lambda: (shot("geocode_result"), next_()))
    type_text("regions of Peru that touch the Pacific Ocean", go)


@later(1000)
def query(next_):
    d = dock()
    d.mode.setCurrentIndex(1)
    d.refresh_layers()
    for i in range(d.layers.count()):
        it = d.layers.item(i)
        it.setCheckState(Qt.CheckState.Checked if it.text() in ("countries", "rivers") else Qt.CheckState.Unchecked)
    d.output.setCurrentIndex(d.output.findText("a selection in countries"))
    iface.mapCanvas().setExtent(QgsRectangle(-5, 36, 40, 56))
    iface.mapCanvas().refresh()
    QTimer.singleShot(1200, lambda: (shot("query_mode_layers"), type_text("Countries crossed by the Danube", go)))

    def go():
        shot("query_typed")
        d.go.click()
        QTimer.singleShot(2500, lambda: shot("query_working"))
        when_done(lambda: (shot("query_result"), next_()))


@later(500)
def finish(next_):
    unloadPlugin("gazet_qgis")  # stops the model servers and closes DuckDB before QGIS tears down
    QgsProject.instance().removeAllMapLayers()  # QGIS 3.40 crashes on quit() with script-added layers
    (OUT / "done").write_text("ok")
    QTimer.singleShot(1500, QgsApplication.instance().quit)


run_steps()
