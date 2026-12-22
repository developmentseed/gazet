"""QGIS side: layers out to files DuckDB reads, results back as layers."""
from __future__ import annotations

import re
from pathlib import Path

from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransformContext,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGeometry,
    QgsMemoryProviderUtils,
    QgsProject,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import QMetaType



def export_layer(layer: QgsVectorLayer, folder: Path) -> Path:
    """Write the layer (its filtered features, in its own CRS) to a GeoPackage with the QGIS feature id as qgis_fid.

    Every provider (files, PostGIS, WFS, memory, edits not yet saved) goes through the same path, so DuckDB never needs
    to know where a layer comes from, and selections can be mapped back by fid."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (re.sub(r"[^A-Za-z0-9_]+", "_", layer.id()) + ".gpkg")
    fields = QgsFields()
    fields.append(QgsField("qgis_fid", QMetaType.Type.LongLong))
    for f in layer.fields():
        fields.append(f)
    opts = QgsVectorFileWriter.SaveVectorOptions()
    opts.driverName = "GPKG"
    opts.fileEncoding = "UTF-8"
    opts.layerOptions = ["SPATIAL_INDEX=NO"]  # the index refuses NULL geometries
    # Multi type: layers often declare LineString but hold MultiLineStrings, which GDAL would refuse.
    wkb = QgsWkbTypes.multiType(layer.wkbType()) if layer.isSpatial() else layer.wkbType()
    writer = QgsVectorFileWriter.create(
        str(path), fields, wkb, layer.crs(), QgsCoordinateTransformContext(), opts)
    if writer.hasError() != QgsVectorFileWriter.WriterError.NoError:
        raise RuntimeError(f"cannot write {path}: {writer.errorMessage()}")
    out = QgsFeature(fields)
    for f in layer.getFeatures():
        g = f.geometry()
        if not g.isNull() and not g.isMultipart():
            g.convertToMultiType()
        out.setGeometry(g)
        out.setAttributes([f.id(), *f.attributes()])
        writer.addFeature(out)
    del writer  # flushes and closes the file
    return path


_TYPES = [
    (("BIGINT", "HUGEINT", "UBIGINT"), QMetaType.Type.LongLong),
    (("INTEGER", "SMALLINT", "TINYINT", "UINTEGER", "USMALLINT", "UTINYINT"), QMetaType.Type.Int),
    (("DOUBLE", "FLOAT", "REAL", "DECIMAL"), QMetaType.Type.Double),
    (("BOOLEAN",), QMetaType.Type.Bool),
]


def _qtype(duck: str) -> QMetaType.Type:
    for names, t in _TYPES:
        if duck.startswith(names):
            return t
    return QMetaType.Type.QString


def _value(v, t):
    if v is None:
        return None
    if t == QMetaType.Type.QString and not isinstance(v, str):
        return str(v)
    if t == QMetaType.Type.Double:
        return float(v)
    return v


def result_layer(name: str, columns: list[tuple[str, str]], rows: list[tuple], geom_col: str | None,
                 crs: str | None) -> QgsVectorLayer:
    """A memory layer from a query result. Geometry is WKB in `geom_col`; without one, a table-only layer."""
    fields = QgsFields()
    attr_idx = []
    for i, (n, t) in enumerate(columns):
        if n == geom_col or t.startswith("GEOMETRY"):
            continue
        fields.append(QgsField(n, _qtype(t)))
        attr_idx.append(i)
    gi = [n for n, _ in columns].index(geom_col) if geom_col else None
    geoms = []
    wkb_type = QgsWkbTypes.Type.NoGeometry
    if gi is not None:
        for r in rows:
            g = QgsGeometry()
            if r[gi] is not None:
                g.fromWkb(bytes(r[gi]))
            geoms.append(g)
        types = {QgsWkbTypes.multiType(g.wkbType()) for g in geoms if not g.isNull()}
        wkb_type = types.pop() if len(types) == 1 else QgsWkbTypes.Type.GeometryCollection
    layer = QgsMemoryProviderUtils.createMemoryLayer(
        name, fields, wkb_type, QgsCoordinateReferenceSystem(crs or "EPSG:4326"))
    feats = []
    ftypes = [fields.at(k).type() for k in range(fields.count())]
    for j, r in enumerate(rows):
        f = QgsFeature(fields)
        f.setAttributes([_value(r[i], ftypes[k]) for k, i in enumerate(attr_idx)])
        if gi is not None and not geoms[j].isNull():
            g = geoms[j]
            if QgsWkbTypes.isMultiType(wkb_type) and not g.isMultipart():
                g.convertToMultiType()
            f.setGeometry(g)
        feats.append(f)
    layer.dataProvider().addFeatures(feats)
    layer.updateExtents()
    return layer


def add_layer(layer: QgsVectorLayer, group_name: str = "Gazet") -> None:
    """Add to the project, in a 'Gazet' group at the top of the layer tree."""
    project = QgsProject.instance()
    project.addMapLayer(layer, False)
    root = project.layerTreeRoot()
    group = root.findGroup(group_name) or root.insertGroup(0, group_name)
    group.insertLayer(0, layer)
