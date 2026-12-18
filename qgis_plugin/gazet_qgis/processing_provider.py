"""Processing algorithms: the same two functions as the dock, for the model builder, batch mode, scripts and a later
orchestrator (anything that can run a Processing algorithm, such as a QGIS MCP bridge).

    processing.run("gazet:geocodeaoi", {"QUERY": "10 km buffer around Odisha", "OUTPUT": "memory:"})
    processing.run("gazet:texttosql", {"LAYERS": [layer], "QUESTION": "...", "OUTPUT": "memory:"})
"""
from __future__ import annotations

from qgis.core import (
    QgsFeatureSink,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingOutputString,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterMultipleLayers,
    QgsProcessingParameterString,
    QgsProcessingProvider,
)

from .runtime import MODELS


def _keys(task: str) -> list[str]:
    return [m.key for m in MODELS.values() if m.task == task]


class _Base(QgsProcessingAlgorithm):
    def __init__(self, plugin):
        super().__init__()
        self.plugin = plugin

    def createInstance(self):  # noqa: N802
        return type(self)(self.plugin)

    def group(self):
        return "Gazet"

    def groupId(self):  # noqa: N802
        return "gazet"

    def flags(self):
        # One shared DuckDB connection and llama-server per model: run on the main thread, one at a time.
        return super().flags() | QgsProcessingAlgorithm.Flag.FlagNoThreading

    def _sink(self, parameters, context, res_layer):
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, res_layer.fields(), res_layer.wkbType(),
                                          res_layer.crs())
        if sink is None:
            raise QgsProcessingException("cannot create the output")
        sink.addFeatures(list(res_layer.getFeatures()), QgsFeatureSink.Flag.FastInsert)
        return dest


class GeocodeAoi(_Base):
    def name(self):
        return "geocodeaoi"

    def displayName(self):  # noqa: N802
        return "Geocode AOI from a description"

    def shortHelpString(self):  # noqa: N802
        from .dock import GEOCODE_HELP

        return GEOCODE_HELP

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterString("QUERY", "Description of the area"))
        self.addParameter(QgsProcessingParameterEnum("MODEL", "Model", options=_keys("geocode"), defaultValue=0))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "AOI", QgsProcessing.SourceType.TypeVectorPolygon))
        self.addOutput(QgsProcessingOutputString("PLAN", "Plan (JSON)"))
        self.addOutput(QgsProcessingOutputString("SQL", "SQL"))

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        import json

        from .qgis_io import result_layer

        query = self.parameterAsString(parameters, "QUERY", context)
        key = _keys("geocode")[self.parameterAsEnum(parameters, "MODEL", context)]
        r = self.plugin.geocoder().run(self.plugin.runtime.server(key), query)
        feedback.pushInfo(f"places: {r.places}")
        feedback.pushInfo(f"plan: {json.dumps(r.plan)}")
        if not r.rows:
            raise QgsProcessingException("the plan returned no geometry")
        cols = [(c, "VARCHAR") for c in r.columns] + [("geometry", "GEOMETRY")]
        dest = self._sink(parameters, context, result_layer(query[:60], cols, r.rows, "geometry", "EPSG:4326"))
        return {"OUTPUT": dest, "PLAN": json.dumps(r.plan), "SQL": r.sql}


class TextToSql(_Base):
    def name(self):
        return "texttosql"

    def displayName(self):  # noqa: N802
        return "Query layers in plain language (DuckDB SQL)"

    def shortHelpString(self):  # noqa: N802
        from .dock import SQL_HELP

        return SQL_HELP

    def initAlgorithm(self, config=None):  # noqa: N802
        self.addParameter(QgsProcessingParameterMultipleLayers("LAYERS", "Layers", QgsProcessing.SourceType.TypeVector))
        self.addParameter(QgsProcessingParameterString("QUESTION", "Question"))
        self.addParameter(QgsProcessingParameterEnum("MODEL", "Model", options=_keys("sql"), defaultValue=0))
        self.addParameter(QgsProcessingParameterBoolean("HINTS", "Value hints", defaultValue=True))
        self.addParameter(QgsProcessingParameterString("SQL_IN", "SQL to run instead of asking the model",
                                                       optional=True, multiLine=True))
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Result", QgsProcessing.SourceType.TypeVectorAnyGeometry))
        self.addOutput(QgsProcessingOutputString("SQL", "SQL"))

    def processAlgorithm(self, parameters, context, feedback):  # noqa: N802
        from .qgis_io import result_layer
        from .sqlmode import QueryFailed

        layers = self.parameterAsLayerList(parameters, "LAYERS", context)
        question = self.parameterAsString(parameters, "QUESTION", context)
        own = self.parameterAsString(parameters, "SQL_IN", context).strip() or None
        key = _keys("sql")[self.parameterAsEnum(parameters, "MODEL", context)]
        tables = [self.plugin.register_layer(layer).name for layer in layers]
        server = None if own else self.plugin.runtime.server(key)
        try:
            res = self.plugin.sql_engine().ask(server, tables, question,
                                               self.parameterAsBool(parameters, "HINTS", context), sql=own)
        except QueryFailed as e:
            raise QgsProcessingException(f"query failed: {e}\nSQL: {e.sql}") from e
        for st in res.steps:
            if st.kind != "prompt":
                feedback.pushInfo(f"{st.kind}: {st.text}")
        crs = res.crs or (layers[0].crs().authid() if layers else "EPSG:4326")
        layer = result_layer(question[:60], res.columns, res.rows, res.geom_col, crs)
        dest = self._sink(parameters, context, layer)
        return {"OUTPUT": dest, "SQL": res.sql}


class Provider(QgsProcessingProvider):
    def __init__(self, plugin):
        super().__init__()
        self.plugin = plugin

    def id(self):
        return "gazet"

    def name(self):
        return "Gazet"

    def loadAlgorithms(self):  # noqa: N802
        self.addAlgorithm(GeocodeAoi(self.plugin))
        self.addAlgorithm(TextToSql(self.plugin))

