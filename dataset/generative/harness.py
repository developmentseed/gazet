"""Schema cards, scenario prompts, and execution validation for generative text-to-SQL data.

Usage:
    python harness.py cards                 # print schema cards
    python harness.py prompts N SEED [DIR] [train|new|eval|evalnew]   # write N scenario prompts (new/evalnew = second expansion)
    python harness.py validate OUT.jsonl    # execute generated pairs, write results
"""
import json
import os
import random
import re
import sys
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

HERE = Path(__file__).parent
LAKE = HERE / "lake"

TABLE_DOCS = {
    "countries": "Natural Earth 1:50m country polygons with population/GDP attributes. EPSG:4326.",
    "populated_places": "Natural Earth 1:50m populated places (points). EPSG:4326.",
    "rivers": "Natural Earth 1:50m river and lake centerlines (linestrings). EPSG:4326.",
    "lakes": "Natural Earth 1:50m lake polygons. EPSG:4326.",
    "airports": "Natural Earth 1:10m airports (points). EPSG:4326.",
    "ports": "Natural Earth 1:10m ports (points). EPSG:4326.",
    "nyc_taxi_zones": "NYC TLC taxi zones (polygons), reprojected to EPSG:4326.",
    "nyc_taxi_trips": "Sample of NYC yellow taxi trips, Jan 2024. PULocationID/DOLocationID reference nyc_taxi_zones.location_id. No geometry.",
    "lisbon_places": "Overture Maps places (POIs, points) in Lisbon. EPSG:4326.",
    "lisbon_buildings": "Overture Maps building footprints (polygons) in Lisbon. EPSG:4326. height in metres.",
    "lisbon_roads": "Overture Maps road segments (linestrings) in Lisbon. EPSG:4326.",
    # Regionally and institutionally diverse sources (build_lake_world.py).
    "uk_police_crimes": "UK street-level crimes within one mile of central London, Apr-Jun 2024 (data.police.uk). Points. month is 'YYYY-MM'.",
    "uk_naptan_stops": "UK public transport access nodes (bus stops, stations) in London from NaPTAN. Points; easting/northing are British National Grid (EPSG:27700).",
    "uk_local_authorities": "UK local authority district boundaries, December 2023 (ONS). Polygons; lad23cd is the official code.",
    "eu_nuts_regions": "Eurostat NUTS 2021 statistical regions at levels 0-3 (levl_code), 1:20M. Polygons; nuts_id prefixes encode the hierarchy.",
    "paris_trees": "Street and park trees managed by the City of Paris (column names in French). Points; hauteurenm = height in m, circonferenceencm = girth in cm.",
    "paris_velib_stations": "Velib' bike-share station locations in Paris (French column names). Points.",
    "nl_municipalities": "Dutch municipalities (gemeenten) 2023 with CBS statistics (Dutch column names). Polygons; water='JA' rows are water areas.",
    "br_fire_hotspots": "Satellite-detected fire hotspots in Brazil over 7 days (INPE Queimadas, Portuguese column names). Points; frp = fire radiative power; some numeric fields are stored as text.",
    "br_sp_municipalities": "Municipalities of Sao Paulo state, Brazil (IBGE 2022, Portuguese column names). Polygons; AREA_KM2 is official area.",
    "bike_share_stations": "Bike-share stations from GBFS feeds of Buenos Aires and Mexico City (system_id). Points.",
    "jp_prefectures": "The 47 prefectures of Japan with Japanese and English names. Polygons.",
    "in_districts": "Districts of India, Census 2011 boundaries (DataMeet). Polygons.",
    "sg_parks": "Parks and playgrounds in Singapore (data.gov.sg). Points; X/Y are SVY21 metres (EPSG:3414), geometry is lon/lat.",
    "zm_health_facilities": "Geo-located health facilities in Zambia (World Bank). Points.",
    "usgs_earthquakes": "Global earthquakes of the past 30 days (USGS feed). Points; depth_km below surface, event_time UTC.",
    "power_plants": "Global Power Plant Database (WRI): ~35k plants with capacity_mw, primary_fuel and generation by year. Points.",
    "ourairports": "Global airports, heliports and seaplane bases (OurAirports). Points; id joins ourairports_runways.airport_ref.",
    "ourairports_runways": "Runways of OurAirports airports. No geometry; airport_ref references ourairports.id; lengths in feet.",
    "geonames_cities": "Cities with population > 15000 (GeoNames). Points; alternatenames is a comma-separated list.",
    "tokyo_places": "Overture Maps places (POIs, points) in central Tokyo, names often in Japanese. EPSG:4326.",
    # Second expansion: other schema styles (build_lake_more.py).
    "states_provinces": "Natural Earth 1:10m first-level administrative divisions (states, provinces, regions) of all countries. Polygons; adm0_a3 is the ISO3 country code, iso_3166_2 the subdivision code, area_sqkm the area.",
    "time_zones": "Natural Earth time zones. No geometry column: wkt holds the polygon as WKT text (use ST_GeomFromText(wkt)); zone is the UTC offset in hours.",
    "railroads": "Natural Earth 1:10m railroads (linestrings) worldwide. EPSG:4326.",
    "marine_areas": "Natural Earth named marine areas: oceans, seas, gulfs, bays, straits (polygons). EPSG:4326.",
    "us_counties": "US counties, 2023 (Census Bureau, 1:20M). Geometry column geom is in EPSG:5070 (CONUS Albers, metres), not lon/lat; geoid is the 5-digit FIPS code, aland/awater in square metres.",
    "world_bank_indicators": "World Bank development indicators by country and year, 2010-2023, long format (one row per country, indicator, year). No geometry; country_iso3 matches countries.iso_a3.",
    "openflights_routes": "Airline routes (OpenFlights, 2014). No geometry; source_airport/destination_airport are IATA codes (match ourairports.iata_code), airline_id references openflights_airlines.",
    "openflights_airlines": "Airlines (OpenFlights). No geometry; active is 'Y' or 'N'.",
    "nairobi_places": "Overture Maps places (POIs, points) in central Nairobi. EPSG:4326.",
    "nairobi_roads": "Overture Maps road segments (linestrings) in central Nairobi. EPSG:4326.",
    "cdmx_buildings": "Overture Maps building footprints (polygons) in central Mexico City. EPSG:4326; height in metres.",
    "tsunami_events": "NOAA historical tsunami events since 2000 BC. No geometry: latitude/longitude columns in degrees; year is negative BC; camelCase column names.",
    "volcano_eruptions": "NOAA significant volcanic eruptions. No geometry: latitude/longitude columns in degrees; vei is the volcanic explosivity index; camelCase column names.",
    "ghcn_stations": "NOAA GHCN-Daily weather stations. No geometry: latitude/longitude columns in degrees; country_code is the FIPS 10-4 code (not ISO), state is set for US and Canadian stations.",
    "fr_departements": "French departements (IGN/INSEE). Geometry column geom is in EPSG:2154 (Lambert-93, metres), not lon/lat; code is the departement number.",
    # Third expansion (build_lake_v3.py): projected coordinates as number columns or as the geometry's CRS, nested Overture.
    "lisbon_pois_pt": "Points of interest in Lisbon (from Overture). geometry is lon/lat; x_pt/y_pt are PT-TM06/ETRS89 metres (EPSG:3763).",
    "paris_velib_l93": "Velib' bike-share stations in Paris. geometry is lon/lat; x_l93/y_l93 are Lambert-93 metres (EPSG:2154).",
    "us_airports_albers": "Airports in the contiguous US (OurAirports). geometry is lon/lat; easting_m/northing_m are CONUS Albers metres (EPSG:5070).",
    "de_cities_utm": "German cities with population > 15000 (GeoNames), German column names. geometry is lon/lat; rechtswert/hochwert are ETRS89 / UTM zone 32N metres (EPSG:25832).",
    "ch_cities_lv95": "Swiss cities with population > 15000 (GeoNames). geometry is lon/lat; E/N are Swiss LV95 metres (EPSG:2056).",
    "uk_districts_bng": "UK local authority districts, 2023 (ONS). Geometry column geom_bng is in British National Grid (EPSG:27700, metres), not lon/lat.",
    "in_districts_utm": "Districts of India between 72 and 78 degrees east (Census 2011). Geometry column shape is in WGS 84 / UTM zone 43N (EPSG:32643, metres), not lon/lat.",
    "nairobi_roads_utm": "Road segments in central Nairobi (from Overture). Geometry column the_geom is in WGS 84 / UTM zone 37S (EPSG:32737, metres), not lon/lat.",
    "jp_prefectures_jgd": "The seven Kanto prefectures of Japan. Geometry column geom is in JGD2011 / Japan Plane Rectangular CS IX (EPSG:6677, metres), not lon/lat.",
    "berlin_places": "Overture Maps places (POIs, points) in central Berlin. EPSG:4326.",
    "lagos_places": "Overture Maps places (POIs, points) in central Lagos. EPSG:4326.",
    "lagos_land_use": "Overture Maps land use polygons in central Lagos; subtype and class describe the use. EPSG:4326.",
}

# Never used for training data: reserved for the held-out gold eval set (new schemas, regions and publishers).
HELD_OUT = {"uk_police_crimes", "nl_municipalities", "br_fire_hotspots", "br_sp_municipalities", "sg_parks",
            "zm_health_facilities", "power_plants", "tokyo_places",
            # second expansion, for gold v2: lon/lat columns only, and a projected CRS under another column name
            "ghcn_stations", "fr_departements"}

EVAL_BUNDLES = [
    ["uk_police_crimes"], ["uk_police_crimes", "uk_local_authorities"], ["nl_municipalities"],
    ["nl_municipalities", "eu_nuts_regions"], ["br_fire_hotspots"], ["br_fire_hotspots", "br_sp_municipalities"],
    ["br_sp_municipalities"], ["sg_parks"], ["zm_health_facilities"], ["zm_health_facilities", "geonames_cities"],
    ["power_plants"], ["power_plants", "countries"], ["power_plants", "eu_nuts_regions"], ["tokyo_places"],
]
# Held-out tables of the second expansion (gold v2): new storage styles on unseen tables.
EVAL_NEW_BUNDLES = [
    ["ghcn_stations"], ["ghcn_stations", "countries"], ["ghcn_stations", "us_counties"],
    ["fr_departements"], ["fr_departements", "geonames_cities"], ["fr_departements", "eu_nuts_regions"],
]

# Table bundles that make sense together (single-table and multi-table); training tables only.
BUNDLES = [
    ["countries"], ["populated_places"], ["airports"], ["lisbon_places"], ["lisbon_buildings"],
    ["lisbon_roads"], ["nyc_taxi_trips"],
    ["countries", "populated_places"], ["countries", "airports"], ["countries", "rivers"],
    ["countries", "lakes"], ["airports", "populated_places"], ["ports", "countries"],
    ["nyc_taxi_zones", "nyc_taxi_trips"], ["lisbon_places", "lisbon_buildings"],
    ["lisbon_places", "lisbon_roads"], ["lisbon_buildings", "lisbon_roads"],
    ["countries", "rivers", "lakes"],
    ["uk_naptan_stops"], ["uk_naptan_stops", "uk_local_authorities"], ["uk_local_authorities", "geonames_cities"],
    ["eu_nuts_regions"], ["eu_nuts_regions", "geonames_cities"], ["eu_nuts_regions", "airports"],
    ["paris_trees"], ["paris_trees", "paris_velib_stations"], ["paris_velib_stations", "eu_nuts_regions"],
    ["bike_share_stations"], ["bike_share_stations", "geonames_cities"],
    ["jp_prefectures"], ["jp_prefectures", "usgs_earthquakes"], ["jp_prefectures", "geonames_cities"],
    ["in_districts"], ["in_districts", "geonames_cities"], ["in_districts", "ourairports"],
    ["usgs_earthquakes"], ["usgs_earthquakes", "countries"], ["usgs_earthquakes", "populated_places"],
    ["ourairports", "ourairports_runways"], ["ourairports", "countries"], ["ourairports", "geonames_cities"],
    ["geonames_cities"], ["geonames_cities", "countries"],
]
# Second expansion (training set v2): the new tables alone and with the tables they join to.
NEW_BUNDLES = [
    ["states_provinces"], ["states_provinces", "geonames_cities"], ["states_provinces", "airports"],
    ["states_provinces", "usgs_earthquakes"], ["states_provinces", "countries"],
    ["time_zones"], ["time_zones", "geonames_cities"], ["time_zones", "airports"],
    ["railroads"], ["railroads", "countries"], ["railroads", "populated_places"],
    ["marine_areas"], ["marine_areas", "ports"], ["marine_areas", "tsunami_events"],
    ["us_counties"], ["us_counties", "geonames_cities"], ["us_counties", "usgs_earthquakes"], ["us_counties", "ourairports"],
    ["world_bank_indicators"], ["world_bank_indicators", "countries"], ["world_bank_indicators", "geonames_cities"],
    ["openflights_routes", "openflights_airlines"], ["openflights_routes", "ourairports"],
    ["nairobi_places"], ["nairobi_roads"], ["nairobi_places", "nairobi_roads"],
    ["cdmx_buildings"], ["cdmx_buildings", "bike_share_stations"],
    ["tsunami_events"], ["tsunami_events", "countries"], ["tsunami_events", "usgs_earthquakes"],
    ["volcano_eruptions"], ["volcano_eruptions", "populated_places"], ["volcano_eruptions", "tsunami_events"],
]
# Third expansion (training set v3), by focus. CRS: projected coordinates beside or as the geometry; nested: Overture.
V3_COLS_BUNDLES = [  # projected x/y number columns beside a lon/lat geometry
    ["lisbon_pois_pt"], ["lisbon_pois_pt", "lisbon_roads"], ["paris_velib_l93"], ["paris_velib_l93", "paris_trees"],
    ["us_airports_albers"], ["us_airports_albers", "usgs_earthquakes"], ["de_cities_utm"], ["de_cities_utm", "airports"],
    ["ch_cities_lv95"], ["ch_cities_lv95", "countries"], ["uk_naptan_stops"], ["uk_naptan_stops", "uk_local_authorities"],
]
V3_PROJ_BUNDLES = [  # geometry stored in a projected CRS, alone and joined to lon/lat or other projected tables
    ["uk_districts_bng"], ["uk_districts_bng", "geonames_cities"], ["uk_districts_bng", "uk_naptan_stops"],
    ["in_districts_utm"], ["in_districts_utm", "ourairports"], ["nairobi_roads_utm"], ["nairobi_roads_utm", "nairobi_places"],
    ["jp_prefectures_jgd"], ["jp_prefectures_jgd", "usgs_earthquakes"], ["us_counties", "us_airports_albers"],
    ["us_counties"], ["us_counties", "usgs_earthquakes"],
]
V3_NESTED_BUNDLES = [
    ["berlin_places"], ["berlin_places", "geonames_cities"], ["lagos_places"], ["lagos_land_use"],
    ["lagos_places", "lagos_land_use"], ["lisbon_places"], ["nairobi_places"], ["lisbon_places", "lisbon_roads"],
    ["nairobi_places", "nairobi_roads"], ["cdmx_buildings"], ["lisbon_buildings"],
]
# Hard questions on the existing training bundles (RL needs questions the model sometimes fails).
V3_HARD_BUNDLES = [b for b in BUNDLES + NEW_BUNDLES if "eu_nuts_regions" not in b]  # publishable only: EU NUTS is non-commercial
assert not any(t in HELD_OUT for b in BUNDLES + NEW_BUNDLES + V3_COLS_BUNDLES + V3_PROJ_BUNDLES + V3_NESTED_BUNDLES for t in b), \
    "held-out table in a training bundle"

SKILLS = [
    "spatial predicates (ST_Intersects / ST_Within / ST_Contains / ST_Touches) for filtering",
    "spatial join with aggregation (e.g. count/sum points per polygon)",
    "distance and nearest-neighbour queries (ST_Distance_Sphere / ST_DWithin, ORDER BY distance LIMIT k, LATERAL)",
    "measurement in real units (area/length via ST_Area_Spheroid, ST_Length_Spheroid, or ST_Transform to a metric CRS)",
    "geometry construction and overlay (ST_Buffer, ST_Union_Agg, ST_Intersection, ST_Difference, ST_ConvexHull, ST_Centroid)",
    "nested Overture-style data: struct fields, lists, UNNEST, list functions, JSON-like attributes",
    "window functions and per-group ranking (ROW_NUMBER, RANK, running totals) combined with spatial attributes",
    "analytical SQL: GROUP BY / HAVING / CTEs / CASE / date-time functions / QUALIFY",
    "bounding-box and envelope filtering (ST_MakeEnvelope, bbox comparisons, ST_Extent)",
    "output shaping: ST_AsGeoJSON, ST_AsText, ST_X/ST_Y, ROUND, string formatting of results",
]
# v3 focus skills for the projected-coordinate bundles: the failure modes seen in the demo model and on gold v2.
# v3.1: output-column choice. Training tables that have a code/ID and a name column, or an official value column
# (gold v1 failures were mostly a code where a name was asked, or a computed area where the official one was asked).
V31_NAMES_BUNDLES = [
    ["airports"], ["ch_cities_lv95"], ["countries"], ["de_cities_utm"], ["geonames_cities"], ["nyc_taxi_zones"],
    ["openflights_airlines"], ["ourairports"], ["paris_velib_stations"], ["populated_places"], ["states_provinces"],
    ["uk_districts_bng"], ["uk_naptan_stops"], ["us_counties"], ["world_bank_indicators"], ["volcano_eruptions"],
    ["countries", "world_bank_indicators"], ["states_provinces", "countries"], ["geonames_cities", "countries"],
    ["ourairports", "countries"], ["airports", "countries"], ["us_counties", "us_airports_albers"],
    ["uk_districts_bng", "uk_naptan_stops"], ["populated_places", "countries"], ["openflights_airlines", "countries"],
    ["paris_velib_stations", "paris_trees"], ["nyc_taxi_zones", "nyc_taxi_trips"],
]
assert not any(t in HELD_OUT or t == "eu_nuts_regions" for b in V31_NAMES_BUNDLES for t in b), "held-out table in v3.1 bundles"
NAMES_SKILLS = [
    "output column choice: the table has both a code/ID column and a human-readable name column; the question asks for the things by what they are ('which counties', 'list the airports', 'name the provinces') without naming columns, so return the name column (add the code only if the question asks for codes or IDs)",
    "official attribute vs computed value: the table has an official figure (population, area_sqkm, capacity, elevation, pop_est); use that column when the question asks for the official, reported or listed value, and compute from the geometry only when it asks for the measured or geometric value",
    "joins and filters on codes, answers with names: join or filter through code columns (ISO codes, GEOID, IATA, station codes) but return the name columns the question asks about",
]
COLS_SKILLS = [
    "output lon/lat of rows from the lon/lat geometry (ST_X/ST_Y) on a table that also has projected x/y number columns; the projected columns are not longitude/latitude",
    "a point or box given in the projected CRS (easting/northing metres): filter or measure distances with the projected number columns, or ST_Transform that point to EPSG:4326 before comparing it with the lon/lat geometry",
    "output projected coordinates (metres) of rows, or convert a lon/lat point the user gives into the projected CRS",
]
PROJ_SKILLS = [
    "distance and nearest-neighbour queries on a geometry stored in a projected CRS (metres): ST_Distance / ST_DWithin directly, transforming any lon/lat input point into that CRS first",
    "area and length on a geometry stored in a projected CRS (metres): ST_Area / ST_Length directly, converting to km2 or km",
    "joins between a projected-CRS table and a lon/lat table: ST_Transform one side so both are in the same CRS before any spatial predicate",
]
NESTED_SKILLS = [s for s in SKILLS if s.startswith(("nested", "window", "analytical"))]
HARD_SKILLS = [s for s in SKILLS if s.startswith(("window", "analytical", "distance", "geometry construction", "nested", "measurement"))]
DIFFICULTIES = ["easy", "medium", "hard"]
STYLES = [
    "terse keyword-style requests a GIS analyst types into a search box",
    "full natural sentences from a non-technical user who does not know column names",
    "precise analyst questions that mention units and thresholds",
    "questions phrased as tasks ('give me', 'list', 'map', 'compare')",
    # Agent callers: the model is also a tool for LLM agents, which write explicit, schema-aware requests.
    "requests from an LLM agent calling this model as a tool: explicit and unambiguous, may name tables and columns and the exact output columns wanted",
    "one-line sub-task instructions from an agent's plan, stating filters, units, ordering and row limit explicitly",
]


LONLAT_CRS = ("EPSG:4326", "OGC:CRS84", "EPSG:4979")


def _projected(geometry_type):
    """True for a GEOMETRY('<crs>') type whose CRS is not a lon/lat one (us_counties, fr_departements, *_bng, *_utm)."""
    m = re.search(r"GEOMETRY\('([^']+)'\)", geometry_type)
    return bool(m) and m.group(1) not in LONLAT_CRS


def con():
    c = duckdb.connect()
    c.execute("LOAD spatial")
    c.execute("SET geometry_always_xy = true")  # DuckDB 2.0: lon/lat axis order for spheroid fns
    for p in sorted(LAKE.glob("*.parquet")):
        if p.stem in TABLE_DOCS:
            # Sources label lon/lat as EPSG:4326, OGC:CRS84 or EPSG:4979; DuckDB 2.0 refuses to join across labels.
            # Projected columns (us_counties, fr_departements) keep their CRS.
            lonlat = [n for n, t, *_ in c.execute(f"DESCRIBE SELECT * FROM '{p}'").fetchall()
                      if t.startswith("GEOMETRY") and not _projected(t)]
            star = "* REPLACE (" + ", ".join(f'"{n}"::GEOMETRY::GEOMETRY(\'EPSG:4326\') AS "{n}"' for n in lonlat) + ")" if lonlat else "*"
            c.execute(f"CREATE VIEW {p.stem} AS SELECT {star} FROM '{p}'")
    return c


def _short(v, n=60):
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def schema_card(c, table):
    """Compact, model-readable description of one table, derived from the data."""
    n = c.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    lines = [f"TABLE {table}  -- {TABLE_DOCS[table]} rows={n}"]
    for name, typ, *_ in c.execute(f"DESCRIBE {table}").fetchall():
        hint = ""
        if typ.startswith("GEOMETRY"):
            gt = c.execute(f'SELECT list(DISTINCT ST_GeometryType("{name}")::VARCHAR ORDER BY ST_GeometryType("{name}")::VARCHAR) FROM {table}').fetchone()[0]
            ext = c.execute(f'SELECT [round(ST_XMin(e),3), round(ST_YMin(e),3), round(ST_XMax(e),3), round(ST_YMax(e),3)] FROM (SELECT ST_Extent_Agg("{name}") e FROM {table})').fetchone()[0]
            hint = f"types={gt} extent={_short(ext, 90)}"
        elif typ.startswith(("STRUCT", "MAP")) or typ.endswith("[]"):
            ex = c.execute(f'SELECT "{name}" FROM {table} WHERE "{name}" IS NOT NULL LIMIT 1').fetchone()
            hint = f"example={_short(ex[0] if ex else None, 160)}"
            typ = _short(typ, 600)
        elif typ in ("VARCHAR",):
            top = c.execute(
                f'SELECT "{name}", count(*) k FROM {table} WHERE "{name}" IS NOT NULL '
                f"GROUP BY 1 ORDER BY k DESC, 1 LIMIT 6"  # tie-break so the card is the same on every run
            ).fetchall()
            distinct = c.execute(f'SELECT approx_count_distinct("{name}") FROM {table}').fetchone()[0]
            if distinct > 0.5 * n:  # id-like / free text: a couple of examples is enough
                hint = f"distinct~{distinct} e.g. {[_short(t[0], 40) for t in top[:2]]}"
            else:
                hint = f"distinct~{distinct} top={[_short(t[0], 30) for t in top]}"
        elif typ in ("BIGINT", "INTEGER", "DOUBLE", "FLOAT", "DECIMAL", "TIMESTAMP", "TIMESTAMP_NS") or typ.startswith("DECIMAL"):
            lo, hi = c.execute(f'SELECT min("{name}"), max("{name}") FROM {table}').fetchone()
            hint = f"range=[{lo}, {hi}]"
        elif typ == "BOOLEAN":
            hint = "true/false"
        lines.append(f"  {name} {typ}  -- {hint}")
    return "\n".join(lines)


def grounding(c, table, seed, n_rows=5, max_values=40):
    """Real values for the generator only (not the student): random rows and full low-cardinality value lists."""
    cols, name_col, values = [], None, []
    for name, typ, *_ in c.execute(f"DESCRIBE {table}").fetchall():
        if typ.startswith("GEOMETRY"):
            crs = re.search(r"'(EPSG:\d+)'", typ)
            centroid = f'ST_Centroid("{name}")'
            if crs and crs.group(1) != "EPSG:4326":  # projected: show lon/lat to the generator anyway
                centroid = f"ST_Transform({centroid}, '{crs.group(1)}', 'EPSG:4326', always_xy := true)"
            cols.append(f"round(ST_X({centroid}), 4) AS lon, round(ST_Y({centroid}), 4) AS lat")
        elif name == "wkt":
            cols.append("round(ST_X(ST_Centroid(ST_GeomFromText(wkt))), 4) AS lon, round(ST_Y(ST_Centroid(ST_GeomFromText(wkt))), 4) AS lat")
        elif typ.startswith('STRUCT("primary"'):
            cols.append(f'"{name}"."primary" AS "{name}.primary"')
            name_col = name_col or f'"{name}"."primary"'
        elif typ.startswith(("STRUCT", "MAP")) or typ.endswith("[]") or name == "id":
            continue
        else:
            cols.append(f'"{name}"')
            if name == "name":
                name_col = '"name"'
            if typ == "VARCHAR":
                distinct = c.execute(f'SELECT count(DISTINCT "{name}") FROM {table}').fetchone()[0]
                if distinct <= max_values:
                    vals = c.execute(f'SELECT list(DISTINCT "{name}" ORDER BY "{name}") FROM {table} WHERE "{name}" IS NOT NULL').fetchone()[0]
                    values.append(f"  {name}: {vals}")
    where = f"WHERE {name_col} IS NOT NULL" if name_col else ""
    rows = c.execute(
        f"SELECT {', '.join(cols)} FROM (SELECT * FROM {table} {where}) USING SAMPLE reservoir({n_rows} ROWS) REPEATABLE ({seed})"
    )
    header = [d[0] for d in rows.description]
    lines = [f"REAL ROWS from {table} (random sample; centroid lon/lat):"]
    lines += ["  " + ", ".join(f"{h}={_short(v, 40)}" for h, v in zip(header, r, strict=True) if v is not None) for r in rows.fetchall()]
    if values:
        lines.append(f"ALL VALUES in {table}:")
        lines += values
    return "\n".join(lines)


GEN_PROMPT = """You are generating training data for a small text-to-SQL model that writes DuckDB SQL (with the spatial extension loaded) for geospatial questions.

Below are the tables available. Each is a DuckDB view with exactly the columns shown.

{cards}

Real data to ground the questions in (use these names, categories and coordinates as literals):

{grounding}

Write {k} diverse (question, sql) pairs for these tables.
- Focus skill: {skill}
- Difficulty: {difficulty}
- Question style: {style}

Rules:
- SQL must be a single read-only DuckDB SELECT (CTEs allowed) that runs on exactly these tables and columns. Use only DuckDB / DuckDB-spatial functions.
- Geometry columns are EPSG:4326 lon/lat degrees unless their type in the card names another CRS (then coordinates are metres in that CRS; ST_Transform to 'EPSG:4326' for lon/lat). Some tables have no geometry column: build points with ST_Point(longitude, latitude), or parse a WKT text column with ST_GeomFromText. Use spheroid functions or ST_Transform(geom, 'EPSG:4326', '<metric EPSG>', always_xy := true) when the question asks for metres/km. Note ST_Distance on 4326 returns degrees.
- Only use literal values (names, categories, codes) that appear in the real rows, value lists or top values above. The query should return at least one row.
- Do not name places, neighbourhoods or landmarks that are not in the data. If a question needs an area or point that is not a row in the data, give its coordinates explicitly in the question.
- Never measure distances, buffers or areas in EPSG:3857 (Web Mercator) or EPSG:6933; their scale is wrong away from the equator. Use the spheroid functions or a local metric CRS (UTM zone or national grid).
- Results must be deterministic: no current_date, now() or random(); whenever you use LIMIT, ORDER BY columns that make the order unique.
- Watch join fan-out: do not SUM a per-country (or per-parent) value after joining to many child rows.
- Return geometries as ST_AsGeoJSON(...) only when the user would want the shape; otherwise return attributes.
- Every question must be answerable from the data alone and must not mention column or table names unless the style says so.
- Make the {k} pairs differ in intent, not just in literal values.

DuckDB spatial is NOT PostGIS. `SET geometry_always_xy = true` is active (lon/lat order). Differences that matter:
- No SRID arguments and no ST_SetSRID: ST_MakeEnvelope(xmin, ymin, xmax, ymax), ST_GeomFromText(wkt), ST_Point(lon, lat).
- ST_Transform takes CRS strings, not integers: ST_Transform(geom, 'EPSG:4326', 'EPSG:3763', always_xy := true).
- No GEOGRAPHY type and no 'spheroid' / use_spheroid argument on ST_Distance or ST_Area. For metres use ST_Distance_Sphere / ST_Distance_Spheroid / ST_DWithin_Spheroid (POINT inputs only), ST_Area_Spheroid, ST_Length_Spheroid, or ST_Transform to a metric CRS. For distances involving lines or polygons, transform to a metric CRS first.
- ST_Collect takes a list: ST_Collect(list(geom)). Aggregates are ST_Union_Agg(geom) and ST_Extent_Agg(geom).
- Table geometry columns carry a CRS type. ST_Distance_Spheroid and ST_DWithin_Spheroid reject it, so cast both arguments: ST_Distance_Spheroid(a.geometry::GEOMETRY, ST_Point(lon, lat)).
- A UTM zone is only valid for data inside that zone; for continental or global extents use the spheroid functions instead.
- List lambdas use the Python-style syntax: list_transform(l, lambda x: x + 1). The arrow form x -> x + 1 is rejected.

Return ONLY a JSON array, no markdown fences:
[{{"question": "...", "sql": "...", "skills": ["..."], "difficulty": "{difficulty}"}}]"""


def make_prompts(n, seed, out_dir="prompts", split="train"):
    rnd = random.Random(seed)
    c = con()
    cards = {t: schema_card(c, t) for t in TABLE_DOCS}
    out = HERE / out_dir
    out.mkdir(exist_ok=True)
    # Stratified: cycle skills/difficulties, walk a shuffled bundle list so coverage is even.
    bundles = {"eval": EVAL_BUNDLES, "evalnew": EVAL_NEW_BUNDLES, "new": NEW_BUNDLES, "v3cols": V3_COLS_BUNDLES, "v3proj": V3_PROJ_BUNDLES,
               "v3nested": V3_NESTED_BUNDLES, "v3hard": V3_HARD_BUNDLES, "v31names": V31_NAMES_BUNDLES}.get(split, BUNDLES)[:]
    skills = {"v3cols": COLS_SKILLS, "v3proj": PROJ_SKILLS, "v3nested": NESTED_SKILLS, "v3hard": HARD_SKILLS,
              "v31names": NAMES_SKILLS}.get(split, SKILLS)
    difficulties = ["hard"] if split == "v3hard" else DIFFICULTIES
    rnd.shuffle(bundles)
    for i in range(n):
        bundle = bundles[i % len(bundles)]
        meta = dict(id=f"s{seed}_{i:03d}", tables=bundle, skill=skills[(i + i // len(bundles)) % len(skills)],
                    difficulty=difficulties[i % len(difficulties)], style=rnd.choice(STYLES), k=6)
        prompt = GEN_PROMPT.format(
            cards="\n\n".join(cards[t] for t in bundle),
            grounding="\n\n".join(grounding(c, t, seed * 1000 + i) for t in bundle),
            **{k: meta[k] for k in ("skill", "difficulty", "style", "k")},
        )
        (out / f"{meta['id']}.txt").write_text(prompt)
        (out / f"{meta['id']}.json").write_text(json.dumps(meta))
    print(f"wrote {n} prompts to {out}")


QUERY_TIMEOUT_S = 30
# Hard cap on a query process's resident memory. DuckDB's memory_limit does not cover allocations made by the
# spatial extension (GEOS), so one generated query once grew to 13.5 GB and the kernel OOM-killed the session.
# The parent polls the child's RSS and kills it past this cap; 4 workers x 1.2 GB fits the ~6 GB free on the laptop VM.
QUERY_RSS_CAP_MB = int(os.environ.get("GAZET_QUERY_RSS_MB", "1200"))
# Comparison children run two queries (2x cap each), so fewer of them run at once: 2 x 2.4 GB worst case.
COMPARE_WORKERS = int(os.environ.get("GAZET_COMPARE_WORKERS", "2"))  # keep workers x 2 x cap under free RAM
FORBIDDEN = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|COPY|ATTACH|INSTALL|LOAD|PRAGMA|SET)\b", re.IGNORECASE)


def exec_one(sql):
    """Run one query on a fresh connection and summarise the result (used inside a worker process)."""
    c = con()
    c.execute("SET threads=2")
    c.execute("SET memory_limit='1GB'")
    t = time.time()
    try:
        cur = c.execute(sql)
        data = cur.fetchmany(1001)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")
    all_null = bool(data) and all(v is None for row in data for v in row)
    return dict(
        n_rows=len(data), ms=round((time.time() - t) * 1000), cols=[d[0] for d in cur.description],
        preview=[[_short(v, 40) for v in row] for row in data[:8]], all_null=all_null,
        ok=len(data) > 0 and not all_null, error=None if data and not all_null else ("empty result" if not data else "all-null result"),
    )


def _validate_row(r):
    sql = r["sql"].strip().rstrip(";")
    res = dict(r, ok=False, error=None, n_rows=None, ms=None, preview=None)
    if FORBIDDEN.search(re.sub(r"'[^']*'", "''", sql)):
        res["error"] = "forbidden statement"
        return res
    # Each query runs in its own process, so a crash, memory blow-up or hang only fails that query.
    rc, out, err, killed = run_capped([sys.executable, "-I", __file__, "exec1"], sql, QUERY_TIMEOUT_S + 10)
    if killed:
        res["error"] = f"timeout >{QUERY_TIMEOUT_S}s" if killed == "timeout" else killed
        return res
    if rc != 0 or not out.strip():
        res["error"] = f"crash (exit {rc}): {err.strip().splitlines()[-1][:150] if err.strip() else ''}"
        return res
    res.update(json.loads(out))
    return res


def run_capped(cmd, stdin_text, timeout, rss_cap_mb=None):
    """Run a query subprocess, killing it past `timeout` seconds or the RSS cap.

    Returns (returncode, stdout, stderr, killed) with killed None, "timeout" or "memory >N MB".
    """
    cap = rss_cap_mb or QUERY_RSS_CAP_MB
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    killed = None

    def watch():
        nonlocal killed
        t0 = time.time()
        while p.poll() is None:
            if time.time() - t0 > timeout:
                killed = "timeout"
            elif _rss_mb(p.pid) > cap:
                killed = f"memory >{cap} MB"
            if killed:
                p.kill()
                return
            time.sleep(0.05)

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    out, err = p.communicate(stdin_text)
    w.join()
    return p.returncode, out, err, killed


def _rss_mb(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0


def validate(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(_validate_row, rows))
    outp = Path(path).with_suffix(".validated.jsonl")
    outp.write_text("\n".join(json.dumps(r, default=str) for r in results))
    ok = sum(r["ok"] for r in results)
    print(f"{ok}/{len(results)} executed with non-empty results -> {outp}")
    for r in results:
        if not r["ok"]:
            print(f"  FAIL [{r.get('scenario')}] {r['error']}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cards":
        c = con()
        for t in TABLE_DOCS:
            print(schema_card(c, t), "\n")
    elif cmd == "prompts":
        make_prompts(int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:6])
    elif cmd == "validate":
        validate(sys.argv[2])
    elif cmd == "exec1":
        print(json.dumps(exec_one(sys.stdin.read()), default=str))
