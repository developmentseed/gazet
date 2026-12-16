"""Third lake expansion (training set v3): coordinate layouts the model gets wrong, and more nested Overture data.

Two groups, training tables only:

- Projected coordinates beside a lon/lat geometry, as plain number columns (the sg_parks / uk_naptan_stops layout the
  demo model gets wrong: asked for lon/lat it returns the projected numbers, and given a point in the projected CRS
  it compares it with the lon/lat geometry). Derived from tables already in the lake, under new names, with the
  projected columns named in different styles (x/y, easting/northing, E/N, rechtswert/hochwert).
- Geometry stored in a projected CRS (the us_counties / fr_departements layout; gold v2 distance and measurement
  questions on it score 18% / 33%): derived tables whose geometry column is in a national grid or UTM zone.
- New Overture tables (nested structs and lists scored 30% on gold v1), from release 2026-11-18.0.

Derived tables keep their source's licence. Overture: CDLA Permissive 2.0 / ODbL by source (places), ODbL (base).

Usage: python build_lake_v3.py [builder ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_lake_world as w  # noqa: E402

OV = "s3://overturemaps-us-west-2/release/2026-11-18.0"
L = w.LAKE

LICENSES = {
    "lisbon_pois_pt": "Overture Maps (CDLA Permissive 2.0 / ODbL by source), derived from lisbon_places",
    "paris_velib_l93": "ODbL (Ville de Paris), derived from paris_velib_stations",
    "us_airports_albers": "Public domain (OurAirports), derived from ourairports",
    "de_cities_utm": "CC BY 4.0 (GeoNames), derived from geonames_cities",
    "ch_cities_lv95": "CC BY 4.0 (GeoNames), derived from geonames_cities",
    "uk_districts_bng": "Open Government Licence v3.0 (ONS), derived from uk_local_authorities",
    "in_districts_utm": "DataMeet maps, Census 2011 districts (verify CC BY licence), derived from in_districts",
    "nairobi_roads_utm": "Overture Maps (ODbL), derived from nairobi_roads",
    "jp_prefectures_jgd": "Derived from MLIT National Land Numerical Information (dataofjapan/land)",
    "berlin_places": "Overture Maps (CDLA Permissive 2.0 / ODbL by source)",
    "lagos_places": "Overture Maps (CDLA Permissive 2.0 / ODbL by source)",
    "lagos_land_use": "Overture Maps (ODbL)",
}


def _src(t):
    return f"'{L / (t + '.parquet')}'"


def _xy(geom, crs, x, y, digits=1):
    """Projected x/y number columns from a lon/lat point geometry."""
    p = f"ST_Transform({geom}::GEOMETRY, 'EPSG:4326', '{crs}', always_xy := true)"
    return f"round(ST_X({p}), {digits}) AS {x}, round(ST_Y({p}), {digits}) AS {y}"


def _proj(geom, crs, name):
    """A geometry column reprojected from lon/lat into a projected CRS, typed with that CRS."""
    return f"ST_Transform({geom}::GEOMETRY, 'EPSG:4326', '{crs}', always_xy := true)::GEOMETRY('{crs}') AS {name}"


# --- projected number columns beside a lon/lat geometry -------------------------------------------------------------

def lisbon_pois_pt():
    # PT-TM06/ETRS89 (EPSG:3763) metres as x_pt / y_pt.
    w.write("lisbon_pois_pt", f"""
        SELECT id, names."primary" AS name, basic_category AS category, confidence, addresses[1].freeform AS address,
               {_xy('geometry', 'EPSG:3763', 'x_pt', 'y_pt')}, geometry
        FROM {_src('lisbon_places')} WHERE names."primary" IS NOT NULL""")


def paris_velib_l93():
    # Lambert-93 (EPSG:2154) as x_l93 / y_l93.
    w.write("paris_velib_l93", f"""
        SELECT stationcode, name, capacity, {_xy('geometry', 'EPSG:2154', 'x_l93', 'y_l93')}, geometry
        FROM {_src('paris_velib_stations')}""")


def us_airports_albers():
    # CONUS Albers (EPSG:5070) as easting_m / northing_m; lower 48 only (the CRS is not valid elsewhere).
    w.write("us_airports_albers", f"""
        SELECT ident, type, name, elevation_ft, iso_region, municipality, iata_code,
               {_xy('geometry', 'EPSG:5070', 'easting_m', 'northing_m', 0)}, geometry
        FROM {_src('ourairports')}
        WHERE iso_country = 'US' AND type IN ('large_airport', 'medium_airport', 'small_airport')
          AND ST_X(geometry::GEOMETRY) BETWEEN -125 AND -66 AND ST_Y(geometry::GEOMETRY) BETWEEN 24 AND 50""")


def de_cities_utm():
    # German column names; ETRS89 / UTM 32N (EPSG:25832) as rechtswert / hochwert.
    w.write("de_cities_utm", f"""
        SELECT geonameid AS id, name, admin1_code AS bundesland_code, population AS einwohner, elevation AS hoehe_m,
               {_xy('geometry', 'EPSG:25832', 'rechtswert', 'hochwert', 0)}, geometry
        FROM {_src('geonames_cities')} WHERE country_code = 'DE'""")


def ch_cities_lv95():
    # Swiss LV95 (EPSG:2056) as upper-case E / N, the Swiss convention.
    w.write("ch_cities_lv95", f"""
        SELECT geonameid AS id, name, admin1_code AS canton_code, population, {_xy('geometry', 'EPSG:2056', 'E', 'N', 0)}, geometry
        FROM {_src('geonames_cities')} WHERE country_code = 'CH'""")


# --- geometry stored in a projected CRS ------------------------------------------------------------------------------

def uk_districts_bng():
    # British National Grid (EPSG:27700) polygons under geom_bng.
    w.write("uk_districts_bng", f"""
        SELECT lad23cd AS district_code, lad23nm AS district_name, {_proj('geometry', 'EPSG:27700', 'geom_bng')}
        FROM {_src('uk_local_authorities')}""")


def in_districts_utm():
    # One UTM zone only (43N, EPSG:32643, 72-78 E): the districts whose centroid falls inside it.
    w.write("in_districts_utm", f"""
        SELECT * EXCLUDE (geometry), {_proj('geometry', 'EPSG:32643', 'shape')}
        FROM {_src('in_districts')} WHERE ST_X(ST_Centroid(geometry::GEOMETRY)) BETWEEN 72 AND 78""")


def nairobi_roads_utm():
    # UTM 37S (EPSG:32737) linestrings, flattened names, under the_geom.
    w.write("nairobi_roads_utm", f"""
        SELECT id, names."primary" AS road_name, class, subclass, {_proj('geometry', 'EPSG:32737', 'the_geom')}
        FROM {_src('nairobi_roads')}""")


def jp_prefectures_jgd():
    # Japan Plane Rectangular CS IX (EPSG:6677, Tokyo region) for the Kanto prefectures only.
    w.write("jp_prefectures_jgd", f"""
        SELECT * EXCLUDE (geometry), {_proj('geometry', 'EPSG:6677', 'geom')}
        FROM {_src('jp_prefectures')}
        WHERE ST_X(ST_Centroid(geometry::GEOMETRY)) BETWEEN 138.9 AND 140.9 AND ST_Y(ST_Centroid(geometry::GEOMETRY)) BETWEEN 34.9 AND 37.2""")


# --- new Overture tables ---------------------------------------------------------------------------------------------

BERLIN = "bbox.xmin > 13.36 AND bbox.xmax < 13.43 AND bbox.ymin > 52.50 AND bbox.ymax < 52.54"
LAGOS = "bbox.xmin > 3.37 AND bbox.xmax < 3.45 AND bbox.ymin > 6.42 AND bbox.ymax < 6.47"


def berlin_places():
    w.write("berlin_places", f"""
        SELECT id, names, basic_category, taxonomy, confidence, operating_status, websites, phones, addresses, brand, geometry
        FROM read_parquet('{OV}/theme=places/type=place/*', hive_partitioning=1) WHERE {BERLIN}""")


def lagos_places():
    w.write("lagos_places", f"""
        SELECT id, names, basic_category, taxonomy, confidence, operating_status, websites, phones, addresses, brand, geometry
        FROM read_parquet('{OV}/theme=places/type=place/*', hive_partitioning=1) WHERE {LAGOS}""")


def lagos_land_use():
    w.write("lagos_land_use", f"""
        SELECT id, names, subtype, class, surface, geometry
        FROM read_parquet('{OV}/theme=base/type=land_use/*', hive_partitioning=1) WHERE {LAGOS}""")


BUILDERS = [lisbon_pois_pt, paris_velib_l93, us_airports_albers, de_cities_utm, ch_cities_lv95,
            uk_districts_bng, in_districts_utm, nairobi_roads_utm, jp_prefectures_jgd,
            berlin_places, lagos_places, lagos_land_use]

if __name__ == "__main__":
    only = set(sys.argv[1:])
    failed = []
    for b in BUILDERS:
        if only and b.__name__ not in only:
            continue
        try:
            b()
        except Exception as e:  # one source failing should not stop the rest
            failed.append(b.__name__)
            print(f"{b.__name__}: FAILED {type(e).__name__}: {str(e)[:300]}")
    print("failed:", failed or "none")
