/** The page's one MapLibre map, shared by the Places and SQL tabs (each draws into its own source). */

import * as maplibregl from 'maplibre-gl';
import 'maplibre-gl/dist/maplibre-gl.css';
// MapLibre looks for its worker next to the bundle, which Vite's build does not emit; hand it the bundled file.
import maplibreWorker from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';

export type Layer = 'result' | 'sql';

maplibregl.setWorkerUrl(maplibreWorker);
export const map = new maplibregl.Map({
  container: 'map',
  style: 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',
  center: [0, 20],
  zoom: 1.5,
});
const empty: GeoJSON.FeatureCollection = { type: 'FeatureCollection', features: [] };

export const mapReady = new Promise<void>((resolve) => map.on('load', () => resolve()));
mapReady.then(() => {
  map.addSource('result', { type: 'geojson', data: empty });
  map.addLayer({ id: 'result-fill', type: 'fill', source: 'result', paint: { 'fill-color': '#2f7d6d', 'fill-opacity': 0.35 } });
  map.addLayer({ id: 'result-line', type: 'line', source: 'result', paint: { 'line-color': '#1d5247', 'line-width': 1.5 } });
  map.on('click', 'result-fill', (e: maplibregl.MapLayerMouseEvent) => {
    const p = e.features?.[0]?.properties;
    if (p) new maplibregl.Popup().setLngLat(e.lngLat).setText(`${p.name ?? 'result'} ${p.subtype ? `(${p.subtype})` : ''}`).addTo(map);
  });

  // SQL tab: any geometry type; a click shows the row.
  map.addSource('sql', { type: 'geojson', data: empty });
  const polys: maplibregl.FilterSpecification = ['in', ['geometry-type'], ['literal', ['Polygon', 'MultiPolygon']]];
  const points: maplibregl.FilterSpecification = ['in', ['geometry-type'], ['literal', ['Point', 'MultiPoint']]];
  map.addLayer({ id: 'sql-fill', type: 'fill', source: 'sql', filter: polys, paint: { 'fill-color': '#2f7d6d', 'fill-opacity': 0.3 } });
  map.addLayer({ id: 'sql-line', type: 'line', source: 'sql', filter: ['!', points], paint: { 'line-color': '#1d5247', 'line-width': 1.5 } });
  map.addLayer({
    id: 'sql-point', type: 'circle', source: 'sql', filter: points,
    paint: { 'circle-radius': 4.5, 'circle-color': '#2f7d6d', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1, 'circle-opacity': 0.85 },
  });
  for (const id of ['sql-fill', 'sql-line', 'sql-point']) {
    map.setLayoutProperty(id, 'visibility', 'none');
    map.on('click', id, (e: maplibregl.MapLayerMouseEvent) => {
      const p = e.features?.[0]?.properties ?? {};
      const div = document.createElement('div');
      div.className = 'sql-popup';
      for (const [k, v] of Object.entries(p)) {
        const row = document.createElement('div');
        const b = document.createElement('b');
        b.textContent = `${k}: `;
        row.append(b, String(v));
        div.append(row);
      }
      new maplibregl.Popup({ maxWidth: '320px' }).setLngLat(e.lngLat).setDOMContent(div).addTo(map);
    });
  }
});

/** Show one tab's layers and hide the other's. */
export function showLayers(layer: Layer): void {
  const vis = (on: boolean) => (on ? 'visible' : 'none');
  for (const id of ['result-fill', 'result-line']) map.setLayoutProperty(id, 'visibility', vis(layer === 'result'));
  for (const id of ['sql-fill', 'sql-line', 'sql-point']) map.setLayoutProperty(id, 'visibility', vis(layer === 'sql'));
}

export function showResult(fc: GeoJSON.FeatureCollection, layer: Layer = 'result'): void {
  (map.getSource(layer) as maplibregl.GeoJSONSource).setData(fc);
  const b = new maplibregl.LngLatBounds();
  const visit = (c: any): void => (typeof c[0] === 'number' ? void b.extend(c as [number, number]) : c.forEach(visit));
  for (const f of fc.features) {
    const g = f.geometry as any;
    (g.type === 'GeometryCollection' ? g.geometries : [g]).forEach((x: any) => visit(x.coordinates));
  }
  if (!b.isEmpty()) map.fitBounds(b, { padding: 40, maxZoom: layer === 'sql' ? 14 : 10, duration: 800 });
}
