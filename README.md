# TrenchTwin

Prototipo de procesado de nubes de puntos de zanjas: geometría, servicios enterrados, QA, exportaciones, visor web y API REST.

## Qué hace
- **Geometría** (`geometry.py`): largo, ancho, profundidad, volumen, pendiente del fondo y secciones transversales.
- **Servicios** (`utilities.py`): detecta tuberías que cruzan la zanja (ajuste de círculo) y calcula su recubrimiento.
- **QA** (`qa.py`): comprobaciones con umbrales configurables (`QAConfig`).
- **Exportaciones** (`exports.py`): PLY, XYZ, GeoJSON de servicios, informe JSON, sección CSV.
- **API + visor** (`api.py`, `viewer/index.html`): sube un XYZ o carga una zanja demo y míralo en 3D.

## Uso
```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
trenchtwin demo --out out        # zanja sintética -> out/report.json, cloud.ply, utilities.geojson
trenchtwin process scan.xyz      # tu propia nube (XYZ o PLY ascii)
trenchtwin serve                 # http://127.0.0.1:8000  (visor + API, docs en /docs)
```

## API
`POST /scans` (archivo XYZ) · `POST /scans/demo` · `GET /scans/{id}/report` · `/section?x=` · `/utilities.geojson` · `/cloud.xyz` · `/points`

Sistema de coordenadas local: X a lo largo de la zanja, Y a través, Z arriba (suelo en ~0).

## Siguiente
Importar LAS/LAZ, CRS real en GeoJSON, persistencia de escaneos, detección de otros servicios (cables), informe PDF.
