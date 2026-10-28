# TrenchTwin

**Punktwolke eines offenen Leitungsgrabens hinein, vermessener und per QA geprüfter digitaler Zwilling heraus.**

[English](README.md) | [Architektur](docs/ARCHITECTURE.md) | [Modulvertrag](docs/CONTRACT.md) | [Roadmap](docs/ROADMAP.md) | [Benchmark](docs/BENCHMARK.md) | [Robustheit](docs/ROBUSTNESS.md) | [Georeferenzierung](docs/GEOREFERENCING.md)

TrenchTwin nimmt die Punktwolke eines offenen Grabens, etwa von einem Smartphone-LiDAR-Scan, und
macht daraus einen digitalen Zwilling. Es findet den Graben in beliebiger Ausrichtung auf geneigtem
Gelände, misst Länge, Breite, Tiefe und Aushubvolumen, erkennt die darin liegenden Rohre
(Durchmesser, Lage, Überdeckung), prüft das Ergebnis gegen konfigurierbare QA-Regeln und erzeugt die
Ausgaben, die auf der Baustelle und im Büro gebraucht werden: eine Bestands-**DXF** für CAD, eine
**GeoJSON** für GIS, einen **PDF-Bericht** sowie ein Datenpaket für einen browserbasierten
**3D-Viewer** mit Abstandsmessung. Alles steht als Python-Bibliothek, Kommandozeilenwerkzeug und
REST-API zur Verfügung und kommt mit Dockerfile und einem CI-Workflow (der Workflow ist noch nicht auf
einer gehosteten CI gelaufen).

> **Status: funktionierender Prototyp, nur auf synthetischen Daten validiert.** Die Pipeline läuft
> Ende-zu-Ende und ist gegen synthetische Szenen mit exakter Referenz (Ground Truth) getestet. Sie
> wurde **noch nicht** auf echten Smartphone-Scans validiert; das ist der erste Punkt der
> [Roadmap](docs/ROADMAP.md). Keine Genauigkeitsangabe in diesem Repository darf als Genauigkeit im
> Feld verstanden werden.

## Was umgesetzt ist und was geplant ist

| Bereich | Stand | Hinweise |
|---|---|---|
| Generator für synthetische Szenen mit exakter Referenz | Umgesetzt | Nur Gelände, Wände, Sohle und obere Rohrhälfte, so wie ein Smartphone sie sieht; Rauschen, Ausreißer, Drehung (Yaw), Neigung, mit Seed |
| Import und Bereinigung von Punktwolken | Umgesetzt | PLY, LAS/LAZ, XYZ/TXT/CSV, OBJ; 1-cm-Voxelraster und statistische Ausreißerentfernung |
| Grabenerkennung | Umgesetzt | Beliebiger Yaw, geneigtes Gelände, UTM-große Koordinaten; robuste Anpassung von Geländeebene, Vertiefung, Wänden und Sohle |
| Rohrerkennung | Umgesetzt | Gerade Rohre entlang der Grabenachse (bis zu 5 Grad Abweichung werden mitgeschätzt, siehe [Bekannte Fehlerfälle](#bekannte-fehlerfaelle)); Kreisanpassung im Querschnitt |
| Messwerte | Umgesetzt | Länge, mittlere Breite, max./mittlere Tiefe, Aushubvolumen per Rasterintegration, Rohrdurchmesser |
| QA-Regeln | Umgesetzt | Sieben Regelcodes mit konfigurierbaren Schwellwerten, siehe [QA-Regeln](#qa-regeln) |
| Export als DXF, GeoJSON, PDF | Umgesetzt | Siehe [Ausgabeformate](#ausgabeformate) |
| 3D-Web-Viewer | Umgesetzt | Einzelne HTML-Datei, Orbit-Steuerung, QA-Panel, Abstandswerkzeug mit zwei Klicks |
| CLI, REST-API, Docker, CI | Umgesetzt | `trenchtwin demo / process / serve / benchmark`; CI-Workflow für Python 3.10 bis 3.12 (noch nicht auf einer gehosteten CI gelaufen) |
| Genauigkeits-Benchmark auf synthetischen Szenen | Umgesetzt | Erzeugter Bericht in [docs/BENCHMARK.md](docs/BENCHMARK.md) |
| **Validierung auf echten Scans** | **Geplant** | Braucht echte Smartphone-Scans mit Referenzmessungen |
| **Georeferenzierung** | **Teilweise** | Eine manuelle starre XY-Platzierung (Drehung plus Versatz) und eine CRS-Bezeichnung werden auf DXF und GeoJSON angewandt, siehe [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md) (englisch). Nicht umgesetzt: GNSS, Schätzung aus Passpunkten, Umprojektion |
| Gebogene, abzweigende oder kreuzende Rohre; geböschte Wände; verbaute Gräben; mehrere Gräben pro Scan | Geplant | Heute nicht modelliert, siehe [Einschränkungen](#einschränkungen) |
| Persistenter Job-Speicher, Authentifizierung, asynchrone Verarbeitung in der API | Geplant | Die API hält Jobs im Arbeitsspeicher |

## Funktionsweise

```mermaid
flowchart LR
    S["synthetic.py<br/>Demo, Tests, Benchmark"] -.-> A
    A["Punktwolke<br/>.ply .las .laz .xyz .txt .csv .obj"] --> B["load_cloud + clean_cloud<br/>Voxelraster, Ausreißerentfernung"]
    B --> C["detect_trench<br/>Geländeebene, Vertiefung,<br/>Wände, Sohle"]
    C --> D["detect_pipes<br/>Kreisanpassung im<br/>Querschnitt"]
    D --> E["compute_measurements<br/>Länge, Breite, Tiefe, Volumen"]
    E --> F["run_qa<br/>Regelprüfung"]
    F --> G["TwinResult<br/>Wolke, Graben, Rohre,<br/>Messwerte, QA"]
    G --> H["DXF"]
    G --> I["GeoJSON"]
    G --> J["PDF-Bericht"]
    G --> K["viewer_data.json<br/>3D-Web-Viewer"]
```

Die CLI (`trenchtwin process`) und die REST-API (`POST /v1/process`) rufen dieselbe Funktion auf,
`trenchtwin.pipeline.process`. Details zu den Algorithmen stehen in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (englisch).

## Schnellstart

Voraussetzung ist Python 3.10 oder neuer. Im Wurzelverzeichnis des Repositorys:

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"          # ohne uv: python3.12 -m venv .venv && pip install -e ".[dev]"

trenchtwin demo --out out/demo      # synthetische Szene -> Pipeline -> alle Ausgaben
trenchtwin serve                    # REST-API unter http://127.0.0.1:8000 (läuft weiter; zweites Terminal nutzen)
```

`trenchtwin demo` erzeugt eine synthetische Szene (10 m Graben, zwei Rohre, 17 Grad Yaw, 2 Grad
Geländeneigung), lässt die Pipeline laufen, gibt die gemessenen Werte neben der bekannten Referenz
sowie das QA-Ergebnis aus und schreibt `twin.dxf`, `twin.geojson`, `report.pdf`,
`viewer_data.json` und `scene.ply` (die bereinigte Wolke) nach `out/demo`.

**Viewer öffnen.** Der Viewer ist eine statische Seite. Das Repository-Wurzelverzeichnis lokal
ausliefern und den Viewer auf das eben geschriebene Paket zeigen lassen:

```bash
python -m http.server 8080 --bind 127.0.0.1
# dann öffnen:
#   http://127.0.0.1:8080/viewer/index.html?data=/out/demo/viewer_data.json
# ein fertiges Beispiel liegt ebenfalls bei:
#   http://127.0.0.1:8080/viewer/index.html?data=/viewer/sample/viewer_data.json
```

Alternativ `viewer/index.html` über einen beliebigen statischen Server öffnen und mit der
Schaltfläche **Open...** eine `viewer_data.json` wählen oder per Drag and Drop auf die Seite ziehen.
Tasten: `M` messen (zwei Punkte anklicken), `T` Draufsicht, `R` Ansicht zurücksetzen, `P` Panel
ein-/ausblenden. Der Viewer lädt three.js (fest auf Version 0.160.0) von öffentlichen CDNs und
braucht deshalb eine Internetverbindung.

**API nutzen**, solange `trenchtwin serve` läuft (interaktive OpenAPI-Dokumentation unter
`http://127.0.0.1:8000/docs`):

```bash
curl -F "file=@out/demo/scene.ply" http://127.0.0.1:8000/v1/process      # liefert job_id, measurements, qa
curl -o twin.dxf http://127.0.0.1:8000/v1/jobs/<job_id>/dxf
```

Die API liefert den Viewer nicht selbst aus, erlaubt aber domänenübergreifende `GET`-Anfragen
(CORS). Der statische Viewer aus dem Schritt oben kann daher einen Job direkt laden:
`http://127.0.0.1:8080/viewer/index.html?data=http://127.0.0.1:8000/v1/jobs/<job_id>/viewer`.

**Docker:**

```bash
make docker
docker run --rm -p 8000:8000 trenchtwin:latest
curl http://127.0.0.1:8000/health
```

## Kommandozeile

| Befehl | Wirkung |
|---|---|
| `trenchtwin demo [--out DIR]` | Erzeugt die synthetische Demo-Szene, verarbeitet sie, gibt Messwerte gegen Referenz und das QA-Ergebnis aus und schreibt alle Ausgaben (Standard `out/demo`) |
| `trenchtwin process FILE [--out DIR]` | Verarbeitet eine Punktwolkendatei und schreibt alle Ausgaben (Standard `out/<Dateiname>`) |
| `trenchtwin serve [--host HOST] [--port PORT]` | Startet die REST-API mit uvicorn (Standard `127.0.0.1:8000`) |
| `trenchtwin benchmark` | Führt `benchmarks/run_benchmark.py` aus und schreibt `docs/BENCHMARK.md` (braucht ein Quell-Checkout) |

`demo` und `process` akzeptieren zusätzlich `--seed`; `process` außerdem `--clean/--no-clean`, `--crs`,
`--origin-x`, `--origin-y` und `--rotation-deg` (manuelle starre XY-Platzierung und CRS-Bezeichnung für
DXF und GeoJSON, siehe [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md); Viewer-Paket, PLY und PDF bleiben
in lokalen Koordinaten). Die maßgebliche Liste liefert `trenchtwin --help`. Die QA-Schwellwerte lassen sich auf der Kommandozeile nicht ändern; es
gelten die unten genannten Standardwerte. Über die Python-API können sie angepasst werden.

## REST-API

Start mit `trenchtwin serve`. Jobs liegen im Serverprozess: die letzten 25 bleiben erhalten, ältere
werden verdrängt, und nach einem Neustart ist alles weg.

| Methode und Pfad | Beschreibung |
|---|---|
| `GET /health` | Lebenszeichen-Prüfung |
| `POST /v1/process` | Multipart-Upload (`file`, höchstens 200 MB, Positivliste für Dateiendungen). Liefert `{"job_id", measurements, qa}` |
| `GET /v1/jobs/{id}` | Dieselbe Zusammenfassung noch einmal (`job_id`, measurements, qa) |
| `GET /v1/jobs/{id}/dxf` | Bestands-DXF |
| `GET /v1/jobs/{id}/geojson` | GeoJSON-FeatureCollection |
| `GET /v1/jobs/{id}/report.pdf` | PDF-Bericht |
| `GET /v1/jobs/{id}/viewer` | `viewer_data.json` für den 3D-Viewer |

Job-IDs werden als UUID geprüft, hochgeladene Dateinamen werden nie vertraut (nur die kleingeschriebene
Endung wird gegen die Positivliste geprüft), und Uploads werden in ein temporäres Verzeichnis
gestreamt, wobei die Größenbegrenzung schon beim Empfang durchgesetzt wird. Fehlercodes: 400 fehlende
oder nicht unterstützte Datei, 404 unbekannter Job, 413 Upload zu groß, 422 Datei nicht lesbar oder
kein Graben gefunden. Die API hat keine Authentifizierung; so nicht in nicht vertrauenswürdigen
Netzen betreiben.

## QA-Regeln

`run_qa` prüft die Geometrie gegen die folgenden Regeln. Eine Meldung enthält Code, Schweregrad,
Text sowie den gemessenen Wert (`value`) und die Grenze (`limit`). Der Bericht gilt als
**bestanden, wenn keine Meldung den Schweregrad `error` hat**; Warnungen und Infos lassen ihn nicht
durchfallen. Die Standardwerte sind beispielhafte technische Platzhalter und stammen nicht aus einer
bestimmten Norm oder Vorgabe eines Leitungsbetreibers; sie sind anhand der eigenen
Projektanforderungen zu setzen.

| Code | Schweregrad | Prüfung | Regelparameter (Standard) |
|---|---|---|---|
| `MIN_COVER` | error | Überdeckung = Geländehöhe minus Rohrscheitel, je Rohr | `min_cover_m` (0,6 m) |
| `PIPE_SEPARATION` | error | Abstand zwischen den Oberflächen zweier benachbarter Rohre | `min_pipe_separation_m` (0,1 m) |
| `MIN_DEPTH` | error | Grabentiefe, Gelände bis Sohle | `min_depth_m` (0,3 m) |
| `FLOOR_SLOPE` | warning | Absolutes Gefälle der Grabensohle entlang der Achse | `max_floor_slope_pct` (2,0 %) |
| `LOW_DENSITY` | warning | Punkte im Graben je m2 Grundrissfläche; markiert zu dünne Scans | `min_point_density_pts_m2` (200) |
| `CLEARANCE` | warning | Lichte Breite zwischen der äußersten Rohroberfläche und der Grabenwand, auf jeder Seite geprüft | `min_width_over_pipe_m` (0,1 m) |
| `NO_PIPES` | warning | Kein Rohr erkannt, daher konnten Überdeckungs-, Abstands- und Breitenprüfung nicht laufen | keiner |

```python
from trenchtwin.pipeline import process
from trenchtwin.qa import QARules

result = process(cloud, qa_rules=QARules(min_cover_m=0.8, max_floor_slope_pct=1.0))
```

## Eingabeformate

| Endung | Hinweise |
|---|---|
| `.ply` | ASCII oder binär, über `plyfile`; RGB-Farben werden gelesen, falls vorhanden |
| `.las`, `.laz` | Über `laspy`; für `.laz` ist ein LAZ-Backend nötig: `pip install -e ".[laz]"` (im Docker-Image bereits enthalten) |
| `.xyz`, `.txt`, `.csv` | Ein Punkt pro Zeile, getrennt durch Leerzeichen, Komma oder Semikolon; eine optionale Kopfzeile wird übersprungen; Spalten 4 bis 6 werden als RGB gelesen, wenn sie wie ganze Zahlen von 0 bis 255 aussehen |
| `.obj` | Nur Vertex-Zeilen (`v`); Flächen und Normalen werden ignoriert |

Koordinaten gelten als Meter. Nicht unterstützte oder leere Dateien lösen einen `ValueError` aus.
Die Reader sind mit synthetischen Dateien getestet; Exporte echter Scanner wurden noch nicht getestet.

## Ausgabeformate

| Ausgabe | Datei | Inhalt |
|---|---|---|
| DXF (R2018, Meter) | `twin.dxf` | Grundriss mit den Layern `TRENCH_OUTLINE`, `PIPE_AXIS`, `PIPE_OUTLINE`, `DIMENSIONS`, `TEXT`; daneben ein `CROSS_SECTION`-Block; Zusammenfassung von Messwerten und QA als Text |
| GeoJSON | `twin.geojson` | Grabenpolygon und je Rohr eine LineString mit `diameter_mm`, `depth_m` (Rohrachse unter Gelände) und `cover_m` (Rohrscheitel unter Gelände); lokale x/y plus konfigurierbarer Versatz, CRS nur als Bezeichnung hinterlegt (Standard `EPSG:25832`), keine Umprojektion |
| PDF-Bericht | `report.pdf` | Ergebnis, Messwerttabelle, QA-Tabelle nach Schweregrad eingefärbt, Rohrtabelle, Grundriss und Querschnitt als Zeichnung (nur reportlab) |
| Viewer-Paket | `viewer_data.json` | Wolke auf höchstens 250.000 Punkte ausgedünnt, Grabenumriss, Rohre, Messwerte und QA für `viewer/index.html` |
| Bereinigte Wolke | `scene.ply` | Die Wolke, auf die sich die Erkennungen beziehen; binäres PLY mit float64-Koordinaten |

## Warum es das gibt, und Entwurfsentscheidungen

Einen offenen Graben vor dem Verfüllen zu dokumentieren (wo die Rohre liegen, wie tief, mit welcher
Überdeckung), geschieht üblicherweise von Hand mit Zollstock oder Maßband und Fotos. Ein Smartphone
mit LiDAR kann den ganzen Graben in wenigen Minuten erfassen, aber eine rohe Punktwolke ist kein
Arbeitsergebnis: Die Bauleitung braucht Zahlen, eine Bestanden/Nicht-bestanden-Prüfung und Dateien
für CAD und GIS. TrenchTwin ist der Schritt zwischen Scan und diesem Ergebnis, gebaut als kleiner,
nachvollziehbarer Prototyp.

- **Klassische robuste Geometrie statt gelerntem Modell.** RANSAC, Methode der kleinsten Quadrate und
  Histogramme auf der Punktwolke. Die Ergebnisse sind deterministisch (jede Zufallsstufe nimmt einen
  Seed), jede Zahl lässt sich auf Punkte zurückführen, es werden keine Trainingsdaten gebraucht, und
  die Abhängigkeiten bleiben klein (NumPy, SciPy). Der Preis sind ausdrückliche Modellannahmen (siehe
  [Einschränkungen](#einschränkungen)); wo sie brechen, ist ein gelernter Segmentierer der naheliegende
  nächste Schritt.
- **Keine Annahme über Ausrichtung oder ebenes Gelände.** Ein Smartphone-Scan hat ein beliebiges
  Koordinatensystem. Die Grabenachse stammt aus der Hauptachse der erkannten Vertiefung und wird an
  den Wänden verfeinert, das Gelände ist eine angepasste, möglicherweise geneigte Ebene, und die Tests
  verwenden Gräben mit beliebigem Yaw bei UTM-großen Koordinatenversätzen.
- **Zuerst synthetische Referenz.** Der Generator erzeugt nur, was ein Smartphone von oben sieht, und
  kennt Tiefe, Breite, Volumen und Rohrgeometrie exakt; so ist jeder Messwert testbar, und der
  Benchmark kann Fehler ausweisen. Die Kehrseite: Der Simulator teilt die Annahmen der Pipeline,
  synthetische Ergebnisse sind daher eine obere Schranke und keine Vorhersage für echte Scans.
- **Ein fester Datenvertrag zwischen den Stufen.** `models.py` enthält die gemeinsamen Typen und
  [`docs/CONTRACT.md`](docs/CONTRACT.md) die öffentliche API jedes Moduls, sodass eine Stufe (zum
  Beispiel die Rohrerkennung) ersetzt werden kann, ohne den Rest anzufassen.
- **QA ist ausdrücklich und nachprüfbar.** Regeln haben Codes, Schweregrade, einen gemessenen Wert und
  eine Grenze, und jede Ausgabe trägt dieselben Meldungen. Schwellwerte sind Parameter, keine
  versteckten Konstanten.
- **Ausgaben für die Werkzeuge, die die Zielgruppe schon nutzt.** DXF mit benannten Layern, GeoJSON,
  ein PDF und ein Viewer ohne Build-Schritt, damit ein Ergebnis vor dem Vertrauen visuell geprüft
  werden kann.

## Genauigkeits-Benchmark

<!-- benchmark-summary:start -->
Die Genauigkeit gegenüber der synthetischen Referenz (Tiefe, Breite, Volumen, Rohrdurchmesser und
Rohrlage über ein Raster aus Rauschpegeln, Yaw und Neigung) steht in
[docs/BENCHMARK.md](docs/BENCHMARK.md). Diese Datei wird von `make benchmark` (oder
`trenchtwin benchmark`) erzeugt und ist die einzige Stelle, an der Genauigkeitswerte genannt werden;
diese README nennt bewusst keine. Der Benchmark läuft auf synthetischen Szenen und misst damit die
Algorithmen unter den Annahmen des Simulators (gerade Rohre, senkrechte Wände, gaußsches Rauschen),
nicht die Genauigkeit im Feld.
<!-- benchmark-summary:end -->

## Einschränkungen

- **Nur synthetisch validiert.** Weder im Repository noch in den Tests liegt ein echter Scan.
- **Szenenmodell.** Ein Graben pro Wolke (die größte Vertiefung), ein ungefähr rechteckiger Grundriss
  mit parallelen Wänden und gerade Rohre entlang der Grabenachse, die mindestens ein Viertel ihrer
  Länge überspannen. Bögen, Abzweige, kurze Stutzen, Hausanschlüsse, kreuzende Rohre sowie
  L-förmige oder verzweigte Gräben sind nicht modelliert.
- **Sichtbarkeit.** Ein Smartphone sieht Rohre von oben; Durchmesser und Lage stammen daher aus dem
  sichtbaren oberen Bogen. Rohre unter Bettung, Wasser, Schlamm oder Verbau werden nicht behandelt,
  und Verdeckungen verschlechtern die Kreisanpassung.
- **Breite bei geböschten Wänden** wird an Wandpunkten zwischen 30 % und 70 % der lokalen Tiefe
  gemessen und ist daher eine Breite auf halber Tiefe, nicht die Breite an der Oberkante.
- **Länge** ist durch den Scanbereich begrenzt; läuft ein Graben aus dem Scan hinaus, wird die
  gescannte Länge gemeldet.
- **Einheiten und Maßstab.** Koordinaten gelten als Meter; es gibt keine Einheitenerkennung. Der
  metrische Maßstab liegt in der Verantwortung der Scan-App.
- **Nur manuelle Georeferenzierung.** DXF und GeoJSON lassen sich mit einer vom Nutzer angegebenen
  Drehung und Verschiebung auf eine Karte legen; das CRS ist nur als Bezeichnung hinterlegt.
  TrenchTwin nutzt kein GNSS, schätzt die Transformation nicht aus Passpunkten und projiziert nicht
  um; eine falsche Transformation wird nicht erkannt. Siehe
  [docs/GEOREFERENCING.md](docs/GEOREFERENCING.md) (englisch).
- <a id="bekannte-fehlerfaelle"></a>**Bekannte Fehlerfälle.** Die synthetischen Stresstests in
  [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md) (englisch) zeigen Fälle, in denen die Pipeline ohne Fehler
  zurückkehrt und das Ergebnis falsch ist: Ein Rohr im Winkel von 8 Grad zum Graben wurde nicht erkannt,
  starkes Rauschen mit Störobjekten führte zu übersehenen und erfundenen Rohren, und ein gebogener Graben
  wurde als gerader, breiterer Graben mit erfundenen Rohren vermessen. **Ein QA-Ergebnis `pass` belegt
  nicht, dass alle Rohre gefunden wurden**; die QA-Regeln prüfen nur die erkannten Rohre. Die Rohranzahl
  sollte im Viewer gegengeprüft werden.
- **QA-Schwellwerte** sind Platzhalter (siehe [QA-Regeln](#qa-regeln)), und nur die Python-API nimmt
  eigene Regeln entgegen.
- **Keine Unsicherheitsangaben.** Messwerte sind Punktschätzungen ohne Konfidenzintervalle.
- **API.** Job-Speicher im Arbeitsspeicher auf die letzten 25 Jobs begrenzt, keine
  Authentifizierung, und eine Anfrage kehrt erst zurück, wenn die Pipeline fertig ist (keine
  Job-Warteschlange).
- **Viewer** braucht Internetzugang für three.js und zeigt eine Stichprobe der Wolke.
- Das ist kein Vermessungsinstrument, und seine Ausgabe ist keine zertifizierte Bestandsdokumentation.

## Entwicklung

```bash
make install     # .venv + editierbare Installation mit Dev-Extras
make test        # pytest
make lint        # ruff
make demo        # Demo-Szene nach out/demo
make serve       # REST-API auf http://127.0.0.1:8000
make benchmark   # Genauigkeits-Benchmark -> docs/BENCHMARK.md
make docker      # Image bauen
```

Die Tests liegen in `tests/`, eine Datei pro Modul, und nutzen synthetische Szenen als Fixtures. Die CI
(`.github/workflows/ci.yml`) führt ruff und pytest mit Python 3.10, 3.11 und 3.12 aus und baut das
Docker-Image mit einem `/health`-Smoke-Test. Siehe [CONTRIBUTING.md](CONTRIBUTING.md) (englisch).

## Roadmap

Zuerst die Validierung auf echten Scans, dann Georeferenzierung, weitere Rohr- und Grabengeometrien,
konfigurierbare QA-Profile und eine produktionsreife API. Einzelheiten und Stand stehen in
[docs/ROADMAP.md](docs/ROADMAP.md) (englisch).

## Lizenz

MIT, siehe [LICENSE](LICENSE).
