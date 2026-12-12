# SO-101 · Claude

Eine kleine Web-App, mit der Claude einen **SO-101-Roboterarm** steuert: Du tippst eine Aufgabe in normaler Sprache
(„Lege den roten Würfel in die Kiste“), Claude schaut durch die Kameras, plant, bewegt den Arm und prüft das Ergebnis.
Es ist kein Training und keine Datensammlung nötig.

Die App läuft in zwei Modi mit **identischer Schnittstelle**:

- **Simulation** – Physiksimulation des SO-101 (MuJoCo) mit Würfeln, Kisten und drei Kameras. Zum gefahrlosen Ausprobieren.
- **Echter Arm** – der SO-101-Follower über LeRobot, mit deinen eigenen Kameras.

Vorbild ist das Video [„Can Agent Control a Real Robot Arm?“](https://www.youtube.com/watch?v=qL5PtLVhsEk) von Nikodem Bartnik.

> **Stand:** Die Simulation ist vollständig getestet (inklusive echter Claude-Läufe). Der Treiber für den echten Arm ist
> geschrieben, aber **noch nicht an Hardware erprobt**. Bitte die [Checkliste für den ersten Start](#erster-start-am-echten-arm) befolgen.

## Schnellstart (Simulation)

Voraussetzungen: Python ≥ 3.11 und eine Claude-Anmeldung (siehe [Claude-Zugang](#claude-zugang)).

```bash
git clone https://github.com/Dome86/so101-claude-agent.git
cd so101-claude-agent

# am einfachsten in der vorhandenen LeRobot-Umgebung:
conda activate lerobot
pip install -e .

python -m so101_agent --sim
```

Dann <http://127.0.0.1:8101> öffnen, **Motoren an** drücken und eine Aufgabe eintippen.

Ohne LeRobot-Umgebung (nur Simulation): `python -m venv .venv && source .venv/bin/activate && pip install -e .`

## Die Oberfläche

| Bereich | Funktion |
|---|---|
| **STOP** (oder `Esc`) | Bricht die Bewegung sofort ab und unterbricht Claude. Der Arm hält seine Position. Weiter geht es erst nach „STOP freigeben“. |
| Kamerabilder | Live-Bilder aller Kameras, optional mit Tisch-Koordinatengitter. Am echten Arm zusätzlich der „digitale Zwilling“. |
| Motoren an/aus | Schaltet das Drehmoment. „Aus“ fährt vorher in die Ruheposition. |
| Home / Ruheposition | Arm zurückklappen (freie Sicht auf den Tisch) bzw. parken. |
| Verlauf | Alles, was Claude denkt, sagt und tut: Werkzeugaufrufe, selbst geschriebener Code, Kamerabilder, Fehler. Am Ende Dauer, Bewegungszeit und Kosten. |
| Modell / Effort | Welches Claude-Modell arbeitet und wie gründlich es nachdenkt. `medium` ist ein guter Start; `high` denkt deutlich länger. |

## Claude-Zugang

Die App nutzt das [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk), also dieselbe Anmeldung wie Claude Code:

- **Claude-Abo:** einmal im Terminal `claude` starten und `/login` ausführen. Die Läufe zählen dann auf dein Abo-Kontingent.
- **API-Schlüssel:** alternativ die Umgebungsvariable `ANTHROPIC_API_KEY` setzen; dann wird pro Token abgerechnet.

Die angezeigten Kosten sind der API-Gegenwert der verbrauchten Tokens. Mit Abo ist das eine Orientierung, keine Rechnung.

## Echter Arm

### Einrichtung

1. **Arm kalibrieren** (falls noch nicht geschehen) mit `lerobot-calibrate`. Die App verwendet diese Kalibrierung
   (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/<robot_id>.json`).
2. `cp config.example.toml config.toml` und unter `[real]` den seriellen Port (`lerobot-find-port`) und die `robot_id` eintragen.
3. **Kameras** anschließen, mit `python -m so101_agent cameras` die Indizes herausfinden (speichert je ein Testbild nach
   `data/camera_test/`) und in `config.toml` eintragen. Sinnvoll sind
   - eine **fest montierte Kamera** mit Blick von oben oder schräg auf den Tisch (z. B. `top`) und
   - optional eine Kamera am Greifer, die `wrist` heißen muss.
4. Der Arm muss so stehen, dass die Unterseite der Basis auf Höhe der Tischfläche liegt (sonst `table_z` anpassen).

### Erster Start am echten Arm

Der Hardware-Teil ist noch unerprobt. Geh beim ersten Mal in dieser Reihenfolge vor und halte die Hand am Netzteil:

1. Arm in die Ruheposition legen, einstecken, `python -m so101_agent --real` starten. Die Motoren bleiben zunächst **aus**.
2. **Digitalen Zwilling prüfen:** Den Arm von Hand bewegen und mit dem Bild „Digitaler Zwilling“ vergleichen. Jedes Gelenk
   muss sich in dieselbe Richtung und etwa gleich weit bewegen. Kleine Abweichungen lassen sich mit `[real.offsets_deg]`
   korrigieren. Dreht ein Gelenk falsch herum, **nicht weitermachen** – dann passt die Kalibrierung nicht zum Modell.
3. Arm zurück in die Ruheposition, **Motoren an**. Der Arm muss ruhig stehen bleiben.
4. **Home** drücken und zusehen. In `config.toml` ist für den Anfang eine niedrige Geschwindigkeit sinnvoll
   (`[limits] max_speed_deg_s = 40`).
5. **Kamera kalibrieren** (unten), dann die erste einfache Aufgabe geben, z. B. „Fahre 10 cm über die Tischmitte und wieder zurück“.

### Kamera kalibrieren

Damit Claude Pixel in Tischkoordinaten umrechnen kann, braucht jede fest montierte Kamera eine Kalibrierung. Zwei Wege:

- **Per Klick** (zuverlässig, 2 Minuten): Im Bereich „Kamera-Kalibrierung“ auf „Kalibrieren …“. Der Arm fährt nacheinander
  Punkte knapp über dem Tisch an, du klickst im Bild jeweils auf die Greiferspitze. Nach 6–8 Punkten „Berechnen und speichern“.
- **Durch Claude** (wie im Video): Aufgabe „Kalibriere die Kamera top“ geben. Claude fährt Punkte an, sucht die
  Greiferspitze selbst im Bild und prüft das Ergebnis. Dauert länger und kostet Tokens.

Die Kalibrierung liegt in `data/camera_calibration_real.json` und gilt, solange Kamera und Arm nicht verschoben werden.

## Sicherheit

Ein Sprachmodell steuert echte Motoren. Die App begrenzt deshalb, was passieren kann:

- **STOP** hält den Arm an und sperrt jede weitere Bewegung bis zur Freigabe.
- Jede Bewegung wird **vor dem Start geprüft**: Gelenkgrenzen (Modell und deine Kalibrierung), kein Teil des Arms unter der
  Tischfläche, Zielpunkt innerhalb des erlaubten Bereichs. Abgelehnte Bewegungen bekommt Claude mit Begründung zurück.
- **Begrenzte Geschwindigkeit** und weiche Bahnen; Bewegungen, denen der Arm nicht folgt (Hindernis, Überlast), werden abgebrochen.
- **Sanfter Greifer:** begrenzte Greifkraft, und nach dem Zugreifen wird nicht weiter gegen das Objekt gedrückt.
- **Überhitzungsschutz:** Steht der Arm lange ausgestreckt, während Claude nachdenkt, klappt er sich automatisch zurück
  (`auto_park_s`); bei zu heißen Motoren werden Bewegungen verweigert.
- Claude hat **nur die Roboter-Werkzeuge**: keine Shell und keinen Dateizugriff über Claude Code. Das Werkzeug `run_python`
  führt allerdings von Claude geschriebenen Python-Code im Prozess der App aus (für Bildverarbeitung und Abläufe). Die App
  lauscht deshalb nur auf `127.0.0.1` und lehnt Anfragen fremder Webseiten ab. Nicht ins Netz freigeben.

Das ersetzt keine Aufsicht: Bleib beim echten Arm dabei, halte den Arbeitsbereich frei und das Netzteil in Reichweite.

## Wie es funktioniert

```
Browser (Aufgabe, STOP, Kameras, Verlauf)
        │  HTTP + WebSocket
server.py ── agent.py ── Claude (Agent SDK) ──┐
        │                                     │ Werkzeuge: look, move_to, pick, place,
        │                                     │ gripper, go_pose, run_python, …
     robot.py  ◄──────────────────────────────┘
   (Prüfungen, Bahnen, STOP)
        │
   ┌────┴─────────────┐
backends/sim.py   backends/real.py
 (MuJoCo-Physik)   (LeRobot, Feetech-Servos, OpenCV-Kameras)
```

- `kinematics.py` rechnet zwischen Gelenkwinkeln und Greifposition um (auf Basis des MuJoCo-Modells des SO-101) und
  prüft Kollisionen mit dem Tisch.
- `robot.py` ist die einzige Stelle, die Bewegungen ausführt – für Simulation und echten Arm derselbe Code.
- `vision.py` enthält die Pixel-↔-Tisch-Umrechnung, das Koordinatengitter und eine einfache Farberkennung.
- `prompt.py` beschreibt Claude den Arm: Koordinatensystem, Reichweite, Greifergeometrie, Arbeitsweise.

Koordinaten: Ursprung unten in der Mitte der Basis, **x nach vorn, y nach links, z nach oben**, Tischfläche bei z = 0, alles in Metern.

### Was der SO-101 kann – und was nicht

- Senkrechtes Greifen von oben geht etwa **11–29 cm** vor der Basis und bis ca. 7 cm Höhe. Weiter außen oder höher muss
  der Greifer flacher stehen (bis ca. 40 cm). Claude kennt diese Grenzen und wählt den Winkel selbst.
- Der Arm hat 5 Achsen: Der Greifer zeigt immer von der Basis weg, nur die Drehung um die eigene Achse ist frei.
- Der Greifer öffnet bis ca. 65 mm.

## Tests

```bash
pip install pytest
python -m pytest
```

Die Tests laufen ohne Hardware und ohne Claude: Kinematik, Greifen/Ablegen in der Simulation, STOP, Blockade-Erkennung,
Kamera-Umrechnung und die Umrechnung der Servo-Werte des echten Arms.

## Lizenz der Robotermodelle

Das MuJoCo-Modell und die 3D-Gitter des SO-101 stammen von [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
(Apache-2.0). Details und Änderungen: [NOTICE.md](NOTICE.md).
