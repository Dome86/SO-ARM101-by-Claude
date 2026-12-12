# Fremdmaterial

`so101_agent/assets/so101/` enthält das MuJoCo-Modell und die 3D-Gitter des SO-101 aus dem Repository
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`Simulation/SO101`), lizenziert unter
Apache-2.0 (siehe `so101_agent/assets/so101/LICENSE.SO-ARM100`).

Änderungen gegenüber dem Original (`so101_new_calib_camera.xml` → `so101.xml`):

- Kamera `wrist` am Greifer ergänzt (für die Simulation der Greiferkamera),
- Site `tcp` ergänzt (Greifpunkt zwischen den Backen).
