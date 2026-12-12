"""Command line: `python -m so101_agent` starts the app, `python -m so101_agent cameras` lists cameras."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="so101_agent", description="Claude steuert einen SO-101-Roboterarm (Simulation oder echter Arm).")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="App starten (Standard)")
    for p in (parser, run):
        p.add_argument("--config", type=Path, default=None, help="Pfad zur config.toml (Standard: ./config.toml)")
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--sim", action="store_const", const="sim", dest="mode", help="Simulation")
        mode.add_argument("--real", action="store_const", const="real", dest="mode", help="echter Arm")
        p.add_argument("--port", dest="serial_port", default=None, help="serieller Port des Arms, z. B. /dev/tty.wchusbserial...")
        p.add_argument("--http-port", type=int, default=None, help="Port der Weboberfläche (Standard 8101)")
        p.add_argument("--scene", default=None, help="Szene der Simulation")
        p.add_argument("-v", "--verbose", action="store_true")
    cams = sub.add_parser("cameras", help="angeschlossene Kameras auflisten und je ein Testbild speichern")
    cams.add_argument("--out", type=Path, default=Path("data/camera_test"))
    args = parser.parse_args()

    if args.command == "cameras":
        import cv2

        from .backends.real import list_cameras

        args.out.mkdir(parents=True, exist_ok=True)
        found = list_cameras()
        if not found:
            print("Keine Kamera gefunden (Kamera-Freigabe für das Terminal in den macOS-Systemeinstellungen prüfen).")
        for cam in found:
            path = args.out / f"camera_{cam['index']}.jpg"
            cv2.imwrite(str(path), cam["frame"])
            print(f"Index {cam['index']}: {cam['width']}x{cam['height']}  ->  {path}")
        return

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    from .config import load_config
    from .server import create_app

    cfg = load_config(args.config, mode=args.mode, serial_port=args.serial_port, port=args.http_port, scene=args.scene)
    where = "SIMULATION" if cfg.mode == "sim" else f"ECHTER ARM an {cfg.serial_port}"
    print(f"\n  SO-101 Claude Agent - {where}\n  Oberfläche: http://{cfg.host}:{cfg.port}\n")
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
