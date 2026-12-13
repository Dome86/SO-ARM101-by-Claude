"""Command line: `python -m so101_agent` starts the app, `python -m so101_agent cameras` lists cameras."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="so101_agent", description="Claude controls an SO-101 robot arm (simulation or real arm).")
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="start the app (default)")
    for p in (parser, run):
        # the options may stand before or after "run": after it they have no default of their own, which would
        # otherwise overwrite what was given before it
        unset = None if p is parser else argparse.SUPPRESS
        p.add_argument("--config", type=Path, default=unset, help="path to config.toml (default: ./config.toml)")
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--sim", action="store_const", const="sim", dest="mode", default=unset, help="start in the simulation (the switch in the app changes over later)")
        mode.add_argument("--real", action="store_const", const="real", dest="mode", default=unset, help="start on the real arm")
        p.add_argument("--port", dest="serial_port", default=unset, help="serial port of the arm, e.g. /dev/tty.wchusbserial...")
        p.add_argument("--http-port", type=int, default=unset, help="port of the web interface (default 8101)")
        p.add_argument("--scene", default=unset, help="simulation scene")
        p.add_argument("-v", "--verbose", action="store_true", default=False if p is parser else argparse.SUPPRESS)
    cams = sub.add_parser("cameras", help="list the connected cameras and save a test image of each")
    cams.add_argument("--out", type=Path, default=Path("data/camera_test"))
    args = parser.parse_args()

    if args.command == "cameras":
        import cv2

        from .backends.real import list_cameras

        args.out.mkdir(parents=True, exist_ok=True)
        found = list_cameras()
        if not found:
            # The first time, macOS asks whether this program may use the camera, and the attempt that
            # triggered the question fails. Keep trying while the question is on the screen.
            import time

            print("No camera can be opened yet. If macOS is asking for camera access, please allow it - waiting up to 60 s ...", flush=True)
            deadline = time.monotonic() + 60
            while not found and time.monotonic() < deadline:
                time.sleep(3)
                found = list_cameras()
        if not found:
            print(
                "No camera found. Check the camera permission of the program this was started from "
                "(macOS System Settings > Privacy & Security > Camera)."
            )
        for cam in found:
            path = args.out / f"camera_{cam['index']}.jpg"
            cv2.imwrite(str(path), cam["frame"])
            print(f"Index {cam['index']}: {cam['width']}x{cam['height']}  ->  {path}")
        return

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    from .config import ConfigError, load_config
    from .server import create_app

    try:
        cfg = load_config(args.config, mode=args.mode, serial_port=args.serial_port, port=args.http_port, scene=args.scene)
    except ConfigError as e:
        raise SystemExit(str(e)) from None
    where = "SIMULATION" if cfg.mode == "sim" else f"REAL ARM on {cfg.serial_port}"
    print(f"\n  SO-101 Claude Agent - {where}\n  Web interface: http://{cfg.host}:{cfg.port}\n")
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
