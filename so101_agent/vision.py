"""Camera helpers: pixel <-> table mapping for fixed cameras, grid overlay, colour blobs.

A fixed camera is calibrated with a homography H that maps table coordinates
(x, y, 1) in metres to pixels (u, v, 1). It is only exact for points on the table
surface. If the position of the camera is known, points at a height above the
table are corrected for parallax.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def fit_projection(xyz: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """3x4 projection matrix that maps the points xyz (n, 3) to the pixels uv (n, 2): normalised DLT."""

    def normalise(pts: np.ndarray) -> np.ndarray:
        centre = pts.mean(0)
        scale = np.sqrt(pts.shape[1]) / np.linalg.norm(pts - centre, axis=1).mean()
        t = np.eye(pts.shape[1] + 1)
        t[:-1, :-1] *= scale
        t[:-1, -1] = -scale * centre
        return t

    tx, tu = normalise(xyz), normalise(uv)
    xh = (tx @ np.c_[xyz, np.ones(len(xyz))].T).T
    uh = (tu @ np.c_[uv, np.ones(len(uv))].T).T
    rows = []
    for (x, y, z, w), (u, v, _) in zip(xh, uh):
        rows.append([x, y, z, w, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u * w])
        rows.append([0, 0, 0, 0, x, y, z, w, -v * x, -v * y, -v * z, -v * w])
    p = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4)
    p = np.linalg.inv(tu) @ p @ tx
    return p / np.linalg.norm(p[2, :3])


def project_points(p: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    h = (p @ np.c_[xyz, np.ones(len(xyz))].T).T
    return h[:, :2] / h[:, 2:3]


class CameraCalibration:
    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self.data: dict[str, dict] = {}
        self.problem: str | None = None  # why a stored calibration could not be used
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
                    raise ValueError("not a table of cameras")
                self.data = data
            except (OSError, ValueError) as e:
                # The app starts all the same, with uncalibrated cameras. The file is kept under another name:
                # the next calibration would otherwise write over it.
                aside = path.with_name(path.name + ".unreadable")
                try:
                    os.replace(path, aside)
                except OSError:
                    aside = path
                self.problem = f"The stored camera calibration could not be read ({e}); the cameras have to be calibrated again. The file is kept as {aside.name}."
                log.warning("%s", self.problem)

    def _save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)  # never a half-written file, also if the app is ended right now

    # ------------------------------------------------------------ setup
    def set_projection(self, camera: str, p: np.ndarray, table_z: float = 0.0) -> None:
        """Exact calibration from a 3x4 projection matrix (simulation)."""
        h = np.column_stack([p[:, 0], p[:, 1], p[:, 2] * table_z + p[:, 3]])
        centre = -np.linalg.solve(p[:, :3], p[:, 3])
        with self._lock:
            self.data[camera] = {"H": (h / h[2, 2]).tolist(), "camera_position": centre.tolist(), "points": [], "table_z": table_z}

    def add_point(self, camera: str, u: float, v: float, x: float, y: float, z: float | None = None) -> int:
        """Add a correspondence: pixel (u, v) shows the point (x, y, z) of the robot frame. Returns the number of points.

        Without z the point is taken to lie on the table.
        """
        with self._lock:
            entry = self.data.setdefault(camera, {"points": []})
            entry.setdefault("points", []).append([float(u), float(v), float(x), float(y)] + ([] if z is None else [float(z)]))
            return len(entry["points"])

    def clear(self, camera: str) -> None:
        with self._lock:
            self.data.pop(camera, None)
            self._save()

    def solve(self, camera: str, table_z: float = 0.0) -> dict:
        """Calibrate from the collected points.

        With points at two heights (at least 8 in all) the full projection is fitted: that is exact for any
        camera and also tells where the camera is. Points in one plane only give the mapping of that plane
        (at least 4, better 6-8): exact if they lie on the table, and off by up to their height above it for
        a camera that looks at the table at an angle - the result says so.

        The error reported is that of each point predicted from the others, not of the fit to itself (which
        would be 0 for any four points).
        """
        with self._lock:
            raw = list(self.data.get(camera, {}).get("points", []))
        if len(raw) < 4:
            raise ValueError(f"need at least 4 calibration points for camera {camera!r}, have {len(raw)}")
        pts = np.array([[*p[:4], p[4] if len(p) > 4 else table_z] for p in raw], dtype=float)
        hull = cv2.convexHull(pts[:, 2:4].astype(np.float32))
        if cv2.contourArea(hull) < 0.006:  # 60 cm2: e.g. a triangle with 11 cm sides
            raise ValueError("the calibration points lie too close together (or on one line): spread them over the area the arm works in")
        heights = pts[:, 4] - table_z
        if len(pts) >= 8 and np.ptp(heights) > 0.03:
            try:
                out = {**self.solve_projection(camera, pts.tolist(), table_z), "method": "projection"}
            except (ValueError, np.linalg.LinAlgError) as e:
                raise ValueError(f"the calibration points do not fit together ({e}): reset and take them again") from None
            with self._lock:
                self.data[camera]["points"] = raw  # more can be added and the fit repeated
                self._save()
            return out

        def fit(sel: np.ndarray) -> np.ndarray:
            h, _ = cv2.findHomography(sel[:, 2:4], sel[:, 0:2], method=0)
            if h is None or not np.all(np.isfinite(h)):
                raise ValueError("the calibration points are degenerate (e.g. all on one line)")
            return h

        h = fit(pts)
        err = []
        if len(pts) >= 5:
            for i in range(len(pts)):  # each point predicted from a fit without it
                try:
                    p = np.linalg.solve(fit(np.delete(pts, i, axis=0)), np.r_[pts[i, 0:2], 1.0])
                    err.append(float(np.linalg.norm(p[:2] / p[2] - pts[i, 2:4])))
                except (ValueError, np.linalg.LinAlgError):
                    err.append(math.inf)
        with self._lock:
            # what an earlier calibration knew about where the camera is no longer holds
            self.data[camera] = {"H": h.tolist(), "points": raw, "table_z": table_z}
            self._save()
        out: dict = {"points": len(pts), "method": "plane"}
        if err and np.all(np.isfinite(err)):
            out |= {"mean_error_mm": round(float(np.mean(err)) * 1000, 1), "max_error_mm": round(float(np.max(err)) * 1000, 1)}
        else:
            out["note"] = "Too few points to say how good this calibration is: take at least 6."
        above = float(np.mean(heights))
        if above > 0.004:
            out["note"] = (
                f"All points were taken about {above * 1000:.0f} mm above the table. If the camera looks at the table at an angle, positions "
                f"on the table are off by up to about that much. Take points at both heights (at least 8) for an exact calibration."
            )
        return out

    def solve_projection(self, camera: str, points: list, table_z: float = 0.0) -> dict:
        """Calibrate from points in space: each entry is [u, v, x, y, z] (pixel and robot coordinates in metres).

        Unlike the homography of `solve`, this also works for a camera that looks at the table at an
        angle and for points above the table, and it yields the position of the camera, which the
        parallax correction needs. At least 8 points that do not all lie in one plane.
        """
        pts = np.array(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 5 or len(pts) < 8:
            raise ValueError("need at least 8 points [u, v, x, y, z]")
        if not np.all(np.isfinite(pts)):
            raise ValueError("the points must be numbers")
        # distance of the points from the plane that fits them best (root mean square)
        if np.linalg.svd(pts[:, 2:5] - pts[:, 2:5].mean(0), compute_uv=False)[-1] / math.sqrt(len(pts)) < 0.004:
            raise ValueError("the points all lie in one plane (within a few millimetres); add points at other heights")
        p = fit_projection(pts[:, 2:5], pts[:, 0:2])
        err_px = np.linalg.norm(project_points(p, pts[:, 2:5]) - pts[:, 0:2], axis=1)
        loo = []
        for i in range(len(pts)):  # each point predicted from a fit without it, as a distance at the point's height
            rest = np.delete(pts, i, axis=0)
            pi = fit_projection(rest[:, 2:5], rest[:, 0:2])
            a = np.c_[pi[:, 0], pi[:, 1], -np.r_[pts[i, 0:2], 1.0]]
            xy = np.linalg.solve(a, -(pi[:, 2] * pts[i, 4] + pi[:, 3]))[:2]
            loo.append(float(np.linalg.norm(xy - pts[i, 2:4])))
        self.set_projection(camera, p, table_z)
        with self._lock:
            self.data[camera]["P"] = p.tolist()
            self.data[camera]["points3d"] = pts.tolist()
            self._save()
            centre = self.data[camera]["camera_position"]
        return {
            "points": len(pts),
            "mean_error_px": round(float(err_px.mean()), 1),
            "max_error_px": round(float(err_px.max()), 1),
            "mean_error_mm": round(float(np.mean(loo)) * 1000, 1),  # leave-one-out
            "max_error_mm": round(float(np.max(loo)) * 1000, 1),
            "camera_position": [round(float(v), 3) for v in centre],
        }

    # ------------------------------------------------------------ queries
    def has(self, camera: str) -> bool:
        return "H" in self.data.get(camera, {})

    def points(self, camera: str) -> list:
        return list(self.data.get(camera, {}).get("points", []))

    def _h(self, camera: str) -> np.ndarray:
        if not self.has(camera):
            raise ValueError(f"camera {camera!r} is not calibrated yet (no pixel <-> table mapping)")
        return np.array(self.data[camera]["H"], dtype=float)

    def table_to_pixel(self, camera: str, x: float, y: float) -> tuple[float, float]:
        p = self._h(camera) @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def pixel_to_table(self, camera: str, u: float, v: float, height: float = 0.0) -> tuple[float, float]:
        """Table position (x, y) seen at pixel (u, v). `height` = height of that point above the table."""
        p = np.linalg.solve(self._h(camera), np.array([u, v, 1.0]))
        x, y = float(p[0] / p[2]), float(p[1] / p[2])
        cam = self.data[camera].get("camera_position")
        if height and cam:
            k = height / (cam[2] - self.data[camera].get("table_z", 0.0))
            x, y = x + (cam[0] - x) * k, y + (cam[1] - y) * k
        return x, y

    def draw_grid(self, camera: str, image: np.ndarray, step: float = 0.05, x_range=(0.0, 0.45), y_range=(-0.30, 0.30)) -> np.ndarray:
        """Overlay the table coordinate grid (labels in cm) on a copy of the image."""
        img = image.copy()
        if not self.has(camera):
            return img
        h, w = img.shape[:2]

        hm = self._h(camera)
        far = 20 * max(h, w)

        def px(x, y):
            """Pixel of a table point, or None if the camera cannot see it (behind it, or beyond its horizon)."""
            p = hm @ np.array([x, y, 1.0])
            if abs(p[2]) < 1e-9:
                return None
            u, v = p[0] / p[2], p[1] / p[2]
            if not (math.isfinite(u) and math.isfinite(v)) or abs(u) > far or abs(v) > far:
                return None
            return int(round(u)), int(round(v))

        def line(a, b, color):
            if a is not None and b is not None:
                cv2.line(overlay, a, b, color, 1, cv2.LINE_AA)

        xs = np.arange(x_range[0], x_range[1] + 1e-9, step)
        ys = np.arange(y_range[0], y_range[1] + 1e-9, step)
        overlay = img.copy()
        for x in xs:  # in pieces: a line that runs past the horizon is then drawn as far as it can be seen
            for y0, y1 in zip(ys[:-1], ys[1:]):
                line(px(x, y0), px(x, y1), (255, 255, 0))
        for y in ys:
            for x0, x1 in zip(xs[:-1], xs[1:]):
                line(px(x0, y), px(x1, y), (255, 0, 255))
        img = cv2.addWeighted(overlay, 0.6, img, 0.4, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        for x in xs:
            at = px(x, y_range[0])
            if at and 0 <= at[0] < w and 0 <= at[1] < h:
                _label(img, f"x{x * 100:.0f}", (at[0] + 3, at[1] - 3), font, (120, 120, 0))
        for y in ys:
            at = px(x_range[1], y)
            if at and 0 <= at[0] < w and 0 <= at[1] < h:
                _label(img, f"y{y * 100:+.0f}", (at[0] - 14, at[1] + 12), font, (150, 0, 150))
        return img


def _label(img, text, org, font, color) -> None:
    cv2.putText(img, text, org, font, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, 0.36, color, 1, cv2.LINE_AA)


# HSV ranges (OpenCV: H 0-179). Red wraps around 0.
COLOR_RANGES = {
    "red": [((0, 110, 70), (8, 255, 255)), ((172, 110, 70), (179, 255, 255))],
    "orange": [((9, 120, 90), (20, 255, 255))],
    "yellow": [((21, 100, 90), (34, 255, 255))],
    "green": [((40, 70, 50), (85, 255, 255))],
    "blue": [((95, 100, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (160, 255, 255))],
}


def find_color(image: np.ndarray, color: str, min_area: int = 60) -> list[dict]:
    """Blobs of a named colour in a BGR image, largest first.

    Each blob: centre (u, v), area in pixels, bounding box (x, y, w, h), and the
    size and angle of the minimum-area rectangle around it.
    """
    if color not in COLOR_RANGES:
        raise ValueError(f"unknown colour {color!r}; known: {', '.join(COLOR_RANGES)}. Use cv2.inRange yourself for others.")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOR_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        m = cv2.moments(c)
        (rx, ry), (rw, rh), angle = cv2.minAreaRect(c)
        blobs.append(
            {
                "center": (round(m["m10"] / m["m00"], 1), round(m["m01"] / m["m00"], 1)),
                "area": int(area),
                "bbox": tuple(int(v) for v in cv2.boundingRect(c)),
                "rect_size": (round(rw, 1), round(rh, 1)),
                "rect_angle": round(angle, 1),
            }
        )
    return sorted(blobs, key=lambda b: -b["area"])


def to_jpeg(image: np.ndarray, quality: int = 80, max_side: int | None = None) -> bytes:
    if max_side and max(image.shape[:2]) > max_side:
        s = max_side / max(image.shape[:2])
        image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
