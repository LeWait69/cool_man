import json
from pathlib import Path
import cv2
import numpy as np


def _build_k(sec: dict) -> np.ndarray:
    if "K" in sec and len(sec["K"]) == 4:
        fx, fy, cx, cy = [float(v) for v in sec["K"]]
    else:
        fx, fy, cx, cy = float(sec["Fx"]), float(sec["Fy"]), float(sec["Cx"]), float(sec["Cy"])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _build_d(sec: dict) -> np.ndarray:
    if "D" in sec and len(sec["D"]) > 0:
        return np.asarray(sec["D"], dtype=np.float64).reshape(1, -1)
    return np.array(
        [
            float(sec.get("K1", 0.0)), float(sec.get("K2", 0.0)),
            float(sec.get("P1", 0.0)), float(sec.get("P2", 0.0)),
            float(sec.get("K3", 0.0)), float(sec.get("K4", 0.0)),
            float(sec.get("K5", 0.0)), float(sec.get("K6", 0.0)),
        ],
        dtype=np.float64,
    ).reshape(1, -1)


class MonoCalibration:
    def __init__(self, json_path: str | Path):
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл калибровки не найден: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        left_sec = data["Left"]
        self.img_size = (int(left_sec["Width"]), int(left_sec["Height"]))
        k_raw = _build_k(left_sec)
        d_raw = _build_d(left_sec)

        new_k, _ = cv2.getOptimalNewCameraMatrix(k_raw, d_raw, self.img_size, alpha=0)
        self.f = float((new_k[0, 0] + new_k[1, 1]) * 0.5)
        self.cx = float(new_k[0, 2])
        self.cy = float(new_k[1, 2])

        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            k_raw, d_raw, None, new_k, self.img_size, cv2.CV_32FC1
        )

    def undistort(self, left_img: np.ndarray) -> np.ndarray:
        return cv2.remap(left_img, self.map_x, self.map_y, cv2.INTER_LINEAR)

    # Совместимость со старым вызовом в add_object.py
    def rectify(self, left_img: np.ndarray, right_img: np.ndarray = None):
        return self.undistort(left_img), right_img


StereoCalibration = MonoCalibration