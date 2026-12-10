import cv2
import numpy as np


class ReferenceBoardTracker:
    def __init__(self, cols: int, rows: int, square_size_mm: float):
        self.cols = int(cols)
        self.rows = int(rows)
        self.square_size_mm = float(square_size_mm)

        objp = np.zeros((self.rows * self.cols, 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.cols, 0:self.rows].T.reshape(-1, 2)
        self.obj_points = objp * self.square_size_mm

        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)

    def detect(self, rect_left_bgr: np.ndarray, calib) -> dict:
        gray = cv2.cvtColor(rect_left_bgr, cv2.COLOR_BGR2GRAY)
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
        found, corners = cv2.findChessboardCorners(gray, (self.cols, self.rows), flags)

        if not found or corners is None:
            return {"found": False, "z_mm": None, "corners": None}

        corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), self.criteria)

        # Кадр уже ректифицирован, поэтому дисторсия = 0, а матрица K строится из f, cx, cy
        k_rect = np.array(
            [
                [calib.f, 0.0, calib.cx],
                [0.0, calib.f, calib.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_zero = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(self.obj_points, corners, k_rect, dist_zero)
        if not ok:
            return {"found": False, "z_mm": None, "corners": None}

        z_mm = float(tvec[2, 0])
        return {
            "found": True,
            "z_mm": z_mm,
            "rvec": rvec,
            "tvec": tvec,
            "corners": corners,
        }

    def draw(self, img_bgr: np.ndarray, board_res: dict):
        if not board_res.get("found"):
            return
        cv2.drawChessboardCorners(img_bgr, (self.cols, self.rows), board_res["corners"], True)
        z_cm = board_res["z_mm"] / 10.0
        pt = tuple(np.round(board_res["corners"][0, 0]).astype(int))
        cv2.putText(
            img_bgr,
            f"Board Z: {z_cm:.1f} cm",
            (max(10, pt[0]), max(25, pt[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )