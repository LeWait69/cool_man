import json
from pathlib import Path
import cv2
import numpy as np


class ObjectDetector:
    def __init__(self, objects_json_path: str | Path, pixel_step: int = 2):
        self.json_path = Path(objects_json_path)
        self.pixel_step = max(1, int(pixel_step))

        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if "objects" in data and len(data["objects"]) > 0:
            self.objects = data["objects"]
        elif "object" in data:
            self.objects = [data["object"]]
        else:
            self.objects = [
                {
                    "id": "red_cylinder",
                    "name": "Red",
                    "width_mm": 25.0,
                    "height_mm": 80.0,
                    "hsv_lower": [0, 110, 60],
                    "hsv_upper": [15, 255, 255],
                    "min_area_px": 600,
                    "open_size": 5,
                    "close_size": 15,
                    "mask_blur": 5,
                    "use_hull": 1,
                }
            ]

    def save_settings(
        self,
        obj_idx: int,
        hsv_lower: list[int],
        hsv_upper: list[int],
        min_area_px: int,
        open_size: int,
        close_size: int,
        mask_blur: int,
        use_hull: int,
    ):
        obj = self.objects[obj_idx]
        obj["hsv_lower"] = [int(v) for v in hsv_lower]
        obj["hsv_upper"] = [int(v) for v in hsv_upper]
        obj["min_area_px"] = int(min_area_px)
        obj["open_size"] = int(open_size)
        obj["close_size"] = int(close_size)
        obj["mask_blur"] = int(mask_blur)
        obj["use_hull"] = int(use_hull)

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({"objects": self.objects}, f, indent=2, ensure_ascii=False)
        print(
            f"[CFG] Сохранено для [{obj['name']}]: HSV={hsv_lower}..{hsv_upper}, "
            f"area={min_area_px}, open={open_size}, close={close_size}, blur={mask_blur}, hull={use_hull}"
        )

    def detect_and_measure(
        self,
        img_bgr: np.ndarray,
        calib,
        active_idx: int = 0,
        active_params: dict | None = None,
    ) -> tuple[list[dict], np.ndarray]:
        blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        results = []
        active_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)

        for i, obj in enumerate(self.objects):
            cfg = active_params if (i == active_idx and active_params is not None) else obj

            lower = np.array(cfg["hsv_lower"], dtype=np.uint8)
            upper = np.array(cfg["hsv_upper"], dtype=np.uint8)
            min_area = int(cfg.get("min_area_px", 600))
            k_open = int(cfg.get("open_size", 5))
            k_close = int(cfg.get("close_size", 15))
            k_blur = int(cfg.get("mask_blur", 5))
            hull_flag = int(cfg.get("use_hull", 1))

            if lower[0] <= upper[0]:
                mask = cv2.inRange(hsv, lower, upper)
            else:
                # Кольцевой диапазон для красного: [H_min..179] и [0..H_max]
                lower1 = np.array([lower[0], lower[1], lower[2]], dtype=np.uint8)
                upper1 = np.array([179, upper[1], upper[2]], dtype=np.uint8)
                lower2 = np.array([0, lower[1], lower[2]], dtype=np.uint8)
                upper2 = np.array([upper[0], upper[1], upper[2]], dtype=np.uint8)
                mask = cv2.bitwise_or(
                    cv2.inRange(hsv, lower1, upper1),
                    cv2.inRange(hsv, lower2, upper2),
                )

            if k_open >= 3:
                k_open = k_open if k_open % 2 == 1 else k_open + 1
                kernel_o = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_o)

            if k_close >= 3:
                k_close = k_close if k_close % 2 == 1 else k_close + 1
                kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_c)

            if k_blur >= 3:
                k_blur = k_blur if k_blur % 2 == 1 else k_blur + 1
                mask = cv2.medianBlur(mask, k_blur)

            if i == active_idx:
                active_mask = mask

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)

            width_mm = float(obj["width_mm"])
            height_mm = float(obj.get("height_mm", 0.0))
            base_name = obj.get("name", f"Obj{i + 1}")

            for idx, cnt in enumerate(contours, start=1):
                if cv2.contourArea(cnt) < min_area:
                    continue

                final_cnt = cv2.convexHull(cnt) if hull_flag == 1 else cnt

                x, y, w_px, h_px = cv2.boundingRect(final_cnt)
                if w_px <= 0:
                    continue

                z_mm = (calib.f * width_mm) / float(w_px)
                u_center = x + w_px * 0.5
                v_center = y + h_px * 0.5
                x_mm = (u_center - calib.cx) * z_mm / calib.f
                y_mm = (v_center - calib.cy) * z_mm / calib.f

                obj_mask = np.zeros(mask.shape, dtype=np.uint8)
                cv2.drawContours(obj_mask, [final_cnt], -1, 255, thickness=-1)

                step = self.pixel_step
                roi_mask = obj_mask[y:y + h_px:step, x:x + w_px:step]
                roi_bgr = img_bgr[y:y + h_px:step, x:x + w_px:step]

                ys_local, xs_local = np.where(roi_mask > 0)
                if len(xs_local) == 0:
                    continue

                us = x + xs_local * step
                vs = y + ys_local * step

                pts_x = (us.astype(np.float64) - calib.cx) * z_mm / calib.f
                pts_y = (vs.astype(np.float64) - calib.cy) * z_mm / calib.f
                pts_z = np.full_like(pts_x, z_mm)

                points_3d_mm = np.column_stack((pts_x, pts_y, pts_z))
                colors_rgb = roi_bgr[ys_local, xs_local][:, ::-1].astype(np.float64) / 255.0

                results.append({
                    "id": f"{obj['id']}_{idx}",
                    "name": f"{base_name} #{idx}",
                    "bbox": (x, y, w_px, h_px),
                    "x_mm": x_mm,
                    "y_mm": y_mm,
                    "z_mm": z_mm,
                    "height_mm": height_mm,
                    "contour_2d": final_cnt,
                    "points_3d_mm": points_3d_mm,
                    "colors_rgb": colors_rgb,
                })

        return results, active_mask