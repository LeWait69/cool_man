import json
from pathlib import Path
import time
import cv2

from src.calibration import MonoCalibration
from src.camera import StereoCamera
from src.reference_board import ReferenceBoardTracker
from src.object_detector import ObjectDetector
from src.map_3d import WorkspaceMap3D
from src.serial_sender import SerialCoordinateSender


ROOT_DIR = Path(__file__).resolve().parent
WORKSPACE_CFG = ROOT_DIR / "config" / "workspace.json"
OBJECTS_CFG = ROOT_DIR / "config" / "objects.json"
SAVED_CLOUDS_DIR = ROOT_DIR / "saved_clouds"

WIN_VIEW = "Workspace 3D - Mono Detection"
WIN_MASK = "Workspace 3D - HSV Mask"
WIN_HSV = "Workspace 3D - HSV Controls"


def create_hsv_trackbars(obj_cfg: dict):
    cv2.namedWindow(WIN_HSV, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_HSV, 420, 460)
    cv2.createTrackbar("H_min", WIN_HSV, 0, 179, lambda x: None)
    cv2.createTrackbar("S_min", WIN_HSV, 0, 255, lambda x: None)
    cv2.createTrackbar("V_min", WIN_HSV, 0, 255, lambda x: None)
    cv2.createTrackbar("H_max", WIN_HSV, 179, 179, lambda x: None)
    cv2.createTrackbar("S_max", WIN_HSV, 255, 255, lambda x: None)
    cv2.createTrackbar("V_max", WIN_HSV, 255, 255, lambda x: None)
    cv2.createTrackbar("MinArea", WIN_HSV, 600, 5000, lambda x: None)
    cv2.createTrackbar("OpenSize", WIN_HSV, 5, 25, lambda x: None)
    cv2.createTrackbar("CloseSize", WIN_HSV, 15, 45, lambda x: None)
    cv2.createTrackbar("MaskBlur", WIN_HSV, 5, 15, lambda x: None)
    cv2.createTrackbar("ConvexHull", WIN_HSV, 1, 1, lambda x: None)
    sync_hsv_trackbars(obj_cfg)


def sync_hsv_trackbars(obj_cfg: dict):
    lower = obj_cfg["hsv_lower"]
    upper = obj_cfg["hsv_upper"]
    cv2.setTrackbarPos("H_min", WIN_HSV, int(lower[0]))
    cv2.setTrackbarPos("S_min", WIN_HSV, int(lower[1]))
    cv2.setTrackbarPos("V_min", WIN_HSV, int(lower[2]))
    cv2.setTrackbarPos("H_max", WIN_HSV, int(upper[0]))
    cv2.setTrackbarPos("S_max", WIN_HSV, int(upper[1]))
    cv2.setTrackbarPos("V_max", WIN_HSV, int(upper[2]))
    cv2.setTrackbarPos("MinArea", WIN_HSV, int(obj_cfg.get("min_area_px", 600)))
    cv2.setTrackbarPos("OpenSize", WIN_HSV, int(obj_cfg.get("open_size", 5)))
    cv2.setTrackbarPos("CloseSize", WIN_HSV, int(obj_cfg.get("close_size", 15)))
    cv2.setTrackbarPos("MaskBlur", WIN_HSV, int(obj_cfg.get("mask_blur", 5)))
    cv2.setTrackbarPos("ConvexHull", WIN_HSV, int(obj_cfg.get("use_hull", 1)))


def read_hsv_trackbars() -> dict:
    return {
        "hsv_lower": [
            cv2.getTrackbarPos("H_min", WIN_HSV),
            cv2.getTrackbarPos("S_min", WIN_HSV),
            cv2.getTrackbarPos("V_min", WIN_HSV),
        ],
        "hsv_upper": [
            cv2.getTrackbarPos("H_max", WIN_HSV),
            cv2.getTrackbarPos("S_max", WIN_HSV),
            cv2.getTrackbarPos("V_max", WIN_HSV),
        ],
        "min_area_px": max(50, cv2.getTrackbarPos("MinArea", WIN_HSV)),
        "open_size": cv2.getTrackbarPos("OpenSize", WIN_HSV),
        "close_size": cv2.getTrackbarPos("CloseSize", WIN_HSV),
        "mask_blur": cv2.getTrackbarPos("MaskBlur", WIN_HSV),
        "use_hull": cv2.getTrackbarPos("ConvexHull", WIN_HSV),
    }


def main():
    with open(WORKSPACE_CFG, "r", encoding="utf-8") as f:
        ws_cfg = json.load(f)

    calib_path = Path(ws_cfg["calib_json"])
    if not calib_path.is_absolute():
        calib_path = ROOT_DIR / calib_path
    calib = MonoCalibration(calib_path)
    print(f"[CALIB] Mono Left: F={calib.f:.2f} px | Cx={calib.cx:.1f} | Cy={calib.cy:.1f}")

    cam_cfg = ws_cfg["camera"]
    camera = StereoCamera(
        index=cam_cfg["index"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
    )

    board_cfg = ws_cfg["reference_board"]
    board_tracker = ReferenceBoardTracker(
        cols=board_cfg["cols"],
        rows=board_cfg["rows"],
        square_size_mm=board_cfg["square_size_mm"],
    )

    detector = ObjectDetector(OBJECTS_CFG, pixel_step=2)
    map_3d = WorkspaceMap3D(ws_cfg["workspace_limits_mm"])

    serial_sender = None
    serial_cfg = ws_cfg.get("serial", {})
    if serial_cfg.get("enabled", False):
        try:
            serial_sender = SerialCoordinateSender(
                port=serial_cfg["port"],
                baudrate=serial_cfg.get("baudrate", 115200),
                send_interval_sec=serial_cfg.get("send_interval_sec", 0.05),
                reset_delay_sec=serial_cfg.get("reset_delay_sec", 2.0),
            )
            print(f"[SERIAL] Подключено к {serial_cfg['port']} @ {serial_cfg.get('baudrate', 115200)}")
        except Exception as exc:
            print(f"[SERIAL] Не удалось открыть порт {serial_cfg.get('port')}: {exc}")

    cv2.namedWindow(WIN_VIEW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_VIEW, 960, 540)
    cv2.namedWindow(WIN_MASK, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_MASK, 480, 270)

    active_idx = 0
    create_hsv_trackbars(detector.objects[active_idx])

    print(
        "Клавиши: [1]/[2] или [Tab] выбрать цвет | [C] сохранить настройки | "
        "[B] доска | [P] пауза | [S] .ply | [R] сброс 3D | [Q]/ESC выход"
    )

    paused = False
    locked_board_z = None
    last_left = None
    prev_t = time.perf_counter()

    try:
        while True:
            if not paused:
                ok, left_raw, _ = camera.read_pair()
                if ok and left_raw is not None:
                    last_left = left_raw

            if last_left is None:
                continue

            img_undist = calib.undistort(last_left)
            params = read_hsv_trackbars()
            objects, mask = detector.detect_and_measure(
                img_undist, calib, active_idx=active_idx, active_params=params
            )

            if serial_sender is not None and not paused:
                serial_sender.send_objects(objects)

            if not map_3d.update(objects, board_z_mm=locked_board_z):
                break

            vis_img = img_undist.copy()

            for obj in objects:
                x, y, w, h = obj["bbox"]
                cv2.drawContours(vis_img, [obj["contour_2d"]], -1, (0, 255, 0), 2)
                cx_px, cy_px = x + w // 2, y + h // 2
                cv2.circle(vis_img, (cx_px, cy_px), 4, (0, 255, 255), -1)

                label = f"{obj['name']} | Z:{obj['z_mm'] / 10.0:.1f}cm X:{obj['x_mm'] / 10.0:.1f}cm"
                cv2.putText(
                    vis_img,
                    label,
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

            dt = max(1e-6, time.perf_counter() - prev_t)
            prev_t = time.perf_counter()
            board_txt = f"{locked_board_z / 10.0:.1f} cm" if locked_board_z is not None else "press [B]"
            active_name = detector.objects[active_idx]["name"]
            hud = (
                f"FPS: {1.0 / dt:.1f} | Found: {len(objects)} | "
                f"Tune: {active_name} [Tab] | Board: {board_txt}{' | PAUSED' if paused else ''}"
            )
            cv2.putText(vis_img, hud, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

            cv2.imshow(WIN_VIEW, vis_img)
            cv2.imshow(WIN_MASK, mask)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            elif key == 9:  # Tab
                active_idx = (active_idx + 1) % len(detector.objects)
                sync_hsv_trackbars(detector.objects[active_idx])
                print(f"[TUNE] Выбран объект: {detector.objects[active_idx]['name']}")
            elif ord("1") <= key <= ord("9"):
                new_idx = key - ord("1")
                if new_idx < len(detector.objects):
                    active_idx = new_idx
                    sync_hsv_trackbars(detector.objects[active_idx])
                    print(f"[TUNE] Выбран объект: {detector.objects[active_idx]['name']}")
            elif key in (ord("b"), ord("B")):
                res = board_tracker.detect(img_undist, calib)
                if res["found"]:
                    locked_board_z = res["z_mm"]
                    print(f"[BOARD] Зафиксирована на дистанции {locked_board_z / 10.0:.1f} см")
                else:
                    print("[BOARD] Доска не найдена — уберите предметы и нажмите [B].")
            elif key in (ord("c"), ord("C")):
                detector.save_settings(active_idx, **params)
            elif key in (ord("p"), ord("P")):
                paused = not paused
            elif key in (ord("s"), ord("S")):
                map_3d.save_ply(SAVED_CLOUDS_DIR)
            elif key in (ord("r"), ord("R")):
                map_3d.reset_view_from_origin()
    finally:
        if serial_sender is not None:
            serial_sender.close()
        camera.release()
        cv2.destroyAllWindows()
        map_3d.close()


if __name__ == "__main__":
    main()