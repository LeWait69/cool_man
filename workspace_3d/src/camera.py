import cv2
import numpy as np


class StereoCamera:
    def __init__(self, index=None, width=2560, height=720, fps=30, max_scan=6):
        self.width = width
        self.height = height
        self.fps = fps
        self.cap, self.index = self._open(index, max_scan)

    def _try_open(self, idx: int, backend: int):
        cap = cv2.VideoCapture(idx, backend)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        frame = None
        for _ in range(6):
            ok, img = cap.read()
            if ok and img is not None and img.size > 0:
                frame = img
        if frame is None:
            cap.release()
            return None
        h, w = frame.shape[:2]
        return cap, (w, h)

    def _open(self, index, max_scan):
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
        indices = [index] if index is not None else range(max_scan + 1)
        for idx in indices:
            for be in backends:
                res = self._try_open(idx, be)
                if res is None:
                    continue
                cap, (w, h) = res
                if w == self.width and h == self.height:
                    print(f"[CAM] Подключён стереомодуль #{idx} ({w}x{h})")
                    return cap, idx
                cap.release()
                if index is not None:
                    break
        raise RuntimeError(f"Стереомодуль {self.width}x{self.height} не найден.")

    def read_pair(self) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, None
        mid = frame.shape[1] // 2
        return True, frame[:, :mid], frame[:, mid:]

    def release(self):
        if self.cap is not None:
            self.cap.release()