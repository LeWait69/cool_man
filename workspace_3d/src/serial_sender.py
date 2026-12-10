import time
import serial


class SerialCoordinateSender:
    def __init__(self, port: str, baudrate: int = 115200, min_interval: float = 0.05):
        self.min_interval = min_interval
        self._last_sent = 0.0
        self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=0.1)
        time.sleep(2.0)  # пауза для перезапуска платы при открытии порта (актуально для Arduino)

    def send_detections(self, detections: list[dict]) -> None:
        now = time.monotonic()
        if now - self._last_sent < self.min_interval:
            return
        if not detections:
            return

        for item in detections:
            label = item["label"]
            x, y, z = item["xyz"]  # в см
            line = f"{label},{x:.2f},{y:.2f},{z:.2f}\n"
            self.ser.write(line.encode("utf-8"))

        self._last_sent = now

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()