from datetime import datetime
from pathlib import Path
import numpy as np
import open3d as o3d


# Векторный шрифт для цифр (координаты в диапазоне 0..1)
_DIGIT_STROKES = {
    "0": [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0))],
    "1": [((0.6, 0), (0.6, 1)), ((0.2, 0.75), (0.6, 1))],
    "2": [((0, 1), (1, 1)), ((1, 1), (1, 0.5)), ((1, 0.5), (0, 0.5)), ((0, 0.5), (0, 0)), ((0, 0), (1, 0))],
    "3": [((0, 1), (1, 1)), ((1, 1), (1, 0)), ((0.1, 0.5), (1, 0.5)), ((0, 0), (1, 0))],
    "4": [((0, 1), (0, 0.5)), ((0, 0.5), (1, 0.5)), ((1, 1), (1, 0))],
    "5": [((1, 1), (0, 1)), ((0, 1), (0, 0.5)), ((0, 0.5), (1, 0.5)), ((1, 0.5), (1, 0)), ((1, 0), (0, 0))],
    "6": [((1, 1), (0, 1)), ((0, 1), (0, 0)), ((0, 0), (1, 0)), ((1, 0), (1, 0.5)), ((1, 0.5), (0, 0.5))],
    "7": [((0, 1), (1, 1)), ((1, 1), (0.35, 0))],
    "8": [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0)), ((0, 0.5), (1, 0.5))],
    "9": [((0, 0), (1, 0)), ((1, 0), (1, 1)), ((1, 1), (0, 1)), ((0, 1), (0, 0.5)), ((0, 0.5), (1, 0.5))],
    "-": [((0.1, 0.5), (0.9, 0.5))],
}


class WorkspaceMap3D:
    def __init__(self, limits_mm: dict):
        self.limits = limits_mm
        self.y_floor = -0.10  # Уровень сетки ZX (поверхность стола)

        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window("Workspace 3D Map (Mono)", width=1000, height=720)

        self.axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.10, origin=[0.0, 0.0, 0.0])
        self.vis.add_geometry(self.axes)

        self.workspace_box = self._create_workspace_box()
        self.vis.add_geometry(self.workspace_box)

        self.pcd = o3d.geometry.PointCloud()
        self.board_frame = o3d.geometry.LineSet()
        self.zx_grid = o3d.geometry.LineSet()
        self.cloud_added = False
        self.board_added = False
        self.grid_added = False
        self._last_grid_z = None

        render = self.vis.get_render_option()
        render.background_color = np.array([0.04, 0.045, 0.06])
        render.point_size = 3.5
        render.show_coordinate_frame = False

        self.last_points = np.empty((0, 3), dtype=np.float64)
        self.last_colors = np.empty((0, 3), dtype=np.float64)

        self.reset_view_from_origin()

    def _create_workspace_box(self) -> o3d.geometry.LineSet:
        x0, x1 = self.limits["min_x"] / 1000.0, self.limits["max_x"] / 1000.0
        y0, y1 = -self.limits["max_y"] / 1000.0, -self.limits["min_y"] / 1000.0
        z0, z1 = 0.0, -max(0.8, self.limits["max_z"] / 1000.0)

        pts = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ], dtype=np.float64)
        lines = np.array([
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ], dtype=np.int32)
        cols = np.array([[0.20, 0.22, 0.26]] * len(lines), dtype=np.float64)

        box = o3d.geometry.LineSet()
        box.points = o3d.utility.Vector3dVector(pts)
        box.lines = o3d.utility.Vector2iVector(lines)
        box.colors = o3d.utility.Vector3dVector(cols)
        return box

    @staticmethod
    def _to_display_m(points_mm: np.ndarray) -> np.ndarray:
        pts_m = points_mm.astype(np.float64) / 1000.0
        out = np.empty_like(pts_m)
        out[:, 0] = pts_m[:, 0]
        out[:, 1] = -pts_m[:, 1]
        out[:, 2] = -pts_m[:, 2]
        return out

    @staticmethod
    def _append_text_xz(
        pts: list,
        lines: list,
        cols: list,
        text: str,
        x_m: float,
        z_m: float,
        y_m: float,
        char_w: float = 0.007,
        char_h: float = 0.011,
        color: list[float] = None,
    ):
        """Добавляет векторные цифры прямо в плоскость ZX."""
        if color is None:
            color = [0.85, 0.90, 0.95]

        spacing = char_w * 1.45
        cursor_x = x_m
        for ch in text:
            strokes = _DIGIT_STROKES.get(ch, [])
            for (u0, v0), (u1, v1) in strokes:
                idx = len(pts)
                pts.append([cursor_x + u0 * char_w, y_m, z_m - v0 * char_h])
                pts.append([cursor_x + u1 * char_w, y_m, z_m - v1 * char_h])
                lines.append([idx, idx + 1])
                cols.append(color)
            cursor_x += spacing

    def _build_board_wireframe(self, board_z_mm: float | None):
        if board_z_mm is None:
            return (
                np.empty((0, 3), dtype=np.float64),
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 3), dtype=np.float64),
            )

        hw = 0.15
        hh = 0.10
        z = -board_z_mm / 1000.0
        pts = np.array([
            [-hw, -hh, z],
            [hw, -hh, z],
            [hw, hh, z],
            [-hw, hh, z],
        ], dtype=np.float64)
        lines = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
        cols = np.array([[0.95, 0.9, 0.2]] * 4, dtype=np.float64)
        return pts, lines, cols

    def _build_zx_grid(self, board_z_mm: float | None):
        """Сетка 1x1 см в плоскости ZX с выделенными осями 0 и подписями каждые 5 см."""
        if board_z_mm is None or board_z_mm <= 0:
            return (
                np.empty((0, 3), dtype=np.float64),
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 3), dtype=np.float64),
            )

        x_min_cm = int(np.floor(self.limits["min_x"] / 10.0))
        x_max_cm = int(np.ceil(self.limits["max_x"] / 10.0))
        z_max_cm = int(np.ceil(board_z_mm / 10.0))
        y_floor = self.y_floor
        y_text = y_floor + 0.0008  # Чуть выше сетки, чтобы цифры не мерцали

        pts = []
        lines = []
        cols = []

        col_minor = [0.15, 0.19, 0.25]
        col_major = [0.33, 0.46, 0.58]  # Каждые 5 см
        col_zero_x = [0.15, 0.95, 0.95]  # Линия X = 0 (центр от камеры до доски)
        col_zero_z = [0.95, 0.45, 0.20]  # Линия Z = 0 (базовая линия камеры)
        col_text = [0.85, 0.92, 1.0]

        # Линии вдоль Z (шаг 1 см по X)
        for x_cm in range(x_min_cm, x_max_cm + 1):
            x_m = x_cm * 0.01
            idx = len(pts)
            pts.append([x_m, y_floor, 0.0])
            pts.append([x_m, y_floor, -z_max_cm * 0.01])
            lines.append([idx, idx + 1])

            if x_cm == 0:
                cols.append(col_zero_x)
            elif x_cm % 5 == 0:
                cols.append(col_major)
            else:
                cols.append(col_minor)

            # Подпись каждые 5 см по оси X (перед линией Z = 0)
            if x_cm % 5 == 0:
                txt = str(x_cm)
                offset_x = -0.004 * len(txt)
                self._append_text_xz(
                    pts, lines, cols, txt, x_m + offset_x, 0.020, y_text, color=col_text
                )

        # Линии вдоль X (шаг 1 см по Z)
        for z_cm in range(0, z_max_cm + 1):
            z_m = -z_cm * 0.01
            idx = len(pts)
            pts.append([x_min_cm * 0.01, y_floor, z_m])
            pts.append([x_max_cm * 0.01, y_floor, z_m])
            lines.append([idx, idx + 1])

            if z_cm == 0:
                cols.append(col_zero_z)
            elif z_cm % 5 == 0:
                cols.append(col_major)
            else:
                cols.append(col_minor)

            # Подпись каждые 5 см по оси Z (вдоль центральной линии X = 0 и у левого края)
            if z_cm > 0 and z_cm % 5 == 0:
                txt = str(z_cm)
                self._append_text_xz(
                    pts, lines, cols, txt, 0.005, z_m + 0.004, y_text, color=col_zero_x
                )
                self._append_text_xz(
                    pts, lines, cols, txt, x_min_cm * 0.01 - 0.028, z_m + 0.004, y_text, color=col_text
                )

        return (
            np.array(pts, dtype=np.float64),
            np.array(lines, dtype=np.int32),
            np.array(cols, dtype=np.float64),
        )

    def reset_view_from_origin(self):
        self.vis.reset_view_point(True)
        ctr = self.vis.get_view_control()
        target_z = -(self.limits["min_z"] + self.limits["max_z"]) * 0.5 / 1000.0
        ctr.set_lookat(np.array([0.0, -0.05, min(-0.25, target_z)], dtype=np.float64))
        ctr.set_front(np.array([0.0, 0.35, 1.0], dtype=np.float64))
        ctr.set_up(np.array([0.0, 1.0, 0.0], dtype=np.float64))
        ctr.set_zoom(0.75)

    def update(self, detected_objects: list[dict], board_z_mm: float | None = None) -> bool:
        pts_list = []
        col_list = []

        for obj in detected_objects:
            p3d = obj.get("points_3d_mm")
            cols = obj.get("colors_rgb")
            if p3d is not None and len(p3d) > 0:
                obj_pts = self._to_display_m(p3d)
                y_min = np.min(obj_pts[:, 1])
                y_max = np.max(obj_pts[:, 1])
                curr_h = y_max - y_min
                target_h = float(obj.get("height_mm", 0.0)) / 1000.0

                if target_h > 0.0 and curr_h > 1e-4:
                    obj_pts[:, 1] = self.y_floor + (obj_pts[:, 1] - y_min) * (target_h / curr_h)
                else:
                    obj_pts[:, 1] += self.y_floor - y_min

                pts_list.append(obj_pts)
                col_list.append(cols)

        if pts_list:
            pts_disp = np.vstack(pts_list)
            rgb = np.vstack(col_list)
        else:
            pts_disp = np.empty((0, 3), dtype=np.float64)
            rgb = np.empty((0, 3), dtype=np.float64)

        self.last_points = pts_disp
        self.last_colors = rgb

        if len(pts_disp) > 0:
            self.pcd.points = o3d.utility.Vector3dVector(pts_disp)
            self.pcd.colors = o3d.utility.Vector3dVector(rgb)
            if not self.cloud_added:
                self.vis.add_geometry(self.pcd, reset_bounding_box=False)
                self.cloud_added = True
            else:
                self.vis.update_geometry(self.pcd)
        elif self.cloud_added:
            self.pcd.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
            self.pcd.colors = o3d.utility.Vector3dVector(np.empty((0, 3)))
            self.vis.update_geometry(self.pcd)

        if board_z_mm != self._last_grid_z:
            self._last_grid_z = board_z_mm

            b_pts, b_lines, b_cols = self._build_board_wireframe(board_z_mm)
            self.board_frame.points = o3d.utility.Vector3dVector(b_pts)
            self.board_frame.lines = o3d.utility.Vector2iVector(b_lines)
            self.board_frame.colors = o3d.utility.Vector3dVector(b_cols)
            if not self.board_added and len(b_pts) > 0:
                self.vis.add_geometry(self.board_frame, reset_bounding_box=False)
                self.board_added = True
            elif self.board_added:
                self.vis.update_geometry(self.board_frame)

            g_pts, g_lines, g_cols = self._build_zx_grid(board_z_mm)
            self.zx_grid.points = o3d.utility.Vector3dVector(g_pts)
            self.zx_grid.lines = o3d.utility.Vector2iVector(g_lines)
            self.zx_grid.colors = o3d.utility.Vector3dVector(g_cols)
            if not self.grid_added and len(g_pts) > 0:
                self.vis.add_geometry(self.zx_grid, reset_bounding_box=False)
                self.grid_added = True
            elif self.grid_added:
                self.vis.update_geometry(self.zx_grid)

        if not self.vis.poll_events():
            return False
        self.vis.update_renderer()
        return True

    def save_ply(self, out_dir: Path):
        if len(self.last_points) == 0:
            print("[PLY] Нет точек для сохранения.")
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"workspace_mono_{datetime.now():%Y%m%d_%H%M%S}.ply"
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.last_points)
        pcd.colors = o3d.utility.Vector3dVector(self.last_colors)
        o3d.io.write_point_cloud(str(path), pcd)
        print(f"[PLY] Сохранено ({len(self.last_points):,} точек): {path}")

    def close(self):
        self.vis.destroy_window()