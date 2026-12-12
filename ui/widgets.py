import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QRectF
from PyQt6.QtGui import (
    QColor, QDragEnterEvent, QDropEvent, QFont, QImage,
    QPainter, QPen, QPixmap, QPolygonF, QWheelEvent
)
from PyQt6.QtWidgets import (
    QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollBar, QSizePolicy, QVBoxLayout, QWidget
)

from core.audio import AudioSettings
from core.engine import (
    Keyframe, MODE_BRUSH, MODE_LINE_COLOR, MODE_LINE_ONLY, MODE_SKETCH, normalize_mode
)
from core.hand_tools import HandPreset, build_checkerboard
from core.i18n import tr
from core.text_writer import TextItem
from ui.styles import get_theme_palette

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PROJECT_EXTS = {".wbproj"}


def np_bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def composite_on_checker(bgra: np.ndarray, size: Tuple[int, int]) -> QPixmap:
    tw, th = size
    ih, iw = bgra.shape[:2]
    scale = min((tw - 10) / max(1, iw), (th - 10) / max(1, ih))
    nw, nh = max(8, int(round(iw * scale))), max(8, int(round(ih * scale)))
    rs = cv2.resize(bgra, (nw, nh), interpolation=cv2.INTER_AREA)
    chk = build_checkerboard(tw, th, cell=9)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    a = rs[:, :, 3:4].astype(np.float32) / 255.0
    chk[oy:oy + nh, ox:ox + nw] = np.clip(
        rs[:, :, :3].astype(np.float32) * a + chk[oy:oy + nh, ox:ox + nw].astype(np.float32) * (1.0 - a),
        0, 255
    ).astype(np.uint8)
    return np_bgr_to_pixmap(chk)


class PreviewStageWidget(QFrame):
    """
    Khung xem trước thương mại: hỗ trợ Zoom/Pan, vừa khung, 100%, lưới căn chỉnh,
    kéo trực tiếp chữ viết tay trên canvas và kéo thả file từ ngoài vào.
    """
    files_dropped = pyqtSignal(list)
    request_try_sample = pyqtSignal()
    request_load_video = pyqtSignal()
    request_load_images = pyqtSignal()
    request_open_project = pyqtSignal()
    text_dragged = pyqtSignal(int, float, float)       # (text_idx, new_x, new_y)
    text_drag_finished = pyqtSignal(int, float, float)
    zoom_changed = pyqtSignal(str)

    def __init__(self, assets_dir: str = ""):
        super().__init__()
        self.assets_dir = assets_dir
        self.setObjectName("StageBox")
        self.setAcceptDrops(True)
        self.setMinimumSize(540, 340)
        self.setMouseTracking(True)

        self._theme = "dark"
        self._zoom_mode = "fit"  # "fit" | "manual"
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._show_grid = False
        self._last_pixmap: Optional[QPixmap] = None
        self._frame_size: Tuple[int, int] = (1280, 720)
        self._texts_ref: List[TextItem] = []
        self._cur_time_sec: float = 0.0

        self._drag_kind: Optional[str] = None  # "pan" | "text"
        self._drag_text_idx: int = -1
        self._drag_start_pos = QPointF()
        self._drag_start_pan = QPointF()
        self._snap_x = False
        self._snap_y = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)

        # Trạng thái trống với thương hiệu KryonX
        self.empty_box = QWidget()
        e_lay = QVBoxLayout(self.empty_box)
        e_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_lay.setSpacing(10)

        self.lbl_brand_logo = QLabel()
        self.lbl_brand_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_brand_logo.setStyleSheet("background: transparent;")

        self.lbl_title = QLabel()
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setStyleSheet("font-size: 18px; font-weight: 700; background: transparent;")

        self.lbl_sub = QLabel()
        self.lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_sub.setObjectName("MutedLabel")

        self.btn_sample = QPushButton()
        self.btn_sample.setObjectName("success")
        self.btn_sample.setMinimumWidth(240)
        self.btn_sample.clicked.connect(self.request_try_sample.emit)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.b_img = QPushButton()
        self.b_img.setObjectName("primary")
        self.b_img.setMinimumWidth(140)
        self.b_img.clicked.connect(self.request_load_images.emit)

        self.b_vid = QPushButton()
        self.b_vid.setMinimumWidth(130)
        self.b_vid.clicked.connect(self.request_load_video.emit)

        self.b_proj = QPushButton()
        self.b_proj.setMinimumWidth(155)
        self.b_proj.clicked.connect(self.request_open_project.emit)

        btn_row.addWidget(self.b_img)
        btn_row.addWidget(self.b_vid)
        btn_row.addWidget(self.b_proj)

        self.lbl_drop = QLabel()
        self.lbl_drop.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop.setObjectName("MutedLabel")

        e_lay.addWidget(self.lbl_brand_logo)
        e_lay.addWidget(self.lbl_title)
        e_lay.addWidget(self.lbl_sub)
        e_lay.addWidget(self.btn_sample, alignment=Qt.AlignmentFlag.AlignCenter)
        e_lay.addLayout(btn_row)
        e_lay.addWidget(self.lbl_drop)
        lay.addWidget(self.empty_box)

        self.set_theme("dark")
        self.retranslate_ui()

    def set_theme(self, theme: str):
        self._theme = theme
        fname = "kryonx_logo_dark.png" if theme == "dark" else "kryonx_logo_light.png"
        p = os.path.join(self.assets_dir, "brand", fname)
        if os.path.exists(p):
            pix = QPixmap(p).scaled(200, 110, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self.lbl_brand_logo.setPixmap(pix)
        self.update()

    def retranslate_ui(self):
        self.lbl_title.setText(tr("welcome_title"))
        self.lbl_sub.setText(tr("welcome_sub"))
        self.btn_sample.setText(tr("btn_try_sample"))
        self.b_img.setText(tr("btn_pick_images"))
        self.b_vid.setText(tr("btn_pick_video"))
        self.b_proj.setText(tr("btn_pick_project"))
        self.lbl_drop.setText(tr("drop_hint"))
        self.setToolTip(tr("tip_canvas_hint"))

    def set_grid(self, show: bool):
        self._show_grid = show
        self.update()

    def set_zoom_fit(self):
        self._zoom_mode = "fit"
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(tr("zoom_fit"))
        self.update()

    def set_zoom_level(self, factor: float):
        self._zoom_mode = "manual"
        self._zoom = float(np.clip(factor, 0.2, 3.0))
        self.zoom_changed.emit(f"{int(round(self._zoom * 100))}%")
        self.update()

    def step_zoom(self, delta: float):
        base = self._effective_scale()
        self.set_zoom_level(base + delta)

    def _effective_scale(self) -> float:
        fw, fh = self._frame_size
        if fw <= 0 or fh <= 0:
            return 1.0
        if self._zoom_mode == "fit":
            return min((self.width() - 24) / fw, (self.height() - 24) / fh)
        return self._zoom

    def _canvas_rect(self) -> QRectF:
        fw, fh = self._frame_size
        s = self._effective_scale()
        dw, dh = fw * s, fh * s
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        return QRectF(cx - dw / 2.0, cy - dh / 2.0, dw, dh)

    def show_frame(self, bgr: np.ndarray, texts: Optional[List[TextItem]] = None, t_sec: float = 0.0):
        self.empty_box.hide()
        self._frame_size = (bgr.shape[1], bgr.shape[0])
        self._last_pixmap = np_bgr_to_pixmap(bgr)
        if texts is not None:
            self._texts_ref = texts
        self._cur_time_sec = t_sec
        self.update()

    def show_empty(self):
        self._last_pixmap = None
        self.empty_box.show()
        self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        if self._last_pixmap is None or not self.empty_box.isHidden():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        rect = self._canvas_rect()
        p.drawPixmap(rect.toRect(), self._last_pixmap)

        pal = get_theme_palette(self._theme)
        p.setPen(QPen(QColor(pal["border"]), 1))
        p.drawRect(rect)

        if self._show_grid:
            p.setPen(QPen(QColor(99, 102, 241, 105), 1, Qt.PenStyle.DashLine))
            for frac in (1 / 3, 2 / 3):
                gx = rect.left() + rect.width() * frac
                gy = rect.top() + rect.height() * frac
                p.drawLine(QPointF(gx, rect.top()), QPointF(gx, rect.bottom()))
                p.drawLine(QPointF(rect.left(), gy), QPointF(rect.right(), gy))
            p.setPen(QPen(QColor(16, 185, 129, 130), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(rect.center().x(), rect.top()), QPointF(rect.center().x(), rect.bottom()))
            p.drawLine(QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y()))

        # Đường căn giữa khi đang kéo chữ
        if self._drag_kind == "text":
            p.setPen(QPen(QColor("#F43F5E"), 1.3, Qt.PenStyle.DashLine))
            if self._snap_x:
                p.drawLine(QPointF(rect.center().x(), rect.top()), QPointF(rect.center().x(), rect.bottom()))
            if self._snap_y:
                p.drawLine(QPointF(rect.left(), rect.center().y()), QPointF(rect.right(), rect.center().y()))

    def _hit_text_on_canvas(self, pos: QPointF) -> int:
        rect = self._canvas_rect()
        if not rect.contains(pos):
            return -1
        nx = (pos.x() - rect.left()) / max(1.0, rect.width())
        ny = (pos.y() - rect.top()) / max(1.0, rect.height())
        best_i, best_d = -1, 0.14
        for i, it in enumerate(self._texts_ref):
            if it.is_visible(self._cur_time_sec):
                d = float(np.hypot(nx - it.x, ny - it.y))
                if d < best_d:
                    best_d, best_i = d, i
        return best_i

    def wheelEvent(self, e: QWheelEvent):
        if self._last_pixmap is None:
            return
        delta = 0.12 if e.angleDelta().y() > 0 else -0.12
        self.step_zoom(delta)

    def mousePressEvent(self, e):
        if self._last_pixmap is None:
            return
        if e.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._drag_kind = "pan"
            self._drag_start_pos = e.position()
            self._drag_start_pan = QPointF(self._pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif e.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_text_on_canvas(e.position())
            if idx >= 0:
                self._drag_kind = "text"
                self._drag_text_idx = idx
                self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mouseMoveEvent(self, e):
        if self._drag_kind == "pan":
            self._pan = self._drag_start_pan + (e.position() - self._drag_start_pos)
            self.update()
        elif self._drag_kind == "text" and 0 <= self._drag_text_idx < len(self._texts_ref):
            rect = self._canvas_rect()
            nx = float(np.clip((e.position().x() - rect.left()) / max(1.0, rect.width()), 0.04, 0.96))
            ny = float(np.clip((e.position().y() - rect.top()) / max(1.0, rect.height()), 0.05, 0.95))
            self._snap_x = abs(nx - 0.5) < 0.025
            self._snap_y = abs(ny - 0.5) < 0.025
            if self._snap_x:
                nx = 0.5
            if self._snap_y:
                ny = 0.5
            self.text_dragged.emit(self._drag_text_idx, nx, ny)
            self.update()
        elif self._last_pixmap is not None:
            self.setCursor(
                Qt.CursorShape.OpenHandCursor if self._hit_text_on_canvas(e.position()) >= 0
                else Qt.CursorShape.ArrowCursor
            )

    def mouseReleaseEvent(self, e):
        if self._drag_kind == "text" and 0 <= self._drag_text_idx < len(self._texts_ref):
            it = self._texts_ref[self._drag_text_idx]
            self.text_drag_finished.emit(self._drag_text_idx, it.x, it.y)
        self._drag_kind = None
        self._drag_text_idx = -1
        self._snap_x = self._snap_y = False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        valid = [p for p in paths if os.path.splitext(p)[1].lower() in (VIDEO_EXTS | IMAGE_EXTS | PROJECT_EXTS)]
        if valid:
            self.files_dropped.emit(valid)


class MultiTrackTimelineWidget(QWidget):
    """
    Timeline đa lớp kiểu CapCut:
    - V1: Hình ảnh / Video (kéo thả đổi vị trí, kéo mép phải đổi thời lượng)
    - V2: Tay vẽ 2D (kéo thả tự do trên dòng thời gian, kéo mép đổi thời lượng)
    - V3: Chữ viết tay (kéo thả đổi thời điểm bắt đầu, kéo mép trái/phải đổi thời lượng)
    - A1: Giọng đọc (kéo thả thời điểm vào giọng, hiển thị waveform)
    - A2: Nhạc nền (hiển thị waveform)
    """
    seek_requested = pyqtSignal(int)
    clip_selected = pyqtSignal(int)
    clip_reordered = pyqtSignal(int, int)            # (old_idx, new_idx)
    clip_trimmed = pyqtSignal(int, float)            # (idx, new_dur_sec)
    keyframe_selected = pyqtSignal(int)
    keyframe_moved = pyqtSignal(int, int)            # (kf_idx, new_frame_idx)
    keyframe_trimmed = pyqtSignal(int, float)        # (kf_idx, new_dur_sec)
    text_selected = pyqtSignal(int)
    text_moved = pyqtSignal(int, float)              # (txt_idx, new_start_sec)
    text_trimmed = pyqtSignal(int, float, float)     # (txt_idx, start_sec, end_sec)
    voice_moved = pyqtSignal(float)                  # (new_voice_start_sec)
    drag_finished = pyqtSignal()                     # Kích hoạt lưu lịch sử Undo

    MODE_COLORS = {
        MODE_LINE_COLOR: QColor("#F59E0B"),
        MODE_LINE_ONLY: QColor("#10B981"),
        MODE_SKETCH: QColor("#A855F7"),
        MODE_BRUSH: QColor("#06B6D4"),
    }

    HEADER_W = 88
    RULER_H = 22
    TRACK_H = 26
    TRACK_GAP = 3

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(self.RULER_H + 5 * (self.TRACK_H + self.TRACK_GAP) + 8)
        self.setMaximumHeight(185)
        self.setMouseTracking(True)

        self._theme = "dark"
        self.total_frames = 150
        self.fps = 30.0
        self.current_frame = 0
        self.px_per_sec = 46.0
        self.scroll_sec = 0.0

        self.source_type = "none"
        self.clips: List[Tuple[str, float]] = []     # [(name, dur_sec), ...]
        self.keyframes: List[Keyframe] = []
        self.texts: List[TextItem] = []
        self.scenes: List[int] = []
        self.audio: AudioSettings = AudioSettings()
        self.music_peaks: Optional[np.ndarray] = None
        self.voice_peaks: Optional[np.ndarray] = None
        self.voice_dur: float = 3.0
        self.music_dur: float = 10.0

        self.selected_kf_idx = -1
        self.selected_text_idx = -1
        self.selected_clip_idx = -1

        self._drag_op: Optional[str] = None
        self._drag_idx: int = -1
        self._drag_offset_sec: float = 0.0
        self._drag_ghost_x: float = 0.0
        self._drop_slot_idx: int = -1

    def set_theme(self, theme: str):
        self._theme = theme
        self.update()

    def set_zoom(self, px_per_sec: float):
        self.px_per_sec = float(np.clip(px_per_sec, 18.0, 180.0))
        self.update()

    def set_data(
        self,
        total_frames: int,
        fps: float,
        source_type: str,
        clips: List[Tuple[str, float]],
        keyframes: List[Keyframe],
        texts: List[TextItem],
        scenes: List[int],
        audio: AudioSettings,
        selected_kf_idx: int = -1,
        selected_text_idx: int = -1,
    ):
        self.total_frames = max(1, total_frames)
        self.fps = max(1.0, fps)
        self.source_type = source_type
        self.clips = clips
        self.keyframes = keyframes
        self.texts = texts
        self.scenes = scenes
        self.audio = audio
        self.selected_kf_idx = selected_kf_idx
        self.selected_text_idx = selected_text_idx
        self.update()

    def set_waveforms(self, music_peaks, music_dur: float, voice_peaks, voice_dur: float):
        self.music_peaks = music_peaks
        self.music_dur = max(0.5, music_dur)
        self.voice_peaks = voice_peaks
        self.voice_dur = max(0.5, voice_dur)
        self.update()

    def set_current_frame(self, frame_idx: int):
        self.current_frame = max(0, min(self.total_frames - 1, frame_idx))
        self.update()

    def set_selected_kf_idx(self, idx: int):
        self.selected_kf_idx = idx
        self.update()

    def set_selected_text_idx(self, idx: int):
        self.selected_text_idx = idx
        self.update()

    def _sec_to_x(self, sec: float) -> float:
        return self.HEADER_W + 8 + (sec - self.scroll_sec) * self.px_per_sec

    def _x_to_sec(self, x: float) -> float:
        return max(0.0, self.scroll_sec + (x - self.HEADER_W - 8) / max(1.0, self.px_per_sec))

    def _track_y(self, track_idx: int) -> int:
        return self.RULER_H + 4 + track_idx * (self.TRACK_H + self.TRACK_GAP)

    def _track_at_y(self, y: float) -> int:
        for i in range(5):
            ty = self._track_y(i)
            if ty <= y <= ty + self.TRACK_H:
                return i
        return -1

    def _clip_rects_v1(self) -> List[Tuple[int, float, float, QRectF]]:
        rects = []
        ty = self._track_y(0) + 2
        th = self.TRACK_H - 4
        if self.source_type == "images":
            cur = 0.0
            for i, (_, dur) in enumerate(self.clips):
                x1, x2 = self._sec_to_x(cur), self._sec_to_x(cur + dur)
                rects.append((i, cur, cur + dur, QRectF(x1, ty, max(14.0, x2 - x1), th)))
                cur += dur
        elif self.source_type == "video":
            tot_s = self.total_frames / self.fps
            x1, x2 = self._sec_to_x(0.0), self._sec_to_x(tot_s)
            rects.append((0, 0.0, tot_s, QRectF(x1, ty, max(20.0, x2 - x1), th)))
        return rects

    def _kf_rects_v2(self) -> List[Tuple[int, float, float, QRectF]]:
        rects = []
        ty = self._track_y(1) + 2
        th = self.TRACK_H - 4
        for i, kf in enumerate(self.keyframes):
            s = kf.frame_idx / self.fps
            e = s + kf.duration_sec
            x1, x2 = self._sec_to_x(s), self._sec_to_x(e)
            rects.append((i, s, e, QRectF(x1, ty, max(14.0, x2 - x1), th)))
        return rects

    def _txt_rects_v3(self) -> List[Tuple[int, float, float, QRectF]]:
        rects = []
        ty = self._track_y(2) + 2
        th = self.TRACK_H - 4
        tot_s = self.total_frames / self.fps
        for i, it in enumerate(self.texts):
            s = it.start_sec
            e = tot_s if it.end_sec < 0 else it.end_sec
            x1, x2 = self._sec_to_x(s), self._sec_to_x(max(s + 0.5, e))
            rects.append((i, s, e, QRectF(x1, ty, max(16.0, x2 - x1), th)))
        return rects

    def _voice_rect_a1(self) -> Optional[QRectF]:
        if not self.audio.has_voice():
            return None
        ty = self._track_y(3) + 2
        th = self.TRACK_H - 4
        x1 = self._sec_to_x(self.audio.voice_start_sec)
        x2 = self._sec_to_x(self.audio.voice_start_sec + self.voice_dur)
        return QRectF(x1, ty, max(20.0, x2 - x1), th)

    def wheelEvent(self, e: QWheelEvent):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.set_zoom(self.px_per_sec * (1.15 if e.angleDelta().y() > 0 else 0.87))
        else:
            step = -e.angleDelta().y() / 120.0 * 1.5
            max_sec = max(0.0, self.total_frames / self.fps - 2.0)
            self.scroll_sec = float(np.clip(self.scroll_sec + step, 0.0, max_sec))
            self.update()

    def mousePressEvent(self, e):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        x, y = e.position().x(), e.position().y()
        if x < self.HEADER_W:
            return

        if y < self.RULER_H + 4:
            self._drag_op = "scrub"
            self.seek_requested.emit(int(round(self._x_to_sec(x) * self.fps)))
            return

        tr_idx = self._track_at_y(y)
        if tr_idx == 0:
            for i, s, end_s, r in self._clip_rects_v1():
                if r.adjusted(-4, 0, 5, 0).contains(x, y):
                    self.selected_clip_idx = i
                    self.clip_selected.emit(i)
                    if self.source_type == "images" and abs(x - r.right()) <= 8:
                        self._drag_op = "trim_v1"
                        self._drag_idx = i
                    elif self.source_type == "images":
                        self._drag_op = "move_v1"
                        self._drag_idx = i
                        self._drag_ghost_x = x
                    self.update()
                    return

        elif tr_idx == 1:
            for i, s, end_s, r in self._kf_rects_v2():
                if r.adjusted(-4, 0, 5, 0).contains(x, y):
                    self.selected_kf_idx = i
                    self.keyframe_selected.emit(i)
                    if abs(x - r.right()) <= 8:
                        self._drag_op = "trim_v2"
                        self._drag_idx = i
                    else:
                        self._drag_op = "move_v2"
                        self._drag_idx = i
                        self._drag_offset_sec = self._x_to_sec(x) - s
                    self.update()
                    return

        elif tr_idx == 2:
            for i, s, end_s, r in self._txt_rects_v3():
                if r.adjusted(-5, 0, 5, 0).contains(x, y):
                    self.selected_text_idx = i
                    self.text_selected.emit(i)
                    if abs(x - r.right()) <= 8:
                        self._drag_op = "trim_v3_r"
                        self._drag_idx = i
                    elif abs(x - r.left()) <= 8:
                        self._drag_op = "trim_v3_l"
                        self._drag_idx = i
                    else:
                        self._drag_op = "move_v3"
                        self._drag_idx = i
                        self._drag_offset_sec = self._x_to_sec(x) - s
                    self.update()
                    return

        elif tr_idx == 3:
            vr = self._voice_rect_a1()
            if vr and vr.contains(x, y):
                self._drag_op = "move_a1"
                self._drag_offset_sec = self._x_to_sec(x) - self.audio.voice_start_sec
                return

        self._drag_op = "scrub"
        self.seek_requested.emit(int(round(self._x_to_sec(x) * self.fps)))

    def mouseMoveEvent(self, e):
        x, y = e.position().x(), e.position().y()
        sec = self._x_to_sec(x)

        if self._drag_op == "scrub":
            self.seek_requested.emit(int(round(sec * self.fps)))
        elif self._drag_op == "trim_v1" and 0 <= self._drag_idx < len(self.clips):
            rects = self._clip_rects_v1()
            start_s = rects[self._drag_idx][1]
            new_dur = round(max(1.0, min(20.0, sec - start_s)), 1)
            self.clip_trimmed.emit(self._drag_idx, new_dur)
        elif self._drag_op == "move_v1":
            self._drag_ghost_x = x
            # Tính khe thả dựa theo tâm các clip V1
            rects = self._clip_rects_v1()
            slot = len(rects)
            for i, _, _, r in rects:
                if x < r.center().x():
                    slot = i
                    break
            self._drop_slot_idx = slot
            self.update()
        elif self._drag_op == "trim_v2" and 0 <= self._drag_idx < len(self.keyframes):
            s = self.keyframes[self._drag_idx].frame_idx / self.fps
            self.keyframe_trimmed.emit(self._drag_idx, round(max(1.0, min(20.0, sec - s)), 1))
        elif self._drag_op == "move_v2" and 0 <= self._drag_idx < len(self.keyframes):
            new_s = max(0.0, sec - self._drag_offset_sec)
            self.keyframe_moved.emit(self._drag_idx, int(round(new_s * self.fps)))
        elif self._drag_op == "move_v3" and 0 <= self._drag_idx < len(self.texts):
            self.text_moved.emit(self._drag_idx, round(max(0.0, sec - self._drag_offset_sec), 1))
        elif self._drag_op == "trim_v3_r" and 0 <= self._drag_idx < len(self.texts):
            s = self.texts[self._drag_idx].start_sec
            self.text_trimmed.emit(self._drag_idx, s, round(max(s + 0.5, sec), 1))
        elif self._drag_op == "trim_v3_l" and 0 <= self._drag_idx < len(self.texts):
            it = self.texts[self._drag_idx]
            end_s = (self.total_frames / self.fps) if it.end_sec < 0 else it.end_sec
            new_s = round(max(0.0, min(end_s - 0.5, sec)), 1)
            self.text_trimmed.emit(self._drag_idx, new_s, it.end_sec)
        elif self._drag_op == "move_a1":
            self.voice_moved.emit(round(max(0.0, sec - self._drag_offset_sec), 1))
        else:
            # Con trỏ resize khi di chuột lên mép clip
            tr_idx = self._track_at_y(y)
            cur = Qt.CursorShape.ArrowCursor
            if tr_idx == 0 and self.source_type == "images":
                for _, _, _, r in self._clip_rects_v1():
                    if abs(x - r.right()) <= 7 and r.top() <= y <= r.bottom():
                        cur = Qt.CursorShape.SizeHorCursor
                    elif r.contains(x, y):
                        cur = Qt.CursorShape.OpenHandCursor
            elif tr_idx == 1:
                for _, _, _, r in self._kf_rects_v2():
                    if abs(x - r.right()) <= 7 and r.top() <= y <= r.bottom():
                        cur = Qt.CursorShape.SizeHorCursor
                    elif r.contains(x, y):
                        cur = Qt.CursorShape.OpenHandCursor
            elif tr_idx == 2:
                for _, _, _, r in self._txt_rects_v3():
                    if (abs(x - r.right()) <= 7 or abs(x - r.left()) <= 7) and r.top() <= y <= r.bottom():
                        cur = Qt.CursorShape.SizeHorCursor
                    elif r.contains(x, y):
                        cur = Qt.CursorShape.OpenHandCursor
            elif tr_idx == 3:
                vr = self._voice_rect_a1()
                if vr and vr.contains(x, y):
                    cur = Qt.CursorShape.OpenHandCursor
            self.setCursor(cur)

    def mouseReleaseEvent(self, e):
        if self._drag_op == "move_v1" and self._drop_slot_idx >= 0:
            target = self._drop_slot_idx
            if target > self._drag_idx:
                target -= 1
            if 0 <= target < len(self.clips) and target != self._drag_idx:
                self.clip_reordered.emit(self._drag_idx, target)
        if self._drag_op and self._drag_op != "scrub":
            self.drag_finished.emit()
        self._drag_op = None
        self._drag_idx = -1
        self._drop_slot_idx = -1
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _draw_waveform(self, p: QPainter, rect: QRectF, peaks: Optional[np.ndarray], color: QColor, loop_dur: Optional[float] = None):
        if peaks is None or len(peaks) == 0:
            return
        p.save()
        p.setClipRect(rect)
        p.setPen(QPen(color, 1.2))
        mid_y = rect.center().y()
        half_h = rect.height() * 0.38
        n = len(peaks)
        step_px = 3.0
        x = rect.left() + 2
        while x < rect.right() - 2:
            rel = (x - rect.left()) / max(1.0, rect.width())
            if loop_dur and loop_dur > 0:
                sec_in = (rel * rect.width()) / max(1.0, self.px_per_sec)
                rel = (sec_in % loop_dur) / loop_dur
            amp = float(peaks[min(n - 1, max(0, int(rel * n)))]) * half_h
            p.drawLine(QPointF(x, mid_y - amp), QPointF(x, mid_y + amp))
            x += step_px
        p.restore()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        pal = get_theme_palette(self._theme)

        p.fillRect(0, 0, w, h, QColor(pal["tl_bg"]))
        p.fillRect(0, 0, w, self.RULER_H, QColor(pal["tl_ruler"]))
        p.setPen(QPen(QColor(pal["border"]), 1))
        p.drawLine(0, self.RULER_H, w, self.RULER_H)

        # Thước thời gian
        total_sec = max(1.0, self.total_frames / self.fps)
        step_sec = 1.0 if self.px_per_sec >= 40 else (2.0 if self.px_per_sec >= 24 else 5.0)
        p.setFont(QFont("Consolas", 8))
        t = 0.0
        while t <= total_sec + 5.0:
            tx = self._sec_to_x(t)
            if tx >= self.HEADER_W:
                p.setPen(QPen(QColor(pal["tl_tick"]), 1))
                p.drawLine(QPointF(tx, 14), QPointF(tx, self.RULER_H))
                p.setPen(QColor(pal["secondary"]))
                p.drawText(QRectF(tx - 16, 1, 36, 13), Qt.AlignmentFlag.AlignCenter, f"{int(t // 60):02d}:{int(t % 60):02d}")
            t += step_sec

        # Tiêu đề 5 track bên trái & nền track
        labels = [tr("track_v1"), tr("track_v2"), tr("track_v3"), tr("track_a1"), tr("track_a2")]
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        for i, lbl in enumerate(labels):
            ty = self._track_y(i)
            bg_c = pal["tl_track"] if i % 2 == 0 else pal["tl_track_alt"]
            p.fillRect(self.HEADER_W, ty, w - self.HEADER_W, self.TRACK_H, QColor(bg_c))
            p.fillRect(0, ty, self.HEADER_W - 1, self.TRACK_H, QColor(pal["sidebar"]))
            p.setPen(QColor(pal["secondary"]))
            p.drawText(QRectF(8, ty, self.HEADER_W - 12, self.TRACK_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, lbl)

        p.setPen(QPen(QColor(pal["border"]), 1))
        p.drawLine(self.HEADER_W - 1, 0, self.HEADER_W - 1, h)

        # Clip vùng vẽ track để không tràn vào Header
        p.save()
        p.setClipRect(self.HEADER_W, 0, w - self.HEADER_W, h)

        # Vạch cảnh
        p.setPen(QPen(QColor("#38BDF8"), 1.0, Qt.PenStyle.DashLine))
        for s in self.scenes:
            sx = self._sec_to_x(s / self.fps)
            p.drawLine(QPointF(sx, self.RULER_H), QPointF(sx, h))

        # V1: Media clips
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        for i, _, _, r in self._clip_rects_v1():
            c = QColor("#3B82F6")
            c.setAlpha(210 if i == self.selected_clip_idx else 155)
            p.setBrush(c)
            p.setPen(QPen(QColor("#FFFFFF"), 1.5) if i == self.selected_clip_idx else QPen(QColor("#60A5FA"), 1.0))
            p.drawRoundedRect(r, 5, 5)
            name = self.clips[i][0] if i < len(self.clips) else "Video"
            if r.width() > 30:
                p.setPen(QColor("#FFFFFF"))
                p.drawText(r.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, name)

        # Vạch thả khi kéo đổi thứ tự V1
        if self._drag_op == "move_v1" and self._drop_slot_idx >= 0:
            rects = self._clip_rects_v1()
            if self._drop_slot_idx < len(rects):
                gx = rects[self._drop_slot_idx][3].left()
            elif rects:
                gx = rects[-1][3].right()
            else:
                gx = self.HEADER_W + 8
            p.setPen(QPen(QColor("#34D399"), 2.5))
            p.drawLine(QPointF(gx, self._track_y(0)), QPointF(gx, self._track_y(0) + self.TRACK_H))

        # V2: Draw Keyframes
        for i, _, _, r in self._kf_rects_v2():
            kf = self.keyframes[i]
            m_id = normalize_mode(kf.mode)
            base_col = self.MODE_COLORS.get(m_id, QColor("#F59E0B"))
            fill = QColor(base_col)
            fill.setAlpha(215 if i == self.selected_kf_idx else 155)
            p.setBrush(fill)
            p.setPen(QPen(QColor("#FFFFFF"), 1.6) if i == self.selected_kf_idx else QPen(base_col.lighter(120), 1.0))
            p.drawRoundedRect(r, 5, 5)
            if r.width() > 28:
                p.setPen(QColor("#0B0D12") if m_id != MODE_SKETCH else QColor("#FFFFFF"))
                p.drawText(r.adjusted(5, 0, -5, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"Draw #{i + 1}")

        # V3: Text layers
        for i, _, _, r in self._txt_rects_v3():
            col = QColor("#8B5CF6")
            col.setAlpha(215 if i == self.selected_text_idx else 155)
            p.setBrush(col)
            p.setPen(QPen(QColor("#FFFFFF"), 1.5) if i == self.selected_text_idx else QPen(QColor("#A78BFA"), 1.0))
            p.drawRoundedRect(r, 5, 5)
            if r.width() > 30:
                p.setPen(QColor("#FFFFFF"))
                p.drawText(r.adjusted(5, 0, -5, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"T{i + 1}: {self.texts[i].text}")

        # A1: Voiceover + Waveform
        vr = self._voice_rect_a1()
        if vr:
            p.setBrush(QColor(20, 184, 166, 95))
            p.setPen(QPen(QColor("#14B8A6"), 1.0))
            p.drawRoundedRect(vr, 5, 5)
            self._draw_waveform(p, vr, self.voice_peaks, QColor("#5EEAD4"))
            if vr.width() > 40:
                p.setPen(QColor("#F0FDFA"))
                p.drawText(vr.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, os.path.basename(self.audio.voice_path))

        # A2: Music + Waveform
        if self.audio.has_music():
            ty = self._track_y(4) + 2
            th = self.TRACK_H - 4
            mr = QRectF(self._sec_to_x(0.0), ty, max(20.0, self._sec_to_x(total_sec) - self._sec_to_x(0.0)), th)
            p.setBrush(QColor(14, 165, 233, 85))
            p.setPen(QPen(QColor("#0EA5E9"), 1.0))
            p.drawRoundedRect(mr, 5, 5)
            self._draw_waveform(p, mr, self.music_peaks, QColor("#7DD3FC"), loop_dur=self.music_dur if self.audio.music_loop else None)
            if mr.width() > 40:
                p.setPen(QColor("#F0F9FF"))
                p.drawText(mr.adjusted(6, 0, -6, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, os.path.basename(self.audio.music_path))

        # Playhead
        px = self._sec_to_x(self.current_frame / self.fps)
        p.setPen(QPen(QColor("#F43F5E"), 2.0))
        p.drawLine(QPointF(px, 10), QPointF(px, h))
        head = QPolygonF([QPointF(px - 6, 10), QPointF(px + 6, 10), QPointF(px + 6, 18), QPointF(px, 23), QPointF(px - 6, 18)])
        p.setBrush(QColor("#F43F5E"))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(head)
        p.restore()


class HandCardWidget(QFrame):
    clicked = pyqtSignal(str)

    def __init__(self, preset: HandPreset, bgra: np.ndarray):
        super().__init__()
        self.preset_id = preset.id
        self.setObjectName("HandCard")
        self.setProperty("selected", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(preset.description or preset.name)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        lbl_img = QLabel()
        lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_img.setFixedHeight(80)
        lbl_img.setPixmap(composite_on_checker(bgra, (132, 76)))
        lbl_img.setStyleSheet("border-radius: 5px; background: transparent;")

        lbl_name = QLabel(preset.name)
        lbl_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_name.setStyleSheet("font-size: 11px; font-weight: 600; background: transparent;")

        lbl_cat = QLabel(preset.category)
        lbl_cat.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_cat.setObjectName("MutedLabel")
        lbl_cat.setStyleSheet("font-size: 10px; background: transparent;")

        lay.addWidget(lbl_img)
        lay.addWidget(lbl_name)
        lay.addWidget(lbl_cat)

    def set_selected(self, selected: bool):
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.preset_id)


class HandGalleryWidget(QWidget):
    preset_selected = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        self.cards: Dict[str, HandCardWidget] = {}

    def set_presets(self, presets: List[HandPreset], hand_map: Dict[str, np.ndarray], selected_id: str):
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.cards.clear()

        for i, p in enumerate(presets):
            bgra = hand_map.get(p.id)
            if bgra is None:
                continue
            card = HandCardWidget(p, bgra)
            card.set_selected(p.id == selected_id)
            card.clicked.connect(self._on_card_clicked)
            self.cards[p.id] = card
            self.grid.addWidget(card, i // 2, i % 2)

    def _on_card_clicked(self, preset_id: str):
        self.set_selected_id(preset_id)
        self.preset_selected.emit(preset_id)

    def set_selected_id(self, preset_id: str):
        for pid, card in self.cards.items():
            card.set_selected(pid == preset_id)


class HandTipPickerWidget(QLabel):
    tip_changed = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setFixedSize(296, 165)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setStyleSheet("border: 1px solid #30333D; border-radius: 7px;")
        self.setToolTip(tr("hint_tip_picker"))

        self._bgra: Optional[np.ndarray] = None
        self._tip_x = 20
        self._tip_y = 20
        self._scale = 1.0
        self._ox = 0
        self._oy = 0
        self._dragging = False

    def set_hand(self, bgra: Optional[np.ndarray], tip_x: int, tip_y: int):
        self._bgra = bgra
        self._tip_x = tip_x
        self._tip_y = tip_y
        self._redraw()

    def set_tip(self, tip_x: int, tip_y: int):
        self._tip_x = tip_x
        self._tip_y = tip_y
        self._redraw()

    def _redraw(self):
        w, h = self.width(), self.height()
        chk = build_checkerboard(w, h, cell=10)
        if self._bgra is not None:
            ih, iw = self._bgra.shape[:2]
            self._scale = min((w - 16) / max(1, iw), (h - 16) / max(1, ih))
            nw, nh = max(8, int(round(iw * self._scale))), max(8, int(round(ih * self._scale)))
            rs = cv2.resize(self._bgra, (nw, nh), interpolation=cv2.INTER_AREA)
            self._ox = (w - nw) // 2
            self._oy = (h - nh) // 2
            a = rs[:, :, 3:4].astype(np.float32) / 255.0
            chk[self._oy:self._oy + nh, self._ox:self._ox + nw] = np.clip(
                rs[:, :, :3].astype(np.float32) * a
                + chk[self._oy:self._oy + nh, self._ox:self._ox + nw].astype(np.float32) * (1.0 - a),
                0, 255
            ).astype(np.uint8)

            cx = int(round(self._ox + self._tip_x * self._scale))
            cy = int(round(self._oy + self._tip_y * self._scale))
            cv2.circle(chk, (cx, cy), 10, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.drawMarker(chk, (cx, cy), (60, 76, 255), cv2.MARKER_CROSS, 18, 2)

        self.setPixmap(np_bgr_to_pixmap(chk))

    def _pick_at(self, px: float, py: float):
        if self._bgra is None or self._scale <= 0:
            return
        ih, iw = self._bgra.shape[:2]
        tx = int(np.clip(round((px - self._ox) / self._scale), 0, iw - 1))
        ty = int(np.clip(round((py - self._oy) / self._scale), 0, ih - 1))
        self._tip_x, self._tip_y = tx, ty
        self._redraw()
        self.tip_changed.emit(tx, ty)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._pick_at(e.position().x(), e.position().y())

    def mouseMoveEvent(self, e):
        if self._dragging:
            self._pick_at(e.position().x(), e.position().y())

    def mouseReleaseEvent(self, e):
        self._dragging = False
