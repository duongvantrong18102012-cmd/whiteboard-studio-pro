import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from core.audio import AudioSettings, build_mux_command, has_audio_stream
from core.engine import Keyframe, WhiteboardEngine
from core.i18n import tr
from core.media import MediaProvider
from core.paths import get_ffmpeg_exe, run_hidden
from core.text_writer import TextItem, TextRenderer


class SceneAnalyzerThread(QThread):
    progress = pyqtSignal(int)
    finished_scenes = pyqtSignal(list)

    def __init__(self, media: MediaProvider):
        super().__init__()
        self.media = media
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        if self.media.source_type == "images":
            self.progress.emit(100)
            self.finished_scenes.emit(self.media.get_clip_starts())
            return
        if not self.media.video_path:
            self.finished_scenes.emit([])
            return

        cap = cv2.VideoCapture(self.media.video_path)
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        min_gap = int(fps * 1.8)
        scenes = [0]
        prev_hist = None
        step = max(1, int(round(fps / 6.0)))
        idx = 0
        while idx < total and not self._cancelled:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.40 and (idx - scenes[-1]) >= min_gap:
                    scenes.append(idx)
            prev_hist = hist
            self.progress.emit(min(100, int(idx / total * 100)))
            idx += step
        cap.release()
        self.progress.emit(100)
        if not self._cancelled:
            self.finished_scenes.emit(scenes)


def compose_frame(
    frame: np.ndarray,
    idx: int,
    fps: float,
    keyframes: List[Keyframe],
    plans: Dict[int, dict],
    hand_map: Dict[str, np.ndarray],
    default_hand: Optional[np.ndarray],
    texts: List[TextItem],
    text_renderer: TextRenderer,
    text_hand: Tuple[Optional[np.ndarray], int, int, float],
    session_state: dict,
    plan_getter=None,
) -> np.ndarray:
    """Ghép 1 frame hoàn chỉnh: hiệu ứng vẽ tay của keyframe + chữ viết tay (dùng chung cho xem trước & xuất)."""
    t = idx / max(1.0, fps)
    text_writing = text_renderer.any_writing(texts, t)

    for kf in keyframes:
        dur_f = max(1, int(round(kf.duration_sec * fps)))
        if kf.frame_idx <= idx < kf.frame_idx + dur_f:
            plan = plans.get(kf.frame_idx) if plan_getter is None else plan_getter(kf)
            if plan is not None:
                prog = (idx - kf.frame_idx) / max(1, dur_f - 1)
                hand = None if text_writing else hand_map.get(kf.hand_id, default_hand)
                frame = WhiteboardEngine.render_frame(plan, prog, hand, kf, session_state=session_state)
            break

    if texts:
        hand_bgra, tip_x, tip_y, scale = text_hand
        frame = text_renderer.apply(frame, texts, t, hand_bgra, (tip_x, tip_y), scale)
    return frame


class ExportThread(QThread):
    progress = pyqtSignal(int)
    status_text = pyqtSignal(str)
    done = pyqtSignal(bool, str)

    def __init__(
        self,
        media: MediaProvider,
        output_path: str,
        keyframes: List[Keyframe],
        hand_map: Dict[str, np.ndarray],
        default_hand_bgra: Optional[np.ndarray],
        keep_audio: bool = True,
        quality_crf: int = 20,
        texts: Optional[List[TextItem]] = None,
        audio: Optional[AudioSettings] = None,
        text_hand: Optional[Tuple[Optional[np.ndarray], int, int, float]] = None,
    ):
        super().__init__()
        self.media = media
        self.output_path = output_path
        self.keyframes = sorted(keyframes, key=lambda k: k.frame_idx)
        self.hand_map = hand_map
        self.default_hand_bgra = default_hand_bgra
        self.quality_crf = quality_crf
        self.texts = list(texts or [])
        self.audio = audio or AudioSettings()
        if not keep_audio:
            self.audio.keep_original = False
        self.text_hand = text_hand or (default_hand_bgra, 20, 20, 0.65)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            self._run()
        except Exception as e:  # Không để luồng chết im lặng
            self.done.emit(False, f"{tr('export_failed')}\n{e}")

    def _run(self):
        fps = self.media.fps
        w, h = self.media.width, self.media.height
        total = max(1, self.media.total_frames)
        temp_out = self.output_path + ".temp_render.avi"

        writer = cv2.VideoWriter(temp_out, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        if not writer.isOpened():
            temp_out = self.output_path + ".temp_render.mp4"
            writer = cv2.VideoWriter(temp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            self.done.emit(False, tr("export_writer_fail"))
            return

        cap_v = cv2.VideoCapture(self.media.video_path) if self.media.source_type == "video" else None
        text_renderer = TextRenderer()
        try:
            self.status_text.emit(tr("export_analyzing"))
            plans: Dict[int, dict] = {}
            for ki, kf in enumerate(self.keyframes):
                if self._cancelled:
                    break
                if cap_v is not None:
                    cap_v.set(cv2.CAP_PROP_POS_FRAMES, kf.frame_idx)
                    ret, f = cap_v.read()
                    f = f if ret else None
                else:
                    f = self.media.read_frame(kf.frame_idx)
                if f is not None:
                    plans[kf.frame_idx] = WhiteboardEngine.prepare_sketch_plan(f, kf.detail, self.media.paper_style)
                self.progress.emit(min(12, int((ki + 1) / max(1, len(self.keyframes)) * 12)))

            if cap_v is not None:
                cap_v.set(cv2.CAP_PROP_POS_FRAMES, 0)

            session_state: dict = {}
            self.status_text.emit(tr("export_rendering"))
            for idx in range(total):
                if self._cancelled:
                    break
                if cap_v is not None:
                    ret, frame = cap_v.read()
                    if not ret or frame is None:
                        break
                else:
                    frame = self.media.read_frame(idx)
                    if frame is None:
                        break
                frame = compose_frame(
                    frame, idx, fps, self.keyframes, plans, self.hand_map,
                    self.default_hand_bgra, self.texts, text_renderer, self.text_hand, session_state,
                )
                writer.write(frame)
                if idx % 4 == 0 or idx == total - 1:
                    self.progress.emit(min(88, 12 + int((idx + 1) / total * 76)))
        finally:
            if cap_v is not None:
                cap_v.release()
            writer.release()

        if self._cancelled:
            if os.path.exists(temp_out):
                os.remove(temp_out)
            self.done.emit(False, tr("export_cancelled"))
            return

        ffmpeg = get_ffmpeg_exe()
        duration = total / max(1.0, fps)
        if ffmpeg:
            self.status_text.emit(tr("export_encoding"))
            original_src = None
            if self.media.source_type == "video" and self.audio.keep_original and has_audio_stream(self.media.video_path or ""):
                original_src = self.media.video_path
            cmd = build_mux_command(ffmpeg, temp_out, self.output_path, duration, self.audio, original_src, self.quality_crf)
            res = run_hidden(cmd)
            if res.returncode == 0 and os.path.exists(self.output_path):
                os.remove(temp_out)
                self.progress.emit(100)
                self.status_text.emit(tr("export_done_short"))
                self.done.emit(True, self.output_path)
                return
            err = res.stderr.decode("utf-8", errors="ignore")[-600:]
            # Thử lại không kèm âm thanh để người dùng vẫn có video
            res2 = run_hidden([ffmpeg, "-y", "-loglevel", "error", "-i", temp_out, "-c:v", "libx264",
                               "-crf", str(self.quality_crf), "-pix_fmt", "yuv420p", self.output_path])
            if res2.returncode == 0:
                os.remove(temp_out)
                self.progress.emit(100)
                self.done.emit(True, self.output_path + "\n\n" + tr("export_audio_failed") + "\n" + err)
                return
        # Không có FFmpeg: chuyển đổi tối thiểu bằng OpenCV
        if temp_out.endswith(".mp4"):
            os.replace(temp_out, self.output_path)
        else:
            cap = cv2.VideoCapture(temp_out)
            wr = cv2.VideoWriter(self.output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            while True:
                ret, f = cap.read()
                if not ret:
                    break
                wr.write(f)
            cap.release()
            wr.release()
            os.remove(temp_out)
        self.progress.emit(100)
        self.done.emit(True, self.output_path)
