"""Chữ viết tay: bàn tay 2D lần theo khung xương từng nét chữ và làm lộ dần chữ sắc nét."""
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.engine import (
    HandCompositor, _build_timeline_events, _chaikin_smooth,
    _ease_in_cubic, _ease_in_out_sine, _ease_out_cubic,
    _resample_arc_length, _trace_skeleton_paths, _zhang_suen_thin,
)
from core.paths import find_font_file

TEXT_FONTS = ["pangolin", "patrick_hand", "segoe_print", "comic", "arial", "arial_bold", "times"]

TEXT_COLORS: Dict[str, Tuple[int, int, int]] = {
    # id: BGR
    "black": (40, 38, 34),
    "blue": (178, 92, 27),
    "red": (52, 52, 214),
    "green": (72, 140, 30),
    "orange": (20, 128, 240),
    "white": (250, 250, 250),
}


@dataclass
class TextItem:
    text: str = "Xin chào!"
    x: float = 0.5           # Tâm chữ theo tỉ lệ chiều rộng khung (0..1)
    y: float = 0.15          # Tâm chữ theo tỉ lệ chiều cao khung (0..1)
    font: str = "pangolin"
    size: int = 64           # Cỡ chữ (px) quy về khung cao 720
    color: str = "black"
    start_sec: float = 0.0
    write_sec: float = 2.5
    end_sec: float = -1.0    # -1 = hiển thị tới hết video
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def is_visible(self, t: float) -> bool:
        if t < self.start_sec:
            return False
        return self.end_sec < 0 or t < self.end_sec

    def is_writing(self, t: float) -> bool:
        return self.start_sec <= t < self.start_sec + self.write_sec

    def cache_key(self, w: int, h: int) -> tuple:
        return (self.text, round(self.x, 4), round(self.y, 4), self.font, self.size, self.color, w, h)


def _load_font(font_key: str, px: int) -> ImageFont.FreeTypeFont:
    path = find_font_file(font_key)
    if path:
        try:
            return ImageFont.truetype(path, px)
        except Exception:
            pass
    return ImageFont.load_default(size=px)


def build_text_plan(item: TextItem, canvas_w: int, canvas_h: int) -> Optional[dict]:
    """Dựng lớp chữ (BGR + alpha) và quỹ đạo bút (khung xương) để viết tay chữ đó."""
    text = (item.text or "").strip("\n")
    if not text.strip():
        return None

    px = max(12, int(round(item.size * canvas_h / 720.0)))
    font = _load_font(item.font, px)
    spacing = int(px * 0.25)

    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    bbox = probe.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align="center")
    pad = max(6, px // 6)
    tw = max(4, int(np.ceil(bbox[2] - bbox[0])) + 2 * pad)
    th = max(4, int(np.ceil(bbox[3] - bbox[1])) + 2 * pad)

    mask_img = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(mask_img).multiline_text(
        (int(round(pad - bbox[0])), int(round(pad - bbox[1]))), text, font=font, fill=255, spacing=spacing, align="center"
    )
    mask = np.array(mask_img, dtype=np.uint8)

    # Vị trí dán (căn tâm theo x, y) — có thể tràn ra ngoài, sẽ được cắt khi ghép
    ox = int(round(item.x * canvas_w - tw / 2.0))
    oy = int(round(item.y * canvas_h - th / 2.0))

    # Khung xương nét chữ → quỹ đạo bút
    bin_mask = (mask > 110).astype(np.uint8) * 255
    skel = _zhang_suen_thin(bin_mask, max_iters=max(6, px // 6))
    raw = _trace_skeleton_paths(skel, min_len=2)

    # Ghép nét theo dòng, rồi trái → phải như người viết thật
    line_h = max(1.0, (th - 2 * pad) / max(1, text.count("\n") + 1))
    strokes: List[np.ndarray] = []
    for s in raw:
        if s[0, 0] > s[-1, 0]:
            s = s[::-1].copy()
        strokes.append(s)
    strokes.sort(key=lambda s: (int((float(s[:, 1].mean()) - pad) // line_h), float(s[:, 0].min())))

    smooth_strokes = []
    for s in strokes:
        sm = _chaikin_smooth(s, iterations=1) if len(s) >= 3 else s
        rs = _resample_arc_length(sm, step_px=max(1.5, px / 28.0))
        smooth_strokes.append(rs + np.array([ox, oy], dtype=np.float32))

    if smooth_strokes:
        pts, draw, _ = _build_timeline_events(smooth_strokes, [1.0] * len(smooth_strokes))
    else:
        pts = np.array([[ox + tw / 2.0, oy + th / 2.0]], dtype=np.float32)
        draw = np.zeros(1, dtype=bool)

    dist = cv2.distanceTransform((mask > 60).astype(np.uint8), cv2.DIST_L2, 3)
    reveal_w = int(np.clip(2.0 * float(dist.max()) + 3, 4, px))

    color = TEXT_COLORS.get(item.color, TEXT_COLORS["black"])
    return {
        "mask": mask,
        "color": np.array(color, dtype=np.float32),
        "ox": ox, "oy": oy, "tw": tw, "th": th,
        "pts": pts, "draw": draw,
        "reveal_w": reveal_w,
        "key": item.cache_key(canvas_w, canvas_h),
    }


def _composite_text(frame: np.ndarray, plan: dict, alpha_mask: np.ndarray) -> None:
    """Dán chữ màu lên frame theo mặt nạ alpha (0..255), có cắt biên an toàn."""
    h, w = frame.shape[:2]
    ox, oy, tw, th = plan["ox"], plan["oy"], plan["tw"], plan["th"]
    x1, y1 = max(0, ox), max(0, oy)
    x2, y2 = min(w, ox + tw), min(h, oy + th)
    if x2 <= x1 or y2 <= y1:
        return
    a = alpha_mask[y1 - oy:y2 - oy, x1 - ox:x2 - ox].astype(np.float32) * (1.0 / 255.0)
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    col = plan["color"][None, None, :]
    frame[y1:y2, x1:x2] = np.clip(roi * (1.0 - a[:, :, None]) + col * a[:, :, None], 0, 255).astype(np.uint8)


def render_text(
    frame: np.ndarray,
    item: TextItem,
    plan: dict,
    t_sec: float,
    hand_bgra: Optional[np.ndarray],
    hand_tip: Tuple[int, int],
    hand_scale: float,
    state: Optional[dict] = None,
    enable_shadow: bool = True,
) -> np.ndarray:
    """Vẽ chữ tại thời điểm t_sec. Trả về frame (có bàn tay nếu đang viết)."""
    if plan is None or not item.is_visible(t_sec):
        return frame

    out = frame.copy()
    write_p = (t_sec - item.start_sec) / max(1e-3, item.write_sec)

    if write_p >= 1.0:
        _composite_text(out, plan, plan["mask"])
        return out

    # Mặt nạ lộ chữ được vẽ tăng dần theo quỹ đạo bút
    if state is None:
        state = {}
    pts, draw = plan["pts"], plan["draw"]
    n = len(pts)
    draw_p = min(1.0, max(0.0, (write_p - 0.06) / 0.86))
    target = int(round((n - 1) * _ease_in_out_sine(draw_p)))

    sk = ("text", plan["key"])
    if state.get("key") != sk or target < state.get("cur", 0):
        state["key"] = sk
        state["reveal"] = np.zeros((plan["th"], plan["tw"]), dtype=np.uint8)
        state["cur"] = 0
    reveal = state["reveal"]
    ox, oy = plan["ox"], plan["oy"]
    for i in range(max(1, state["cur"] + 1), target + 1):
        if draw[i]:
            p0 = (int(round(pts[i - 1, 0] - ox)), int(round(pts[i - 1, 1] - oy)))
            p1 = (int(round(pts[i, 0] - ox)), int(round(pts[i, 1] - oy)))
            cv2.line(reveal, p0, p1, 255, plan["reveal_w"], cv2.LINE_AA)
    state["cur"] = max(state["cur"], target)

    alpha = cv2.min(plan["mask"], reveal)
    # Hoàn thiện mượt những chấm/dấu nhỏ còn sót ở cuối đoạn viết
    if write_p > 0.88:
        f = _ease_in_out_sine((write_p - 0.88) / 0.12)
        alpha = cv2.addWeighted(alpha, 1.0 - f, plan["mask"], f, 0)
    _composite_text(out, plan, alpha)

    if hand_bgra is None:
        return out

    h, w = out.shape[:2]
    tip = pts[min(n - 1, target)].copy()
    lift = 0.0 if draw[min(n - 1, target)] else 0.5
    enter, leave = 0.06, 0.92
    if write_p < enter:
        k = _ease_out_cubic(write_p / enter)
        start = np.array([w * 0.9, h * 1.1], dtype=np.float32)
        tip = start * (1.0 - k) + pts[0] * k
        lift = 1.0 - k
    elif write_p > leave:
        k = _ease_in_cubic((write_p - leave) / (1.0 - leave))
        end = np.array([w * 0.92, h * 1.14], dtype=np.float32)
        tip = tip * (1.0 - k) + end * k
        lift = k

    prev = pts[max(0, min(n - 1, target) - 3)]
    tilt = float(np.clip(-(tip[0] - prev[0]) * 0.12, -4.0, 4.0))
    return HandCompositor.composite(
        out, hand_bgra, float(tip[0]), float(tip[1]),
        hand_tip[0], hand_tip[1], hand_scale,
        tilt_deg=tilt, lift_amount=lift, enable_shadow=enable_shadow,
    )


class TextRenderer:
    """Quản lý cache plan & trạng thái tăng dần cho nhiều đối tượng chữ."""

    def __init__(self):
        self._plans: Dict[str, Tuple[tuple, Optional[dict]]] = {}
        self._states: Dict[str, dict] = {}

    def clear(self):
        self._plans.clear()
        self._states.clear()

    def plan_for(self, item: TextItem, w: int, h: int) -> Optional[dict]:
        key = item.cache_key(w, h)
        cached = self._plans.get(item.id)
        if cached is None or cached[0] != key:
            self._plans[item.id] = (key, build_text_plan(item, w, h))
            self._states.pop(item.id, None)
        return self._plans[item.id][1]

    def any_writing(self, items: List[TextItem], t: float) -> bool:
        return any(it.is_writing(t) and (it.text or "").strip() for it in items)

    def apply(
        self,
        frame: np.ndarray,
        items: List[TextItem],
        t: float,
        hand_bgra: Optional[np.ndarray],
        hand_tip: Tuple[int, int],
        hand_scale: float,
        enable_shadow: bool = True,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        visible = [it for it in items if it.is_visible(t)]
        if not visible:
            return frame
        # Chỉ bàn tay của chữ đang viết sớm nhất được hiển thị
        writer = None
        for it in sorted(visible, key=lambda i: i.start_sec):
            if it.is_writing(t):
                writer = it
                break
        out = frame
        for it in sorted(visible, key=lambda i: i.start_sec):
            plan = self.plan_for(it, w, h)
            st = self._states.setdefault(it.id, {})
            out = render_text(
                out, it, plan, t,
                hand_bgra if it is writer else None,
                hand_tip, hand_scale, st, enable_shadow,
            )
        return out
