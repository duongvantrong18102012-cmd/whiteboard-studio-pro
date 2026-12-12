"""Lưu & mở dự án (.wbproj) dạng JSON — gồm nguồn media, hiệu ứng, chữ, âm thanh và bàn tay."""
import base64
import json
import os
from dataclasses import asdict, fields
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.audio import AudioSettings
from core.engine import Keyframe, normalize_easing, normalize_mode
from core.hand_tools import HandPreset
from core.text_writer import TextItem

PROJECT_EXT = ".wbproj"
PROJECT_VERSION = 2


def _rel(path: str, base_dir: str) -> str:
    try:
        return os.path.relpath(path, base_dir)
    except ValueError:  # Khác ổ đĩa trên Windows
        return path


def _resolve(entry: Dict[str, str], base_dir: str) -> Tuple[str, bool]:
    """Tìm lại file: đường dẫn tuyệt đối → tương đối theo file dự án → cùng thư mục dự án."""
    abs_p = entry.get("path", "")
    if abs_p and os.path.exists(abs_p):
        return abs_p, True
    rel_p = entry.get("rel", "")
    if rel_p:
        cand = os.path.normpath(os.path.join(base_dir, rel_p))
        if os.path.exists(cand):
            return cand, True
    if abs_p:
        cand = os.path.join(base_dir, os.path.basename(abs_p))
        if os.path.exists(cand):
            return cand, True
    return abs_p, False


def _file_entry(path: str, base_dir: str) -> Dict[str, str]:
    return {"path": os.path.abspath(path), "rel": _rel(os.path.abspath(path), base_dir)} if path else {}


def _from_dict(cls, data: Dict[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def _encode_png(bgra: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgra)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _decode_png(b64: str) -> Optional[np.ndarray]:
    try:
        data = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


def save_project(path: str, state: Dict[str, Any]) -> None:
    """
    state gồm: source_type, video_path, clips[(path, dur)], paper_style, resolution_key,
    keyframes, texts, audio, hand{id,tip_x,tip_y,scale}, custom_hands[(preset, bgra)], scenes.
    """
    base_dir = os.path.dirname(os.path.abspath(path))
    audio: AudioSettings = state.get("audio") or AudioSettings()
    audio_d = asdict(audio)
    audio_d["music"] = _file_entry(audio.music_path, base_dir)
    audio_d["voice"] = _file_entry(audio.voice_path, base_dir)

    data = {
        "app": "Whiteboard Studio Pro",
        "version": PROJECT_VERSION,
        "source": {
            "type": state.get("source_type", "none"),
            "video": _file_entry(state.get("video_path") or "", base_dir),
            "clips": [dict(_file_entry(p, base_dir), duration=float(d)) for p, d in state.get("clips", [])],
        },
        "paper_style": state.get("paper_style", "white_studio"),
        "resolution_key": state.get("resolution_key", "hd_16_9"),
        "keyframes": [asdict(k) for k in state.get("keyframes", [])],
        "texts": [asdict(t) for t in state.get("texts", [])],
        "audio": audio_d,
        "hand": state.get("hand", {}),
        "custom_hands": [
            {"preset": asdict(p), "png": _encode_png(img)} for p, img in state.get("custom_hands", [])
        ],
        "scenes": list(state.get("scenes", [])),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_project(path: str) -> Tuple[Dict[str, Any], List[str]]:
    """Đọc dự án. Trả về (state, danh_sách_file_bị_thiếu)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "source" not in data:
        raise ValueError("Invalid project file")

    base_dir = os.path.dirname(os.path.abspath(path))
    missing: List[str] = []
    src = data.get("source", {})

    clips: List[Tuple[str, float]] = []
    for c in src.get("clips", []):
        p, ok = _resolve(c, base_dir)
        if ok:
            clips.append((p, float(c.get("duration", 4.5))))
        else:
            missing.append(p)

    video_path = ""
    if src.get("type") == "video":
        video_path, ok = _resolve(src.get("video", {}), base_dir)
        if not ok:
            missing.append(video_path)
            video_path = ""

    keyframes = []
    for k in data.get("keyframes", []):
        kf = _from_dict(Keyframe, k)
        kf.mode = normalize_mode(kf.mode)
        kf.easing = normalize_easing(kf.easing)
        keyframes.append(kf)

    texts = [_from_dict(TextItem, t) for t in data.get("texts", [])]

    a = data.get("audio", {}) or {}
    audio = _from_dict(AudioSettings, a)
    for key, attr in (("music", "music_path"), ("voice", "voice_path")):
        entry = a.get(key) or {}
        if entry:
            p, ok = _resolve(entry, base_dir)
            setattr(audio, attr, p if ok else "")
            if not ok:
                missing.append(p)

    custom_hands = []
    for ch in data.get("custom_hands", []):
        img = _decode_png(ch.get("png", ""))
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            custom_hands.append((_from_dict(HandPreset, ch.get("preset", {})), img))

    state = {
        "source_type": src.get("type", "none") if (clips or video_path) else "none",
        "video_path": video_path,
        "clips": clips,
        "paper_style": data.get("paper_style", "white_studio"),
        "resolution_key": data.get("resolution_key", "hd_16_9"),
        "keyframes": keyframes,
        "texts": texts,
        "audio": audio,
        "hand": data.get("hand", {}),
        "custom_hands": custom_hands,
        "scenes": data.get("scenes", []),
    }
    return state, missing
