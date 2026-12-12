"""Nhạc nền & giọng đọc: cấu hình và trộn âm thanh vào video bằng FFmpeg."""
import os
import re
from dataclasses import dataclass
from typing import List, Optional

from core.paths import get_ffmpeg_exe, run_hidden


@dataclass
class AudioSettings:
    music_path: str = ""
    music_volume: int = 60        # %
    music_loop: bool = True
    music_fade_out: bool = True
    voice_path: str = ""
    voice_volume: int = 100       # %
    voice_start_sec: float = 0.0
    duck_music: bool = True       # Tự giảm nhạc khi có giọng đọc
    keep_original: bool = True    # Giữ âm thanh gốc của video đầu vào
    original_volume: int = 100    # %

    def has_music(self) -> bool:
        return bool(self.music_path) and os.path.exists(self.music_path)

    def has_voice(self) -> bool:
        return bool(self.voice_path) and os.path.exists(self.voice_path)


_DUR_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def probe_duration(path: str) -> Optional[float]:
    """Đọc độ dài (giây) của file âm thanh/video bằng FFmpeg."""
    exe = get_ffmpeg_exe()
    if not exe or not path or not os.path.exists(path):
        return None
    try:
        res = run_hidden([exe, "-hide_banner", "-i", path], timeout=20)
        m = _DUR_RE.search(res.stderr.decode("utf-8", errors="ignore"))
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    except Exception:
        pass
    return None


def build_mux_command(
    ffmpeg: str,
    video_in: str,
    out_path: str,
    duration: float,
    audio: AudioSettings,
    original_src: Optional[str],
    crf: int,
) -> List[str]:
    """Tạo lệnh FFmpeg: nén H.264 + trộn nhạc nền, giọng đọc và âm thanh gốc."""
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", video_in]
    labels: List[str] = []
    filters: List[str] = []
    idx = 1

    music_label = voice_label = None
    if audio.has_music():
        if audio.music_loop:
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", audio.music_path]
        chain = f"[{idx}:a]aresample=48000,volume={audio.music_volume / 100.0:.3f}"
        if audio.music_fade_out and duration > 3:
            chain += f",afade=t=out:st={max(0.0, duration - 2.0):.2f}:d=2"
        chain += "[mus]"
        filters.append(chain)
        music_label = "mus"
        idx += 1

    if audio.has_voice():
        cmd += ["-i", audio.voice_path]
        delay = int(max(0.0, audio.voice_start_sec) * 1000)
        filters.append(
            f"[{idx}:a]aresample=48000,adelay={delay}:all=1,"
            f"volume={audio.voice_volume / 100.0:.3f}[voc]"
        )
        voice_label = "voc"
        idx += 1

    if music_label and voice_label and audio.duck_music:
        filters.append("[voc]asplit=2[voc][vsc]")
        filters.append("[mus][vsc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=500[mus]")

    if music_label:
        labels.append(music_label)
    if voice_label:
        labels.append(voice_label)

    if original_src and audio.keep_original:
        cmd += ["-i", original_src]
        filters.append(f"[{idx}:a]aresample=48000,volume={audio.original_volume / 100.0:.3f}[org]")
        labels.append("org")
        idx += 1

    cmd += ["-map", "0:v:0"]
    if labels:
        if len(labels) == 1:
            filters.append(f"[{labels[0]}]anull[aout]")
        else:
            ins = "".join(f"[{l}]" for l in labels)
            filters.append(f"{ins}amix=inputs={len(labels)}:duration=longest:normalize=0[aout]")
        cmd += ["-filter_complex", ";".join(filters), "-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]

    cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-t", f"{duration:.3f}", out_path,
    ]
    return cmd


def has_audio_stream(path: str) -> bool:
    exe = get_ffmpeg_exe()
    if not exe or not path or not os.path.exists(path):
        return False
    try:
        res = run_hidden([exe, "-hide_banner", "-i", path], timeout=20)
        return "Audio:" in res.stderr.decode("utf-8", errors="ignore")
    except Exception:
        return False


def extract_waveform_peaks(path: str, num_bins: int = 240):
    """Đọc biên độ sóng âm thanh (0..1) bằng FFmpeg để vẽ waveform trên Timeline."""
    import numpy as np
    exe = get_ffmpeg_exe()
    if not exe or not path or not os.path.exists(path):
        return None
    try:
        res = run_hidden(
            [exe, "-hide_banner", "-loglevel", "error", "-i", path,
             "-vn", "-ac", "1", "-ar", "4000", "-f", "s16le", "pipe:1"],
            timeout=25,
        )
        if res.returncode != 0 or not res.stdout:
            return None
        samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32)
        if samples.size < 16:
            return None
        bins = max(16, min(num_bins, samples.size))
        trimmed = samples[: (samples.size // bins) * bins].reshape(bins, -1)
        peaks = np.max(np.abs(trimmed), axis=1)
        mx = float(peaks.max())
        if mx > 1e-3:
            peaks = peaks / mx
        return np.clip(peaks, 0.04, 1.0)
    except Exception:
        return None
