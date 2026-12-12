"""Đường dẫn tài nguyên hoạt động cả khi chạy mã nguồn lẫn khi đóng gói .exe (PyInstaller)."""
import os
import shutil
import subprocess
import sys
from typing import List, Optional


def app_base_dir() -> str:
    """Thư mục chứa tài nguyên đi kèm (assets). Với PyInstaller là sys._MEIPASS."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def assets_dir() -> str:
    return os.path.join(app_base_dir(), "assets")


def user_data_dir() -> str:
    """Thư mục ghi được của người dùng (lưu mẫu tay tự tải lên...)."""
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    path = os.path.join(base, "WhiteboardStudioPro")
    os.makedirs(path, exist_ok=True)
    return path


_FFMPEG_CACHE: Optional[str] = None


def get_ffmpeg_exe() -> Optional[str]:
    """Tìm FFmpeg: ưu tiên bản đi kèm (imageio-ffmpeg), sau đó tới PATH hệ thống."""
    global _FFMPEG_CACHE
    if _FFMPEG_CACHE and os.path.exists(_FFMPEG_CACHE):
        return _FFMPEG_CACHE
    exe = None
    try:
        import imageio_ffmpeg  # type: ignore
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = None
    if not exe or not os.path.exists(exe):
        exe = shutil.which("ffmpeg")
    _FFMPEG_CACHE = exe
    return exe


def run_hidden(cmd: List[str], timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """Chạy tiến trình con không hiện cửa sổ console (quan trọng với bản .exe trên Windows)."""
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    return subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout, check=False, **kwargs
    )


def find_font_file(font_key: str) -> Optional[str]:
    """Trả về đường dẫn file font theo khóa (font đi kèm hoặc font Windows)."""
    bundled = {
        "patrick_hand": "PatrickHand-Regular.ttf",
        "pangolin": "Pangolin-Regular.ttf",
    }
    windows = {
        "segoe_print": ["segoepr.ttf"],
        "comic": ["comic.ttf"],
        "arial": ["arial.ttf"],
        "arial_bold": ["arialbd.ttf"],
        "segoe_ui": ["segoeui.ttf"],
        "times": ["times.ttf"],
    }
    if font_key in bundled:
        p = os.path.join(assets_dir(), "fonts", bundled[font_key])
        if os.path.exists(p):
            return p
    win_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for name in windows.get(font_key, []):
        p = os.path.join(win_dir, name)
        if os.path.exists(p):
            return p
    # Dự phòng: font bất kỳ có hỗ trợ tiếng Việt
    for name in ("arial.ttf", "segoeui.ttf", "tahoma.ttf"):
        p = os.path.join(win_dir, name)
        if os.path.exists(p):
            return p
    for fname in bundled.values():
        p = os.path.join(assets_dir(), "fonts", fname)
        if os.path.exists(p):
            return p
    return None
