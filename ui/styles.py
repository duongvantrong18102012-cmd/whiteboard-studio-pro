"""Hệ thống giao diện Thương Mại (Dark Mode & Light Mode) theo chuẩn Creative Studio."""
from typing import Dict

THEME_PALETTES: Dict[str, Dict[str, str]] = {
    "dark": {
        "bg": "#101114",
        "sidebar": "#181A20",
        "surface": "#20232B",
        "surface_alt": "#14161C",
        "hover": "#2A2E39",
        "border": "#30333D",
        "primary": "#6366F1",
        "primary_hover": "#818CF8",
        "success": "#10B981",
        "success_hover": "#34D399",
        "danger": "#EF4444",
        "danger_bg": "#3B181C",
        "text": "#F5F5F7",
        "secondary": "#9295A1",
        "canvas_bg": "#0B0C0F",
        "tl_bg": "#14161B",
        "tl_ruler": "#1A1D24",
        "tl_track": "#1C1F27",
        "tl_track_alt": "#171920",
        "tl_tick": "#353947",
        "chk_a": "#2E3340",
        "chk_b": "#222630",
    },
    "light": {
        "bg": "#F1F3F7",
        "sidebar": "#FFFFFF",
        "surface": "#F6F7FA",
        "surface_alt": "#EBEEF5",
        "hover": "#E4E7F0",
        "border": "#D6DAE6",
        "primary": "#4F46E5",
        "primary_hover": "#6366F1",
        "success": "#059669",
        "success_hover": "#10B981",
        "danger": "#DC2626",
        "danger_bg": "#FEE2E2",
        "text": "#111827",
        "secondary": "#6B7280",
        "canvas_bg": "#E5E8F0",
        "tl_bg": "#F7F8FC",
        "tl_ruler": "#ECEEF5",
        "tl_track": "#E9ECF4",
        "tl_track_alt": "#F1F3F9",
        "tl_tick": "#C4CAD8",
        "chk_a": "#E5E7EB",
        "chk_b": "#D1D5DB",
    },
}


def get_theme_palette(theme: str) -> Dict[str, str]:
    return THEME_PALETTES.get(theme, THEME_PALETTES["dark"])


def get_qss(theme: str = "dark") -> str:
    p = get_theme_palette(theme)
    return f"""
QMainWindow, QWidget, QDialog {{
    background-color: {p['bg']};
    color: {p['text']};
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 13px;
}}

QFrame#TopBar {{
    background-color: {p['sidebar']};
    border-bottom: 1px solid {p['border']};
}}

QFrame#GroupPill {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 9px;
}}

QLabel#AppBrand {{
    font-size: 14px;
    font-weight: 700;
    color: {p['text']};
}}

QLabel#ProBadge {{
    background-color: {p['primary']};
    color: #FFFFFF;
    border-radius: 5px;
    padding: 1px 6px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.6px;
}}

QLabel#StatusPill {{
    background-color: {p['surface']};
    color: {p['secondary']};
    border: 1px solid {p['border']};
    border-radius: 11px;
    padding: 4px 11px;
    font-size: 12px;
}}

QFrame#StageBox {{
    background-color: {p['canvas_bg']};
    border: 1px solid {p['border']};
    border-radius: 10px;
}}

QFrame#CanvasToolBar, QFrame#TransportBar, QFrame#TimelineToolbar {{
    background-color: {p['sidebar']};
    border: 1px solid {p['border']};
    border-radius: 8px;
}}

QFrame#InspectorPanel {{
    background-color: {p['sidebar']};
    border-left: 1px solid {p['border']};
}}

QTabWidget::pane {{
    border: none;
    background-color: {p['sidebar']};
}}

QTabBar::tab {{
    background-color: {p['surface']};
    color: {p['secondary']};
    border: 1px solid {p['border']};
    border-radius: 7px;
    padding: 6px 10px;
    margin: 4px 2px;
    font-weight: 600;
    font-size: 12px;
}}

QTabBar::tab:selected {{
    background-color: {p['primary']};
    color: #FFFFFF;
    border-color: {p['primary']};
}}

QTabBar::tab:hover:!selected {{
    background-color: {p['hover']};
    color: {p['text']};
}}

QScrollArea {{
    border: none;
    background-color: transparent;
}}

QFrame#Card {{
    background-color: {p['surface']};
    border: 1px solid {p['border']};
    border-radius: 10px;
}}

QLabel#SectionTitle {{
    color: {p['secondary']};
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}}

QLabel#MutedLabel {{
    color: {p['secondary']};
    font-size: 12px;
}}

QLabel#ValueBadge {{
    background-color: {p['surface_alt']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 5px;
    padding: 2px 7px;
    font-family: 'Consolas', monospace;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton {{
    background-color: {p['surface']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 7px;
    padding: 5px 11px;
    font-weight: 600;
    min-height: 22px;
}}
QPushButton:hover {{
    background-color: {p['hover']};
    border-color: {p['primary']};
}}
QPushButton:disabled {{
    background-color: {p['surface_alt']};
    color: {p['secondary']};
    border-color: {p['border']};
}}

QPushButton#primary {{
    background-color: {p['primary']};
    border-color: {p['primary']};
    color: #FFFFFF;
}}
QPushButton#primary:hover {{
    background-color: {p['primary_hover']};
    border-color: {p['primary_hover']};
}}

QPushButton#success {{
    background-color: {p['success']};
    border-color: {p['success']};
    color: #FFFFFF;
    padding: 6px 14px;
}}
QPushButton#success:hover {{
    background-color: {p['success_hover']};
    border-color: {p['success_hover']};
}}

QPushButton#danger {{
    background-color: {p['danger_bg']};
    border-color: {p['danger']};
    color: {p['danger']};
}}
QPushButton#danger:hover {{
    background-color: {p['danger']};
    color: #FFFFFF;
}}

QPushButton#ghostBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    color: {p['text']};
    padding: 4px 8px;
    border-radius: 6px;
}}
QPushButton#ghostBtn:hover {{
    background-color: {p['hover']};
    border-color: {p['border']};
}}
QPushButton#ghostBtn:checked {{
    background-color: {p['primary']};
    color: #FFFFFF;
}}

QPushButton#modeBtn {{
    text-align: left;
    padding: 7px 10px;
    background-color: {p['surface_alt']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    font-weight: 600;
    color: {p['text']};
}}
QPushButton#modeBtn:checked {{
    background-color: {p['primary']};
    border-color: {p['primary']};
    color: #FFFFFF;
}}

QFrame#HandCard {{
    background-color: {p['surface_alt']};
    border: 2px solid {p['border']};
    border-radius: 9px;
}}
QFrame#HandCard:hover {{
    border-color: {p['secondary']};
}}
QFrame#HandCard[selected="true"] {{
    background-color: {p['hover']};
    border: 2px solid {p['primary']};
}}

QListWidget {{
    background-color: {p['surface_alt']};
    border: 1px solid {p['border']};
    border-radius: 8px;
    padding: 3px;
    outline: none;
    color: {p['text']};
}}
QListWidget::item {{
    padding: 6px 8px;
    border-radius: 6px;
    margin-bottom: 2px;
}}
QListWidget::item:selected {{
    background-color: {p['primary']};
    color: #FFFFFF;
}}
QListWidget::item:hover:!selected {{
    background-color: {p['hover']};
}}

QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {{
    background-color: {p['surface_alt']};
    border: 1px solid {p['border']};
    border-radius: 7px;
    padding: 4px 8px;
    color: {p['text']};
    min-height: 24px;
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QTextEdit:hover {{
    border-color: {p['primary']};
}}
QComboBox QAbstractItemView {{
    background-color: {p['surface']};
    color: {p['text']};
    selection-background-color: {p['primary']};
    selection-color: #FFFFFF;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {p['border']};
    border-radius: 3px;
}}
QSlider::sub-page:horizontal {{
    background: {p['primary']};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: #FFFFFF;
    border: 2px solid {p['primary']};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 8px;
}}

QCheckBox {{
    spacing: 8px;
    color: {p['text']};
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid {p['border']};
    background: {p['surface_alt']};
}}
QCheckBox::indicator:checked {{
    background: {p['primary']};
    border-color: {p['primary']};
}}

QProgressBar {{
    border: 1px solid {p['border']};
    border-radius: 7px;
    background-color: {p['surface_alt']};
    text-align: center;
    color: {p['text']};
    font-weight: 600;
    min-height: 18px;
}}
QProgressBar::chunk {{
    background-color: {p['success']};
    border-radius: 6px;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 7px;
}}
QScrollBar::handle:vertical {{
    background: {p['border']};
    border-radius: 3px;
    min-height: 24px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
"""
