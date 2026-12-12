import copy
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QIcon, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QSlider, QTabWidget, QTextEdit, QVBoxLayout, QWidget
)

from core.audio import AudioSettings, extract_waveform_peaks, probe_duration
from core.engine import (
    DRAW_MODES, Keyframe, MODE_LINE_COLOR, WhiteboardEngine,
    normalize_easing, normalize_mode
)
from core.hand_tools import (
    HandPreset, detect_pen_tip, imread_unicode,
    load_hand_presets, remove_solid_background, trim_and_pad_hand
)
from core.history import CommandHistory
from core.i18n import get_lang, set_lang, tr
from core.media import CANVAS_RESOLUTIONS, PAPER_STYLES, MediaProvider
from core.project import PROJECT_EXT, load_project, save_project
from core.text_writer import TEXT_COLORS, TEXT_FONTS, TextItem, TextRenderer
from core.workers import ExportThread, SceneAnalyzerThread, compose_frame
from ui.export_dialog import ExportDialog
from ui.styles import get_qss
from ui.widgets import (
    HandGalleryWidget, HandTipPickerWidget, IMAGE_EXTS,
    MultiTrackTimelineWidget, PROJECT_EXTS, PreviewStageWidget, VIDEO_EXTS
)


class WhiteboardStudioWindow(QMainWindow):
    def __init__(self, assets_dir: str):
        super().__init__()
        self.assets_dir = assets_dir
        self.hands_dir = os.path.join(assets_dir, "hands")
        self.theme = "dark"

        self.resize(1420, 880)
        self.setMinimumSize(1140, 720)

        icon_p = os.path.join(assets_dir, "brand", "app_icon.png")
        if os.path.exists(icon_p):
            self.setWindowIcon(QIcon(icon_p))

        self.media = MediaProvider()
        self.current_frame_idx = 0
        self.is_playing = False
        self.scenes: List[int] = []
        self.keyframes: List[Keyframe] = []
        self.texts: List[TextItem] = []
        self.audio = AudioSettings()
        self.project_path: Optional[str] = None
        self.is_dirty: bool = False
        self.history = CommandHistory(max_steps=40)

        self.plan_cache: OrderedDict[Tuple[int, int, str], dict] = OrderedDict()
        self._preview_session: dict = {}
        self._text_renderer = TextRenderer()
        self._is_fullscreen_preview = False

        self.presets: List[HandPreset] = []
        self.custom_hands: List[Tuple[HandPreset, np.ndarray]] = []
        self.hand_map: Dict[str, np.ndarray] = {}
        self.active_hand_id: str = "marker_vector"
        self.active_tip_x: int = 20
        self.active_tip_y: int = 69
        self.active_hand_scale: float = 0.65

        self.analyzer: Optional[SceneAnalyzerThread] = None
        self.exporter: Optional[ExportThread] = None
        self._export_dlg: Optional[ExportDialog] = None

        self._load_preset_hands()
        self._init_timers()
        self._build_ui()
        self._bind_shortcuts()
        self._apply_theme("dark")
        self._retranslate_ui()
        self._sync_hand_inspector()
        self._update_project_badge()

    def _load_preset_hands(self):
        self.presets = load_hand_presets(self.hands_dir)
        for p in self.presets:
            path = os.path.join(self.hands_dir, p.filename)
            img = imread_unicode(path, cv2.IMREAD_UNCHANGED)
            if img is not None and len(img.shape) == 3 and img.shape[2] == 4:
                self.hand_map[p.id] = img

        if self.presets:
            first = self.presets[0]
            self.active_hand_id = first.id
            self.active_tip_x = first.tip_x
            self.active_tip_y = first.tip_y
            self.active_hand_scale = first.default_scale

    def _init_timers(self):
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        self._detail_debounce = QTimer(self)
        self._detail_debounce.setSingleShot(True)
        self._detail_debounce.timeout.connect(self.refresh_frame)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence(Qt.Key.Key_K), self, activated=self.add_keyframe_at_current)
        QShortcut(QKeySequence(Qt.Key.Key_S), self, activated=self.split_at_playhead)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected_kf)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_frame(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_frame(1))
        QShortcut(QKeySequence("Shift+Left"), self, activated=lambda: self._step_frame(-10))
        QShortcut(QKeySequence("Shift+Right"), self, activated=lambda: self._step_frame(10))
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, activated=self.redo)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_project_dialog)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_project_dialog)
        QShortcut(QKeySequence(Qt.Key.Key_F11), self, activated=self._toggle_fullscreen_preview)

    # ==========================================================
    # UNDO / REDO SNAPSHOTS
    # ==========================================================
    def _capture_snapshot(self) -> dict:
        return {
            "clips": [(c.path, c.duration_sec) for c in self.media.image_clips],
            "keyframes": copy.deepcopy(self.keyframes),
            "texts": copy.deepcopy(self.texts),
            "audio": copy.deepcopy(self.audio),
            "paper_style": self.media.paper_style,
            "resolution_key": self.media.resolution_key,
            "scenes": list(self.scenes),
            "frame": self.current_frame_idx,
        }

    def _push_undo(self):
        self.history.push(self._capture_snapshot())
        self._update_undo_buttons()

    def _restore_snapshot(self, snap: dict):
        if self.media.source_type == "images":
            cur_paths = [(c.path, c.duration_sec) for c in self.media.image_clips]
            if cur_paths != snap["clips"]:
                self.media.reset()
                for p, d in snap["clips"]:
                    self.media.add_images([p], sec_each=d)
        self.media.set_paper_and_resolution(snap["paper_style"], snap["resolution_key"])
        self.keyframes = snap["keyframes"]
        self.texts = snap["texts"]
        self.audio = snap["audio"]
        self.scenes = snap["scenes"]

        self._preview_session.clear()
        self._text_renderer.clear()
        self.plan_cache.clear()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_text_list()
        self._refresh_audio_labels()
        self._refresh_timeline()
        self._update_project_badge()
        self._update_undo_buttons()
        self.seek_to(snap.get("frame", 0))
        self._mark_dirty()

    def undo(self):
        snap = self.history.undo(self._capture_snapshot())
        if snap is not None:
            self._restore_snapshot(snap)

    def redo(self):
        snap = self.history.redo(self._capture_snapshot())
        if snap is not None:
            self._restore_snapshot(snap)

    def _update_undo_buttons(self):
        for b in (self.btn_undo, self.btn_tl_undo):
            b.setEnabled(self.history.can_undo())
        for b in (self.btn_redo, self.btn_tl_redo):
            b.setEnabled(self.history.can_redo())

    def _mark_dirty(self, dirty: bool = True):
        self.is_dirty = dirty
        self._update_window_title()

    def _update_window_title(self):
        base = tr("app_title")
        name = os.path.basename(self.project_path) if self.project_path else ""
        star = " *" if self.is_dirty else ""
        self.setWindowTitle(f"{base} — {name}{star}" if name else f"{base}{star}")

    # ==========================================================
    # XÂY DỰNG GIAO DIỆN COMMERCIAL STUDIO
    # ==========================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ----- 1. TOP TOOLBAR (3 NHÓM RÕ RÀNG + CTA XUẤT VIDEO) -----
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(54)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(12, 6, 12, 6)
        tb.setSpacing(10)

        # Thương hiệu: Icon App + Whiteboard Studio PRO + KryonX
        brand_box = QHBoxLayout()
        brand_box.setSpacing(7)
        lbl_ic = QLabel()
        icon_p = os.path.join(self.assets_dir, "brand", "app_icon.png")
        if os.path.exists(icon_p):
            lbl_ic.setPixmap(QPixmap(icon_p).scaled(28, 28, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self.lbl_brand = QLabel()
        self.lbl_brand.setObjectName("AppBrand")
        lbl_pro = QLabel("PRO")
        lbl_pro.setObjectName("ProBadge")
        self.lbl_kryonx = QLabel()
        self.lbl_kryonx.setObjectName("MutedLabel")
        self.lbl_kryonx.setStyleSheet("font-size: 11px; font-weight: 600;")
        brand_box.addWidget(lbl_ic)
        brand_box.addWidget(self.lbl_brand)
        brand_box.addWidget(lbl_pro)
        brand_box.addWidget(self.lbl_kryonx)
        tb.addLayout(brand_box)

        # Nhóm 1: Dự án (Mở, Lưu, Undo, Redo)
        grp1 = QFrame()
        grp1.setObjectName("GroupPill")
        g1 = QHBoxLayout(grp1)
        g1.setContentsMargins(4, 3, 4, 3)
        g1.setSpacing(4)
        self.btn_open_proj = QPushButton()
        self.btn_open_proj.setObjectName("ghostBtn")
        self.btn_open_proj.clicked.connect(self.open_project_dialog)
        self.btn_save_proj = QPushButton()
        self.btn_save_proj.setObjectName("ghostBtn")
        self.btn_save_proj.clicked.connect(self.save_project_dialog)
        self.btn_undo = QPushButton("↶")
        self.btn_undo.setObjectName("ghostBtn")
        self.btn_undo.setFixedWidth(30)
        self.btn_undo.setEnabled(False)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo = QPushButton("↷")
        self.btn_redo.setObjectName("ghostBtn")
        self.btn_redo.setFixedWidth(30)
        self.btn_redo.setEnabled(False)
        self.btn_redo.clicked.connect(self.redo)
        g1.addWidget(self.btn_open_proj)
        g1.addWidget(self.btn_save_proj)
        g1.addWidget(self.btn_undo)
        g1.addWidget(self.btn_redo)
        tb.addWidget(grp1)

        # Nhóm 2: Nội dung (Thêm Ảnh, Nhập Video)
        grp2 = QFrame()
        grp2.setObjectName("GroupPill")
        g2 = QHBoxLayout(grp2)
        g2.setContentsMargins(4, 3, 4, 3)
        g2.setSpacing(4)
        self.btn_open_i = QPushButton()
        self.btn_open_i.setObjectName("ghostBtn")
        self.btn_open_i.clicked.connect(self.add_images_dialog)
        self.btn_open_v = QPushButton()
        self.btn_open_v.setObjectName("ghostBtn")
        self.btn_open_v.clicked.connect(self.load_video_dialog)
        g2.addWidget(self.btn_open_i)
        g2.addWidget(self.btn_open_v)
        tb.addWidget(grp2)

        # Nhóm 3: Công cụ AI (Quét cảnh, Tự gắn Key)
        grp3 = QFrame()
        grp3.setObjectName("GroupPill")
        g3 = QHBoxLayout(grp3)
        g3.setContentsMargins(4, 3, 4, 3)
        g3.setSpacing(4)
        self.btn_scan_scenes = QPushButton()
        self.btn_scan_scenes.setObjectName("ghostBtn")
        self.btn_scan_scenes.clicked.connect(self.analyze_scenes)
        self.btn_auto_keys = QPushButton()
        self.btn_auto_keys.setObjectName("ghostBtn")
        self.btn_auto_keys.clicked.connect(self.auto_apply_scene_keys)
        g3.addWidget(self.btn_scan_scenes)
        g3.addWidget(self.btn_auto_keys)
        tb.addWidget(grp3)

        tb.addStretch()

        self.lbl_status_pill = QLabel()
        self.lbl_status_pill.setObjectName("StatusPill")
        tb.addWidget(self.lbl_status_pill)

        self.btn_theme = QPushButton("🌙")
        self.btn_theme.setFixedWidth(36)
        self.btn_theme.clicked.connect(self._toggle_theme)
        tb.addWidget(self.btn_theme)

        self.btn_lang = QPushButton("VI")
        self.btn_lang.setFixedWidth(38)
        self.btn_lang.clicked.connect(self._toggle_language)
        tb.addWidget(self.btn_lang)

        self.btn_top_export = QPushButton()
        self.btn_top_export.setObjectName("primary")
        self.btn_top_export.clicked.connect(self.open_export_dialog)
        tb.addWidget(self.btn_top_export)

        outer.addWidget(topbar)

        # ----- 2. BODY: CANVAS STAGE + SIDEBAR INSPECTOR -----
        body = QWidget()
        b_lay = QHBoxLayout(body)
        b_lay.setContentsMargins(0, 0, 0, 0)
        b_lay.setSpacing(0)

        left_col = QWidget()
        l_lay = QVBoxLayout(left_col)
        l_lay.setContentsMargins(10, 8, 10, 8)
        l_lay.setSpacing(6)

        self.stage = PreviewStageWidget(assets_dir=self.assets_dir)

        # Canvas Top Control Bar (Zoom, Fit, 100%, Grid, Fullscreen, Canvas Size)
        c_bar = QFrame()
        c_bar.setObjectName("CanvasToolBar")
        c_bar.setFixedHeight(36)
        cb_lay = QHBoxLayout(c_bar)
        cb_lay.setContentsMargins(8, 2, 8, 2)
        cb_lay.setSpacing(6)

        self.lbl_canvas_dim = QLabel("1280 × 720")
        self.lbl_canvas_dim.setObjectName("ValueBadge")
        cb_lay.addWidget(self.lbl_canvas_dim)

        cb_lay.addStretch()

        b_zout = QPushButton("−")
        b_zout.setObjectName("ghostBtn")
        b_zout.setFixedWidth(28)
        b_zout.clicked.connect(lambda: self.stage.step_zoom(-0.15))

        self.b_zfit = QPushButton()
        self.b_zfit.setObjectName("ghostBtn")
        self.b_zfit.clicked.connect(self.stage.set_zoom_fit)

        b_z100 = QPushButton("100%")
        b_z100.setObjectName("ghostBtn")
        b_z100.clicked.connect(lambda: self.stage.set_zoom_level(1.0))

        b_zin = QPushButton("+")
        b_zin.setObjectName("ghostBtn")
        b_zin.setFixedWidth(28)
        b_zin.clicked.connect(lambda: self.stage.step_zoom(0.15))

        self.lbl_zoom_val = QLabel("Fit")
        self.lbl_zoom_val.setObjectName("MutedLabel")
        self.lbl_zoom_val.setMinimumWidth(46)

        self.b_grid = QPushButton()
        self.b_grid.setObjectName("ghostBtn")
        self.b_grid.setCheckable(True)
        self.b_grid.toggled.connect(self.stage.set_grid)

        self.b_fullscreen = QPushButton()
        self.b_fullscreen.setObjectName("ghostBtn")
        self.b_fullscreen.clicked.connect(self._toggle_fullscreen_preview)

        cb_lay.addWidget(b_zout)
        cb_lay.addWidget(self.b_zfit)
        cb_lay.addWidget(b_z100)
        cb_lay.addWidget(b_zin)
        cb_lay.addWidget(self.lbl_zoom_val)
        cb_lay.addWidget(self.b_grid)
        cb_lay.addWidget(self.b_fullscreen)
        l_lay.addWidget(c_bar)

        # Stage
        self.stage.files_dropped.connect(self._handle_dropped_files)
        self.stage.request_try_sample.connect(self.load_sample_project)
        self.stage.request_load_video.connect(self.load_video_dialog)
        self.stage.request_load_images.connect(self.add_images_dialog)
        self.stage.request_open_project.connect(self.open_project_dialog)
        self.stage.text_dragged.connect(self._on_canvas_text_dragged)
        self.stage.text_drag_finished.connect(self._on_canvas_text_drag_finished)
        self.stage.zoom_changed.connect(self.lbl_zoom_val.setText)
        l_lay.addWidget(self.stage, stretch=1)

        # Transport Bar
        transport = QFrame()
        transport.setObjectName("TransportBar")
        transport.setFixedHeight(40)
        tr_lay = QHBoxLayout(transport)
        tr_lay.setContentsMargins(10, 3, 10, 3)
        tr_lay.setSpacing(8)

        self.btn_prev = QPushButton("⏮")
        self.btn_prev.setObjectName("ghostBtn")
        self.btn_prev.setFixedWidth(34)
        self.btn_prev.clicked.connect(lambda: self._step_frame(-1))

        self.btn_play = QPushButton()
        self.btn_play.setObjectName("primary")
        self.btn_play.setMinimumWidth(92)
        self.btn_play.clicked.connect(self.toggle_play)

        self.btn_next = QPushButton("⏭")
        self.btn_next.setObjectName("ghostBtn")
        self.btn_next.setFixedWidth(34)
        self.btn_next.clicked.connect(lambda: self._step_frame(1))

        self.lbl_time = QLabel("00:00.0 / 00:00.0")
        self.lbl_time.setFont(QFont("Consolas", 11))
        self.lbl_time.setStyleSheet("padding: 0 6px;")

        self.chk_live_fx = QCheckBox()
        self.chk_live_fx.setChecked(True)
        self.chk_live_fx.stateChanged.connect(self.refresh_frame)

        self.btn_add_key = QPushButton()
        self.btn_add_key.clicked.connect(self.add_keyframe_at_current)

        tr_lay.addWidget(self.btn_prev)
        tr_lay.addWidget(self.btn_play)
        tr_lay.addWidget(self.btn_next)
        tr_lay.addWidget(self.lbl_time)
        tr_lay.addStretch()
        tr_lay.addWidget(self.chk_live_fx)
        tr_lay.addWidget(self.btn_add_key)
        l_lay.addWidget(transport)

        # Timeline Toolbar (Undo, Redo, Split, Delete, Timeline Zoom)
        tl_bar = QFrame()
        tl_bar.setObjectName("TimelineToolbar")
        tl_bar.setFixedHeight(34)
        tlb = QHBoxLayout(tl_bar)
        tlb.setContentsMargins(8, 2, 8, 2)
        tlb.setSpacing(6)

        self.btn_tl_undo = QPushButton()
        self.btn_tl_undo.setObjectName("ghostBtn")
        self.btn_tl_undo.setEnabled(False)
        self.btn_tl_undo.clicked.connect(self.undo)

        self.btn_tl_redo = QPushButton()
        self.btn_tl_redo.setObjectName("ghostBtn")
        self.btn_tl_redo.setEnabled(False)
        self.btn_tl_redo.clicked.connect(self.redo)

        self.btn_split = QPushButton()
        self.btn_split.setObjectName("ghostBtn")
        self.btn_split.clicked.connect(self.split_at_playhead)

        tlb.addWidget(self.btn_tl_undo)
        tlb.addWidget(self.btn_tl_redo)
        tlb.addWidget(self.btn_split)
        tlb.addStretch()

        self.lbl_tl_zoom = QLabel()
        self.lbl_tl_zoom.setObjectName("MutedLabel")
        self.sld_tl_zoom = QSlider(Qt.Orientation.Horizontal)
        self.sld_tl_zoom.setRange(20, 150)
        self.sld_tl_zoom.setValue(46)
        self.sld_tl_zoom.setFixedWidth(110)
        self.sld_tl_zoom.valueChanged.connect(lambda v: self.timeline.set_zoom(float(v)))
        tlb.addWidget(self.lbl_tl_zoom)
        tlb.addWidget(self.sld_tl_zoom)
        l_lay.addWidget(tl_bar)

        # Multi-Track Timeline (V1/V2/V3/A1/A2)
        self.timeline = MultiTrackTimelineWidget()
        self.timeline.seek_requested.connect(self.seek_to)
        self.timeline.clip_selected.connect(self._on_tl_clip_selected)
        self.timeline.clip_reordered.connect(self._on_tl_clip_reordered)
        self.timeline.clip_trimmed.connect(self._on_tl_clip_trimmed)
        self.timeline.keyframe_selected.connect(self._on_tl_kf_selected)
        self.timeline.keyframe_moved.connect(self._on_tl_kf_moved)
        self.timeline.keyframe_trimmed.connect(self._on_tl_kf_trimmed)
        self.timeline.text_selected.connect(self._on_tl_text_selected)
        self.timeline.text_moved.connect(self._on_tl_text_moved)
        self.timeline.text_trimmed.connect(self._on_tl_text_trimmed)
        self.timeline.voice_moved.connect(self._on_tl_voice_moved)
        self.timeline.drag_finished.connect(self._on_tl_drag_finished)
        l_lay.addWidget(self.timeline)

        # ----- 3. RIGHT INSPECTOR (4 TAB GỌN GÀNG) -----
        self.inspector = QFrame()
        self.inspector.setObjectName("InspectorPanel")
        self.inspector.setFixedWidth(372)
        ins_lay = QVBoxLayout(self.inspector)
        ins_lay.setContentsMargins(8, 8, 8, 8)
        ins_lay.setSpacing(6)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_canvas(), "")
        self.tabs.addTab(self._build_tab_draw_and_hand(), "")
        self.tabs.addTab(self._build_tab_text(), "")
        self.tabs.addTab(self._build_tab_audio(), "")
        ins_lay.addWidget(self.tabs)

        b_lay.addWidget(left_col, stretch=1)
        b_lay.addWidget(self.inspector)
        outer.addWidget(body, stretch=1)

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        widget.setMaximumWidth(346)
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sa.setWidget(widget)
        return sa

    def _make_card(self) -> Tuple[QFrame, QVBoxLayout, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)
        lbl = QLabel()
        lbl.setObjectName("SectionTitle")
        lay.addWidget(lbl)
        return card, lay, lbl

    # ---------- TAB 1: CANVAS ----------
    def _build_tab_canvas(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        c_can, cn_lay, self.sec_canvas_title = self._make_card()
        form = QFormLayout()
        form.setVerticalSpacing(9)
        self.lbl_paper_row = QLabel()
        self.cmb_paper = QComboBox()
        self.cmb_paper.currentIndexChanged.connect(self._on_paper_or_res_changed)
        form.addRow(self.lbl_paper_row, self.cmb_paper)

        self.lbl_res_row = QLabel()
        self.cmb_res = QComboBox()
        self.cmb_res.currentIndexChanged.connect(self._on_paper_or_res_changed)
        form.addRow(self.lbl_res_row, self.cmb_res)
        cn_lay.addLayout(form)
        lay.addWidget(c_can)

        c_sl, cs_lay, self.sec_slides_title = self._make_card()
        self.list_slides = QListWidget()
        self.list_slides.setMinimumHeight(130)
        self.list_slides.setMaximumHeight(200)
        cs_lay.addWidget(self.list_slides)

        s_btns = QHBoxLayout()
        self.b_add_more_slides = QPushButton()
        self.b_add_more_slides.setObjectName("primary")
        self.b_add_more_slides.clicked.connect(self.add_images_dialog)
        self.b_del_slide = QPushButton()
        self.b_del_slide.setObjectName("danger")
        self.b_del_slide.clicked.connect(self._remove_selected_slide)
        s_btns.addWidget(self.b_add_more_slides)
        s_btns.addWidget(self.b_del_slide)
        cs_lay.addLayout(s_btns)
        lay.addWidget(c_sl)

        lay.addStretch()
        return self._wrap_scroll(page)

    # ---------- TAB 2: VẼ & TAY 2D ----------
    def _build_tab_draw_and_hand(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        c_list, cl_lay, self.sec_kf_title = self._make_card()
        self.list_kf = QListWidget()
        self.list_kf.setMinimumHeight(85)
        self.list_kf.setMaximumHeight(115)
        self.list_kf.currentRowChanged.connect(self._on_list_select_kf)
        cl_lay.addWidget(self.list_kf)

        kf_btns = QHBoxLayout()
        self.b_add_kf = QPushButton()
        self.b_add_kf.clicked.connect(self.add_keyframe_at_current)
        self.b_slide_up = QPushButton("⬆")
        self.b_slide_up.setFixedWidth(36)
        self.b_slide_up.clicked.connect(lambda: self._move_selected_slide(-1))
        self.b_slide_dn = QPushButton("⬇")
        self.b_slide_dn.setFixedWidth(36)
        self.b_slide_dn.clicked.connect(lambda: self._move_selected_slide(1))
        self.b_del_kf = QPushButton()
        self.b_del_kf.setObjectName("danger")
        self.b_del_kf.clicked.connect(self.delete_selected_kf)
        kf_btns.addWidget(self.b_add_kf)
        kf_btns.addWidget(self.b_slide_up)
        kf_btns.addWidget(self.b_slide_dn)
        kf_btns.addWidget(self.b_del_kf)
        cl_lay.addLayout(kf_btns)
        lay.addWidget(c_list)

        c_mode, cm_lay, self.sec_mode_title = self._make_card()
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: Dict[str, QPushButton] = {}
        for m in DRAW_MODES:
            btn = QPushButton()
            btn.setObjectName("modeBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _chk, mode=m: self._on_mode_btn_clicked(mode))
            self.mode_group.addButton(btn)
            self.mode_buttons[m] = btn
            cm_lay.addWidget(btn)
        self.mode_buttons[MODE_LINE_COLOR].setChecked(True)
        lay.addWidget(c_mode)

        c_tune, ct_lay, self.sec_tune_title = self._make_card()
        form = QFormLayout()
        form.setVerticalSpacing(8)
        self.lbl_dur_row = QLabel()
        self.spn_dur = QDoubleSpinBox()
        self.spn_dur.setRange(1.0, 20.0)
        self.spn_dur.setSingleStep(0.5)
        self.spn_dur.setValue(4.5)
        self.spn_dur.valueChanged.connect(self._on_kf_param_changed)
        form.addRow(self.lbl_dur_row, self.spn_dur)

        self.lbl_detail_row = QLabel()
        det_row = QHBoxLayout()
        self.sld_detail = QSlider(Qt.Orientation.Horizontal)
        self.sld_detail.setRange(15, 95)
        self.sld_detail.setValue(60)
        self.lbl_detail_val = QLabel("60%")
        self.lbl_detail_val.setObjectName("ValueBadge")
        self.sld_detail.valueChanged.connect(self._on_detail_slider_changed)
        det_row.addWidget(self.sld_detail, stretch=1)
        det_row.addWidget(self.lbl_detail_val)
        form.addRow(self.lbl_detail_row, det_row)

        self.lbl_easing_row = QLabel()
        self.cmb_easing = QComboBox()
        self.cmb_easing.currentIndexChanged.connect(self._on_kf_param_changed)
        form.addRow(self.lbl_easing_row, self.cmb_easing)
        ct_lay.addLayout(form)

        self.chk_shadow = QCheckBox()
        self.chk_shadow.setChecked(True)
        self.chk_shadow.stateChanged.connect(self._on_kf_param_changed)
        self.chk_tilt = QCheckBox()
        self.chk_tilt.setChecked(True)
        self.chk_tilt.stateChanged.connect(self._on_kf_param_changed)
        ct_lay.addWidget(self.chk_shadow)
        ct_lay.addWidget(self.chk_tilt)

        self.btn_apply_all = QPushButton()
        self.btn_apply_all.clicked.connect(self._apply_effect_to_all_kfs)
        ct_lay.addWidget(self.btn_apply_all)
        lay.addWidget(c_tune)

        # Mẫu bàn tay 2D tích hợp gọn bên dưới
        c_gal, cg_lay, self.sec_hand_gal_title = self._make_card()
        self.hand_gallery = HandGalleryWidget()
        self.hand_gallery.set_presets(self.presets, self.hand_map, self.active_hand_id)
        self.hand_gallery.preset_selected.connect(self._on_select_hand_preset)
        cg_lay.addWidget(self.hand_gallery)

        self.chk_hand_apply_all = QCheckBox()
        self.chk_hand_apply_all.setChecked(True)
        cg_lay.addWidget(self.chk_hand_apply_all)

        self.btn_upload_hand = QPushButton()
        self.btn_upload_hand.clicked.connect(self.load_custom_hand)
        cg_lay.addWidget(self.btn_upload_hand)
        lay.addWidget(c_gal)

        c_cal, cc_lay, self.sec_hand_cal_title = self._make_card()
        sc_row = QHBoxLayout()
        self.lbl_sc_title = QLabel()
        self.sld_scale = QSlider(Qt.Orientation.Horizontal)
        self.sld_scale.setRange(25, 160)
        self.sld_scale.setValue(int(round(self.active_hand_scale * 100)))
        self.lbl_scale_val = QLabel(f"{int(round(self.active_hand_scale * 100))}%")
        self.lbl_scale_val.setObjectName("ValueBadge")
        self.sld_scale.valueChanged.connect(self._on_scale_slider_changed)
        sc_row.addWidget(self.lbl_sc_title)
        sc_row.addWidget(self.sld_scale, stretch=1)
        sc_row.addWidget(self.lbl_scale_val)
        cc_lay.addLayout(sc_row)

        self.lbl_tip_hint = QLabel()
        self.lbl_tip_hint.setObjectName("MutedLabel")
        self.lbl_tip_hint.setWordWrap(True)
        cc_lay.addWidget(self.lbl_tip_hint)

        self.tip_picker = HandTipPickerWidget()
        self.tip_picker.tip_changed.connect(self._on_tip_picked)
        cc_lay.addWidget(self.tip_picker, alignment=Qt.AlignmentFlag.AlignCenter)

        tip_foot = QHBoxLayout()
        self.lbl_tip_coords = QLabel()
        self.lbl_tip_coords.setObjectName("MutedLabel")
        self.btn_auto_tip = QPushButton()
        self.btn_auto_tip.clicked.connect(self._auto_detect_current_tip)
        tip_foot.addWidget(self.lbl_tip_coords)
        tip_foot.addStretch()
        tip_foot.addWidget(self.btn_auto_tip)
        cc_lay.addLayout(tip_foot)
        lay.addWidget(c_cal)

        lay.addStretch()
        return self._wrap_scroll(page)

    # ---------- TAB 3: CHỮ VIẾT TAY ----------
    def _build_tab_text(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        c_list, cl_lay, self.sec_txt_list_title = self._make_card()
        self.list_texts = QListWidget()
        self.list_texts.setMinimumHeight(85)
        self.list_texts.setMaximumHeight(120)
        self.list_texts.currentRowChanged.connect(self._on_list_select_text)
        cl_lay.addWidget(self.list_texts)

        tb_row = QHBoxLayout()
        self.b_add_txt = QPushButton()
        self.b_add_txt.setObjectName("primary")
        self.b_add_txt.clicked.connect(self.add_text_item)
        self.b_del_txt = QPushButton()
        self.b_del_txt.setObjectName("danger")
        self.b_del_txt.clicked.connect(self.delete_selected_text)
        tb_row.addWidget(self.b_add_txt)
        tb_row.addWidget(self.b_del_txt)
        cl_lay.addLayout(tb_row)
        lay.addWidget(c_list)

        c_edit, ce_lay, self.sec_txt_edit_title = self._make_card()
        self.lbl_txt_content = QLabel()
        self.txt_edit = QTextEdit()
        self.txt_edit.setFixedHeight(62)
        self.txt_edit.textChanged.connect(self._on_text_param_changed)
        ce_lay.addWidget(self.lbl_txt_content)
        ce_lay.addWidget(self.txt_edit)

        form = QFormLayout()
        form.setVerticalSpacing(8)
        self.lbl_font_row = QLabel()
        self.cmb_font = QComboBox()
        self.cmb_font.currentIndexChanged.connect(self._on_text_param_changed)
        form.addRow(self.lbl_font_row, self.cmb_font)

        self.lbl_size_row = QLabel()
        sz_row = QHBoxLayout()
        self.sld_txt_size = QSlider(Qt.Orientation.Horizontal)
        self.sld_txt_size.setRange(24, 130)
        self.sld_txt_size.setValue(64)
        self.lbl_txt_size_val = QLabel("64px")
        self.lbl_txt_size_val.setObjectName("ValueBadge")
        self.sld_txt_size.valueChanged.connect(self._on_text_param_changed)
        sz_row.addWidget(self.sld_txt_size, stretch=1)
        sz_row.addWidget(self.lbl_txt_size_val)
        form.addRow(self.lbl_size_row, sz_row)

        self.lbl_color_row = QLabel()
        col_row = QHBoxLayout()
        col_row.setSpacing(6)
        self.color_btns: Dict[str, QPushButton] = {}
        self._active_text_color = "black"
        for cid, (b, g, r) in TEXT_COLORS.items():
            btn = QPushButton()
            btn.setFixedSize(24, 24)
            btn.setCheckable(True)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: rgb({r},{g},{b}); border: 2px solid #475569; border-radius: 12px; padding: 0; }}"
                f"QPushButton:checked {{ border: 3px solid #6366F1; }}"
            )
            btn.clicked.connect(lambda _c, k=cid: self._on_pick_text_color(k))
            self.color_btns[cid] = btn
            col_row.addWidget(btn)
        col_row.addStretch()
        self.color_btns["black"].setChecked(True)
        form.addRow(self.lbl_color_row, col_row)

        self.lbl_pos_row = QLabel()
        pos_row = QHBoxLayout()
        self.b_pos_top = QPushButton()
        self.b_pos_mid = QPushButton()
        self.b_pos_bot = QPushButton()
        self.b_pos_top.clicked.connect(lambda: self._set_text_pos_preset(0.5, 0.14))
        self.b_pos_mid.clicked.connect(lambda: self._set_text_pos_preset(0.5, 0.50))
        self.b_pos_bot.clicked.connect(lambda: self._set_text_pos_preset(0.5, 0.86))
        pos_row.addWidget(self.b_pos_top)
        pos_row.addWidget(self.b_pos_mid)
        pos_row.addWidget(self.b_pos_bot)
        form.addRow(self.lbl_pos_row, pos_row)

        self.lbl_px_row = QLabel()
        self.sld_txt_x = QSlider(Qt.Orientation.Horizontal)
        self.sld_txt_x.setRange(5, 95)
        self.sld_txt_x.setValue(50)
        self.sld_txt_x.valueChanged.connect(self._on_text_param_changed)
        form.addRow(self.lbl_px_row, self.sld_txt_x)

        self.lbl_py_row = QLabel()
        self.sld_txt_y = QSlider(Qt.Orientation.Horizontal)
        self.sld_txt_y.setRange(5, 95)
        self.sld_txt_y.setValue(15)
        self.sld_txt_y.valueChanged.connect(self._on_text_param_changed)
        form.addRow(self.lbl_py_row, self.sld_txt_y)

        self.lbl_tstart_row = QLabel()
        self.spn_txt_start = QDoubleSpinBox()
        self.spn_txt_start.setRange(0.0, 600.0)
        self.spn_txt_start.setSingleStep(0.5)
        self.spn_txt_start.valueChanged.connect(self._on_text_param_changed)
        form.addRow(self.lbl_tstart_row, self.spn_txt_start)

        self.lbl_twrite_row = QLabel()
        self.spn_txt_write = QDoubleSpinBox()
        self.spn_txt_write.setRange(0.5, 15.0)
        self.spn_txt_write.setSingleStep(0.5)
        self.spn_txt_write.setValue(2.5)
        self.spn_txt_write.valueChanged.connect(self._on_text_param_changed)
        form.addRow(self.lbl_twrite_row, self.spn_txt_write)
        ce_lay.addLayout(form)

        self.chk_txt_forever = QCheckBox()
        self.chk_txt_forever.setChecked(True)
        self.chk_txt_forever.stateChanged.connect(self._on_text_param_changed)
        ce_lay.addWidget(self.chk_txt_forever)

        end_row = QHBoxLayout()
        self.lbl_tend_row = QLabel()
        self.spn_txt_end = QDoubleSpinBox()
        self.spn_txt_end.setRange(0.5, 600.0)
        self.spn_txt_end.setSingleStep(0.5)
        self.spn_txt_end.setValue(6.0)
        self.spn_txt_end.setEnabled(False)
        self.spn_txt_end.valueChanged.connect(self._on_text_param_changed)
        end_row.addWidget(self.lbl_tend_row)
        end_row.addWidget(self.spn_txt_end)
        ce_lay.addLayout(end_row)

        lay.addWidget(c_edit)
        lay.addStretch()
        return self._wrap_scroll(page)

    # ---------- TAB 4: ÂM THANH ----------
    def _build_tab_audio(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        c_mus, cm_lay, self.sec_music_title = self._make_card()
        m_row = QHBoxLayout()
        self.btn_pick_music = QPushButton()
        self.btn_pick_music.setObjectName("primary")
        self.btn_pick_music.clicked.connect(self._pick_music)
        self.btn_clear_music = QPushButton()
        self.btn_clear_music.clicked.connect(self._clear_music)
        m_row.addWidget(self.btn_pick_music, stretch=1)
        m_row.addWidget(self.btn_clear_music)
        cm_lay.addLayout(m_row)

        self.lbl_music_file = QLabel()
        self.lbl_music_file.setObjectName("MutedLabel")
        cm_lay.addWidget(self.lbl_music_file)

        mv_row = QHBoxLayout()
        self.lbl_mvol_row = QLabel()
        self.sld_music_vol = QSlider(Qt.Orientation.Horizontal)
        self.sld_music_vol.setRange(0, 150)
        self.sld_music_vol.setValue(60)
        self.lbl_music_vol = QLabel("60%")
        self.lbl_music_vol.setObjectName("ValueBadge")
        self.sld_music_vol.valueChanged.connect(self._on_audio_changed)
        mv_row.addWidget(self.lbl_mvol_row)
        mv_row.addWidget(self.sld_music_vol, stretch=1)
        mv_row.addWidget(self.lbl_music_vol)
        cm_lay.addLayout(mv_row)

        self.chk_music_loop = QCheckBox()
        self.chk_music_loop.setChecked(True)
        self.chk_music_loop.stateChanged.connect(self._on_audio_changed)
        self.chk_music_fade = QCheckBox()
        self.chk_music_fade.setChecked(True)
        self.chk_music_fade.stateChanged.connect(self._on_audio_changed)
        cm_lay.addWidget(self.chk_music_loop)
        cm_lay.addWidget(self.chk_music_fade)
        lay.addWidget(c_mus)

        c_voc, cv_lay, self.sec_voice_title = self._make_card()
        v_row = QHBoxLayout()
        self.btn_pick_voice = QPushButton()
        self.btn_pick_voice.setObjectName("primary")
        self.btn_pick_voice.clicked.connect(self._pick_voice)
        self.btn_clear_voice = QPushButton()
        self.btn_clear_voice.clicked.connect(self._clear_voice)
        v_row.addWidget(self.btn_pick_voice, stretch=1)
        v_row.addWidget(self.btn_clear_voice)
        cv_lay.addLayout(v_row)

        self.lbl_voice_file = QLabel()
        self.lbl_voice_file.setObjectName("MutedLabel")
        cv_lay.addWidget(self.lbl_voice_file)

        vv_row = QHBoxLayout()
        self.lbl_vvol_row = QLabel()
        self.sld_voice_vol = QSlider(Qt.Orientation.Horizontal)
        self.sld_voice_vol.setRange(0, 150)
        self.sld_voice_vol.setValue(100)
        self.lbl_voice_vol = QLabel("100%")
        self.lbl_voice_vol.setObjectName("ValueBadge")
        self.sld_voice_vol.valueChanged.connect(self._on_audio_changed)
        vv_row.addWidget(self.lbl_vvol_row)
        vv_row.addWidget(self.sld_voice_vol, stretch=1)
        vv_row.addWidget(self.lbl_voice_vol)
        cv_lay.addLayout(vv_row)

        vs_row = QHBoxLayout()
        self.lbl_vstart_row = QLabel()
        self.spn_voice_start = QDoubleSpinBox()
        self.spn_voice_start.setRange(0.0, 600.0)
        self.spn_voice_start.setSingleStep(0.5)
        self.spn_voice_start.valueChanged.connect(self._on_audio_changed)
        vs_row.addWidget(self.lbl_vstart_row)
        vs_row.addWidget(self.spn_voice_start)
        cv_lay.addLayout(vs_row)

        self.chk_duck = QCheckBox()
        self.chk_duck.setChecked(True)
        self.chk_duck.stateChanged.connect(self._on_audio_changed)
        self.chk_audio = QCheckBox()
        self.chk_audio.setChecked(True)
        self.chk_audio.stateChanged.connect(self._on_audio_changed)
        cv_lay.addWidget(self.chk_duck)
        cv_lay.addWidget(self.chk_audio)
        lay.addWidget(c_voc)

        lay.addStretch()
        return self._wrap_scroll(page)

    # ==========================================================
    # THEME (DARK / LIGHT) & ĐA NGÔN NGỮ
    # ==========================================================
    def _apply_theme(self, theme: str):
        self.theme = theme
        self.setStyleSheet(get_qss(theme))
        self.stage.set_theme(theme)
        self.timeline.set_theme(theme)
        self.btn_theme.setText("☀️" if theme == "dark" else "🌙")
        self.btn_theme.setToolTip(tr("tip_theme"))

    def _toggle_theme(self):
        self._apply_theme("light" if self.theme == "dark" else "dark")

    def _toggle_language(self):
        set_lang("en" if get_lang() == "vi" else "vi")
        self._retranslate_ui()

    def _toggle_fullscreen_preview(self):
        self._is_fullscreen_preview = not self._is_fullscreen_preview
        self.inspector.setVisible(not self._is_fullscreen_preview)
        self.timeline.setVisible(not self._is_fullscreen_preview)
        if self._is_fullscreen_preview:
            self.showMaximized()

    def _refill_combo(self, cmb: QComboBox, items: List[Tuple[str, object]], default_idx: int = 0):
        cur = cmb.currentData()
        cmb.blockSignals(True)
        cmb.clear()
        sel = default_idx
        for i, (label, data) in enumerate(items):
            cmb.addItem(label, userData=data)
            if cur is not None and data == cur:
                sel = i
        cmb.setCurrentIndex(min(max(0, sel), max(0, cmb.count() - 1)))
        cmb.blockSignals(False)

    def _retranslate_ui(self):
        self._update_window_title()
        self.btn_lang.setText("VI" if get_lang() == "vi" else "EN")
        self.lbl_brand.setText(tr("brand"))
        self.lbl_kryonx.setText(tr("powered_by"))
        self.btn_open_proj.setText(tr("btn_open_proj"))
        self.btn_save_proj.setText(tr("btn_save_proj"))
        self.btn_undo.setToolTip(tr("btn_undo"))
        self.btn_redo.setToolTip(tr("btn_redo"))
        self.btn_open_i.setText(tr("btn_add_images"))
        self.btn_open_v.setText(tr("btn_add_video"))
        self.btn_scan_scenes.setText(tr("btn_scan_scenes"))
        self.btn_scan_scenes.setToolTip(tr("tip_scan_scenes"))
        self.btn_auto_keys.setText(tr("btn_auto_keys"))
        self.btn_auto_keys.setToolTip(tr("tip_auto_keys"))
        self.btn_top_export.setText(tr("btn_export_top"))
        self.btn_theme.setToolTip(tr("tip_theme"))

        self.b_zfit.setText(tr("zoom_fit"))
        self.b_grid.setText(tr("btn_grid"))
        self.b_fullscreen.setText(tr("btn_fullscreen"))
        self.stage.retranslate_ui()
        self.btn_prev.setToolTip(tr("tip_prev"))
        self.btn_next.setToolTip(tr("tip_next"))
        self.btn_play.setToolTip(tr("tip_play"))
        self.btn_play.setText(tr("btn_pause") if self.is_playing else tr("btn_play"))
        self.chk_live_fx.setText(tr("chk_live_fx"))
        self.btn_add_key.setText(tr("btn_add_key"))

        self.btn_tl_undo.setText(tr("btn_undo"))
        self.btn_tl_redo.setText(tr("btn_redo"))
        self.btn_split.setText(tr("btn_split"))
        self.btn_split.setToolTip(tr("tip_split"))
        self.lbl_tl_zoom.setText(tr("tl_zoom"))

        self.tabs.setTabText(0, tr("tab_canvas"))
        self.tabs.setTabText(1, tr("tab_effects"))
        self.tabs.setTabText(2, tr("tab_text"))
        self.tabs.setTabText(3, tr("tab_export"))

        # Tab 1 Canvas
        self.sec_canvas_title.setText(tr("sec_canvas"))
        self.lbl_paper_row.setText(tr("lbl_paper"))
        self._refill_combo(self.cmb_paper, [(tr(f"paper_{pid}"), pid) for pid in PAPER_STYLES])
        self.lbl_res_row.setText(tr("lbl_res"))
        self._refill_combo(self.cmb_res, [(tr(f"res_{rid}"), rid) for rid in CANVAS_RESOLUTIONS])
        self.sec_slides_title.setText(tr("sec_slides"))
        self.b_add_more_slides.setText(tr("btn_add_images"))
        self.b_del_slide.setText(tr("btn_del_slide"))

        # Tab 2 Vẽ & Tay
        self.sec_kf_title.setText(tr("sec_keyframes"))
        self.b_add_kf.setText(tr("btn_add_kf"))
        self.b_del_kf.setText(tr("btn_del_kf"))
        self.sec_mode_title.setText(tr("sec_draw_mode"))
        for m in DRAW_MODES:
            self.mode_buttons[m].setText(tr(f"mode_{m}"))
            self.mode_buttons[m].setToolTip(tr(f"tip_{m}"))
        self.sec_tune_title.setText(tr("sec_tune"))
        self.lbl_dur_row.setText(tr("lbl_duration"))
        self.spn_dur.setSuffix(tr("suffix_sec"))
        self.lbl_detail_row.setText(tr("lbl_detail"))
        self.lbl_easing_row.setText(tr("lbl_easing"))
        self._refill_combo(self.cmb_easing, [(tr("easing_ease"), "ease"), (tr("easing_linear"), "linear")])
        self.chk_shadow.setText(tr("chk_shadow"))
        self.chk_tilt.setText(tr("chk_tilt"))
        self.btn_apply_all.setText(tr("btn_apply_all"))

        self.sec_hand_gal_title.setText(tr("sec_hand_gallery"))
        self.chk_hand_apply_all.setText(tr("chk_hand_all"))
        self.btn_upload_hand.setText(tr("btn_upload_hand"))
        self.sec_hand_cal_title.setText(tr("sec_hand_cal"))
        self.lbl_sc_title.setText(tr("lbl_hand_scale"))
        self.lbl_tip_hint.setText(tr("hint_tip_picker"))
        self.lbl_tip_coords.setText(f"{tr('lbl_tip_coords')} ({self.active_tip_x}, {self.active_tip_y})")
        self.btn_auto_tip.setText(tr("btn_auto_tip"))

        # Tab 3 Text
        self.sec_txt_list_title.setText(tr("sec_text_list"))
        self.b_add_txt.setText(tr("btn_add_text"))
        self.b_del_txt.setText(tr("btn_del_text"))
        self.sec_txt_edit_title.setText(tr("sec_text_edit"))
        self.lbl_txt_content.setText(tr("lbl_text_content"))
        self.txt_edit.setPlaceholderText(tr("ph_text_content"))
        self.lbl_font_row.setText(tr("lbl_font"))
        self._refill_combo(self.cmb_font, [(tr(f"font_{f}"), f) for f in TEXT_FONTS])
        self.lbl_size_row.setText(tr("lbl_size"))
        self.lbl_color_row.setText(tr("lbl_color"))
        self.lbl_pos_row.setText(tr("lbl_pos"))
        self.b_pos_top.setText(tr("pos_top"))
        self.b_pos_mid.setText(tr("pos_mid"))
        self.b_pos_bot.setText(tr("pos_bot"))
        self.lbl_px_row.setText(tr("lbl_pos_x"))
        self.lbl_py_row.setText(tr("lbl_pos_y"))
        self.lbl_tstart_row.setText(tr("lbl_text_start"))
        self.spn_txt_start.setSuffix(tr("suffix_sec"))
        self.lbl_twrite_row.setText(tr("lbl_text_write"))
        self.spn_txt_write.setSuffix(tr("suffix_sec"))
        self.chk_txt_forever.setText(tr("chk_text_forever"))
        self.lbl_tend_row.setText(tr("lbl_text_end"))
        self.spn_txt_end.setSuffix(tr("suffix_sec"))

        # Tab 4 Audio
        self.sec_music_title.setText(tr("lbl_music"))
        self.btn_pick_music.setText(tr("btn_choose_music"))
        self.btn_clear_music.setText(tr("btn_clear"))
        self.lbl_mvol_row.setText(tr("lbl_volume"))
        self.chk_music_loop.setText(tr("chk_loop_music"))
        self.chk_music_fade.setText(tr("chk_fade_music"))
        self.sec_voice_title.setText(tr("lbl_voice"))
        self.btn_pick_voice.setText(tr("btn_choose_voice"))
        self.btn_clear_voice.setText(tr("btn_clear"))
        self.lbl_vvol_row.setText(tr("lbl_volume"))
        self.lbl_vstart_row.setText(tr("lbl_voice_start"))
        self.spn_voice_start.setSuffix(tr("suffix_sec"))
        self.chk_duck.setText(tr("chk_duck"))
        self.chk_audio.setText(tr("chk_orig_audio"))

        self._refresh_audio_labels()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_text_list()
        self._update_project_badge()

    # ==========================================================
    # MEDIA & MẪU THỬ
    # ==========================================================
    def load_sample_project(self):
        sample = os.path.join(self.assets_dir, "samples", "sample_idea.png")
        if not os.path.exists(sample):
            return
        self.media.reset()
        self.keyframes.clear()
        self.texts.clear()
        self.scenes.clear()
        self.history.clear()
        self.project_path = None
        self.add_image_files([sample])
        self.texts.append(TextItem(
            text=tr("sample_text"), x=0.5, y=0.11, font="pangolin",
            size=62, color="blue", start_sec=0.0, write_sec=1.8, end_sec=-1.0
        ))
        self._refresh_text_list()
        self.list_texts.setCurrentRow(0)
        self._refresh_timeline()
        self.seek_to(int(round(1.1 * self.media.fps)))
        self._mark_dirty(False)

    def _handle_dropped_files(self, paths: List[str]):
        projs = [p for p in paths if os.path.splitext(p)[1].lower() in PROJECT_EXTS]
        vids = [p for p in paths if os.path.splitext(p)[1].lower() in VIDEO_EXTS]
        imgs = [p for p in paths if os.path.splitext(p)[1].lower() in IMAGE_EXTS]
        if projs:
            self.load_project_file(projs[0])
        elif vids:
            self.load_video_file(vids[0])
        elif imgs:
            self.add_image_files(imgs)

    def load_video_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_pick_video"), "", "Video (*.mp4 *.mov *.avi *.mkv *.webm)")
        if path:
            self.load_video_file(path)

    def load_video_file(self, path: str):
        if self.is_playing:
            self.toggle_play()
        if not self.media.load_video(path):
            QMessageBox.warning(self, tr("dlg_err"), tr("msg_open_fail"))
            return
        self.history.clear()
        self.current_frame_idx = 0
        self.scenes.clear()
        self.keyframes.clear()
        self.plan_cache.clear()
        self._preview_session.clear()
        self.cmb_res.setEnabled(False)
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_timeline()
        self._update_project_badge(os.path.basename(path))
        self._update_undo_buttons()
        self.seek_to(0)
        self._mark_dirty()

    def add_images_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr("btn_pick_images"), "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if paths:
            self.add_image_files(paths)

    def add_image_files(self, paths: List[str]):
        if self.is_playing:
            self.toggle_play()
        if self.media.source_type != "none":
            self._push_undo()

        dur_each = self.spn_dur.value()
        was_images = (self.media.source_type == "images")
        ok, added_items = self.media.add_images(paths, sec_each=dur_each)
        if not ok:
            QMessageBox.warning(self, tr("dlg_err"), tr("msg_open_fail"))
            return

        if not was_images:
            self.scenes.clear()
            self.keyframes.clear()
            self.plan_cache.clear()
            self._preview_session.clear()

        self.cmb_res.setEnabled(True)
        cur_mode = self._get_checked_mode()
        cur_easing = str(self.cmb_easing.currentData() or "ease")
        for start_f, dur_s in added_items:
            self.scenes.append(start_f)
            self.keyframes.append(Keyframe(
                frame_idx=start_f, duration_sec=dur_s, mode=cur_mode,
                detail=self.sld_detail.value(), hand_scale=self.active_hand_scale,
                tip_x=self.active_tip_x, tip_y=self.active_tip_y,
                hand_id=self.active_hand_id, easing=cur_easing,
                enable_shadow=self.chk_shadow.isChecked(), enable_tilt=self.chk_tilt.isChecked(),
            ))

        self.keyframes.sort(key=lambda k: k.frame_idx)
        self._refresh_slide_list()
        self._refresh_kf_list()
        if self.keyframes:
            self.list_kf.setCurrentRow(len(self.keyframes) - len(added_items))
        self._refresh_timeline()
        self._update_project_badge()
        self._mark_dirty()
        first_new = added_items[0][0]
        self.seek_to(first_new + int(round(dur_each * self.media.fps * 0.38)))

    def _move_selected_slide(self, delta: int):
        row = self.list_kf.currentRow()
        self._on_tl_clip_reordered(row, row + delta)

    def _remove_selected_slide(self):
        if self.media.source_type != "images":
            return
        row = self.list_slides.currentRow()
        if not (0 <= row < len(self.media.image_clips)):
            return
        self._push_undo()
        self.media.image_clips.pop(row)
        self.media._rebuild_clip_ranges()
        if 0 <= row < len(self.keyframes):
            self.keyframes.pop(row)
        new_starts = self.media.get_clip_starts()
        for i, sf in enumerate(new_starts):
            if i < len(self.keyframes):
                self.keyframes[i].frame_idx = sf
        self.scenes = list(new_starts)
        self.plan_cache.clear()
        self._preview_session.clear()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_timeline()
        self._update_project_badge()
        self._mark_dirty()
        if self.media.image_clips:
            self.seek_to(min(self.current_frame_idx, self.media.total_frames - 1))
        else:
            self.media.source_type = "none"
            self.stage.show_empty()

    def _on_paper_or_res_changed(self):
        self._push_undo()
        self.media.set_paper_and_resolution(self.cmb_paper.currentData(), self.cmb_res.currentData())
        self.plan_cache.clear()
        self._preview_session.clear()
        self._text_renderer.clear()
        self._update_project_badge()
        self.refresh_frame()
        self._mark_dirty()

    def _refresh_slide_list(self):
        self.list_slides.clear()
        for i, clip in enumerate(self.media.image_clips):
            self.list_slides.addItem(tr("slide_item", i=i + 1, name=os.path.basename(clip.path), sec=clip.duration_sec))

    def _update_project_badge(self, video_name: Optional[str] = None):
        self.lbl_canvas_dim.setText(f"{self.media.width} × {self.media.height}")
        if self.media.source_type == "none":
            self.lbl_status_pill.setText(tr("no_media"))
            return
        total_sec = self.media.total_frames / max(1.0, self.media.fps)
        if self.media.source_type == "images":
            txt = tr("badge_images", n=len(self.media.image_clips), sec=total_sec, w=self.media.width, h=self.media.height)
        else:
            name = video_name or os.path.basename(self.media.video_path or "Video")
            txt = tr("badge_video", name=name, sec=total_sec, w=self.media.width, h=self.media.height)
        self.lbl_status_pill.setText(txt)

    # ==========================================================
    # PHÁT & RENDER
    # ==========================================================
    def toggle_play(self):
        if self.media.source_type == "none":
            return
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play.setText(tr("btn_pause"))
            self.play_timer.start(max(16, int(round(1000.0 / min(60.0, max(15.0, self.media.fps))))))
        else:
            self.btn_play.setText(tr("btn_play"))
            self.play_timer.stop()

    def _on_play_tick(self):
        if self.media.source_type == "none":
            return
        if self.current_frame_idx + 1 >= self.media.total_frames:
            self.toggle_play()
            return
        self.seek_to(self.current_frame_idx + 1)

    def _step_frame(self, delta: int):
        if self.media.source_type == "none":
            return
        if self.is_playing:
            self.toggle_play()
        self.seek_to(self.current_frame_idx + delta)

    def seek_to(self, frame_idx: int):
        if self.media.source_type == "none":
            return
        self.current_frame_idx = max(0, min(self.media.total_frames - 1, frame_idx))
        self.timeline.set_current_frame(self.current_frame_idx)
        self.refresh_frame()

    def _fmt_time(self, f_idx: int) -> str:
        sec = f_idx / max(1.0, self.media.fps)
        return f"{int(sec // 60):02d}:{sec % 60:04.1f}"

    def _get_or_build_plan(self, kf: Keyframe) -> Optional[dict]:
        key = (kf.frame_idx, kf.detail, self.media.paper_style)
        if key in self.plan_cache:
            self.plan_cache.move_to_end(key)
            return self.plan_cache[key]
        base = self.media.read_frame(kf.frame_idx)
        if base is None:
            return None
        plan = WhiteboardEngine.prepare_sketch_plan(base, kf.detail, self.media.paper_style)
        self.plan_cache[key] = plan
        if len(self.plan_cache) > 24:
            self.plan_cache.popitem(last=False)
        return plan

    def refresh_frame(self):
        if self.media.source_type == "none":
            self.stage.show_empty()
            return
        frame = self.media.read_frame(self.current_frame_idx)
        if frame is None:
            return

        if self.chk_live_fx.isChecked():
            default_hand = self.hand_map.get(self.active_hand_id)
            if default_hand is None and self.presets:
                default_hand = self.hand_map.get(self.presets[0].id)
            text_hand = (default_hand, self.active_tip_x, self.active_tip_y, self.active_hand_scale)
            frame = compose_frame(
                frame, self.current_frame_idx, self.media.fps, self.keyframes, {},
                self.hand_map, default_hand, self.texts, self._text_renderer,
                text_hand, self._preview_session, plan_getter=self._get_or_build_plan,
            )

        t_sec = self.current_frame_idx / max(1.0, self.media.fps)
        self.stage.show_frame(frame, texts=self.texts, t_sec=t_sec)
        self.lbl_time.setText(f"{self._fmt_time(self.current_frame_idx)} / {self._fmt_time(self.media.total_frames)}")

    # ==========================================================
    # TƯƠNG TÁC TIMELINE ĐA TRACK (KÉO THẢ CAPCUT, TRIM, TÁCH)
    # ==========================================================
    def _on_tl_clip_selected(self, idx: int):
        if 0 <= idx < self.list_slides.count():
            self.list_slides.setCurrentRow(idx)
        if 0 <= idx < len(self.keyframes):
            self.list_kf.setCurrentRow(idx)

    def _on_tl_clip_reordered(self, old_idx: int, new_idx: int):
        if self.media.source_type != "images":
            return
        n = len(self.media.image_clips)
        if not (0 <= old_idx < n and 0 <= new_idx < n and old_idx != new_idx):
            return
        self._push_undo()
        starts = self.media.move_clip(old_idx, new_idx)
        if old_idx < len(self.keyframes) and new_idx < len(self.keyframes):
            kf = self.keyframes.pop(old_idx)
            self.keyframes.insert(new_idx, kf)
        for i, sf in enumerate(starts):
            if i < len(self.keyframes):
                self.keyframes[i].frame_idx = sf
        self.scenes = list(starts)
        self.plan_cache.clear()
        self._preview_session.clear()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self.list_kf.setCurrentRow(new_idx)
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    def _on_tl_clip_trimmed(self, idx: int, new_dur: float):
        if self.media.source_type != "images" or not (0 <= idx < len(self.media.image_clips)):
            return
        starts = self.media.update_clip_duration(idx, new_dur)
        if idx < len(self.keyframes):
            self.keyframes[idx].duration_sec = new_dur
        for i, sf in enumerate(starts):
            if i < len(self.keyframes):
                self.keyframes[i].frame_idx = sf
        self.scenes = list(starts)
        self._preview_session.clear()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_timeline()
        self._update_project_badge()
        self.refresh_frame()

    def _on_tl_kf_selected(self, idx: int):
        if 0 <= idx < len(self.keyframes):
            self.list_kf.setCurrentRow(idx)
            self.tabs.setCurrentIndex(1)

    def _on_tl_kf_moved(self, idx: int, new_frame: int):
        if 0 <= idx < len(self.keyframes):
            self.keyframes[idx].frame_idx = max(0, min(self.media.total_frames - 1, new_frame))
            self._preview_session.clear()
            self._refresh_kf_list()
            self._refresh_timeline()
            self.refresh_frame()

    def _on_tl_kf_trimmed(self, idx: int, new_dur: float):
        if 0 <= idx < len(self.keyframes):
            self.keyframes[idx].duration_sec = new_dur
            self._preview_session.clear()
            self._refresh_kf_list()
            self._refresh_timeline()
            self.refresh_frame()

    def _on_tl_text_selected(self, idx: int):
        if 0 <= idx < len(self.texts):
            self.list_texts.setCurrentRow(idx)
            self.tabs.setCurrentIndex(2)

    def _on_tl_text_moved(self, idx: int, new_start: float):
        if 0 <= idx < len(self.texts):
            it = self.texts[idx]
            if it.end_sec >= 0:
                span = max(0.5, it.end_sec - it.start_sec)
                it.end_sec = new_start + span
            it.start_sec = new_start
            self._text_renderer.clear()
            self._refresh_text_list()
            self._on_list_select_text(idx)
            self._refresh_timeline()
            self.refresh_frame()

    def _on_tl_text_trimmed(self, idx: int, start_s: float, end_s: float):
        if 0 <= idx < len(self.texts):
            it = self.texts[idx]
            it.start_sec = start_s
            it.end_sec = end_s
            self._text_renderer.clear()
            self._refresh_text_list()
            self._on_list_select_text(idx)
            self._refresh_timeline()
            self.refresh_frame()

    def _on_tl_voice_moved(self, new_start: float):
        self.audio.voice_start_sec = new_start
        self.spn_voice_start.blockSignals(True)
        self.spn_voice_start.setValue(new_start)
        self.spn_voice_start.blockSignals(False)
        self._refresh_timeline()

    def _on_tl_drag_finished(self):
        self._push_undo()
        self._mark_dirty()

    def split_at_playhead(self):
        """Tách Keyframe vẽ tay hoặc Chữ viết tay tại vị trí đầu đọc."""
        if self.media.source_type == "none":
            return
        t_sec = self.current_frame_idx / max(1.0, self.media.fps)
        # Ưu tiên tách Chữ đang chọn nếu đầu đọc nằm giữa chữ
        ti = self.list_texts.currentRow()
        if 0 <= ti < len(self.texts):
            it = self.texts[ti]
            end_s = (self.media.total_frames / self.media.fps) if it.end_sec < 0 else it.end_sec
            if it.start_sec + 0.3 < t_sec < end_s - 0.3:
                self._push_undo()
                clone = copy.deepcopy(it)
                clone.id = TextItem().id
                clone.start_sec = round(t_sec, 1)
                clone.end_sec = it.end_sec
                it.end_sec = round(t_sec, 1)
                self.texts.insert(ti + 1, clone)
                self._text_renderer.clear()
                self._refresh_text_list()
                self._refresh_timeline()
                self.refresh_frame()
                self._mark_dirty()
                return

        # Tách Keyframe V2 tại đầu đọc
        for i, kf in enumerate(self.keyframes):
            s_f = kf.frame_idx
            e_f = s_f + int(round(kf.duration_sec * self.media.fps))
            if s_f + 10 < self.current_frame_idx < e_f - 10:
                self._push_undo()
                left_dur = (self.current_frame_idx - s_f) / self.media.fps
                right_dur = (e_f - self.current_frame_idx) / self.media.fps
                kf.duration_sec = round(max(1.0, left_dur), 1)
                right_kf = copy.deepcopy(kf)
                right_kf.frame_idx = self.current_frame_idx
                right_kf.duration_sec = round(max(1.0, right_dur), 1)
                self.keyframes.insert(i + 1, right_kf)
                self._preview_session.clear()
                self._refresh_kf_list()
                self._refresh_timeline()
                self.refresh_frame()
                self._mark_dirty()
                return

    def _on_canvas_text_dragged(self, idx: int, nx: float, ny: float):
        if 0 <= idx < len(self.texts):
            self.texts[idx].x = nx
            self.texts[idx].y = ny
            self._block_text_signals(True)
            self.list_texts.setCurrentRow(idx)
            self.sld_txt_x.setValue(int(round(nx * 100)))
            self.sld_txt_y.setValue(int(round(ny * 100)))
            self._block_text_signals(False)
            self.refresh_frame()

    def _on_canvas_text_drag_finished(self, idx: int, nx: float, ny: float):
        self._push_undo()
        self._mark_dirty()

    # ==========================================================
    # KEYFRAME & CẢNH
    # ==========================================================
    def analyze_scenes(self):
        if self.media.source_type == "none":
            QMessageBox.information(self, tr("dlg_info"), tr("msg_need_media"))
            return
        self.btn_scan_scenes.setEnabled(False)
        self.analyzer = SceneAnalyzerThread(self.media)
        self.analyzer.finished_scenes.connect(self._on_scenes_done)
        self.analyzer.start()

    def _on_scenes_done(self, scenes: list):
        self.scenes = scenes
        self.btn_scan_scenes.setEnabled(True)
        self._refresh_timeline()
        QMessageBox.information(self, tr("dlg_done"), tr("msg_scenes_found", n=len(scenes)))

    def auto_apply_scene_keys(self):
        if not self.scenes:
            if self.media.source_type == "images":
                self.scenes = self.media.get_clip_starts()
            else:
                QMessageBox.information(self, tr("dlg_info"), tr("msg_need_scan"))
                return
        self._push_undo()
        cur_mode = self._get_checked_mode()
        cur_easing = str(self.cmb_easing.currentData() or "ease")
        self.keyframes = [
            Keyframe(
                frame_idx=s, duration_sec=self.spn_dur.value(), mode=cur_mode,
                detail=self.sld_detail.value(), hand_scale=self.active_hand_scale,
                tip_x=self.active_tip_x, tip_y=self.active_tip_y,
                hand_id=self.active_hand_id, easing=cur_easing,
                enable_shadow=self.chk_shadow.isChecked(), enable_tilt=self.chk_tilt.isChecked(),
            )
            for s in self.scenes
        ]
        self._preview_session.clear()
        self._refresh_kf_list()
        if self.keyframes:
            self.list_kf.setCurrentRow(0)
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    def add_keyframe_at_current(self):
        if self.media.source_type == "none":
            return
        self._push_undo()
        new_kf = Keyframe(
            frame_idx=self.current_frame_idx, duration_sec=self.spn_dur.value(),
            mode=self._get_checked_mode(), detail=self.sld_detail.value(),
            hand_scale=self.active_hand_scale, tip_x=self.active_tip_x, tip_y=self.active_tip_y,
            hand_id=self.active_hand_id, easing=str(self.cmb_easing.currentData() or "ease"),
            enable_shadow=self.chk_shadow.isChecked(), enable_tilt=self.chk_tilt.isChecked(),
        )
        self.keyframes.append(new_kf)
        self.keyframes.sort(key=lambda k: k.frame_idx)
        idx = self.keyframes.index(new_kf)
        self._preview_session.clear()
        self._refresh_kf_list()
        self.list_kf.setCurrentRow(idx)
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    def delete_selected_kf(self):
        row = self.list_kf.currentRow()
        if 0 <= row < len(self.keyframes):
            self._push_undo()
            self.keyframes.pop(row)
            self._preview_session.clear()
            self._refresh_kf_list()
            self._refresh_timeline()
            self.refresh_frame()
            self._mark_dirty()

    def _refresh_kf_list(self):
        cur = self.list_kf.currentRow()
        self.list_kf.blockSignals(True)
        self.list_kf.clear()
        for i, kf in enumerate(self.keyframes):
            mode_label = tr(f"mode_{normalize_mode(kf.mode)}").strip()
            self.list_kf.addItem(QListWidgetItem(f"#{i + 1} · {self._fmt_time(kf.frame_idx)} · {mode_label} ({kf.duration_sec:.1f}s)"))
        if 0 <= cur < len(self.keyframes):
            self.list_kf.setCurrentRow(cur)
        self.list_kf.blockSignals(False)

    def _refresh_timeline(self):
        clips_meta = [(os.path.basename(c.path), c.duration_sec) for c in self.media.image_clips]
        self.timeline.set_data(
            self.media.total_frames, self.media.fps, self.media.source_type,
            clips_meta, self.keyframes, self.texts, self.scenes, self.audio,
            selected_kf_idx=self.list_kf.currentRow(),
            selected_text_idx=self.list_texts.currentRow(),
        )

    def _on_list_select_kf(self, row: int):
        self.timeline.set_selected_kf_idx(row)
        if not (0 <= row < len(self.keyframes)):
            return
        kf = self.keyframes[row]
        self._block_inspector_signals(True)
        m_id = normalize_mode(kf.mode)
        if m_id in self.mode_buttons:
            self.mode_buttons[m_id].setChecked(True)
        self.spn_dur.setValue(kf.duration_sec)
        self.sld_detail.setValue(kf.detail)
        self.lbl_detail_val.setText(f"{kf.detail}%")
        e_id = normalize_easing(kf.easing)
        ei = self.cmb_easing.findData(e_id)
        if ei >= 0:
            self.cmb_easing.setCurrentIndex(ei)
        self.chk_shadow.setChecked(kf.enable_shadow)
        self.chk_tilt.setChecked(kf.enable_tilt)

        self.active_hand_id = kf.hand_id
        self.active_tip_x = kf.tip_x
        self.active_tip_y = kf.tip_y
        self.active_hand_scale = kf.hand_scale
        self.sld_scale.setValue(int(round(kf.hand_scale * 100)))
        self.lbl_scale_val.setText(f"{int(round(kf.hand_scale * 100))}%")
        self.hand_gallery.set_selected_id(kf.hand_id)
        self._sync_hand_inspector()
        self._block_inspector_signals(False)

        dur_f = max(1, int(round(kf.duration_sec * self.media.fps)))
        if not (kf.frame_idx <= self.current_frame_idx < kf.frame_idx + dur_f):
            self.seek_to(kf.frame_idx + int(round(dur_f * 0.42)))

    def _block_inspector_signals(self, block: bool):
        for w in (self.spn_dur, self.sld_detail, self.cmb_easing, self.chk_shadow, self.chk_tilt, self.sld_scale):
            w.blockSignals(block)

    def _get_checked_mode(self) -> str:
        for mode, btn in self.mode_buttons.items():
            if btn.isChecked():
                return mode
        return MODE_LINE_COLOR

    def _on_mode_btn_clicked(self, mode: str):
        self.mode_buttons[mode].setChecked(True)
        self._on_kf_param_changed()

    def _on_detail_slider_changed(self, val: int):
        self.lbl_detail_val.setText(f"{val}%")
        row = self.list_kf.currentRow()
        if 0 <= row < len(self.keyframes):
            self.keyframes[row].detail = val
            self._preview_session.clear()
            self._detail_debounce.start(75)
            self._mark_dirty()

    def _on_kf_param_changed(self):
        row = self.list_kf.currentRow()
        if not (0 <= row < len(self.keyframes)):
            return
        self._push_undo()
        kf = self.keyframes[row]
        new_dur = self.spn_dur.value()
        kf.mode = self._get_checked_mode()
        kf.duration_sec = new_dur
        kf.detail = self.sld_detail.value()
        kf.easing = str(self.cmb_easing.currentData() or "ease")
        kf.enable_shadow = self.chk_shadow.isChecked()
        kf.enable_tilt = self.chk_tilt.isChecked()

        if self.media.source_type == "images" and row < len(self.media.image_clips):
            starts = self.media.update_clip_duration(row, new_dur)
            for i, sf in enumerate(starts):
                if i < len(self.keyframes):
                    self.keyframes[i].frame_idx = sf
            self.scenes = list(starts)
            self._refresh_slide_list()
            self._update_project_badge()

        self._preview_session.clear()
        self._refresh_kf_list()
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    def _apply_effect_to_all_kfs(self):
        if not self.keyframes:
            return
        self._push_undo()
        mode = self._get_checked_mode()
        dur = self.spn_dur.value()
        detail = self.sld_detail.value()
        easing = str(self.cmb_easing.currentData() or "ease")
        sh, tilt = self.chk_shadow.isChecked(), self.chk_tilt.isChecked()

        for i, kf in enumerate(self.keyframes):
            kf.mode, kf.duration_sec, kf.detail = mode, dur, detail
            kf.easing, kf.enable_shadow, kf.enable_tilt = easing, sh, tilt
            if self.media.source_type == "images" and i < len(self.media.image_clips):
                self.media.image_clips[i].duration_sec = dur

        if self.media.source_type == "images":
            self.media._rebuild_clip_ranges()
            starts = self.media.get_clip_starts()
            for i, sf in enumerate(starts):
                if i < len(self.keyframes):
                    self.keyframes[i].frame_idx = sf
            self.scenes = list(starts)
            self._refresh_slide_list()
            self._update_project_badge()

        self._preview_session.clear()
        self._refresh_kf_list()
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    # ==========================================================
    # CHỮ VIẾT TAY
    # ==========================================================
    def add_text_item(self):
        self._push_undo()
        cur_sec = self.current_frame_idx / max(1.0, self.media.fps)
        item = TextItem(
            text=tr("sample_text"), x=0.5, y=0.15, font="pangolin", size=64,
            color=self._active_text_color, start_sec=round(cur_sec, 1),
            write_sec=2.0, end_sec=-1.0,
        )
        self.texts.append(item)
        self._refresh_text_list()
        self.list_texts.setCurrentRow(len(self.texts) - 1)
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    def delete_selected_text(self):
        row = self.list_texts.currentRow()
        if 0 <= row < len(self.texts):
            self._push_undo()
            self.texts.pop(row)
            self._text_renderer.clear()
            self._refresh_text_list()
            self._refresh_timeline()
            self.refresh_frame()
            self._mark_dirty()

    def _refresh_text_list(self):
        cur = self.list_texts.currentRow()
        self.list_texts.blockSignals(True)
        self.list_texts.clear()
        for i, it in enumerate(self.texts):
            preview = (it.text or "").replace("\n", " ")[:22]
            self.list_texts.addItem(f"T{i + 1} · {it.start_sec:.1f}s · {preview}")
        if 0 <= cur < len(self.texts):
            self.list_texts.setCurrentRow(cur)
        self.list_texts.blockSignals(False)

    def _on_list_select_text(self, row: int):
        self.timeline.set_selected_text_idx(row)
        if not (0 <= row < len(self.texts)):
            return
        it = self.texts[row]
        self._block_text_signals(True)
        self.txt_edit.setPlainText(it.text)
        fi = self.cmb_font.findData(it.font)
        if fi >= 0:
            self.cmb_font.setCurrentIndex(fi)
        self.sld_txt_size.setValue(it.size)
        self.lbl_txt_size_val.setText(f"{it.size}px")
        self._active_text_color = it.color
        for cid, btn in self.color_btns.items():
            btn.setChecked(cid == it.color)
        self.sld_txt_x.setValue(int(round(it.x * 100)))
        self.sld_txt_y.setValue(int(round(it.y * 100)))
        self.spn_txt_start.setValue(it.start_sec)
        self.spn_txt_write.setValue(it.write_sec)
        forever = it.end_sec < 0
        self.chk_txt_forever.setChecked(forever)
        self.spn_txt_end.setEnabled(not forever)
        if not forever:
            self.spn_txt_end.setValue(it.end_sec)
        self._block_text_signals(False)

    def _block_text_signals(self, block: bool):
        for w in (
            self.txt_edit, self.cmb_font, self.sld_txt_size, self.sld_txt_x,
            self.sld_txt_y, self.spn_txt_start, self.spn_txt_write,
            self.chk_txt_forever, self.spn_txt_end,
        ):
            w.blockSignals(block)

    def _on_pick_text_color(self, cid: str):
        self._active_text_color = cid
        for k, btn in self.color_btns.items():
            btn.setChecked(k == cid)
        self._on_text_param_changed()

    def _set_text_pos_preset(self, x: float, y: float):
        self._block_text_signals(True)
        self.sld_txt_x.setValue(int(round(x * 100)))
        self.sld_txt_y.setValue(int(round(y * 100)))
        self._block_text_signals(False)
        self._on_text_param_changed()

    def _on_text_param_changed(self):
        self.lbl_txt_size_val.setText(f"{self.sld_txt_size.value()}px")
        self.spn_txt_end.setEnabled(not self.chk_txt_forever.isChecked())
        row = self.list_texts.currentRow()
        if not (0 <= row < len(self.texts)):
            return
        it = self.texts[row]
        it.text = self.txt_edit.toPlainText()
        it.font = str(self.cmb_font.currentData() or "pangolin")
        it.size = self.sld_txt_size.value()
        it.color = self._active_text_color
        it.x = self.sld_txt_x.value() / 100.0
        it.y = self.sld_txt_y.value() / 100.0
        it.start_sec = self.spn_txt_start.value()
        it.write_sec = self.spn_txt_write.value()
        it.end_sec = -1.0 if self.chk_txt_forever.isChecked() else max(it.start_sec + 0.5, self.spn_txt_end.value())
        self._refresh_text_list()
        self._refresh_timeline()
        self.refresh_frame()
        self._mark_dirty()

    # ==========================================================
    # MẪU BÀN TAY 2D
    # ==========================================================
    def _on_select_hand_preset(self, preset_id: str):
        preset = next((p for p in self.presets if p.id == preset_id), None)
        if preset is None:
            return
        self.active_hand_id = preset.id
        self.active_tip_x = preset.tip_x
        self.active_tip_y = preset.tip_y
        self.active_hand_scale = preset.default_scale

        self._block_inspector_signals(True)
        self.sld_scale.setValue(int(round(preset.default_scale * 100)))
        self.lbl_scale_val.setText(f"{int(round(preset.default_scale * 100))}%")
        self._block_inspector_signals(False)
        self._sync_hand_inspector()
        self._apply_hand_to_keyframes()

    def _on_scale_slider_changed(self, val: int):
        self.lbl_scale_val.setText(f"{val}%")
        self.active_hand_scale = val / 100.0
        self._apply_hand_to_keyframes()

    def _on_tip_picked(self, tx: int, ty: int):
        self.active_tip_x, self.active_tip_y = tx, ty
        self.lbl_tip_coords.setText(f"{tr('lbl_tip_coords')} ({tx}, {ty})")
        self._apply_hand_to_keyframes()

    def _auto_detect_current_tip(self):
        bgra = self.hand_map.get(self.active_hand_id)
        if bgra is None:
            return
        self.active_tip_x, self.active_tip_y = detect_pen_tip(bgra)
        self._sync_hand_inspector()
        self._apply_hand_to_keyframes()

    def _sync_hand_inspector(self):
        self.tip_picker.set_hand(self.hand_map.get(self.active_hand_id), self.active_tip_x, self.active_tip_y)
        self.lbl_tip_coords.setText(f"{tr('lbl_tip_coords')} ({self.active_tip_x}, {self.active_tip_y})")

    def _apply_hand_to_keyframes(self):
        if self.chk_hand_apply_all.isChecked():
            for kf in self.keyframes:
                kf.hand_id = self.active_hand_id
                kf.tip_x = self.active_tip_x
                kf.tip_y = self.active_tip_y
                kf.hand_scale = self.active_hand_scale
        else:
            row = self.list_kf.currentRow()
            if 0 <= row < len(self.keyframes):
                kf = self.keyframes[row]
                kf.hand_id = self.active_hand_id
                kf.tip_x = self.active_tip_x
                kf.tip_y = self.active_tip_y
                kf.hand_scale = self.active_hand_scale
        self.refresh_frame()
        self._mark_dirty()

    def load_custom_hand(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_upload_hand"), "", "Images (*.png *.jpg *.jpeg *.webp)")
        if not path:
            return
        raw = imread_unicode(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            QMessageBox.warning(self, tr("dlg_err"), tr("msg_open_fail"))
            return
        bgra = trim_and_pad_hand(remove_solid_background(raw, tolerance=36.0, feather=16.0), target_max_dim=560, pad=18)
        tx, ty = detect_pen_tip(bgra)
        custom_id = f"custom_{len(self.presets) + 1}"
        preset = HandPreset(
            id=custom_id, name=os.path.splitext(os.path.basename(path))[0][:18],
            category="Custom", filename="", tip_x=tx, tip_y=ty, default_scale=0.65,
        )
        self.presets.append(preset)
        self.custom_hands.append((preset, bgra))
        self.hand_map[custom_id] = bgra
        self.hand_gallery.set_presets(self.presets, self.hand_map, custom_id)
        self._on_select_hand_preset(custom_id)

    # ==========================================================
    # NHẠC NỀN, GIỌNG ĐỌC & WAVEFORM
    # ==========================================================
    def _pick_music(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_choose_music"), "", "Audio (*.mp3 *.wav *.m4a *.aac *.ogg)")
        if path:
            self._push_undo()
            self.audio.music_path = path
            self._refresh_audio_labels()
            self._refresh_timeline()
            self._mark_dirty()

    def _clear_music(self):
        self._push_undo()
        self.audio.music_path = ""
        self._refresh_audio_labels()
        self._refresh_timeline()
        self._mark_dirty()

    def _pick_voice(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_choose_voice"), "", "Audio (*.mp3 *.wav *.m4a *.aac *.ogg)")
        if path:
            self._push_undo()
            self.audio.voice_path = path
            self._refresh_audio_labels()
            self._refresh_timeline()
            self._mark_dirty()

    def _clear_voice(self):
        self._push_undo()
        self.audio.voice_path = ""
        self._refresh_audio_labels()
        self._refresh_timeline()
        self._mark_dirty()

    def _on_audio_changed(self):
        self.audio.music_volume = self.sld_music_vol.value()
        self.lbl_music_vol.setText(f"{self.audio.music_volume}%")
        self.audio.music_loop = self.chk_music_loop.isChecked()
        self.audio.music_fade_out = self.chk_music_fade.isChecked()
        self.audio.voice_volume = self.sld_voice_vol.value()
        self.lbl_voice_vol.setText(f"{self.audio.voice_volume}%")
        self.audio.voice_start_sec = self.spn_voice_start.value()
        self.audio.duck_music = self.chk_duck.isChecked()
        self.audio.keep_original = self.chk_audio.isChecked()
        self._refresh_timeline()
        self._mark_dirty()

    def _refresh_audio_labels(self):
        m_peaks = v_peaks = None
        m_dur, v_dur = 10.0, 3.0
        if self.audio.has_music():
            dur = probe_duration(self.audio.music_path)
            if dur:
                m_dur = dur
            m_peaks = extract_waveform_peaks(self.audio.music_path, 220)
            self.lbl_music_file.setText(f"🎵 {os.path.basename(self.audio.music_path)} ({m_dur:.1f}s)")
        else:
            self.lbl_music_file.setText(tr("no_file"))

        if self.audio.has_voice():
            dur = probe_duration(self.audio.voice_path)
            if dur:
                v_dur = dur
            v_peaks = extract_waveform_peaks(self.audio.voice_path, 180)
            self.lbl_voice_file.setText(f"🎙 {os.path.basename(self.audio.voice_path)} ({v_dur:.1f}s)")
        else:
            self.lbl_voice_file.setText(tr("no_file"))

        self.timeline.set_waveforms(m_peaks, m_dur, v_peaks, v_dur)

    # ==========================================================
    # LƯU & MỞ DỰ ÁN (.wbproj)
    # ==========================================================
    def save_project_dialog(self) -> bool:
        path = self.project_path
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, tr("btn_save_proj"), f"project{PROJECT_EXT}", f"Whiteboard Project (*{PROJECT_EXT})"
            )
        if not path:
            return False
        if not path.lower().endswith(PROJECT_EXT):
            path += PROJECT_EXT
        state = {
            "source_type": self.media.source_type,
            "video_path": self.media.video_path,
            "clips": [(c.path, c.duration_sec) for c in self.media.image_clips],
            "paper_style": self.media.paper_style,
            "resolution_key": self.media.resolution_key,
            "keyframes": self.keyframes,
            "texts": self.texts,
            "audio": self.audio,
            "hand": {
                "id": self.active_hand_id, "tip_x": self.active_tip_x,
                "tip_y": self.active_tip_y, "scale": self.active_hand_scale,
            },
            "custom_hands": self.custom_hands,
            "scenes": self.scenes,
        }
        try:
            save_project(path, state)
            self.project_path = path
            self._mark_dirty(False)
            QMessageBox.information(self, tr("dlg_done"), tr("msg_proj_saved", path=path))
            return True
        except Exception as e:
            QMessageBox.critical(self, tr("dlg_err"), str(e))
            return False

    def open_project_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_open_proj"), "", f"Whiteboard Project (*{PROJECT_EXT})")
        if path:
            self.load_project_file(path)

    def load_project_file(self, path: str):
        if self.is_playing:
            self.toggle_play()
        try:
            state, missing = load_project(path)
        except Exception as e:
            QMessageBox.critical(self, tr("dlg_err"), f"{tr('msg_open_fail')}\n{e}")
            return

        self.history.clear()
        self.media.reset()
        self.plan_cache.clear()
        self._preview_session.clear()
        self._text_renderer.clear()
        self.media.set_paper_and_resolution(state["paper_style"], state["resolution_key"])

        for preset, bgra in state.get("custom_hands", []):
            self.custom_hands.append((preset, bgra))
            self.presets = [p for p in self.presets if p.id != preset.id] + [preset]
            self.hand_map[preset.id] = bgra
        if state.get("custom_hands"):
            self.hand_gallery.set_presets(self.presets, self.hand_map, self.active_hand_id)

        if state["source_type"] == "images" and state["clips"]:
            for p_img, dur in state["clips"]:
                self.media.add_images([p_img], sec_each=dur)
            self.cmb_res.setEnabled(True)
        elif state["source_type"] == "video" and state["video_path"]:
            self.media.load_video(state["video_path"])
            self.cmb_res.setEnabled(False)

        self.keyframes = state["keyframes"]
        self.texts = state["texts"]
        self.audio = state["audio"]
        self.scenes = state["scenes"]

        h_info = state.get("hand") or {}
        if h_info.get("id") in self.hand_map:
            self.active_hand_id = h_info["id"]
            self.active_tip_x = int(h_info.get("tip_x", self.active_tip_x))
            self.active_tip_y = int(h_info.get("tip_y", self.active_tip_y))
            self.active_hand_scale = float(h_info.get("scale", self.active_hand_scale))
            self.hand_gallery.set_selected_id(self.active_hand_id)

        pi = self.cmb_paper.findData(self.media.paper_style)
        if pi >= 0:
            self.cmb_paper.setCurrentIndex(pi)
        ri = self.cmb_res.findData(self.media.resolution_key)
        if ri >= 0:
            self.cmb_res.setCurrentIndex(ri)

        self.sld_music_vol.setValue(self.audio.music_volume)
        self.chk_music_loop.setChecked(self.audio.music_loop)
        self.chk_music_fade.setChecked(self.audio.music_fade_out)
        self.sld_voice_vol.setValue(self.audio.voice_volume)
        self.spn_voice_start.setValue(self.audio.voice_start_sec)
        self.chk_duck.setChecked(self.audio.duck_music)
        self.chk_audio.setChecked(self.audio.keep_original)

        self.project_path = path
        self._refresh_audio_labels()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_text_list()
        if self.keyframes:
            self.list_kf.setCurrentRow(0)
        if self.texts:
            self.list_texts.setCurrentRow(0)
        self._sync_hand_inspector()
        self._refresh_timeline()
        self._update_project_badge()
        self._update_undo_buttons()
        self._mark_dirty(False)
        self.seek_to(0)

        if missing:
            QMessageBox.warning(self, tr("dlg_info"), tr("msg_proj_missing", files="\n".join(missing)))

    def closeEvent(self, e):
        if self.is_dirty:
            ans = QMessageBox.question(
                self, tr("dlg_info"), tr("msg_unsaved"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel
            )
            if ans == QMessageBox.StandardButton.Cancel:
                e.ignore()
                return
            if ans == QMessageBox.StandardButton.Yes and not self.save_project_dialog():
                e.ignore()
                return
        e.accept()

    # ==========================================================
    # XUẤT VIDEO MP4 (QUA MODAL DIALOG GỌN SẠCH)
    # ==========================================================
    def open_export_dialog(self):
        if self.media.source_type == "none":
            QMessageBox.information(self, tr("dlg_info"), tr("msg_need_media"))
            return
        if self.is_playing:
            self.toggle_play()

        dlg = ExportDialog(self, "whiteboard_output.mp4", is_video=(self.media.source_type == "video"))
        self._export_dlg = dlg
        dlg.btn_start.clicked.connect(self._start_export_from_dialog)
        dlg.btn_cancel.clicked.connect(self._cancel_export)
        dlg.exec()
        self._export_dlg = None

    def _start_export_from_dialog(self):
        dlg = self._export_dlg
        if dlg is None:
            return
        dlg.set_running(True)
        dlg.progress.setValue(0)
        crf = int(dlg.cmb_quality.currentData() or 20)
        default_hand = self.hand_map.get(self.active_hand_id)
        text_hand = (default_hand, self.active_tip_x, self.active_tip_y, self.active_hand_scale)
        keep_orig = dlg.chk_orig_audio.isChecked() and self.chk_audio.isChecked()

        self.exporter = ExportThread(
            self.media, dlg.output_path, self.keyframes, self.hand_map, default_hand,
            keep_audio=keep_orig, quality_crf=crf,
            texts=self.texts, audio=self.audio, text_hand=text_hand,
        )
        self.exporter.progress.connect(dlg.progress.setValue)
        self.exporter.status_text.connect(dlg.lbl_status.setText)
        self.exporter.done.connect(dlg.on_finished)
        self.exporter.start()

    def _cancel_export(self):
        if self.exporter is not None:
            self.exporter.cancel()
