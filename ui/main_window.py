import os
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSlider, QTabWidget, QTextEdit, QVBoxLayout, QWidget
)

from core.audio import AudioSettings, probe_duration
from core.engine import (
    DRAW_MODES, Keyframe, MODE_LINE_COLOR, WhiteboardEngine,
    normalize_easing, normalize_mode
)
from core.hand_tools import (
    HandPreset, detect_pen_tip, imread_unicode,
    load_hand_presets, remove_solid_background, trim_and_pad_hand
)
from core.i18n import get_lang, set_lang, tr
from core.media import CANVAS_RESOLUTIONS, PAPER_STYLES, MediaProvider
from core.project import PROJECT_EXT, load_project, save_project
from core.text_writer import TEXT_COLORS, TEXT_FONTS, TextItem, TextRenderer
from core.workers import ExportThread, SceneAnalyzerThread, compose_frame
from ui.styles import STUDIO_QSS
from ui.widgets import (
    HandGalleryWidget, HandTipPickerWidget, IMAGE_EXTS,
    PROJECT_EXTS, PreviewStageWidget, TimelineWidget, VIDEO_EXTS
)


class WhiteboardStudioWindow(QMainWindow):
    def __init__(self, assets_dir: str):
        super().__init__()
        self.assets_dir = assets_dir
        self.hands_dir = os.path.join(assets_dir, "hands")

        self.resize(1380, 850)
        self.setMinimumSize(1120, 700)
        self.setStyleSheet(STUDIO_QSS)

        self.media = MediaProvider()
        self.current_frame_idx = 0
        self.is_playing = False
        self.scenes: List[int] = []
        self.keyframes: List[Keyframe] = []
        self.texts: List[TextItem] = []
        self.audio = AudioSettings()
        self.project_path: Optional[str] = None
        self.is_dirty: bool = False

        self.plan_cache: OrderedDict[Tuple[int, int, str], dict] = OrderedDict()
        self._preview_session: dict = {}
        self._text_renderer = TextRenderer()

        self.presets: List[HandPreset] = []
        self.custom_hands: List[Tuple[HandPreset, np.ndarray]] = []
        self.hand_map: Dict[str, np.ndarray] = {}
        self.active_hand_id: str = "marker_vector"
        self.active_tip_x: int = 20
        self.active_tip_y: int = 69
        self.active_hand_scale: float = 0.65

        self.analyzer: Optional[SceneAnalyzerThread] = None
        self.exporter: Optional[ExportThread] = None

        self._load_preset_hands()
        self._init_timers()
        self._build_ui()
        self._bind_shortcuts()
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
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected_kf)
        QShortcut(QKeySequence(Qt.Key.Key_Left), self, activated=lambda: self._step_frame(-1))
        QShortcut(QKeySequence(Qt.Key.Key_Right), self, activated=lambda: self._step_frame(1))
        QShortcut(QKeySequence("Shift+Left"), self, activated=lambda: self._step_frame(-10))
        QShortcut(QKeySequence("Shift+Right"), self, activated=lambda: self._step_frame(10))
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_project_dialog)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.open_project_dialog)

    def _mark_dirty(self, dirty: bool = True):
        self.is_dirty = dirty
        self._update_window_title()

    def _update_window_title(self):
        base = tr("app_title")
        name = os.path.basename(self.project_path) if self.project_path else ""
        star = " *" if self.is_dirty else ""
        self.setWindowTitle(f"{base} — {name}{star}" if name else f"{base}{star}")

    # ==========================================================
    # XÂY DỰNG GIAO DIỆN
    # ==========================================================
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ----- 1. TOP TOOLBAR -----
        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(52)
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(12, 6, 12, 6)
        tb.setSpacing(8)

        self.lbl_brand = QLabel()
        self.lbl_brand.setObjectName("AppBrand")
        tb.addWidget(self.lbl_brand)

        self.btn_open_proj = QPushButton()
        self.btn_open_proj.clicked.connect(self.open_project_dialog)
        self.btn_save_proj = QPushButton()
        self.btn_save_proj.clicked.connect(self.save_project_dialog)
        tb.addWidget(self.btn_open_proj)
        tb.addWidget(self.btn_save_proj)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.Shape.VLine)
        sep1.setStyleSheet("color: #283044;")
        tb.addWidget(sep1)

        self.btn_open_i = QPushButton()
        self.btn_open_i.setObjectName("primary")
        self.btn_open_i.clicked.connect(self.add_images_dialog)
        self.btn_open_v = QPushButton()
        self.btn_open_v.clicked.connect(self.load_video_dialog)
        tb.addWidget(self.btn_open_i)
        tb.addWidget(self.btn_open_v)

        self.btn_scan_scenes = QPushButton()
        self.btn_scan_scenes.clicked.connect(self.analyze_scenes)
        self.btn_auto_keys = QPushButton()
        self.btn_auto_keys.clicked.connect(self.auto_apply_scene_keys)
        tb.addWidget(self.btn_scan_scenes)
        tb.addWidget(self.btn_auto_keys)

        tb.addStretch()

        self.lbl_status_pill = QLabel()
        self.lbl_status_pill.setObjectName("StatusPill")
        tb.addWidget(self.lbl_status_pill)

        self.btn_lang = QPushButton("🇻🇳 VI")
        self.btn_lang.setObjectName("langBtn")
        self.btn_lang.clicked.connect(self._toggle_language)
        tb.addWidget(self.btn_lang)

        self.btn_top_export = QPushButton()
        self.btn_top_export.setObjectName("success")
        self.btn_top_export.clicked.connect(self.export_video)
        tb.addWidget(self.btn_top_export)

        outer.addWidget(topbar)

        # ----- 2. BODY -----
        body = QWidget()
        b_lay = QHBoxLayout(body)
        b_lay.setContentsMargins(0, 0, 0, 0)
        b_lay.setSpacing(0)

        left_col = QWidget()
        l_lay = QVBoxLayout(left_col)
        l_lay.setContentsMargins(12, 10, 12, 8)
        l_lay.setSpacing(8)

        self.stage = PreviewStageWidget()
        self.stage.files_dropped.connect(self._handle_dropped_files)
        self.stage.request_try_sample.connect(self.load_sample_project)
        self.stage.request_load_video.connect(self.load_video_dialog)
        self.stage.request_load_images.connect(self.add_images_dialog)
        self.stage.request_open_project.connect(self.open_project_dialog)
        l_lay.addWidget(self.stage, stretch=1)

        # Transport
        transport = QFrame()
        transport.setObjectName("TransportBar")
        transport.setFixedHeight(44)
        tr_lay = QHBoxLayout(transport)
        tr_lay.setContentsMargins(10, 4, 10, 4)
        tr_lay.setSpacing(8)

        self.btn_prev = QPushButton("⏮")
        self.btn_prev.setFixedWidth(36)
        self.btn_prev.clicked.connect(lambda: self._step_frame(-1))

        self.btn_play = QPushButton()
        self.btn_play.setObjectName("primary")
        self.btn_play.setMinimumWidth(96)
        self.btn_play.clicked.connect(self.toggle_play)

        self.btn_next = QPushButton("⏭")
        self.btn_next.setFixedWidth(36)
        self.btn_next.clicked.connect(lambda: self._step_frame(1))

        self.lbl_time = QLabel("00:00.0 / 00:00.0")
        self.lbl_time.setFont(QFont("Consolas", 11))
        self.lbl_time.setStyleSheet("color: #CBD5E1; padding: 0 6px;")

        self.chk_live_fx = QCheckBox()
        self.chk_live_fx.setChecked(True)
        self.chk_live_fx.stateChanged.connect(self.refresh_frame)

        self.btn_add_key = QPushButton()
        self.btn_add_key.setObjectName("accent")
        self.btn_add_key.clicked.connect(self.add_keyframe_at_current)

        tr_lay.addWidget(self.btn_prev)
        tr_lay.addWidget(self.btn_play)
        tr_lay.addWidget(self.btn_next)
        tr_lay.addWidget(self.lbl_time)
        tr_lay.addStretch()
        tr_lay.addWidget(self.chk_live_fx)
        tr_lay.addWidget(self.btn_add_key)
        l_lay.addWidget(transport)

        self.timeline = TimelineWidget()
        self.timeline.seek_requested.connect(self.seek_to)
        self.timeline.keyframe_selected.connect(self._on_timeline_select_kf)
        self.timeline.keyframe_moved.connect(self._on_timeline_move_kf)
        self.timeline.text_selected.connect(self._on_timeline_select_text)
        l_lay.addWidget(self.timeline)

        self.lbl_legend = QLabel()
        self.lbl_legend.setStyleSheet("color: #64748B; font-size: 11px;")
        l_lay.addWidget(self.lbl_legend)

        # ----- INSPECTOR 4 TAB -----
        inspector = QFrame()
        inspector.setObjectName("InspectorPanel")
        inspector.setFixedWidth(404)
        ins_lay = QVBoxLayout(inspector)
        ins_lay.setContentsMargins(8, 8, 8, 8)
        ins_lay.setSpacing(6)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_effects(), "")
        self.tabs.addTab(self._build_tab_text(), "")
        self.tabs.addTab(self._build_tab_hands(), "")
        self.tabs.addTab(self._build_tab_export(), "")
        ins_lay.addWidget(self.tabs)

        b_lay.addWidget(left_col, stretch=1)
        b_lay.addWidget(inspector)
        outer.addWidget(body, stretch=1)

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        widget.setMaximumWidth(366)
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

    # ---------- TAB 1: CẢNH & VẼ ----------
    def _build_tab_effects(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        c_list, cl_lay, self.sec_kf_title = self._make_card()
        self.list_kf = QListWidget()
        self.list_kf.setMinimumHeight(105)
        self.list_kf.setMaximumHeight(140)
        self.list_kf.currentRowChanged.connect(self._on_list_select_kf)
        cl_lay.addWidget(self.list_kf)

        kf_btns = QHBoxLayout()
        self.b_add_kf = QPushButton()
        self.b_add_kf.clicked.connect(self.add_keyframe_at_current)
        self.b_slide_up = QPushButton()
        self.b_slide_up.clicked.connect(lambda: self._move_selected_slide(-1))
        self.b_slide_dn = QPushButton()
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
        form.setVerticalSpacing(9)
        form.setHorizontalSpacing(10)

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
        lay.addStretch()
        return self._wrap_scroll(page)

    # ---------- TAB 2: CHỮ VIẾT TAY ----------
    def _build_tab_text(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        c_list, cl_lay, self.sec_txt_list_title = self._make_card()
        self.list_texts = QListWidget()
        self.list_texts.setMinimumHeight(90)
        self.list_texts.setMaximumHeight(125)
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
        self.txt_edit.setFixedHeight(64)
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
            btn.setFixedSize(26, 26)
            btn.setCheckable(True)
            btn.setStyleSheet(
                f"QPushButton {{ background-color: rgb({r},{g},{b}); border: 2px solid #334155; border-radius: 13px; padding: 0; }}"
                f"QPushButton:checked {{ border: 3px solid #38BDF8; }}"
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

    # ---------- TAB 3: BÀN TAY 2D ----------
    def _build_tab_hands(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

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

    # ---------- TAB 4: ÂM THANH & XUẤT ----------
    def _build_tab_export(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(4, 6, 4, 8)
        lay.setSpacing(10)

        # Card 1: Nhạc nền & Giọng đọc
        c_aud, ca_lay, self.sec_audio_title = self._make_card()

        # Nhạc nền
        m_row = QHBoxLayout()
        self.lbl_music_row = QLabel()
        self.btn_pick_music = QPushButton()
        self.btn_pick_music.clicked.connect(self._pick_music)
        self.btn_clear_music = QPushButton()
        self.btn_clear_music.clicked.connect(self._clear_music)
        m_row.addWidget(self.lbl_music_row)
        m_row.addWidget(self.btn_pick_music, stretch=1)
        m_row.addWidget(self.btn_clear_music)
        ca_lay.addLayout(m_row)

        self.lbl_music_file = QLabel()
        self.lbl_music_file.setObjectName("MutedLabel")
        ca_lay.addWidget(self.lbl_music_file)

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
        ca_lay.addLayout(mv_row)

        self.chk_music_loop = QCheckBox()
        self.chk_music_loop.setChecked(True)
        self.chk_music_loop.stateChanged.connect(self._on_audio_changed)
        self.chk_music_fade = QCheckBox()
        self.chk_music_fade.setChecked(True)
        self.chk_music_fade.stateChanged.connect(self._on_audio_changed)
        ca_lay.addWidget(self.chk_music_loop)
        ca_lay.addWidget(self.chk_music_fade)

        # Giọng đọc
        v_row = QHBoxLayout()
        self.lbl_voice_row = QLabel()
        self.btn_pick_voice = QPushButton()
        self.btn_pick_voice.clicked.connect(self._pick_voice)
        self.btn_clear_voice = QPushButton()
        self.btn_clear_voice.clicked.connect(self._clear_voice)
        v_row.addWidget(self.lbl_voice_row)
        v_row.addWidget(self.btn_pick_voice, stretch=1)
        v_row.addWidget(self.btn_clear_voice)
        ca_lay.addLayout(v_row)

        self.lbl_voice_file = QLabel()
        self.lbl_voice_file.setObjectName("MutedLabel")
        ca_lay.addWidget(self.lbl_voice_file)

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
        ca_lay.addLayout(vv_row)

        vs_row = QHBoxLayout()
        self.lbl_vstart_row = QLabel()
        self.spn_voice_start = QDoubleSpinBox()
        self.spn_voice_start.setRange(0.0, 600.0)
        self.spn_voice_start.setSingleStep(0.5)
        self.spn_voice_start.valueChanged.connect(self._on_audio_changed)
        vs_row.addWidget(self.lbl_vstart_row)
        vs_row.addWidget(self.spn_voice_start)
        ca_lay.addLayout(vs_row)

        self.chk_duck = QCheckBox()
        self.chk_duck.setChecked(True)
        self.chk_duck.stateChanged.connect(self._on_audio_changed)
        self.chk_audio = QCheckBox()
        self.chk_audio.setChecked(True)
        self.chk_audio.stateChanged.connect(self._on_audio_changed)
        ca_lay.addWidget(self.chk_duck)
        ca_lay.addWidget(self.chk_audio)
        lay.addWidget(c_aud)

        # Card 2: Nền giấy & Khổ video
        c_can, cn_lay, self.sec_canvas_title = self._make_card()
        form_c = QFormLayout()
        form_c.setVerticalSpacing(8)
        self.lbl_paper_row = QLabel()
        self.cmb_paper = QComboBox()
        self.cmb_paper.currentIndexChanged.connect(self._on_paper_or_res_changed)
        form_c.addRow(self.lbl_paper_row, self.cmb_paper)

        self.lbl_res_row = QLabel()
        self.cmb_res = QComboBox()
        self.cmb_res.currentIndexChanged.connect(self._on_paper_or_res_changed)
        form_c.addRow(self.lbl_res_row, self.cmb_res)
        cn_lay.addLayout(form_c)
        lay.addWidget(c_can)

        # Card 3: Slides
        c_sl, cs_lay, self.sec_slides_title = self._make_card()
        self.list_slides = QListWidget()
        self.list_slides.setMinimumHeight(80)
        self.list_slides.setMaximumHeight(115)
        cs_lay.addWidget(self.list_slides)

        s_btns = QHBoxLayout()
        self.b_add_more_slides = QPushButton()
        self.b_add_more_slides.clicked.connect(self.add_images_dialog)
        self.b_del_slide = QPushButton()
        self.b_del_slide.clicked.connect(self._remove_selected_slide)
        s_btns.addWidget(self.b_add_more_slides)
        s_btns.addWidget(self.b_del_slide)
        cs_lay.addLayout(s_btns)
        lay.addWidget(c_sl)

        # Card 4: Xuất MP4
        c_exp, ce_lay, self.sec_export_title = self._make_card()
        form_e = QFormLayout()
        self.lbl_quality_row = QLabel()
        self.cmb_quality = QComboBox()
        form_e.addRow(self.lbl_quality_row, self.cmb_quality)
        ce_lay.addLayout(form_e)

        exp_btns = QHBoxLayout()
        self.btn_export = QPushButton()
        self.btn_export.setObjectName("success")
        self.btn_export.clicked.connect(self.export_video)
        self.btn_cancel_export = QPushButton()
        self.btn_cancel_export.setObjectName("danger")
        self.btn_cancel_export.setEnabled(False)
        self.btn_cancel_export.clicked.connect(self._cancel_export)
        exp_btns.addWidget(self.btn_export, stretch=1)
        exp_btns.addWidget(self.btn_cancel_export)
        ce_lay.addLayout(exp_btns)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        ce_lay.addWidget(self.progress)

        self.lbl_export_status = QLabel()
        self.lbl_export_status.setObjectName("MutedLabel")
        ce_lay.addWidget(self.lbl_export_status)
        lay.addWidget(c_exp)

        lay.addStretch()
        return self._wrap_scroll(page)

    # ==========================================================
    # ĐA NGÔN NGỮ (VI / EN)
    # ==========================================================
    def _toggle_language(self):
        set_lang("en" if get_lang() == "vi" else "vi")
        self._retranslate_ui()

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
        self.btn_lang.setText("🇻🇳 VI" if get_lang() == "vi" else "🇺🇸 EN")

        self.lbl_brand.setText(tr("brand"))
        self.btn_open_proj.setText(tr("btn_open_proj"))
        self.btn_save_proj.setText(tr("btn_save_proj"))
        self.btn_open_i.setText(tr("btn_add_images"))
        self.btn_open_v.setText(tr("btn_add_video"))
        self.btn_scan_scenes.setText(tr("btn_scan_scenes"))
        self.btn_scan_scenes.setToolTip(tr("tip_scan_scenes"))
        self.btn_auto_keys.setText(tr("btn_auto_keys"))
        self.btn_auto_keys.setToolTip(tr("tip_auto_keys"))
        self.btn_top_export.setText(tr("btn_export_top"))

        self.stage.retranslate_ui()
        self.btn_prev.setToolTip(tr("tip_prev"))
        self.btn_next.setToolTip(tr("tip_next"))
        self.btn_play.setToolTip(tr("tip_play"))
        self.btn_play.setText(tr("btn_pause") if self.is_playing else tr("btn_play"))
        self.chk_live_fx.setText(tr("chk_live_fx"))
        self.btn_add_key.setText(tr("btn_add_key"))
        self.lbl_legend.setText(tr("timeline_legend"))

        self.tabs.setTabText(0, tr("tab_effects"))
        self.tabs.setTabText(1, tr("tab_text"))
        self.tabs.setTabText(2, tr("tab_hands"))
        self.tabs.setTabText(3, tr("tab_export"))

        # Tab 1
        self.sec_kf_title.setText(tr("sec_keyframes"))
        self.b_add_kf.setText(tr("btn_add_kf"))
        self.b_slide_up.setText(tr("btn_up"))
        self.b_slide_dn.setText(tr("btn_down"))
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

        # Tab 2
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
        for cid, btn in self.color_btns.items():
            btn.setToolTip(tr(f"col_{cid}"))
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

        # Tab 3
        self.sec_hand_gal_title.setText(tr("sec_hand_gallery"))
        self.chk_hand_apply_all.setText(tr("chk_hand_all"))
        self.btn_upload_hand.setText(tr("btn_upload_hand"))
        self.sec_hand_cal_title.setText(tr("sec_hand_cal"))
        self.lbl_sc_title.setText(tr("lbl_hand_scale"))
        self.lbl_tip_hint.setText(tr("hint_tip_picker"))
        self.tip_picker.setToolTip(tr("hint_tip_picker"))
        self.lbl_tip_coords.setText(f"{tr('lbl_tip_coords')} ({self.active_tip_x}, {self.active_tip_y})")
        self.btn_auto_tip.setText(tr("btn_auto_tip"))

        # Tab 4
        self.sec_audio_title.setText(tr("sec_audio"))
        self.lbl_music_row.setText(tr("lbl_music"))
        self.btn_pick_music.setText(tr("btn_choose_music"))
        self.btn_clear_music.setText(tr("btn_clear"))
        self.lbl_mvol_row.setText(tr("lbl_volume"))
        self.chk_music_loop.setText(tr("chk_loop_music"))
        self.chk_music_fade.setText(tr("chk_fade_music"))
        self.lbl_voice_row.setText(tr("lbl_voice"))
        self.btn_pick_voice.setText(tr("btn_choose_voice"))
        self.btn_clear_voice.setText(tr("btn_clear"))
        self.lbl_vvol_row.setText(tr("lbl_volume"))
        self.lbl_vstart_row.setText(tr("lbl_voice_start"))
        self.spn_voice_start.setSuffix(tr("suffix_sec"))
        self.chk_duck.setText(tr("chk_duck"))
        self.chk_audio.setText(tr("chk_orig_audio"))
        self.sec_canvas_title.setText(tr("sec_canvas"))
        self.lbl_paper_row.setText(tr("lbl_paper"))
        self._refill_combo(self.cmb_paper, [(tr(f"paper_{pid}"), pid) for pid in PAPER_STYLES])
        self.lbl_res_row.setText(tr("lbl_res"))
        self._refill_combo(self.cmb_res, [(tr(f"res_{rid}"), rid) for rid in CANVAS_RESOLUTIONS])
        self.sec_slides_title.setText(tr("sec_slides"))
        self.b_add_more_slides.setText(tr("btn_add_images"))
        self.b_del_slide.setText(tr("btn_del_slide"))
        self.sec_export_title.setText(tr("sec_export"))
        self.lbl_quality_row.setText(tr("lbl_quality"))
        self._refill_combo(self.cmb_quality, [(tr("q_high"), 17), (tr("q_balanced"), 20), (tr("q_light"), 24)], 1)
        self.btn_export.setText(tr("btn_start_export"))
        self.btn_cancel_export.setText(tr("btn_cancel"))
        self.lbl_export_status.setText(tr("export_ready"))

        self._refresh_audio_labels()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self._refresh_text_list()
        self._update_project_badge()

    # ==========================================================
    # NGUỒN MEDIA & MẪU THỬ NGAY
    # ==========================================================
    def load_sample_project(self):
        sample = os.path.join(self.assets_dir, "samples", "sample_idea.png")
        if not os.path.exists(sample):
            return
        self.media.reset()
        self.keyframes.clear()
        self.texts.clear()
        self.scenes.clear()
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
        path, _ = QFileDialog.getOpenFileName(
            self, tr("btn_pick_video"), "", "Video (*.mp4 *.mov *.avi *.mkv *.webm)"
        )
        if path:
            self.load_video_file(path)

    def load_video_file(self, path: str):
        if self.is_playing:
            self.toggle_play()
        if not self.media.load_video(path):
            QMessageBox.warning(self, tr("dlg_err"), tr("msg_open_fail"))
            return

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
        self.seek_to(0)
        self._mark_dirty()

    def add_images_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("btn_pick_images"), "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if paths:
            self.add_image_files(paths)

    def add_image_files(self, paths: List[str]):
        if self.is_playing:
            self.toggle_play()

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
        if self.media.source_type != "images":
            return
        row = self.list_kf.currentRow()
        target = row + delta
        if not (0 <= row < len(self.media.image_clips) and 0 <= target < len(self.media.image_clips)):
            return

        starts = self.media.move_clip(row, target)
        if row < len(self.keyframes) and target < len(self.keyframes):
            kf = self.keyframes.pop(row)
            self.keyframes.insert(target, kf)
        for i, sf in enumerate(starts):
            if i < len(self.keyframes):
                self.keyframes[i].frame_idx = sf
        self.scenes = list(starts)
        self.plan_cache.clear()
        self._preview_session.clear()
        self._refresh_slide_list()
        self._refresh_kf_list()
        self.list_kf.setCurrentRow(target)
        self._refresh_timeline()
        self._mark_dirty()

    def _remove_selected_slide(self):
        if self.media.source_type != "images":
            return
        row = self.list_slides.currentRow()
        if not (0 <= row < len(self.media.image_clips)):
            return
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
        paper_id = self.cmb_paper.currentData()
        res_id = self.cmb_res.currentData()
        self.media.set_paper_and_resolution(paper_id, res_id)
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
    # PHÁT & RENDER KHUNG HÌNH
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

        self.stage.show_frame(frame)
        self.lbl_time.setText(f"{self._fmt_time(self.current_frame_idx)} / {self._fmt_time(self.media.total_frames)}")

    # ==========================================================
    # KEYFRAME & CẢNH
    # ==========================================================
    def analyze_scenes(self):
        if self.media.source_type == "none":
            QMessageBox.information(self, tr("dlg_info"), tr("msg_need_media"))
            return
        self.btn_scan_scenes.setEnabled(False)
        self.analyzer = SceneAnalyzerThread(self.media)
        self.analyzer.progress.connect(self.progress.setValue)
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
        self.timeline.set_data(
            self.media.total_frames, self.media.fps, self.keyframes, self.scenes,
            selected_idx=self.list_kf.currentRow(),
            can_drag_keyframes=(self.media.source_type == "video"),
            texts=self.texts, selected_text_idx=self.list_texts.currentRow(),
        )

    def _on_timeline_select_kf(self, idx: int):
        if 0 <= idx < len(self.keyframes):
            self.list_kf.setCurrentRow(idx)
            self.tabs.setCurrentIndex(0)

    def _on_timeline_move_kf(self, idx: int, new_frame: int):
        if not (0 <= idx < len(self.keyframes)) or self.media.source_type != "video":
            return
        self.keyframes[idx].frame_idx = max(0, min(self.media.total_frames - 1, new_frame))
        self._preview_session.clear()
        self._refresh_kf_list()
        self._refresh_timeline()
        self.seek_to(self.keyframes[idx].frame_idx)
        self._mark_dirty()

    def _on_list_select_kf(self, row: int):
        self.timeline.set_selected_idx(row)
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
        cur_sec = self.current_frame_idx / max(1.0, self.media.fps)
        item = TextItem(
            text=tr("sample_text"),
            x=0.5, y=0.15, font="pangolin", size=64,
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

    def _on_timeline_select_text(self, idx: int):
        if 0 <= idx < len(self.texts):
            self.list_texts.setCurrentRow(idx)
            self.tabs.setCurrentIndex(1)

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
    # NHẠC NỀN & GIỌNG ĐỌC
    # ==========================================================
    def _pick_music(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_choose_music"), "", "Audio (*.mp3 *.wav *.m4a *.aac *.ogg)")
        if path:
            self.audio.music_path = path
            self._refresh_audio_labels()
            self._mark_dirty()

    def _clear_music(self):
        self.audio.music_path = ""
        self._refresh_audio_labels()
        self._mark_dirty()

    def _pick_voice(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("btn_choose_voice"), "", "Audio (*.mp3 *.wav *.m4a *.aac *.ogg)")
        if path:
            self.audio.voice_path = path
            self._refresh_audio_labels()
            self._mark_dirty()

    def _clear_voice(self):
        self.audio.voice_path = ""
        self._refresh_audio_labels()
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
        self._mark_dirty()

    def _refresh_audio_labels(self):
        if self.audio.has_music():
            dur = probe_duration(self.audio.music_path)
            s = f" ({dur:.1f}s)" if dur else ""
            self.lbl_music_file.setText(f"🎵 {os.path.basename(self.audio.music_path)}{s}")
        else:
            self.lbl_music_file.setText(tr("no_file"))

        if self.audio.has_voice():
            dur = probe_duration(self.audio.voice_path)
            s = f" ({dur:.1f}s)" if dur else ""
            self.lbl_voice_file.setText(f"🎙 {os.path.basename(self.audio.voice_path)}{s}")
        else:
            self.lbl_voice_file.setText(tr("no_file"))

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
        path, _ = QFileDialog.getOpenFileName(
            self, tr("btn_open_proj"), "", f"Whiteboard Project (*{PROJECT_EXT})"
        )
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

        # Đồng bộ giao diện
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
    # XUẤT VIDEO MP4
    # ==========================================================
    def export_video(self):
        if self.media.source_type == "none":
            QMessageBox.information(self, tr("dlg_info"), tr("msg_need_media"))
            return
        out_path, _ = QFileDialog.getSaveFileName(self, tr("btn_export_top"), "whiteboard_output.mp4", "MP4 Video (*.mp4)")
        if not out_path:
            return
        if self.is_playing:
            self.toggle_play()

        self.tabs.setCurrentIndex(3)
        self.btn_export.setEnabled(False)
        self.btn_top_export.setEnabled(False)
        self.btn_cancel_export.setEnabled(True)
        self.progress.setValue(0)

        crf = int(self.cmb_quality.currentData() or 20)
        default_hand = self.hand_map.get(self.active_hand_id)
        text_hand = (default_hand, self.active_tip_x, self.active_tip_y, self.active_hand_scale)

        self.exporter = ExportThread(
            self.media, out_path, self.keyframes, self.hand_map, default_hand,
            keep_audio=self.chk_audio.isChecked(), quality_crf=crf,
            texts=self.texts, audio=self.audio, text_hand=text_hand,
        )
        self.exporter.progress.connect(self.progress.setValue)
        self.exporter.status_text.connect(self.lbl_export_status.setText)
        self.exporter.done.connect(self._on_export_done)
        self.exporter.start()

    def _cancel_export(self):
        if self.exporter is not None:
            self.exporter.cancel()

    def _on_export_done(self, ok: bool, msg: str):
        self.btn_export.setEnabled(True)
        self.btn_top_export.setEnabled(True)
        self.btn_cancel_export.setEnabled(False)
        self.lbl_export_status.setText(tr("export_done_short") if ok else tr("export_cancelled"))
        if ok:
            QMessageBox.information(self, tr("dlg_done"), tr("msg_export_ok", path=msg))
        else:
            QMessageBox.warning(self, tr("dlg_info"), msg)
