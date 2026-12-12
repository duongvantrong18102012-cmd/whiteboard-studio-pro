"""Hộp thoại Xuất Video MP4 gọn đẹp, tách khỏi thanh công cụ chỉnh sửa."""
import os
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QVBoxLayout
)

from core.i18n import tr


class ExportDialog(QDialog):
    def __init__(self, parent, default_name: str = "whiteboard_output.mp4", is_video: bool = False):
        super().__init__(parent)
        self.setWindowTitle(tr("dlg_export_title"))
        self.setMinimumWidth(460)
        self.setModal(True)

        self.output_path = os.path.abspath(default_name)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 18, 18, 18)
        lay.setSpacing(12)

        form = QFormLayout()
        form.setVerticalSpacing(10)

        path_row = QHBoxLayout()
        self.edt_path = QLineEdit(self.output_path)
        self.edt_path.setReadOnly(True)
        btn_browse = QPushButton("...")
        btn_browse.setFixedWidth(40)
        btn_browse.clicked.connect(self._browse)
        path_row.addWidget(self.edt_path, stretch=1)
        path_row.addWidget(btn_browse)
        form.addRow("File MP4:", path_row)

        self.cmb_quality = QComboBox()
        self.cmb_quality.addItem(tr("q_high"), userData=17)
        self.cmb_quality.addItem(tr("q_balanced"), userData=20)
        self.cmb_quality.addItem(tr("q_light"), userData=24)
        self.cmb_quality.setCurrentIndex(1)
        form.addRow(tr("lbl_quality"), self.cmb_quality)
        lay.addLayout(form)

        self.chk_orig_audio = QCheckBox(tr("chk_orig_audio"))
        self.chk_orig_audio.setChecked(True)
        self.chk_orig_audio.setVisible(is_video)
        lay.addWidget(self.chk_orig_audio)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        lay.addWidget(self.progress)

        self.lbl_status = QLabel(tr("export_ready"))
        self.lbl_status.setObjectName("MutedLabel")
        lay.addWidget(self.lbl_status)

        btns = QHBoxLayout()
        self.btn_start = QPushButton(tr("btn_start_export"))
        self.btn_start.setObjectName("success")
        self.btn_cancel = QPushButton(tr("btn_cancel"))
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setEnabled(False)
        btns.addWidget(self.btn_start, stretch=1)
        btns.addWidget(self.btn_cancel)
        lay.addLayout(btns)

    def _browse(self):
        p, _ = QFileDialog.getSaveFileName(self, tr("btn_export_top"), self.edt_path.text(), "MP4 Video (*.mp4)")
        if p:
            if not p.lower().endswith(".mp4"):
                p += ".mp4"
            self.output_path = p
            self.edt_path.setText(p)

    def set_running(self, running: bool):
        self.btn_start.setEnabled(not running)
        self.btn_cancel.setEnabled(running)

    def on_finished(self, ok: bool, msg: str):
        self.set_running(False)
        self.lbl_status.setText(tr("export_done_short") if ok else tr("export_cancelled"))
        if ok:
            QMessageBox.information(self, tr("dlg_done"), tr("msg_export_ok", path=msg))
            self.accept()
        else:
            QMessageBox.warning(self, tr("dlg_info"), msg)
