import os
import sys
import tempfile
import unittest
import wave

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.audio import AudioSettings, build_mux_command, has_audio_stream
from core.engine import (
    DRAW_MODES, Keyframe, MODE_LINE_COLOR, MODE_LINE_ONLY,
    WhiteboardEngine, normalize_mode
)
from core.hand_tools import (
    detect_pen_tip, imread_unicode, imwrite_unicode,
    load_hand_presets, remove_solid_background
)
from core.i18n import get_lang, set_lang, tr
from core.media import MediaProvider
from core.project import load_project, save_project
from core.text_writer import TextItem, TextRenderer, build_text_plan
from core.workers import ExportThread
from ui.main_window import WhiteboardStudioWindow


def make_test_illustration(w: int = 800, h: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), (250, 250, 252), dtype=np.uint8)
    cv2.circle(img, (650, 100), 48, (40, 200, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (650, 100), 48, (30, 80, 140), 3, cv2.LINE_AA)
    cv2.rectangle(img, (180, 210), (430, 390), (195, 225, 245), -1)
    cv2.rectangle(img, (180, 210), (430, 390), (30, 35, 45), 4, cv2.LINE_AA)
    roof = np.array([[155, 210], [305, 110], [455, 210]], dtype=np.int32)
    cv2.fillPoly(img, [roof], (70, 75, 220))
    cv2.polylines(img, [roof], True, (30, 35, 45), 4, cv2.LINE_AA)
    cv2.rectangle(img, (545, 270), (575, 390), (45, 85, 130), -1)
    cv2.circle(img, (560, 225), 62, (65, 175, 70), -1, cv2.LINE_AA)
    return img


def make_sine_wav(path: str, duration_sec: float = 1.5, freq: float = 440.0):
    sr = 22050
    n = int(sr * duration_sec)
    t = np.linspace(0, duration_sec, n, endpoint=False)
    samples = (np.sin(2 * np.pi * freq * t) * 12000).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


class TestWhiteboardSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(sys.argv)
        cls.assets_dir = os.path.join(ROOT_DIR, "assets")
        cls.hands_dir = os.path.join(cls.assets_dir, "hands")

    def test_presets_exist_and_transparent(self):
        presets = load_hand_presets(self.hands_dir)
        self.assertGreaterEqual(len(presets), 8)
        for p in presets:
            path = os.path.join(self.hands_dir, p.filename)
            self.assertTrue(os.path.exists(path), f"Missing {path}")
            bgra = imread_unicode(path, cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(bgra)
            self.assertEqual(bgra.shape[2], 4)
            self.assertLess(int(bgra[0, 0, 3]), 15)

    def test_chroma_key_and_tip_detector(self):
        synth = np.full((240, 240, 3), (0, 255, 0), dtype=np.uint8)
        cv2.line(synth, (30, 50), (210, 210), (30, 40, 220), 18, cv2.LINE_AA)
        bgra = remove_solid_background(synth)
        self.assertLess(int(bgra[5, 5, 3]), 10)
        self.assertGreater(int(bgra[130, 120, 3]), 230)
        tx, ty = detect_pen_tip(bgra)
        self.assertLess(tx, 50)
        self.assertLess(abs(ty - 50), 25)

    def test_engine_all_modes(self):
        img = make_test_illustration()
        presets = load_hand_presets(self.hands_dir)
        hand = imread_unicode(os.path.join(self.hands_dir, presets[0].filename), cv2.IMREAD_UNCHANGED)
        plan = WhiteboardEngine.prepare_sketch_plan(img, detail=65, paper_style="white_studio")
        self.assertEqual(normalize_mode("Vẽ Nét + Tô Màu"), MODE_LINE_COLOR)
        for mode in DRAW_MODES:
            kf = Keyframe(
                frame_idx=0, duration_sec=4.0, mode=mode, detail=65,
                hand_scale=0.6, tip_x=presets[0].tip_x, tip_y=presets[0].tip_y, hand_id=presets[0].id
            )
            sess = {}
            out = None
            for p in [0.02, 0.35, 0.70, 0.98]:
                out = WhiteboardEngine.render_frame(plan, p, hand, kf, session_state=sess)
                self.assertEqual(out.shape, img.shape)
            if mode != MODE_LINE_ONLY:
                diff = float(np.mean(np.abs(out.astype(np.float32) - img.astype(np.float32))))
                self.assertLess(diff, 2.5, f"Mode {mode} final diff too high: {diff}")

    def test_handwritten_text_renderer(self):
        item = TextItem(text="Ý Tưởng Tuyệt Vời!", x=0.5, y=0.2, font="pangolin", size=60, color="blue", start_sec=0.0, write_sec=2.0)
        plan = build_text_plan(item, 800, 480)
        self.assertIsNotNone(plan)
        self.assertGreater(len(plan["pts"]), 10)
        bg = np.full((480, 800, 3), 248, dtype=np.uint8)
        tr_eng = TextRenderer()
        mid = tr_eng.apply(bg, [item], 1.0, None, (20, 20), 0.6)
        done = tr_eng.apply(bg, [item], 2.5, None, (20, 20), 0.6)
        self.assertEqual(done.shape, bg.shape)
        self.assertGreater(float(np.mean(np.abs(done.astype(np.float32) - bg.astype(np.float32)))), 0.2)
        self.assertGreater(float(np.mean(np.abs(done.astype(np.float32) - mid.astype(np.float32)))), 0.05)

    def test_media_audio_text_and_export_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.png")
            p2 = os.path.join(tmp, "s2.png")
            mus = os.path.join(tmp, "music.wav")
            voc = os.path.join(tmp, "voice.wav")
            imwrite_unicode(p1, make_test_illustration())
            imwrite_unicode(p2, cv2.cvtColor(make_test_illustration(), cv2.COLOR_BGR2RGB))
            make_sine_wav(mus, 1.5, 330.0)
            make_sine_wav(voc, 1.2, 520.0)

            media = MediaProvider()
            media.set_paper_and_resolution("warm_sketch", "hd_16_9")
            ok, _ = media.add_images([p1, p2], sec_each=1.2)
            self.assertTrue(ok)
            starts = media.update_clip_duration(0, 1.4)
            self.assertEqual(starts[1], int(round(1.4 * media.fps)))

            presets = load_hand_presets(self.hands_dir)
            hand = imread_unicode(os.path.join(self.hands_dir, presets[0].filename), cv2.IMREAD_UNCHANGED)
            kfs = [
                Keyframe(frame_idx=starts[0], duration_sec=1.4, mode=MODE_LINE_COLOR,
                         tip_x=presets[0].tip_x, tip_y=presets[0].tip_y, hand_id=presets[0].id),
                Keyframe(frame_idx=starts[1], duration_sec=1.2, mode=MODE_LINE_ONLY,
                         tip_x=presets[0].tip_x, tip_y=presets[0].tip_y, hand_id=presets[0].id),
            ]
            texts = [TextItem(text="Demo Text", start_sec=0.1, write_sec=1.0)]
            audio = AudioSettings(music_path=mus, voice_path=voc, duck_music=True)
            cmd = build_mux_command("ffmpeg", "in.avi", "out.mp4", 2.6, audio, None, 22)
            self.assertIn("sidechaincompress", " ".join(cmd))

            out_mp4 = os.path.join(tmp, "out_with_audio.mp4")
            exp = ExportThread(media, out_mp4, kfs, {presets[0].id: hand}, hand, keep_audio=False,
                               quality_crf=23, texts=texts, audio=audio,
                               text_hand=(hand, presets[0].tip_x, presets[0].tip_y, 0.6))
            res = {}
            exp.done.connect(lambda ok_f, msg: res.update({"ok": ok_f, "msg": msg}))
            exp.run()
            self.assertTrue(res.get("ok"), res.get("msg"))
            self.assertTrue(os.path.exists(out_mp4))
            self.assertTrue(has_audio_stream(out_mp4))

            cap = cv2.VideoCapture(out_mp4)
            self.assertTrue(cap.isOpened())
            self.assertGreaterEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 60)
            cap.release()

    def test_project_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_p = os.path.join(tmp, "slide.png")
            proj_p = os.path.join(tmp, "demo.wbproj")
            imwrite_unicode(img_p, make_test_illustration())
            state = {
                "source_type": "images",
                "video_path": "",
                "clips": [(img_p, 4.0)],
                "paper_style": "warm_sketch",
                "resolution_key": "hd_16_9",
                "keyframes": [Keyframe(frame_idx=0, duration_sec=4.0, mode=MODE_LINE_COLOR)],
                "texts": [TextItem(text="Xin chào")],
                "audio": AudioSettings(music_volume=45),
                "hand": {"id": "marker_vector", "tip_x": 20, "tip_y": 69, "scale": 0.65},
                "custom_hands": [],
                "scenes": [0],
            }
            save_project(proj_p, state)
            loaded, missing = load_project(proj_p)
            self.assertEqual(missing, [])
            self.assertEqual(loaded["paper_style"], "warm_sketch")
            self.assertEqual(loaded["texts"][0].text, "Xin chào")
            self.assertEqual(loaded["audio"].music_volume, 45)

    def test_ui_smoke_and_i18n(self):
        set_lang("vi")
        win = WhiteboardStudioWindow(assets_dir=self.assets_dir)
        win.load_sample_project()
        self.assertEqual(len(win.keyframes), 1)
        self.assertEqual(len(win.texts), 1)

        # Kiểm tra Dark / Light mode
        self.assertEqual(win.theme, "dark")
        win._toggle_theme()
        self.assertEqual(win.theme, "light")
        win._toggle_theme()
        self.assertEqual(win.theme, "dark")

        # Kiểm tra đa ngôn ngữ
        win._toggle_language()
        self.assertEqual(get_lang(), "en")
        self.assertEqual(win.tabs.tabText(0), "🖼 Canvas")

        win._toggle_language()
        self.assertEqual(get_lang(), "vi")
        win._on_select_hand_preset("pencil_classic")
        self.assertEqual(win.keyframes[0].hand_id, "pencil_classic")
        win._on_mode_btn_clicked(MODE_LINE_ONLY)
        self.assertEqual(win.keyframes[0].mode, MODE_LINE_ONLY)

        # Kiểm tra Undo / Redo + Trim + Split trên Timeline
        win._on_tl_kf_trimmed(0, 6.0)
        self.assertEqual(win.keyframes[0].duration_sec, 6.0)
        win._on_tl_drag_finished()
        win.seek_to(int(round(3.0 * win.media.fps)))
        win.list_texts.setCurrentRow(-1)
        win.split_at_playhead()
        self.assertEqual(len(win.keyframes), 2)
        win.undo()
        self.assertEqual(len(win.keyframes), 1)
        win.redo()
        self.assertEqual(len(win.keyframes), 2)

        win.is_dirty = False
        win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
