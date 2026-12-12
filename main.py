import os
import sys

from PyQt6.QtWidgets import QApplication

from core.paths import assets_dir
from core.project import PROJECT_EXT
from ui.main_window import WhiteboardStudioWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Whiteboard Studio Pro")
    win = WhiteboardStudioWindow(assets_dir=assets_dir())
    win.show()

    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) and sys.argv[1].lower().endswith(PROJECT_EXT):
        win.load_project_file(sys.argv[1])

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
