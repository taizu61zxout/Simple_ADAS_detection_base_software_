from __future__ import annotations

import sys
from argparse import ArgumentParser

from PySide6.QtWidgets import QApplication

from src.ui.main_window import MainWindow
from src.utils.logger import configure_logging


def main() -> None:
    parser = ArgumentParser(description="簡易ADAS")
    parser.add_argument("--config", default="config/realtime_cpu.yaml", help="設定 YAML のパス")
    args = parser.parse_args()
    configure_logging()
    app = QApplication(sys.argv)
    window = MainWindow(args.config)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
