from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.input.camera import CameraSource
from src.input.video_file import VideoFileSource
from src.ui.inference_thread import InferenceThread
from src.ui.settings_dialog import SettingsDialog
from src.utils.config import CUSTOM_PROFILE_PATH, custom_profile_exists, load_config, save_custom_profile


class MainWindow(QMainWindow):
    def __init__(self, config_path: str | Path = "config/realtime_cpu.yaml"):
        super().__init__()
        self.config_path = Path(config_path)
        self.cfg = load_config(config_path)
        ui_cfg = self.cfg.get("ui", {})
        self.setWindowTitle("簡易ADAS")
        self.resize(int(ui_cfg.get("width", 1280)), int(ui_cfg.get("height", 800)))
        self.thread: InferenceThread | None = None
        # 最後に開いたソースを再生成する factory（停止 → 再開で使う）
        self._last_source_factory = None
        self._settings_dialog: SettingsDialog | None = None
        self._build_ui()
        self._build_menu()

    def closeEvent(self, event) -> None:
        # 詳細設定ダイアログが開いていれば閉じる
        if self._settings_dialog is not None:
            try:
                self._settings_dialog.close()
            except Exception:
                pass
            self._settings_dialog = None
        self._stop()
        super().closeEvent(event)

    def _build_ui(self) -> None:
        self.video_label = QLabel("入力ソースを選択してください")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(320, 240)
        self.video_label.setStyleSheet("background: #111; color: #ddd;")

        self.btn_play = QPushButton("再生/一時停止")
        self.btn_stop = QPushButton("停止")
        self.fps_label = QLabel("FPS: -")
        self.frame_label = QLabel("Frame: -")
        self.lag_label = QLabel("実時間比: -")
        self.lag_label.setMinimumWidth(140)
        self.lag_label.setToolTip("動画本来の再生スピードに対する処理速度（直近 ~1 秒）。0% = リアルタイム維持")
        self.lag_avg_label = QLabel("平均: -")
        self.lag_avg_label.setMinimumWidth(120)
        self.lag_avg_label.setToolTip("起動からの累積平均速度比")
        self.seek_slider = QSlider(Qt.Horizontal)
        self.seek_slider.setEnabled(False)
        self.seek_slider.sliderReleased.connect(self._seek)

        self.center_label, self.center_slider = self._lane_slider("台形ゾーン中心", "center_x_ratio", 35, 65, 100)
        self.depth_label, self.depth_slider = self._lane_slider("台形の奥行き(固定値)", "zone_top_y_ratio", 20, 80, 100, invert_label=True)
        self.width_label, self.width_slider = self._lane_slider("手前幅", "zone_bottom_width_ratio", 20, 70, 100)
        self.curve_label, self.curve_slider = self._lane_slider("カーブ寄せ", "zone_top_offset_ratio", -20, 20, 100)
        # 奥行きモード切替
        self.depth_mode_label = QLabel("奥行きモード")
        self.depth_mode_combo = QComboBox()
        self.depth_mode_combo.addItems(["自動 (消失点ベース)", "固定 (スライダー値)"])
        self.depth_mode_combo.setCurrentIndex(0 if self.cfg.get("lane", {}).get("auto_depth", True) else 1)
        self.depth_mode_combo.currentIndexChanged.connect(self._sync_feature_flags)

        self.chk_enhancement = self._checkbox("視認性補正", "enable_enhancement")
        self.chk_detection = self._checkbox("検出/追跡", "enable_detection")
        self.chk_lanes = self._checkbox("車線/LDW", "enable_lanes")
        self.chk_signs = self._checkbox("信号/標識", "enable_signs")
        self.chk_risk = self._checkbox("危険判定", "enable_risk")
        self.chk_mask = self._checkbox("路面マスク", "show_debug_mask")

        # ROI モード切替 + 矩形パラメータ
        self.roi_mode_label = QLabel("ROI 推論")
        self.roi_mode_label.setToolTip("YOLO 入力を限定して高速化。OFF / 台形 (自車レーン) / 矩形 (手動)")
        self.roi_mode_combo = QComboBox()
        self._roi_mode_options = [
            ("OFF (全画面)", "off"),
            ("台形 (自車レーン)", "trapezoid"),
            ("矩形 (手動指定)", "rectangle"),
        ]
        for label, _ in self._roi_mode_options:
            self.roi_mode_combo.addItem(label)
        current_mode = str(self.cfg.get("ui", {}).get("roi_mode", "off"))
        # 後方互換: enable_roi_crop=True を trapezoid と解釈
        if current_mode == "off" and bool(self.cfg.get("ui", {}).get("enable_roi_crop", False)):
            current_mode = "trapezoid"
        try:
            ridx = next(i for i, (_, m) in enumerate(self._roi_mode_options) if m == current_mode)
        except StopIteration:
            ridx = 0
        self.roi_mode_combo.setCurrentIndex(ridx)
        self.roi_mode_combo.currentIndexChanged.connect(self._sync_feature_flags)

        # 矩形 ROI の 4 スライダー (X 位置 / Y 位置 / 幅 / 高さ、全て 0-100%)
        rect_cfg = self.cfg.get("ui", {}).get("roi_rect", {}) or {}
        self.roi_rect_x_label, self.roi_rect_x_slider = self._make_roi_slider(
            "ROI 矩形 X 位置", "x_ratio", int(float(rect_cfg.get("x_ratio", 0.05)) * 100))
        self.roi_rect_y_label, self.roi_rect_y_slider = self._make_roi_slider(
            "ROI 矩形 Y 位置", "y_ratio", int(float(rect_cfg.get("y_ratio", 0.30)) * 100))
        self.roi_rect_w_label, self.roi_rect_w_slider = self._make_roi_slider(
            "ROI 矩形 幅", "w_ratio", int(float(rect_cfg.get("w_ratio", 0.90)) * 100))
        self.roi_rect_h_label, self.roi_rect_h_slider = self._make_roi_slider(
            "ROI 矩形 高さ", "h_ratio", int(float(rect_cfg.get("h_ratio", 0.65)) * 100))
        self._set_roi_rect_sliders_enabled(current_mode == "rectangle")

        # 処理解像度（max_process_width）: 0 = 自動（元のまま）
        self.quality_label = QLabel("処理解像度")
        self.quality_combo = QComboBox()
        self._quality_options = [
            ("自動 (元のまま)", 0),
            ("1280px (高画質)", 1280),
            ("960px (標準)", 960),
            ("720px", 720),
            ("540px (軽量)", 540),
            ("360px (超軽量)", 360),
            ("320px (Pi 向け)", 320),
        ]
        # 表示解像度 (display_max_width): overlay の精細さを決める
        self.display_quality_label = QLabel("表示解像度")
        self.display_quality_label.setToolTip(
            "表示キャンバスのサイズ。動画ピクセルは処理解像度のまま引き伸ばしされるが、"
            "BB/矢印/文字はこの解像度で描画される。大きいほど overlay が綺麗"
        )
        self.display_quality_combo = QComboBox()
        self._display_quality_options = [
            ("元動画サイズ", 0),
            ("1920px (高画質)", 1920),
            ("1280px (推奨)", 1280),
            ("960px", 960),
            ("720px", 720),
            ("540px (軽量)", 540),
            ("360px (超軽量)", 360),
            ("320px (Pi 向け)", 320),
            ("240px (極小)", 240),
            ("160px (最小)", 160),
            ("80px (実験)", 80),
        ]
        for label, _ in self._display_quality_options:
            self.display_quality_combo.addItem(label)
        current_dw = int(self.cfg.get("ui", {}).get("display_max_width", 0) or 0)
        try:
            didx = next(i for i, (_, w) in enumerate(self._display_quality_options) if w == current_dw)
        except StopIteration:
            didx = 0
        self.display_quality_combo.setCurrentIndex(didx)
        self.display_quality_combo.currentIndexChanged.connect(self._sync_feature_flags)

        # Overlay 大きさ (BB / 矢印 / 文字すべてに効く倍率)
        self.thickness_label = QLabel("Overlay 大きさ")
        self.thickness_label.setToolTip("BB / 矢印 / 文字すべての大きさ倍率。極小→極大の 5 段階")
        self.thickness_combo = QComboBox()
        self._thickness_options = [
            ("極小 (0.5x)", 0.5),
            ("小さい (0.75x)", 0.75),
            ("普通 (1.0x)", 1.0),
            ("大きい (1.5x)", 1.5),
            ("極大 (2.0x)", 2.0),
        ]
        for label, _ in self._thickness_options:
            self.thickness_combo.addItem(label)
        current_th = float(self.cfg.get("ui", {}).get("overlay_size_scale", 1.0))
        try:
            tidx = next(i for i, (_, v) in enumerate(self._thickness_options) if abs(v - current_th) < 1e-3)
        except StopIteration:
            tidx = 2  # 普通
        self.thickness_combo.setCurrentIndex(tidx)
        self.thickness_combo.currentIndexChanged.connect(self._sync_feature_flags)
        for label, _ in self._quality_options:
            self.quality_combo.addItem(label)
        current_w = int(self.cfg.get("ui", {}).get("max_process_width", 0) or 0)
        try:
            qidx = next(i for i, (_, w) in enumerate(self._quality_options) if w == current_w)
        except StopIteration:
            qidx = 0
        self.quality_combo.setCurrentIndex(qidx)
        self.quality_combo.currentIndexChanged.connect(self._sync_feature_flags)

        # YOLO11 モデルバリアント
        self.yolo_label = QLabel("YOLOモデル")
        self.yolo_combo = QComboBox()
        self._yolo_options = [
            # YOLO11 系 (既存、Ultralytics)
            ("n (最速 / 軽量 5MB)", "models/yolo11n.pt"),
            ("s (高速 / 18MB)", "models/yolo11s.pt"),
            ("m (バランス / 40MB)", "models/yolo11m.pt"),
            ("l (高精度 / 50MB)", "models/yolo11l.pt"),
            ("x (最高精度 / 110MB)", "models/yolo11x.pt"),
            # 追加: 外部モデル (ONNX/TFLite)
            ("YOLOX-Nano (超軽量 3.5MB)", "models/yolox_nano.onnx"),
            ("YOLOX-Tiny (軽量 20MB)", "models/yolox_tiny.onnx"),
            ("NanoDet-Plus-m (4.6MB)", "models/nanodet-plus-m_320.onnx"),
            ("EfficientDet-Lite0 (4.6MB)", "models/efficientdet_lite0.tflite"),
        ]
        for label, _ in self._yolo_options:
            self.yolo_combo.addItem(label)
        current_w = str(self.cfg.get("detector", {}).get("weights", "models/yolo11n.pt"))
        try:
            yidx = next(i for i, (_, p) in enumerate(self._yolo_options) if p == current_w)
        except StopIteration:
            yidx = 0
        self.yolo_combo.setCurrentIndex(yidx)
        self.yolo_combo.currentIndexChanged.connect(self._sync_feature_flags)

        # 解析間隔（detector + lane every_n_frames）
        self.skip_label = QLabel("解析間隔")
        self.skip_combo = QComboBox()
        self._skip_options = [(f"{n}フレーム毎" if n > 1 else "毎フレーム", n) for n in range(1, 21)]
        for label, _ in self._skip_options:
            self.skip_combo.addItem(label)
        current_n = int(self.cfg.get("detector", {}).get("every_n_frames", 1))
        try:
            sidx = next(i for i, (_, n) in enumerate(self._skip_options) if n == current_n)
        except StopIteration:
            sidx = 0
        self.skip_combo.setCurrentIndex(sidx)
        self.skip_combo.currentIndexChanged.connect(self._sync_feature_flags)

        side = QVBoxLayout()
        side.addWidget(QLabel("プロファイル"))
        self.profile_combo = QComboBox()
        self._profiles = self._build_profile_list()
        for label, _ in self._profiles:
            self.profile_combo.addItem(label)
        # 現在の config_path から初期選択を決定
        try:
            current_index = next(i for i, (_, p) in enumerate(self._profiles) if Path(p) == self.config_path)
        except StopIteration:
            current_index = 0
        self.profile_combo.setCurrentIndex(current_index)
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        side.addWidget(self.profile_combo)
        side.addWidget(self.depth_mode_label)
        side.addWidget(self.depth_mode_combo)
        for label, slider in (
            (self.center_label, self.center_slider),
            (self.depth_label, self.depth_slider),
            (self.width_label, self.width_slider),
            (self.curve_label, self.curve_slider),
        ):
            side.addWidget(label)
            side.addWidget(slider)
        side.addWidget(self.yolo_label)
        side.addWidget(self.yolo_combo)
        side.addWidget(self.quality_label)
        side.addWidget(self.quality_combo)
        side.addWidget(self.display_quality_label)
        side.addWidget(self.display_quality_combo)
        side.addWidget(self.thickness_label)
        side.addWidget(self.thickness_combo)
        side.addWidget(self.skip_label)
        side.addWidget(self.skip_combo)
        side.addWidget(QLabel("機能"))
        for checkbox in (
            self.chk_detection,
            self.chk_lanes,
            self.chk_risk,
            self.chk_signs,
            self.chk_enhancement,
            self.chk_mask,
        ):
            side.addWidget(checkbox)
        side.addWidget(self.roi_mode_label)
        side.addWidget(self.roi_mode_combo)
        for lbl, sld in (
            (self.roi_rect_x_label, self.roi_rect_x_slider),
            (self.roi_rect_y_label, self.roi_rect_y_slider),
            (self.roi_rect_w_label, self.roi_rect_w_slider),
            (self.roi_rect_h_label, self.roi_rect_h_slider),
        ):
            side.addWidget(lbl)
            side.addWidget(sld)
        self.btn_settings = QPushButton("詳細設定...")
        self.btn_settings.setToolTip("プロファイル YAML の全項目を編集 (ライブ反映)")
        self.btn_settings.clicked.connect(self._open_settings_dialog)
        side.addWidget(self.btn_settings)
        self.btn_save_profile = QPushButton("現在の設定を保存...")
        self.btn_save_profile.setToolTip("現在の cfg を config/custom_<名前>.yaml に保存しプロファイル一覧に追加")
        self.btn_save_profile.clicked.connect(self._save_current_as_custom)
        side.addWidget(self.btn_save_profile)
        side.addStretch(1)

        self.alert_table = QTableWidget(0, 4)
        self.alert_table.setHorizontalHeaderLabels(["level", "kind", "target", "message"])
        self.alert_table.verticalHeader().setVisible(False)
        self.alert_table.setMaximumHeight(180)

        center = QVBoxLayout()
        center.addWidget(self.video_label, 1)
        center.addWidget(self.alert_table)

        main = QHBoxLayout()
        left = QWidget()
        left.setLayout(side)
        left_scroll = QScrollArea()
        left_scroll.setWidget(left)
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(200)
        left_scroll.setMaximumWidth(280)
        self.setMinimumSize(560, 400)
        main.addWidget(left_scroll)
        main.addLayout(center, 1)

        ctrl = QHBoxLayout()
        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(self.btn_stop)
        ctrl.addWidget(self.seek_slider, 1)
        ctrl.addWidget(self.fps_label)
        ctrl.addWidget(self.frame_label)
        ctrl.addWidget(self.lag_label)
        ctrl.addWidget(self.lag_avg_label)

        layout = QVBoxLayout()
        layout.addLayout(main, 1)
        layout.addLayout(ctrl)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

        self.btn_play.clicked.connect(self._play_pause)
        self.btn_stop.clicked.connect(self._stop)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        open_action = QAction("動画ファイルを開く...", self)
        open_action.triggered.connect(self._open_file)
        camera_action = QAction("カメラを選択...", self)
        camera_action.triggered.connect(self._open_camera)
        file_menu.addAction(open_action)
        file_menu.addAction(camera_action)

    def _checkbox(self, text: str, key: str) -> QCheckBox:
        checkbox = QCheckBox(text)
        checkbox.setChecked(bool(self.cfg.get("ui", {}).get(key, True)))
        checkbox.stateChanged.connect(self._sync_feature_flags)
        checkbox.setProperty("config_key", key)
        return checkbox

    def _sync_feature_flags(self) -> None:
        ui_cfg = self.cfg.setdefault("ui", {})
        lane_cfg = self.cfg.setdefault("lane", {})
        for slider in (self.center_slider, self.depth_slider, self.width_slider, self.curve_slider):
            lane_cfg[str(slider.property("config_key"))] = slider.value() / 100
        lane_cfg["auto_depth"] = self.depth_mode_combo.currentIndex() == 0
        for checkbox in (
            self.chk_detection,
            self.chk_lanes,
            self.chk_risk,
            self.chk_signs,
            self.chk_enhancement,
            self.chk_mask,
        ):
            ui_cfg[str(checkbox.property("config_key"))] = checkbox.isChecked()
        # 処理解像度・表示解像度・解析間隔・YOLOモデル
        _, width_value = self._quality_options[self.quality_combo.currentIndex()]
        ui_cfg["max_process_width"] = int(width_value)
        _, display_width_value = self._display_quality_options[self.display_quality_combo.currentIndex()]
        ui_cfg["display_max_width"] = int(display_width_value)
        _, thickness_value = self._thickness_options[self.thickness_combo.currentIndex()]
        ui_cfg["overlay_size_scale"] = float(thickness_value)
        _, skip_value = self._skip_options[self.skip_combo.currentIndex()]
        detector_cfg = self.cfg.setdefault("detector", {})
        detector_cfg["every_n_frames"] = int(skip_value)
        lane_cfg["every_n_frames"] = int(skip_value)
        _, yolo_weights = self._yolo_options[self.yolo_combo.currentIndex()]
        detector_cfg["weights"] = yolo_weights
        # ROI モード + 矩形パラメータ
        _, roi_mode = self._roi_mode_options[self.roi_mode_combo.currentIndex()]
        ui_cfg["roi_mode"] = roi_mode
        ui_cfg["roi_rect"] = {
            "x_ratio": self.roi_rect_x_slider.value() / 100,
            "y_ratio": self.roi_rect_y_slider.value() / 100,
            "w_ratio": self.roi_rect_w_slider.value() / 100,
            "h_ratio": self.roi_rect_h_slider.value() / 100,
        }
        self._set_roi_rect_sliders_enabled(roi_mode == "rectangle")
        # 再生中ならスレッドに通知して Pipeline へ live 反映
        if self.thread is not None and hasattr(self.thread, "apply_settings"):
            self.thread.apply_settings(self.cfg)

    def _lane_slider(
        self,
        text: str,
        key: str,
        min_value: int,
        max_value: int,
        scale: int,
        invert_label: bool = False,
    ) -> tuple[QLabel, QSlider]:
        label = QLabel()
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_value, max_value)
        slider.setValue(int(float(self.cfg.get("lane", {}).get(key, 0.5 if key == "center_x_ratio" else 0.0)) * scale))
        slider.setProperty("config_key", key)
        slider.setProperty("label_text", text)
        slider.setProperty("invert_label", invert_label)
        slider.valueChanged.connect(self._sync_feature_flags)
        slider.valueChanged.connect(lambda _value, target=slider, target_label=label: self._update_lane_slider_label(target_label, target))
        self._update_lane_slider_label(label, slider)
        return label, slider

    def _update_lane_slider_label(self, label: QLabel, slider: QSlider) -> None:
        value = slider.value()
        if bool(slider.property("invert_label")):
            value = 100 - value
        label.setText(f"{slider.property('label_text')}: {value}%")

    def _apply_feature_flags(self) -> None:
        ui_cfg = self.cfg.get("ui", {})
        lane_cfg = self.cfg.get("lane", {})
        for slider, label in (
            (self.center_slider, self.center_label),
            (self.depth_slider, self.depth_label),
            (self.width_slider, self.width_label),
            (self.curve_slider, self.curve_label),
        ):
            key = str(slider.property("config_key"))
            slider.blockSignals(True)
            slider.setValue(int(float(lane_cfg.get(key, slider.value() / 100)) * 100))
            slider.blockSignals(False)
            self._update_lane_slider_label(label, slider)
        for checkbox in (
            self.chk_detection,
            self.chk_lanes,
            self.chk_risk,
            self.chk_signs,
            self.chk_enhancement,
            self.chk_mask,
        ):
            key = str(checkbox.property("config_key"))
            checkbox.blockSignals(True)
            checkbox.setChecked(bool(ui_cfg.get(key, True)))
            checkbox.blockSignals(False)
        # 処理解像度・解析間隔の再同期
        current_w = int(ui_cfg.get("max_process_width", 0) or 0)
        try:
            qidx = next(i for i, (_, w) in enumerate(self._quality_options) if w == current_w)
        except StopIteration:
            qidx = 0
        self.quality_combo.blockSignals(True)
        self.quality_combo.setCurrentIndex(qidx)
        self.quality_combo.blockSignals(False)
        current_dw = int(ui_cfg.get("display_max_width", 0) or 0)
        try:
            didx = next(i for i, (_, w) in enumerate(self._display_quality_options) if w == current_dw)
        except StopIteration:
            didx = 0
        self.display_quality_combo.blockSignals(True)
        self.display_quality_combo.setCurrentIndex(didx)
        self.display_quality_combo.blockSignals(False)
        current_th = float(ui_cfg.get("overlay_size_scale", 1.0))
        try:
            tidx = next(i for i, (_, v) in enumerate(self._thickness_options) if abs(v - current_th) < 1e-3)
        except StopIteration:
            tidx = 2
        self.thickness_combo.blockSignals(True)
        self.thickness_combo.setCurrentIndex(tidx)
        self.thickness_combo.blockSignals(False)
        current_n = int(self.cfg.get("detector", {}).get("every_n_frames", 1))
        try:
            sidx = next(i for i, (_, n) in enumerate(self._skip_options) if n == current_n)
        except StopIteration:
            sidx = 0
        self.skip_combo.blockSignals(True)
        self.skip_combo.setCurrentIndex(sidx)
        self.skip_combo.blockSignals(False)
        current_w_yolo = str(self.cfg.get("detector", {}).get("weights", "models/yolo11n.pt"))
        try:
            yidx = next(i for i, (_, p) in enumerate(self._yolo_options) if p == current_w_yolo)
        except StopIteration:
            yidx = 0
        self.yolo_combo.blockSignals(True)
        self.yolo_combo.setCurrentIndex(yidx)
        self.yolo_combo.blockSignals(False)
        # ROI モード + 矩形パラメータ
        current_mode = str(ui_cfg.get("roi_mode", "off"))
        if current_mode == "off" and bool(ui_cfg.get("enable_roi_crop", False)):
            current_mode = "trapezoid"
        try:
            ridx = next(i for i, (_, m) in enumerate(self._roi_mode_options) if m == current_mode)
        except StopIteration:
            ridx = 0
        self.roi_mode_combo.blockSignals(True)
        self.roi_mode_combo.setCurrentIndex(ridx)
        self.roi_mode_combo.blockSignals(False)
        rect_cfg = ui_cfg.get("roi_rect", {}) or {}
        for slider, key, default in (
            (self.roi_rect_x_slider, "x_ratio", 0.05),
            (self.roi_rect_y_slider, "y_ratio", 0.30),
            (self.roi_rect_w_slider, "w_ratio", 0.90),
            (self.roi_rect_h_slider, "h_ratio", 0.65),
        ):
            slider.blockSignals(True)
            slider.setValue(int(float(rect_cfg.get(key, default)) * 100))
            slider.blockSignals(False)
        self._set_roi_rect_sliders_enabled(current_mode == "rectangle")

    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "動画選択", "", "Videos (*.mp4 *.mov *.avi *.mkv)")
        if path:
            self._last_source_factory = lambda p=path: VideoFileSource(p)
            self._start_source()

    def _open_camera(self) -> None:
        devices = CameraSource.list_devices()
        if not devices:
            self.video_label.setText("カメラが見つかりません")
            return
        labels = [f"Camera {idx}" for idx in devices]
        selected, ok = QInputDialog.getItem(self, "カメラ選択", "デバイス:", labels, 0, False)
        if ok and selected:
            idx = devices[labels.index(selected)]
            self._last_source_factory = lambda i=idx: CameraSource(i)
            self._start_source()

    def _start_source(self) -> None:
        """factory から新しいソースを作り、新しい thread を起動する。"""
        if self._last_source_factory is None:
            return
        self._stop()
        self._sync_feature_flags()
        source = self._last_source_factory()
        self.thread = InferenceThread(source, self.cfg)
        self.thread.frame_ready.connect(self._on_frame)
        self.thread.error.connect(self._on_error)
        self.thread.finished_signal.connect(self._on_finished)
        self.thread.start()
        self.btn_play.setText("一時停止")

    def _on_frame(self, frame: np.ndarray, meta: dict) -> None:
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)
        self.fps_label.setText(f"FPS: {meta.get('fps', 0):.1f}")
        self.frame_label.setText(f"Frame: {meta.get('frame_idx', 0)}")
        lag_pct = float(meta.get("lag_percent", 0.0))
        ratio = float(meta.get("realtime_ratio", 1.0))
        speed_pct = ratio * 100.0
        if lag_pct < 5:
            color, status = "#3c3", "リアルタイム"
        elif lag_pct < 20:
            color, status = "#cc3", "やや遅延"
        elif lag_pct < 50:
            color, status = "#e83", "遅延"
        else:
            color, status = "#e33", "重い遅延"
        self.lag_label.setText(f"実時間比 {speed_pct:.0f}% (-{lag_pct:.0f}% {status})")
        self.lag_label.setStyleSheet(f"color: {color}; font-weight: bold;")
        avg_ratio = float(meta.get("avg_realtime_ratio", 1.0))
        avg_lag_pct = float(meta.get("avg_lag_percent", 0.0))
        avg_speed_pct = avg_ratio * 100.0
        if avg_lag_pct < 5:
            avg_color = "#3c3"
        elif avg_lag_pct < 20:
            avg_color = "#cc3"
        elif avg_lag_pct < 50:
            avg_color = "#e83"
        else:
            avg_color = "#e33"
        self.lag_avg_label.setText(f"平均 {avg_speed_pct:.0f}% (-{avg_lag_pct:.0f}%)")
        self.lag_avg_label.setStyleSheet(f"color: {avg_color};")
        frame_count = meta.get("frame_count")
        if frame_count:
            self.seek_slider.setEnabled(True)
            self.seek_slider.blockSignals(True)
            self.seek_slider.setRange(0, int(frame_count) - 1)
            self.seek_slider.setValue(int(meta.get("frame_idx", 0)))
            self.seek_slider.blockSignals(False)
        self._update_alerts(meta.get("alerts", []))

    def _update_alerts(self, alerts) -> None:
        self.alert_table.setRowCount(len(alerts))
        for row, alert in enumerate(alerts):
            values = [alert.level, alert.kind, alert.target_id if alert.target_id is not None else "-", alert.message]
            for col, value in enumerate(values):
                self.alert_table.setItem(row, col, QTableWidgetItem(str(value)))
        self.alert_table.resizeColumnsToContents()

    def _on_error(self, message: str) -> None:
        self.video_label.setText(message)

    def _on_finished(self) -> None:
        self.btn_play.setText("再生/一時停止")

    def _play_pause(self) -> None:
        # thread が無い場合 → 最後のソースで再起動
        if self.thread is None:
            if self._last_source_factory is not None:
                self._start_source()
            return
        if self.thread.paused:
            self.thread.resume()
            self.btn_play.setText("一時停止")
        else:
            self.thread.pause()
            self.btn_play.setText("再生")

    def _seek(self) -> None:
        if self.thread is not None:
            self.thread.seek(self.seek_slider.value())

    def _stop(self) -> None:
        if self.thread is not None:
            try:
                self.thread.stop()
                # 3 秒待っても終わらない場合は強制終了（カメラ read() ブロック等の対策）
                if not self.thread.wait(3000):
                    self.thread.requestInterruption()
                    self.thread.terminate()
                    self.thread.wait(1000)
            except Exception:
                pass
            self.thread = None
        self.btn_play.setText("再生/一時停止")

    def _make_roi_slider(self, text: str, key: str, value: int) -> tuple[QLabel, QSlider]:
        label = QLabel(f"{text}: {value}%")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(value)
        slider.setProperty("roi_key", key)
        slider.setProperty("label_text", text)
        slider.valueChanged.connect(self._sync_feature_flags)
        slider.valueChanged.connect(lambda v, lbl=label, t=text: lbl.setText(f"{t}: {v}%"))
        return label, slider

    def _set_roi_rect_sliders_enabled(self, enabled: bool) -> None:
        for w in (self.roi_rect_x_slider, self.roi_rect_y_slider,
                  self.roi_rect_w_slider, self.roi_rect_h_slider):
            w.setEnabled(enabled)
        for w in (self.roi_rect_x_label, self.roi_rect_y_label,
                  self.roi_rect_w_label, self.roi_rect_h_label):
            w.setStyleSheet("" if enabled else "color: #777;")

    def _build_profile_list(self) -> list[tuple[str, str]]:
        builtins = [
            ("標準 (MPS / 推奨)", "config/realtime_cpu.yaml"),
            ("フル品質 (全機能)", "config/full_quality.yaml"),
            ("超軽量", "config/turbo_cpu.yaml"),
            ("映像のみ", "config/view_only.yaml"),
            ("Pi 最低構成 ver1", "config/pi_minimal_ver1.yaml"),
        ]
        # カスタムスロットは常に末尾に 1 つだけ存在
        custom_label = "カスタム" + (" ★" if custom_profile_exists() else " (未保存)")
        return builtins + [(custom_label, str(CUSTOM_PROFILE_PATH))]

    def _save_current_as_custom(self) -> None:
        save_custom_profile(self.cfg)
        # ラベル更新 (★ マーク)
        self._profiles = self._build_profile_list()
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for label, _ in self._profiles:
            self.profile_combo.addItem(label)
        # カスタム枠を選択状態に
        custom_idx = len(self._profiles) - 1
        self.profile_combo.setCurrentIndex(custom_idx)
        self.profile_combo.blockSignals(False)
        self.config_path = Path(CUSTOM_PROFILE_PATH)

    def _open_settings_dialog(self) -> None:
        # default = 現在ロードされているプロファイルのファイル値（リセット先）
        from src.utils.config import load_config
        default_cfg = load_config(self.config_path)
        if self._settings_dialog is None:
            dialog = SettingsDialog(self.cfg, self, default_cfg=default_cfg)
            dialog.settingsChanged.connect(self._on_dialog_settings_changed)
            self._settings_dialog = dialog
        else:
            self._settings_dialog.cfg = self.cfg
            self._settings_dialog.set_default_snapshot(default_cfg)
            self._settings_dialog.refresh_from_cfg()
        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    def _on_dialog_settings_changed(self, cfg: dict) -> None:
        """ダイアログで値が変わったら Pipeline へ即時反映し、左パネル UI とも同期する。"""
        self.cfg = cfg
        # 左パネル側の値（処理解像度コンボ、解析間隔コンボ、YOLO コンボ、各チェック）を再同期
        self._apply_feature_flags()
        if self.thread is not None and hasattr(self.thread, "apply_settings"):
            self.thread.apply_settings(self.cfg)

    def _on_profile_changed(self, index: int) -> None:
        if index < 0 or index >= len(self._profiles):
            return
        _, path = self._profiles[index]
        target = Path(path)
        # カスタムが未保存ならコンボの選択を巻き戻し、標準にフォールバック
        if target == Path(CUSTOM_PROFILE_PATH) and not target.exists():
            self.video_label.setText("カスタムプロファイル未保存。詳細設定を編集して「現在の設定を保存」してください。")
            return
        self.config_path = target
        self.cfg = load_config(path)
        self._apply_feature_flags()
        if self._settings_dialog is not None:
            self._settings_dialog.cfg = self.cfg
            self._settings_dialog.set_default_snapshot(self.cfg)
            self._settings_dialog.refresh_from_cfg()
        # 再生中なら停止（次の動画/カメラ起動で新 cfg が反映される）
        if self.thread is not None:
            self._stop()
