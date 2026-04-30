import json
import os
import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

def _sanitize_qt_runtime_env():
    """避免 OpenCV 自带 Qt 插件路径污染，导致 PyQt5 xcb 加载失败。"""
    for key in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        value = os.environ.get(key, "")
        if "cv2/qt/plugins" in value.replace("\\", "/"):
            os.environ.pop(key, None)

    # 无图形会话时，避免直接崩溃（可用于远程/容器环境调试）。
    if sys.platform.startswith("linux"):
        has_gui_session = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if not has_gui_session and "QT_QPA_PLATFORM" not in os.environ:
            os.environ["QT_QPA_PLATFORM"] = "offscreen"


_sanitize_qt_runtime_env()

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QPointF, QSettings, Qt
from PyQt5.QtGui import QImage, QKeySequence, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

try:
    from pycocotools import mask as mask_utils
except Exception:
    mask_utils = None


@dataclass
class LoadedImage:
    path: str
    display_name: str
    coco_image_id: Optional[int] = None


@dataclass
class InstanceView:
    ann_id: int
    image_id: int
    category_name: str
    color: Tuple[int, int, int]
    visible: bool = True


@dataclass
class AreaView:
    index: int
    area: int
    bbox: List[int]
    mask: np.ndarray


class CocoStore:
    def __init__(self):
        self.data: Optional[dict] = None
        self.path: Optional[str] = None
        self.base_dir: Optional[str] = None

        self.images_by_id: Dict[int, dict] = {}
        self.categories_by_id: Dict[int, dict] = {}
        self.anns_by_image_id: Dict[int, List[dict]] = {}
        self.ann_index_by_id: Dict[int, dict] = {}

    def clear(self):
        self.__init__()

    def load(self, json_path: str):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.path = json_path
        self.base_dir = os.path.dirname(json_path)

        self._rebuild_indexes()

    def _rebuild_indexes(self):
        if not self.data:
            self.images_by_id = {}
            self.categories_by_id = {}
            self.anns_by_image_id = {}
            self.ann_index_by_id = {}
            return

        self.images_by_id = {img["id"]: img for img in self.data.get("images", [])}
        self.categories_by_id = {cat["id"]: cat for cat in self.data.get("categories", [])}
        self.anns_by_image_id = {}
        self.ann_index_by_id = {}

        for ann in self.data.get("annotations", []):
            image_id = ann["image_id"]
            self.anns_by_image_id.setdefault(image_id, []).append(ann)
            self.ann_index_by_id[ann["id"]] = ann

    def remove_annotation(self, ann_id: int):
        if not self.data:
            return
        ann = self.ann_index_by_id.get(ann_id)
        if not ann:
            return

        image_id = ann["image_id"]
        if image_id in self.anns_by_image_id:
            self.anns_by_image_id[image_id] = [a for a in self.anns_by_image_id[image_id] if a["id"] != ann_id]

        self.data["annotations"] = [a for a in self.data.get("annotations", []) if a["id"] != ann_id]
        self.ann_index_by_id.pop(ann_id, None)

    def remove_annotation_with_backup(self, ann_id: int) -> Optional[dict]:
        if not self.data:
            return None

        ann = self.ann_index_by_id.get(ann_id)
        if not ann:
            return None

        annotations = self.data.get("annotations", [])
        removed_index = -1
        for i, a in enumerate(annotations):
            if a.get("id") == ann_id:
                removed_index = i
                break
        if removed_index < 0:
            return None

        ann_copy = deepcopy(ann)

        annotations.pop(removed_index)
        image_id = ann["image_id"]
        if image_id in self.anns_by_image_id:
            self.anns_by_image_id[image_id] = [a for a in self.anns_by_image_id[image_id] if a["id"] != ann_id]
        self.ann_index_by_id.pop(ann_id, None)

        return {
            "type": "instance",
            "ann": ann_copy,
            "index": removed_index,
        }

    def replace_annotation_with_backup(
        self,
        ann_id: int,
        updated_ann: Optional[dict],
        backup_type: str = "area",
        metadata: Optional[dict] = None,
    ) -> Optional[dict]:
        if not self.data:
            return None

        ann = self.ann_index_by_id.get(ann_id)
        if not ann:
            return None

        annotations = self.data.get("annotations", [])
        ann_index = -1
        for idx, item in enumerate(annotations):
            if item.get("id") == ann_id:
                ann_index = idx
                break
        if ann_index < 0:
            return None

        if updated_ann is not None and updated_ann.get("id") != ann_id:
            return None

        backup = {
            "type": backup_type,
            "ann": deepcopy(ann),
            "index": ann_index,
        }
        if metadata:
            backup.update(metadata)

        if updated_ann is None:
            annotations.pop(ann_index)
        else:
            annotations[ann_index] = deepcopy(updated_ann)

        self._rebuild_indexes()
        return backup

    def remove_image_with_backup(self, image_id: int) -> Optional[dict]:
        if not self.data:
            return None

        images = self.data.get("images", [])
        image_index = -1
        image_obj = None
        for idx, img in enumerate(images):
            if img.get("id") == image_id:
                image_index = idx
                image_obj = img
                break

        if image_index < 0 or image_obj is None:
            return None

        ann_backups: List[dict] = []
        annotations = self.data.get("annotations", [])
        for idx, ann in enumerate(annotations):
            if ann.get("image_id") == image_id:
                ann_backups.append({"ann": deepcopy(ann), "index": idx})

        for item in reversed(ann_backups):
            annotations.pop(item["index"])

        images.pop(image_index)
        self._rebuild_indexes()

        return {
            "type": "image",
            "image": deepcopy(image_obj),
            "image_index": image_index,
            "annotations": ann_backups,
        }

    def restore_annotation_from_backup(self, backup: dict) -> bool:
        if not self.data:
            return False
        if not backup or "ann" not in backup:
            return False

        ann = deepcopy(backup["ann"])
        ann_id = ann["id"]
        if ann_id in self.ann_index_by_id:
            return False

        annotations = self.data.get("annotations", [])
        index = backup.get("index", len(annotations))
        index = max(0, min(index, len(annotations)))
        annotations.insert(index, ann)

        image_id = ann["image_id"]
        self.anns_by_image_id.setdefault(image_id, []).append(ann)
        self.ann_index_by_id[ann_id] = ann
        return True

    def restore_annotation_state_from_backup(self, backup: dict) -> bool:
        if not self.data:
            return False
        if not backup or "ann" not in backup:
            return False

        ann = deepcopy(backup["ann"])
        ann_id = ann["id"]
        annotations = self.data.get("annotations", [])

        for idx, item in enumerate(annotations):
            if item.get("id") == ann_id:
                annotations[idx] = ann
                self._rebuild_indexes()
                return True

        index = backup.get("index", len(annotations))
        index = max(0, min(index, len(annotations)))
        annotations.insert(index, ann)
        self._rebuild_indexes()
        return True

    def restore_image_from_backup(self, backup: dict) -> bool:
        if not self.data:
            return False
        if not backup or "image" not in backup:
            return False

        image_obj = deepcopy(backup["image"])
        image_id = image_obj.get("id")
        if image_id in self.images_by_id:
            return False

        images = self.data.get("images", [])
        image_index = backup.get("image_index", len(images))
        image_index = max(0, min(image_index, len(images)))
        images.insert(image_index, image_obj)

        annotations = self.data.get("annotations", [])
        ann_backups = backup.get("annotations", [])
        ann_backups = sorted(ann_backups, key=lambda it: it.get("index", len(annotations)))
        for item in ann_backups:
            ann = deepcopy(item.get("ann"))
            if not ann:
                continue
            idx = item.get("index", len(annotations))
            idx = max(0, min(idx, len(annotations)))
            annotations.insert(idx, ann)

        self._rebuild_indexes()
        return True

    def save(self, out_path: str):
        if not self.data:
            return
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)


def seeded_color(seed_value: int) -> Tuple[int, int, int]:
    rng = random.Random(seed_value)
    return (
        rng.randint(30, 255),
        rng.randint(30, 255),
        rng.randint(30, 255),
    )


class ImageCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 480)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setAutoFillBackground(True)

        self._pixmap: Optional[QPixmap] = None
        self._message: str = "请先打开图片或导入批量图片"
        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)

        self._panning = False
        self._pan_last = QPoint(0, 0)

        self.on_image_clicked = None

    def set_message(self, message: str):
        self._message = message
        self._pixmap = None
        self.update()

    def set_rgb_image(self, rgb: np.ndarray, reset_view: bool = False):
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg.copy())
        self._message = ""
        if reset_view:
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)
        self.update()

    def _fit_scale(self) -> float:
        if not self._pixmap or self._pixmap.isNull() or self.width() <= 0 or self.height() <= 0:
            return 1.0
        return min(self.width() / self._pixmap.width(), self.height() / self._pixmap.height())

    def _total_scale(self) -> float:
        return self._fit_scale() * self._zoom

    def _widget_to_image(self, pos: QPoint) -> Optional[Tuple[float, float]]:
        if not self._pixmap or self._pixmap.isNull():
            return None

        scale = self._total_scale()
        if scale <= 0:
            return None

        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        img_x = (pos.x() - cx) / scale + self._pixmap.width() / 2.0
        img_y = (pos.y() - cy) / scale + self._pixmap.height() / 2.0

        if img_x < 0 or img_y < 0 or img_x >= self._pixmap.width() or img_y >= self._pixmap.height():
            return None
        return img_x, img_y

    def wheelEvent(self, event):
        if not self._pixmap or self._pixmap.isNull():
            return

        cursor_img = self._widget_to_image(event.pos())
        if cursor_img is None:
            return

        old_zoom = self._zoom
        if event.angleDelta().y() > 0:
            self._zoom *= 1.15
        else:
            self._zoom /= 1.15
        self._zoom = max(0.1, min(20.0, self._zoom))

        if abs(self._zoom - old_zoom) < 1e-9:
            return

        fit_scale = self._fit_scale()
        new_scale = fit_scale * self._zoom
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        img_center = QPointF(self._pixmap.width() / 2.0, self._pixmap.height() / 2.0)
        img_point = QPointF(cursor_img[0], cursor_img[1])

        target = QPointF(event.pos())
        mapped = QPointF((img_point.x() - img_center.x()) * new_scale, (img_point.y() - img_center.y()) * new_scale)
        self._pan = target - center - mapped
        self.update()

    def mousePressEvent(self, event):
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._panning = True
            self._pan_last = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.LeftButton and callable(self.on_image_clicked):
            img_pt = self._widget_to_image(event.pos())
            if img_pt is not None:
                self.on_image_clicked(int(round(img_pt[0])), int(round(img_pt[1])))

    def mouseMoveEvent(self, event):
        if not self._panning:
            return
        delta = event.pos() - self._pan_last
        self._pan = QPointF(self._pan.x() + delta.x(), self._pan.y() + delta.y())
        self._pan_last = event.pos()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.MiddleButton, Qt.RightButton):
            self._panning = False
            self.setCursor(Qt.ArrowCursor)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)

        if not self._pixmap or self._pixmap.isNull():
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, self._message)
            return

        scale = self._total_scale()
        painter.translate(self.width() / 2.0 + self._pan.x(), self.height() / 2.0 + self._pan.y())
        painter.scale(scale, scale)
        painter.drawPixmap(
            int(-self._pixmap.width() / 2.0),
            int(-self._pixmap.height() / 2.0),
            self._pixmap,
        )


class MainWindow(QMainWindow):
    IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("COCO实例分割结果显示工具")
        self.resize(1500, 900)

        self.settings = QSettings("MySegLabelTool", "SegViewer")
        self.last_dir: str = self.settings.value("last_dir", os.path.expanduser("~"), type=str)

        self.coco = CocoStore()
        self.images: List[LoadedImage] = []
        self.current_index = -1

        self.instance_views: List[InstanceView] = []
        self.instance_checkboxes: Dict[int, QCheckBox] = {}
        self.area_combos: Dict[int, QComboBox] = {}
        self.instance_rows: Dict[int, QWidget] = {}
        self.selected_ann_id: Optional[int] = None
        self.selected_area_index: Optional[int] = None

        self.current_base_rgb: Optional[np.ndarray] = None
        self.current_masks: Dict[int, np.ndarray] = {}
        self.current_area_infos: Dict[int, List[AreaView]] = {}
        self.undo_stack: List[dict] = []
        self.last_delete_context: str = "instance"

        self._build_ui()
        self._build_menu_and_shortcuts()

    def _get_dialog_dir(self) -> str:
        if self.last_dir and os.path.isdir(self.last_dir):
            return self.last_dir
        return os.path.expanduser("~")

    def _remember_path(self, path: str):
        if not path:
            return
        candidate = path if os.path.isdir(path) else os.path.dirname(path)
        if candidate and os.path.isdir(candidate):
            self.last_dir = candidate
            self.settings.setValue("last_dir", candidate)

    def _build_ui(self):
        root = QWidget(self)
        self.setCentralWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(8, 8, 8, 8)

        toolbar_layout = QHBoxLayout()
        self.btn_open_image = QPushButton("打开单张图片")
        self.btn_open_batch = QPushButton("批量导入图片")
        self.btn_open_coco = QPushButton("导入COCO标注")
        self.btn_prev = QPushButton("上一张")
        self.btn_next = QPushButton("下一张")
        self.btn_delete_instance = QPushButton("删除选中区域/实例")
        self.btn_undo = QPushButton("撤销删除")
        self.btn_save = QPushButton("保存标注JSON")

        for b in [
            self.btn_open_image,
            self.btn_open_batch,
            self.btn_open_coco,
            self.btn_prev,
            self.btn_next,
            self.btn_delete_instance,
            self.btn_undo,
            self.btn_save,
        ]:
            toolbar_layout.addWidget(b)

        toolbar_layout.addStretch(1)
        root_layout.addLayout(toolbar_layout)

        splitter = QSplitter(Qt.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("图片列表"))
        self.list_images = QListWidget()
        self.list_images.setFocusPolicy(Qt.ClickFocus)
        left_layout.addWidget(self.list_images)

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(0, 0, 0, 0)
        self.image_canvas = ImageCanvas()
        self.image_canvas.on_image_clicked = self.on_canvas_click
        center_layout.addWidget(self.image_canvas)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("实例列表（勾选=显示，多区域可下拉）"))

        self.instance_scroll = QScrollArea()
        self.instance_scroll.setFocusPolicy(Qt.ClickFocus)
        self.instance_scroll.setWidgetResizable(True)
        self.instance_scroll_content = QWidget()
        self.instance_layout = QVBoxLayout(self.instance_scroll_content)
        self.instance_layout.addStretch(1)
        self.instance_scroll.setWidget(self.instance_scroll_content)
        right_layout.addWidget(self.instance_scroll)

        splitter.addWidget(left_panel)
        splitter.addWidget(center_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([280, 880, 320])

        root_layout.addWidget(splitter)

        # events
        self.btn_open_image.clicked.connect(self.open_single_image)
        self.btn_open_batch.clicked.connect(self.open_batch_images)
        self.btn_open_coco.clicked.connect(self.open_coco_json)
        self.btn_prev.clicked.connect(self.prev_image)
        self.btn_next.clicked.connect(self.next_image)
        self.btn_delete_instance.clicked.connect(self.delete_selected_instance)
        self.btn_undo.clicked.connect(self.undo_delete)
        self.btn_save.clicked.connect(self.save_coco)

        self.list_images.currentRowChanged.connect(self.on_image_selected)
        self.list_images.itemClicked.connect(lambda _item: self._set_delete_context("image"))

    def _build_menu_and_shortcuts(self):
        menubar = self.menuBar()
        file_menu = menubar.addMenu("文件")

        act_open_img = QAction("打开单张图片", self)
        act_open_batch = QAction("批量导入图片", self)
        act_open_coco = QAction("导入COCO标注", self)
        act_undo = QAction("撤销删除", self)
        act_save = QAction("保存标注JSON", self)

        file_menu.addAction(act_open_img)
        file_menu.addAction(act_open_batch)
        file_menu.addAction(act_open_coco)
        file_menu.addAction(act_undo)
        file_menu.addSeparator()
        file_menu.addAction(act_save)

        act_open_img.triggered.connect(self.open_single_image)
        act_open_batch.triggered.connect(self.open_batch_images)
        act_open_coco.triggered.connect(self.open_coco_json)
        act_undo.triggered.connect(self.undo_delete)
        act_save.triggered.connect(self.save_coco)

        QShortcut(QKeySequence(Qt.Key_A), self, activated=self.prev_image)
        QShortcut(QKeySequence(Qt.Key_D), self, activated=self.next_image)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=self.prev_image)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=self.next_image)
        QShortcut(QKeySequence(Qt.Key_Delete), self, activated=self.delete_selected_instance)
        QShortcut(QKeySequence(Qt.Key_Backspace), self, activated=self.delete_selected_instance)
        QShortcut(QKeySequence("Ctrl+Z"), self, activated=self.undo_delete)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.save_coco)

    # ---------- image loading ----------

    def open_single_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            self._get_dialog_dir(),
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        self._remember_path(path)
        self.images = [
            LoadedImage(
                path=path,
                display_name=os.path.basename(path),
                coco_image_id=self._find_matching_coco_image_id(path),
            )
        ]
        self.refresh_image_list(select_idx=0)

    def open_batch_images(self):
        chooser = QMessageBox(self)
        chooser.setWindowTitle("批量导入")
        chooser.setText("请选择批量导入方式")
        btn_files = chooser.addButton("选择多张图片文件", QMessageBox.AcceptRole)
        btn_folder = chooser.addButton("选择文件夹", QMessageBox.AcceptRole)
        btn_cancel = chooser.addButton("取消", QMessageBox.RejectRole)
        chooser.exec_()

        clicked = chooser.clickedButton()
        if clicked == btn_cancel or clicked is None:
            return

        paths: List[str] = []
        if clicked == btn_files:
            file_paths, _ = QFileDialog.getOpenFileNames(
                self,
                "批量选择图片",
                self._get_dialog_dir(),
                "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)",
            )
            if not file_paths:
                return
            self._remember_path(file_paths[0])
            paths = file_paths
        elif clicked == btn_folder:
            folder = QFileDialog.getExistingDirectory(
                self,
                "选择图片文件夹（自动加载全部图片）",
                self._get_dialog_dir(),
            )
            if not folder:
                return
            self._remember_path(folder)
            all_entries = [os.path.join(folder, name) for name in os.listdir(folder)]
            paths = [p for p in all_entries if os.path.isfile(p) and os.path.splitext(p)[1].lower() in self.IMAGE_EXTS]
            if not paths:
                QMessageBox.information(self, "提示", "该文件夹下未找到支持的图片文件。")
                return

        self.images = []
        for p in sorted(paths):
            self.images.append(
                LoadedImage(
                    path=p,
                    display_name=os.path.basename(p),
                    coco_image_id=self._find_matching_coco_image_id(p),
                )
            )

        self.refresh_image_list(select_idx=0)

    def refresh_image_list(self, select_idx: int = 0):
        self.list_images.blockSignals(True)
        self.list_images.clear()
        for item in self.images:
            self.list_images.addItem(item.display_name)
        self.list_images.blockSignals(False)

        if self.images:
            select_idx = max(0, min(select_idx, len(self.images) - 1))
            self.list_images.setCurrentRow(select_idx)
            self.current_index = select_idx
            self.render_current_image()
        else:
            self.current_index = -1
            self.image_canvas.set_message("暂无图片")
            self.instance_views = []
            self.selected_ann_id = None
            self.selected_area_index = None
            self.current_masks = {}
            self.current_area_infos = {}
            self.clear_instance_panel()

    def on_image_selected(self, row: int):
        if row < 0 or row >= len(self.images):
            return
        self.current_index = row
        if self.list_images.hasFocus():
            self._set_delete_context("image")
        self.render_current_image()

    def prev_image(self):
        if not self.images:
            return
        new_idx = max(0, self.current_index - 1)
        self.list_images.setCurrentRow(new_idx)

    def next_image(self):
        if not self.images:
            return
        new_idx = min(len(self.images) - 1, self.current_index + 1)
        self.list_images.setCurrentRow(new_idx)

    # ---------- coco ----------

    def open_coco_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择COCO标注文件", self._get_dialog_dir(), "JSON (*.json)")
        if not path:
            return
        self._remember_path(path)

        try:
            self.coco.load(path)
            self.undo_stack = []
        except Exception as e:
            QMessageBox.critical(self, "加载失败", f"COCO文件加载失败:\n{e}")
            return

        # refresh mapping for existing images
        for i in range(len(self.images)):
            self.images[i].coco_image_id = self._find_matching_coco_image_id(self.images[i].path)

        if self.current_index >= 0:
            self.render_current_image()

        QMessageBox.information(self, "导入成功", f"已导入COCO标注: {os.path.basename(path)}")

    def _find_matching_coco_image_id(self, image_path: str) -> Optional[int]:
        if not self.coco.data:
            return None

        target_abs = os.path.abspath(image_path)
        target_name = os.path.basename(image_path)

        for img_id, img in self.coco.images_by_id.items():
            file_name = img.get("file_name", "")
            if not file_name:
                continue

            if self.coco.base_dir:
                candidate_abs = os.path.abspath(os.path.join(self.coco.base_dir, file_name))
                if candidate_abs == target_abs:
                    return img_id

            if os.path.basename(file_name) == target_name:
                return img_id

        return None

    def save_coco(self):
        if not self.coco.data:
            QMessageBox.warning(self, "提示", "尚未加载COCO标注文件。")
            return

        default_name = "annotations_modified.json"
        if self.coco.path:
            src_name = os.path.basename(self.coco.path)
            default_name = src_name.replace(".json", "_modified.json")

        default_path = os.path.join(self._get_dialog_dir(), default_name)
        out_path, _ = QFileDialog.getSaveFileName(self, "保存标注JSON", default_path, "JSON (*.json)")
        if not out_path:
            return
        self._remember_path(out_path)

        try:
            self.coco.save(out_path)
        except Exception as e:
            QMessageBox.critical(self, "保存失败", f"保存失败:\n{e}")
            return

        QMessageBox.information(self, "保存成功", f"标注已保存到:\n{out_path}")

    # ---------- rendering ----------

    def render_current_image(self):
        if self.current_index < 0 or self.current_index >= len(self.images):
            return

        item = self.images[self.current_index]
        bgr = cv2.imread(item.path, cv2.IMREAD_COLOR)
        if bgr is None:
            self.image_canvas.set_message(f"图片读取失败:\n{item.path}")
            self.current_base_rgb = None
            self.current_masks = {}
            self.current_area_infos = {}
            self.clear_instance_panel()
            return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.current_base_rgb = rgb

        anns = []
        if item.coco_image_id is not None and self.coco.data:
            anns = self.coco.anns_by_image_id.get(item.coco_image_id, [])

        old_visibility = {inst.ann_id: inst.visible for inst in self.instance_views}
        self.instance_views = []
        for ann in anns:
            ann_id = ann["id"]
            category_id = ann.get("category_id")
            cat_name = self.coco.categories_by_id.get(category_id, {}).get("name", f"cls_{category_id}")
            self.instance_views.append(
                InstanceView(
                    ann_id=ann_id,
                    image_id=ann["image_id"],
                    category_name=cat_name,
                    color=seeded_color(ann_id),
                    visible=old_visibility.get(ann_id, True),
                )
            )

        self.current_masks = {}
        self.current_area_infos = {}
        h, w = rgb.shape[:2]
        for ann in anns:
            mask = self._decode_segmentation(ann.get("segmentation"), h, w)
            if mask is not None:
                mask = (mask > 0).astype(np.uint8)
                self.current_masks[ann["id"]] = mask
                self.current_area_infos[ann["id"]] = self._split_mask_areas(mask)

        self._validate_current_selection()
        self.rebuild_instance_panel()
        self.refresh_canvas_only(rgb, reset_view=True)

    def refresh_canvas_only(self, rgb: Optional[np.ndarray] = None, reset_view: bool = False):
        if self.current_index < 0 or self.current_index >= len(self.images):
            return

        item = self.images[self.current_index]
        if rgb is None:
            rgb = self.current_base_rgb
            if rgb is None:
                bgr = cv2.imread(item.path, cv2.IMREAD_COLOR)
                if bgr is None:
                    self.image_canvas.set_message(f"图片读取失败:\n{item.path}")
                    return
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.current_base_rgb = rgb

        overlay_rgb = self._draw_instances(rgb, item.coco_image_id)
        self.show_rgb_image(overlay_rgb, reset_view=reset_view)

    def show_rgb_image(self, rgb: np.ndarray, reset_view: bool = False):
        self.image_canvas.set_rgb_image(rgb, reset_view=reset_view)

    def resizeEvent(self, event):
        super().resizeEvent(event)

    def _draw_instances(self, rgb: np.ndarray, coco_image_id: Optional[int]) -> np.ndarray:
        if coco_image_id is None or not self.coco.data:
            return rgb

        out = rgb.copy().astype(np.float32)
        h, w = out.shape[:2]

        visible_ann_ids = {inst.ann_id for inst in self.instance_views if inst.visible}
        anns = self.coco.anns_by_image_id.get(coco_image_id, [])

        for ann in anns:
            ann_id = ann["id"]
            if ann_id not in visible_ann_ids:
                continue

            mask = self.current_masks.get(ann_id)
            if mask is None:
                mask = self._decode_segmentation(ann.get("segmentation"), h, w)
            if mask is None:
                continue

            color = seeded_color(ann_id)
            area_infos = self.current_area_infos.get(ann_id)
            if area_infos:
                multi_area = len(area_infos) > 1
                for area_info in area_infos:
                    area_color = self._area_color(ann_id, area_info.index, color, multi_area)
                    is_selected_area = (
                        ann_id == self.selected_ann_id
                        and area_info.index == self.selected_area_index
                    )
                    alpha = 0.62 if is_selected_area else 0.38
                    m = area_info.mask > 0
                    out[m, 0] = out[m, 0] * (1 - alpha) + area_color[0] * alpha
                    out[m, 1] = out[m, 1] * (1 - alpha) + area_color[1] * alpha
                    out[m, 2] = out[m, 2] * (1 - alpha) + area_color[2] * alpha

                    contour_mask = (area_info.mask * 255).astype(np.uint8)
                    contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if is_selected_area:
                        cv2.drawContours(out, contours, -1, (255, 255, 255), 6)
                        cv2.drawContours(out, contours, -1, area_color, 3)
                    else:
                        cv2.drawContours(out, contours, -1, area_color, 2)
                continue

            alpha = 0.45
            m = mask > 0
            out[m, 0] = out[m, 0] * (1 - alpha) + color[0] * alpha
            out[m, 1] = out[m, 1] * (1 - alpha) + color[1] * alpha
            out[m, 2] = out[m, 2] * (1 - alpha) + color[2] * alpha

            contour_mask = (mask * 255).astype(np.uint8)
            contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            thickness = 4 if ann_id == self.selected_ann_id else 2
            cv2.drawContours(out, contours, -1, color, thickness)

        return np.clip(out, 0, 255).astype(np.uint8)

    def _decode_segmentation(self, segmentation, img_h: int, img_w: int) -> Optional[np.ndarray]:
        if segmentation is None:
            return None

        # Polygon list
        if isinstance(segmentation, list):
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            for poly in segmentation:
                if len(poly) < 6:
                    continue
                pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
                pts = np.round(pts).astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
            return mask

        # RLE (compressed or uncompressed)
        if isinstance(segmentation, dict) and "counts" in segmentation and "size" in segmentation:
            if mask_utils is None:
                return None
            try:
                rle = segmentation
                if isinstance(rle["counts"], list):
                    rle = mask_utils.frPyObjects(rle, rle["size"][0], rle["size"][1])
                decoded = mask_utils.decode(rle)
                if decoded.ndim == 3:
                    decoded = np.any(decoded, axis=2).astype(np.uint8)
                else:
                    decoded = decoded.astype(np.uint8)
                if decoded.shape[0] != img_h or decoded.shape[1] != img_w:
                    decoded = cv2.resize(decoded, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                return decoded
            except Exception:
                return None

        return None

    def _split_mask_areas(self, mask: np.ndarray) -> List[AreaView]:
        binary = (mask > 0).astype(np.uint8)
        if not np.any(binary):
            return []

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
        raw_areas = []
        for label_id in range(1, num_labels):
            x = int(stats[label_id, cv2.CC_STAT_LEFT])
            y = int(stats[label_id, cv2.CC_STAT_TOP])
            w = int(stats[label_id, cv2.CC_STAT_WIDTH])
            h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area <= 0:
                continue
            raw_areas.append((y, x, w, h, area, label_id))

        area_infos: List[AreaView] = []
        for index, (_y, _x, w, h, area, label_id) in enumerate(sorted(raw_areas), start=1):
            component_mask = (labels == label_id).astype(np.uint8)
            bbox = self._bbox_from_mask(component_mask)
            if bbox[2] <= 0 or bbox[3] <= 0:
                continue
            area_infos.append(
                AreaView(
                    index=index,
                    area=area,
                    bbox=bbox,
                    mask=component_mask,
                )
            )
        return area_infos

    def _area_color(
        self,
        ann_id: int,
        area_index: int,
        instance_color: Tuple[int, int, int],
        multi_area: bool,
    ) -> Tuple[int, int, int]:
        if not multi_area:
            return instance_color
        return seeded_color(ann_id * 10007 + area_index * 7919)

    def _bbox_from_mask(self, mask: np.ndarray) -> List[int]:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return [0, 0, 0, 0]
        x0 = int(xs.min())
        y0 = int(ys.min())
        x1 = int(xs.max())
        y1 = int(ys.max())
        return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]

    def _mask_to_polygons(self, mask: np.ndarray) -> List[List[float]]:
        contour_mask = ((mask > 0).astype(np.uint8) * 255)
        contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons: List[List[float]] = []
        for contour in contours:
            if len(contour) < 3 or cv2.contourArea(contour) <= 0:
                continue
            points = contour.reshape(-1, 2)
            if points.shape[0] < 3:
                continue
            polygons.append(points.astype(float).reshape(-1).tolist())
        return polygons

    def _mask_to_rle(self, mask: np.ndarray) -> Optional[dict]:
        if mask_utils is None:
            return None
        rle = mask_utils.encode(np.asfortranarray((mask > 0).astype(np.uint8)))
        counts = rle.get("counts")
        if isinstance(counts, bytes):
            rle["counts"] = counts.decode("ascii")
        rle["size"] = [int(mask.shape[0]), int(mask.shape[1])]
        return rle

    def _encode_mask_for_annotation(self, mask: np.ndarray, original_segmentation) -> Optional[object]:
        if isinstance(original_segmentation, list):
            polygons = self._mask_to_polygons(mask)
            if polygons or mask_utils is None:
                return polygons
            return self._mask_to_rle(mask)
        if isinstance(original_segmentation, dict):
            return self._mask_to_rle(mask)
        if mask_utils is not None:
            return self._mask_to_rle(mask)
        return self._mask_to_polygons(mask)

    def _validate_current_selection(self):
        all_ann_ids = [inst.ann_id for inst in self.instance_views]
        if not all_ann_ids:
            self.selected_ann_id = None
            self.selected_area_index = None
            return

        if self.selected_ann_id not in set(all_ann_ids):
            self.selected_ann_id = all_ann_ids[0]
            self.selected_area_index = None

        area_infos = self.current_area_infos.get(self.selected_ann_id, [])
        valid_area_indices = {area.index for area in area_infos}
        if valid_area_indices:
            if self.selected_area_index not in valid_area_indices:
                self.selected_area_index = area_infos[0].index
        else:
            self.selected_area_index = None

    # ---------- instance panel / editing ----------

    def clear_instance_panel(self):
        while self.instance_layout.count() > 0:
            item = self.instance_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.instance_checkboxes = {}
        self.area_combos = {}
        self.instance_rows = {}

    def rebuild_instance_panel(self):
        self.clear_instance_panel()

        if not self.instance_views:
            self.instance_layout.insertWidget(0, QLabel("当前图片无实例或未匹配到COCO图像"))
            return

        for idx, inst in enumerate(self.instance_views):
            row = QWidget()
            row_layout = QVBoxLayout(row)
            row_layout.setContentsMargins(4, 2, 4, 2)
            row_layout.setSpacing(2)

            top_layout = QHBoxLayout()
            top_layout.setContentsMargins(0, 0, 0, 0)

            color_box = QLabel()
            color_box.setFixedSize(14, 14)
            color_box.setStyleSheet(
                f"background-color: rgb({inst.color[0]}, {inst.color[1]}, {inst.color[2]}); border: 1px solid #333;"
            )

            cb = QCheckBox(f"{inst.category_name}_{inst.ann_id}")
            cb.setChecked(inst.visible)
            cb.stateChanged.connect(self.on_instance_visibility_changed)
            cb.clicked.connect(lambda _checked, ann_id=inst.ann_id: self._on_instance_checkbox_clicked(ann_id))

            top_layout.addWidget(color_box)
            top_layout.addWidget(cb)
            top_layout.addStretch(1)
            row_layout.addLayout(top_layout)

            area_infos = self.current_area_infos.get(inst.ann_id, [])
            if len(area_infos) > 1:
                combo = QComboBox()
                combo.setFocusPolicy(Qt.ClickFocus)
                for area_info in area_infos:
                    x, y, w, h = area_info.bbox
                    combo.addItem(
                        f"区域 {area_info.index}  面积 {area_info.area}  bbox {x},{y},{w},{h}",
                        area_info.index,
                    )

                selected_index = self.selected_area_index if inst.ann_id == self.selected_ann_id else area_infos[0].index
                for combo_idx in range(combo.count()):
                    if combo.itemData(combo_idx) == selected_index:
                        combo.setCurrentIndex(combo_idx)
                        break

                combo.currentIndexChanged.connect(
                    lambda _idx, ann_id=inst.ann_id: self._on_area_combo_changed(ann_id)
                )
                row_layout.addWidget(combo)
                self.area_combos[inst.ann_id] = combo

            self.instance_layout.insertWidget(idx, row)
            self.instance_checkboxes[inst.ann_id] = cb
            self.instance_rows[inst.ann_id] = row

        self.instance_layout.addStretch(1)
        self.refresh_instance_row_highlight()

    def on_instance_visibility_changed(self):
        for inst in self.instance_views:
            cb = self.instance_checkboxes.get(inst.ann_id)
            inst.visible = bool(cb and cb.isChecked())

        if self.selected_ann_id is not None:
            selected_cb = self.instance_checkboxes.get(self.selected_ann_id)
            if selected_cb and not selected_cb.isChecked():
                self.selected_ann_id = None
                self.selected_area_index = None
                self.refresh_instance_row_highlight()

        self.refresh_canvas_only()

    def refresh_instance_row_highlight(self):
        for ann_id, row in self.instance_rows.items():
            if ann_id == self.selected_ann_id:
                row.setStyleSheet("background: rgba(80, 120, 255, 60);")
            else:
                row.setStyleSheet("")

    def set_selected_ann(
        self,
        ann_id: Optional[int],
        area_index: Optional[int] = None,
        ensure_visible: bool = True,
    ):
        if ann_id is None or ann_id not in self.instance_checkboxes:
            self.selected_ann_id = None
            self.selected_area_index = None
            self.refresh_instance_row_highlight()
            self.refresh_canvas_only()
            return

        old_selected_ann_id = self.selected_ann_id
        self.selected_ann_id = ann_id
        area_infos = self.current_area_infos.get(ann_id, [])
        valid_area_indices = {area.index for area in area_infos}
        if area_index is None and ann_id == old_selected_ann_id and self.selected_area_index in valid_area_indices:
            area_index = self.selected_area_index
        if area_index not in valid_area_indices:
            area_index = area_infos[0].index if area_infos else None
        self.selected_area_index = area_index
        self._set_delete_context("instance")
        cb = self.instance_checkboxes.get(ann_id)
        if cb and ensure_visible and not cb.isChecked():
            cb.setChecked(True)
        if cb and not isinstance(QApplication.focusWidget(), QComboBox):
            cb.setFocus()

        combo = self.area_combos.get(ann_id)
        if combo is not None and area_index is not None:
            combo.blockSignals(True)
            for combo_idx in range(combo.count()):
                if combo.itemData(combo_idx) == area_index:
                    combo.setCurrentIndex(combo_idx)
                    break
            combo.blockSignals(False)

        self.refresh_instance_row_highlight()
        self.refresh_canvas_only()

    def on_canvas_click(self, x: int, y: int):
        picked = self._pick_instance_at(x, y)
        if picked is None:
            self.set_selected_ann(None, ensure_visible=True)
            return
        ann_id, area_index = picked
        self.set_selected_ann(ann_id, area_index=area_index, ensure_visible=True)

    def _on_instance_checkbox_clicked(self, ann_id: int):
        self._set_delete_context("instance")
        self.set_selected_ann(ann_id, ensure_visible=False)

    def _on_area_combo_changed(self, ann_id: int):
        combo = self.area_combos.get(ann_id)
        if combo is None:
            return
        area_index = combo.currentData()
        self._set_delete_context("instance")
        self.set_selected_ann(ann_id, area_index=area_index, ensure_visible=True)

    def _pick_instance_at(self, x: int, y: int) -> Optional[Tuple[int, Optional[int]]]:
        if self.current_index < 0 or self.current_index >= len(self.images):
            return None

        item = self.images[self.current_index]
        if item.coco_image_id is None:
            return None

        anns = self.coco.anns_by_image_id.get(item.coco_image_id, [])
        candidates: List[Tuple[int, Optional[int], float]] = []

        for ann in anns:
            ann_id = ann["id"]
            cb = self.instance_checkboxes.get(ann_id)
            if cb is not None and not cb.isChecked():
                continue

            mask = self.current_masks.get(ann_id)
            if mask is None:
                continue
            if y < 0 or x < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
                continue
            area_infos = self.current_area_infos.get(ann_id, [])
            for area_info in area_infos:
                if area_info.mask[y, x] > 0:
                    candidates.append((ann_id, area_info.index, float(area_info.area)))
                    break

            if not area_infos and mask[y, x] > 0:
                area = float(ann.get("area", np.sum(mask)))
                candidates.append((ann_id, None, area))

        if not candidates:
            return None

        # 多实例重叠时，优先选更小的实例
        candidates.sort(key=lambda it: it[2])
        ann_id, area_index, _area = candidates[0]
        return ann_id, area_index

    def _get_selected_ann_id(self) -> Optional[int]:
        if self.selected_ann_id is not None:
            return self.selected_ann_id

        # 选中的定义：具有键盘焦点或最近被点击的checkbox
        focused = QApplication.focusWidget()
        if isinstance(focused, QCheckBox):
            for ann_id, cb in self.instance_checkboxes.items():
                if cb is focused:
                    return ann_id
        if isinstance(focused, QComboBox):
            for ann_id, combo in self.area_combos.items():
                if combo is focused:
                    return ann_id

        # fallback: 返回第一个勾选中的实例
        for ann_id, cb in self.instance_checkboxes.items():
            if cb.isChecked():
                return ann_id
        return None

    def _get_selected_area_index(self, ann_id: int) -> Optional[int]:
        focused = QApplication.focusWidget()
        if isinstance(focused, QComboBox):
            for focused_ann_id, combo in self.area_combos.items():
                if combo is focused and focused_ann_id == ann_id:
                    return combo.currentData()

        if ann_id == self.selected_ann_id:
            area_infos = self.current_area_infos.get(ann_id, [])
            valid_area_indices = {area.index for area in area_infos}
            if self.selected_area_index in valid_area_indices:
                return self.selected_area_index

        combo = self.area_combos.get(ann_id)
        if combo is not None:
            return combo.currentData()

        area_infos = self.current_area_infos.get(ann_id, [])
        if len(area_infos) == 1:
            return area_infos[0].index
        return None

    def _set_delete_context(self, context: str):
        if context in ("image", "instance"):
            self.last_delete_context = context

    def _is_focus_inside(self, widget: QWidget) -> bool:
        focused = QApplication.focusWidget()
        while focused is not None:
            if focused is widget:
                return True
            focused = focused.parentWidget()
        return False

    def _is_delete_image_context(self) -> bool:
        if self._is_focus_inside(self.list_images):
            return True

        for cb in self.instance_checkboxes.values():
            if self._is_focus_inside(cb):
                return False
        for combo in self.area_combos.values():
            if self._is_focus_inside(combo):
                return False

        if self._is_focus_inside(self.instance_scroll) or self._is_focus_inside(self.image_canvas):
            return False

        return self.last_delete_context == "image"

    def delete_selected_instance(self):
        if self._is_delete_image_context():
            self.delete_selected_image()
            return
        self.delete_selected_instance_impl()

    def delete_selected_instance_impl(self):
        if not self.coco.data:
            QMessageBox.warning(self, "提示", "请先导入COCO标注文件。")
            return

        if self.current_index < 0 or self.current_index >= len(self.images):
            return

        ann_id = self._get_selected_ann_id()
        if ann_id is None:
            QMessageBox.information(self, "提示", "请先在右侧实例列表中点击一个实例。")
            return

        area_index = self._get_selected_area_index(ann_id)
        area_infos = self.current_area_infos.get(ann_id, [])
        if area_infos and area_index is not None:
            self.delete_selected_area_impl(ann_id, area_index)
            return

        ret = QMessageBox.question(
            self,
            "确认删除",
            f"确认删除实例 {ann_id} 吗？此操作会修改当前内存中的标注数据。",
        )
        if ret != QMessageBox.Yes:
            return

        backup = self.coco.remove_annotation_with_backup(ann_id)
        if backup is not None:
            self.undo_stack.append(backup)
        self.selected_ann_id = None
        self.selected_area_index = None
        self.render_current_image()

    def delete_selected_area_impl(self, ann_id: int, area_index: int):
        ann = self.coco.ann_index_by_id.get(ann_id)
        mask = self.current_masks.get(ann_id)
        area_info = self._find_area_info(ann_id, area_index)
        if ann is None or mask is None or area_info is None:
            QMessageBox.warning(self, "提示", "未找到当前选中的独立区域。")
            return

        area_infos = self.current_area_infos.get(ann_id, [])
        if len(area_infos) > 1:
            confirm_text = f"确认删除实例 {ann_id} 的区域 {area_index} 吗？\n该实例的其他区域会保留。"
        else:
            confirm_text = f"确认删除实例 {ann_id} 的唯一区域吗？\n删除后该实例会从标注中移除。"

        ret = QMessageBox.question(self, "确认删除", confirm_text)
        if ret != QMessageBox.Yes:
            return

        new_mask = (mask > 0).astype(np.uint8)
        new_mask[area_info.mask > 0] = 0

        updated_ann: Optional[dict] = None
        remaining_area = int(np.sum(new_mask > 0))
        if remaining_area > 0:
            segmentation = self._encode_mask_for_annotation(new_mask, ann.get("segmentation"))
            if segmentation is None:
                QMessageBox.warning(self, "提示", "当前环境无法重新编码该标注的mask，删除区域失败。")
                return

            updated_ann = deepcopy(ann)
            updated_ann["segmentation"] = segmentation
            updated_ann["area"] = remaining_area
            updated_ann["bbox"] = self._bbox_from_mask(new_mask)

        backup = self.coco.replace_annotation_with_backup(
            ann_id,
            updated_ann,
            backup_type="area",
            metadata={"area_index": area_index},
        )
        if backup is not None:
            self.undo_stack.append(backup)

        if remaining_area > 0:
            remaining_count = max(0, len(area_infos) - 1)
            self.selected_ann_id = ann_id
            self.selected_area_index = min(area_index, remaining_count) if remaining_count else None
        else:
            self.selected_ann_id = None
            self.selected_area_index = None
        self._set_delete_context("instance")
        self.render_current_image()

    def _find_area_info(self, ann_id: int, area_index: int) -> Optional[AreaView]:
        for area_info in self.current_area_infos.get(ann_id, []):
            if area_info.index == area_index:
                return area_info
        return None

    def delete_selected_image(self):
        if self.current_index < 0 or self.current_index >= len(self.images):
            return

        item = self.images[self.current_index]
        ret = QMessageBox.question(
            self,
            "确认删除",
            f"确认删除图片 {item.display_name} 吗？\n（图片文件本身不会被删除，仅从当前列表和标注中移除）",
        )
        if ret != QMessageBox.Yes:
            return

        deleted_idx = self.current_index
        deleted_item = deepcopy(item)

        backup: dict = {
            "type": "image",
            "ui_item": deleted_item,
            "ui_index": deleted_idx,
        }
        if self.coco.data and item.coco_image_id is not None:
            coco_backup = self.coco.remove_image_with_backup(item.coco_image_id)
            if coco_backup is not None:
                backup["coco"] = coco_backup

        self.images.pop(deleted_idx)
        self.undo_stack.append(backup)
        self._set_delete_context("image")

        next_idx = deleted_idx if deleted_idx < len(self.images) else len(self.images) - 1
        self.refresh_image_list(select_idx=max(0, next_idx))

    def undo_delete(self):
        if not self.undo_stack:
            QMessageBox.information(self, "提示", "没有可撤销的删除操作。")
            return

        backup = self.undo_stack.pop()
        if backup.get("type") == "image":
            coco_backup = backup.get("coco")
            if coco_backup is not None:
                restored = self.coco.restore_image_from_backup(coco_backup)
                if not restored:
                    QMessageBox.warning(self, "提示", "撤销失败：历史记录无效。")
                    return

            ui_item = backup.get("ui_item")
            if isinstance(ui_item, LoadedImage):
                restored_item = LoadedImage(
                    path=ui_item.path,
                    display_name=ui_item.display_name,
                    coco_image_id=ui_item.coco_image_id,
                )
            else:
                restored_item = LoadedImage(
                    path=ui_item.get("path", ""),
                    display_name=ui_item.get("display_name", ""),
                    coco_image_id=ui_item.get("coco_image_id"),
                )

            insert_idx = backup.get("ui_index", len(self.images))
            insert_idx = max(0, min(insert_idx, len(self.images)))
            self.images.insert(insert_idx, restored_item)
            self._set_delete_context("image")
            self.refresh_image_list(select_idx=insert_idx)
            return

        if backup.get("type") == "area":
            restored = self.coco.restore_annotation_state_from_backup(backup)
            if not restored:
                QMessageBox.warning(self, "提示", "撤销失败：历史记录无效。")
                return

            self.selected_ann_id = backup["ann"]["id"]
            self.selected_area_index = backup.get("area_index")
            self._set_delete_context("instance")
            self.render_current_image()
            return

        restored = self.coco.restore_annotation_from_backup(backup)
        if not restored:
            QMessageBox.warning(self, "提示", "撤销失败：历史记录无效。")
            return

        self.selected_ann_id = backup["ann"]["id"]
        self.selected_area_index = None
        self._set_delete_context("instance")
        self.render_current_image()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
