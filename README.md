# 图片实例分割标注结果显示工具（Python + Qt）

本项目提供一个基于 Python + Qt（PyQt5）的桌面工具，用于查看 COCO 格式实例分割标注结果，并支持实例可视化开关、实例删除和保存修改后的标注文件。

---

## 1. 功能概览

本工具已实现以下功能：

1. 图片显示：支持打开单张图片、批量导入图片文件夹。  
2. 左侧图片列表：批量导入后左侧显示全部文件名，点击即可切换显示。  
3. 上一张/下一张快捷键：支持键盘快速切图。  
4. COCO 标注导入：可导入 COCO annotation JSON，解析实例分割数据（支持 RLE/Polygon）。  
5. 分割结果叠加显示：不同实例采用不同颜色，半透明 mask 覆盖原图，并绘制轮廓。  
6. 右侧实例 label 列表：以“class_name + id”显示，并附带颜色块；可勾选显示/隐藏实例。  
7. 实例删除功能：支持按钮和快捷键（Delete / Backspace）删除某个 instance。  
8. 撤销删除功能：支持快捷键 Ctrl+Z。  
9. 保存功能：支持快捷键 Ctrl+S 保存，按 COCO 原格式输出 JSON。  
10. 图像交互：支持滚轮缩放、鼠标中键/右键平移、鼠标左键点选实例。  
11. 使用文档：即当前 README。
12. 文件对话框记忆：打开/保存文件时自动记忆并定位到上次访问目录。

---

## 2. 项目文件

- app.py：主程序入口（Qt GUI + COCO 解析 + 可视化 + 删除 + 保存）
- requirements.txt：依赖列表
- _annotations.coco.json：示例 COCO 标注文件（你提供）

---

## 3. 环境要求

- 操作系统：Linux / Windows / macOS
- Python：建议 3.9+

依赖包：
- PyQt5
- numpy
- opencv-python-headless
- pycocotools

> 说明：你的 COCO 示例中 `segmentation.counts` 为压缩 RLE 字符串，解码依赖 `pycocotools`。

---

## 4. 安装与运行

在项目根目录执行：

```bash
pip install -r requirements.txt
python app.py
```

启动后会打开 GUI 主界面。

---

## 5. 界面说明

界面分为三栏：

- 左侧：图片列表（批量导入后显示所有文件名）
- 中间：图片显示区（原图 + 半透明实例分割叠加）
- 右侧：实例列表（颜色块 + label + 显示开关）

顶部按钮区：

- 打开单张图片
- 批量导入图片
- 导入COCO标注
- 上一张
- 下一张
- 删除选中实例
- 撤销删除
- 保存标注JSON

---

## 6. 操作流程（推荐）

### 第一步：导入图片

可选两种方式：

1. 单张导入：点击“打开单张图片”
2. 批量导入：点击“批量导入图片”，直接选择文件夹，程序自动加载该文件夹下全部图片

批量导入后，左侧会显示文件名列表，点击任意文件名即可切换图像。

### 目录记忆（快速访问）

打开/保存相关对话框会记忆上次访问的目录。下次执行打开图片、导入 COCO、保存 JSON 时，会默认定位到最近一次使用的位置。

### 第二步：导入 COCO 标注

点击“导入COCO标注”，选择 `_annotations.coco.json`（或你的其他 COCO 文件）。

程序会自动根据以下规则匹配图片与标注中的 `images`：

1. 优先按绝对路径匹配（COCO `file_name` 相对 JSON 路径拼接后）
2. 若失败，按文件名（basename）匹配

### 第三步：查看/控制实例显示

右侧会出现实例列表，格式为：

- `class_name_id`（例如 `car_12`）
- 左侧颜色块为该实例叠加颜色
- 勾选：显示实例
- 取消勾选：隐藏实例

图像区交互：
- 鼠标滚轮：缩放
- 鼠标中键或右键拖拽：平移
- 鼠标左键点击实例：按点击位置自动选中实例（右侧同步高亮）
- 鼠标左键双击：重置缩放/平移视图

### 第四步：删除实例

在右侧先点击目标实例（或勾选目标实例），然后：

- 点击“删除选中实例”按钮，或
- 使用快捷键 Delete / Backspace

删除会直接修改内存中的标注数据（当前会弹确认框）。

### 第五步：保存结果

点击“保存标注JSON”或按 Ctrl+S，选择输出路径。

保存后的 JSON 仍保持 COCO 格式结构（含 `info/images/annotations/categories`），并反映你删除后的实例结果。

### 第六步：撤销删除

若误删实例，可点击“撤销删除”或按 Ctrl+Z，恢复最近一次删除的实例。

---

## 7. 快捷键说明

- 上一张：A / 左方向键
- 下一张：D / 右方向键
- 删除实例：Delete / Backspace
- 撤销删除：Ctrl + Z
- 保存：Ctrl + S

---

## 8. COCO 格式兼容说明

程序支持：

1. `segmentation` 为 Polygon（list）
2. `segmentation` 为 RLE（dict，含 `counts` 和 `size`）
   - 包括压缩 RLE 字符串（需 `pycocotools`）

你提供的 `_annotations.coco.json` 属于典型 COCO RLE 形式，程序可直接解析并叠加显示。

---

## 9. 注意事项

1. 若某张图未显示实例，可能原因：
   - 该图在 COCO 中没有对应 `image_id`
   - 图片路径/文件名无法匹配 COCO `images.file_name`
2. 删除操作仅在内存生效，必须“保存”后才会写入 JSON 文件。
3. 当前未实现撤销（Undo），建议先另存为新文件。

---

## 10. 后续可扩展项（可按需继续开发）

- 撤销/重做（Undo/Redo）
- 实例搜索过滤（按类别）
- 批量删除同类别实例
- 实例属性编辑（category_id、bbox、area 重算）
- 缩放/平移/鼠标拾取实例
- 自动加载 COCO 中全部图像列表

---

## 11. 常见问题

### Q1：启动报 `No module named pycocotools`
安装依赖：

```bash
pip install pycocotools
```

### Q2：图像能显示但没有分割结果
请检查：
- 是否已导入 COCO 文件
- 图片文件名是否与 COCO 中 `images.file_name` 对应
- 右侧实例是否被取消勾选

### Q3：启动报 xcb / Qt platform plugin 错误
典型报错：
- `Could not load the Qt platform plugin "xcb" in .../cv2/qt/plugins`

原因：`opencv-python` 自带 Qt 插件路径会与 PyQt5 冲突。

处理方式：
1. 使用本项目当前依赖（`opencv-python-headless`）。
2. 若环境里已装过 `opencv-python`，先卸载再重装依赖。
3. 若在无桌面会话（无 `DISPLAY`/`WAYLAND_DISPLAY`）环境运行，程序会自动切到 `offscreen` 模式（可用于验证逻辑，但不可见窗口）。

### Q4：删除后为什么 JSON 没变
因为删除只改内存，需要执行“保存标注JSON”或按 Ctrl+S 输出到文件。

---

## 12. 启动示例

```bash
cd /home/robot/Code/MySegLabelTool
pip install -r requirements.txt
python app.py
```

完成后即可在 GUI 中进行图片切换、实例显示控制、删除与保存。
