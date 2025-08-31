import gradio as gr
from PIL import Image, UnidentifiedImageError
from typing import List, Union, Tuple
import re
import math

def hex_to_rgb(color) -> Tuple[int,int,int]:
    """兼容多种颜色输入：
       - '#rrggbb' 或 '#rgb'
       - 'rgb(r,g,b)' 或 'rgba(r,g,b,a)'
       - (r,g,b) 或 [r,g,b]
       返回 (r,g,b)，解析失败时返回白色 (255,255,255)
    """
    if not color:
        return (255, 255, 255)
    # 已经是序列
    if isinstance(color, (tuple, list)):
        try:
            return tuple(int(max(0, min(255, int(c)))) for c in color[:3])
        except Exception:
            return (255, 255, 255)
    # 字符串处理
    if isinstance(color, str):
        s = color.strip()
        # 十六进制
        if s.startswith("#"):
            s = s.lstrip("#")
            if len(s) == 3:
                s = "".join([c*2 for c in s])
            if len(s) == 6:
                try:
                    return tuple(int(s[i:i+2], 16) for i in (0, 2, 4))
                except Exception:
                    return (255, 255, 255)
        # rgb(...) 或 rgba(...)
        if s.lower().startswith("rgb"):
            nums = re.findall(r"(-?\d+)", s)
            if len(nums) >= 3:
                try:
                    return tuple(min(255, max(0, int(n))) for n in nums[:3])
                except Exception:
                    return (255, 255, 255)
    # 不能解析时回退白色
    return (255, 255, 255)

def open_images(files: Union[List[str], str]):
    if not files:
        return []
    if isinstance(files, str):
        files = [files]
    images = []
    try:
        for fp in files:
            img = Image.open(fp).convert("RGB")
            images.append(img)
    except UnidentifiedImageError:
        raise ValueError("上传的文件中包含无法识别为图片的文件。")
    except Exception as e:
        raise ValueError(f"读取图片出错：{e}")
    return images

def resize_keep_aspect(img: Image.Image, target_w: int = None, target_h: int = None):
    w, h = img.size
    if target_w is None and target_h is None:
        return img
    if target_h is None:
        scale = target_w / w
    elif target_w is None:
        scale = target_h / h
    else:
        scale_w = target_w / w
        scale_h = target_h / h
        scale = min(scale_w, scale_h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return img.resize(new_size, Image.LANCZOS)

def layout_grid_metrics(images: List[Image.Image], cols: int, spacing: int):
    # images in list order -> fill rows left-to-right, top-to-bottom
    n = len(images)
    rows = math.ceil(n / cols)
    # compute column widths and row heights
    col_widths = [0] * cols
    row_heights = [0] * rows
    for idx, im in enumerate(images):
        r = idx // cols
        c = idx % cols
        col_widths[c] = max(col_widths[c], im.width)
        row_heights[r] = max(row_heights[r], im.height)
    total_w = sum(col_widths) + spacing * (cols - 1)
    total_h = sum(row_heights) + spacing * (rows - 1)
    return total_w, total_h, col_widths, row_heights

def render_grid(images: List[Image.Image], cols: int, spacing: int, bg_rgb: Tuple[int,int,int]):
    n = len(images)
    rows = math.ceil(n / cols)
    total_w, total_h, col_widths, row_heights = layout_grid_metrics(images, cols, spacing)
    out = Image.new("RGB", (total_w, total_h), bg_rgb)
    # compute x offsets for columns and y offsets for rows
    x_offsets = []
    x = 0
    for w in col_widths:
        x_offsets.append(x)
        x += w + spacing
    y_offsets = []
    y = 0
    for h in row_heights:
        y_offsets.append(y)
        y += h + spacing
    # paste each image centered in its cell
    for idx, im in enumerate(images):
        r = idx // cols
        c = idx % cols
        cell_x = x_offsets[c]
        cell_y = y_offsets[r]
        cell_w = col_widths[c]
        cell_h = row_heights[r]
        paste_x = cell_x + (cell_w - im.width) // 2
        paste_y = cell_y + (cell_h - im.height) // 2
        out.paste(im, (paste_x, paste_y))
    return out, total_w, total_h

def find_best_grid(images: List[Image.Image], spacing: int, bg_rgb: Tuple[int,int,int],
                   max_cols_search: int, objective: str, order_strategy: str):
    n = len(images)
    if max_cols_search <= 0:
        max_cols_search = n
    max_cols_search = min(max_cols_search, n)
    # generate different orderings to try
    def order_images(strategy):
        if strategy == "original":
            return images[:]
        if strategy == "width":
            return sorted(images, key=lambda im: im.width, reverse=True)
        if strategy == "height":
            return sorted(images, key=lambda im: im.height, reverse=True)
        if strategy == "area":
            return sorted(images, key=lambda im: im.width*im.height, reverse=True)
        return images[:]

    best = None  # tuple (metric_value, out_image, cols, w, h, order_name)
    strategies = [order_strategy] if order_strategy != "all" else ["original","width","height","area"]
    for cols in range(1, max_cols_search+1):
        for strat in strategies:
            seq = order_images(strat)
            out_img, w, h = render_grid(seq, cols, spacing, bg_rgb)[0:3]
            if objective == "area":
                metric = w * h
            elif objective == "maxside":
                metric = max(w, h)
            elif objective == "width":
                metric = w
            elif objective == "height":
                metric = h
            else:
                metric = w * h
            if best is None or metric < best[0]:
                best = (metric, out_img, cols, w, h, strat)
    return best

def concat_images(files: Union[List[str], str],
                  mode: str = "scale_height",
                  orientation: str = "horizontal",
                  spacing: int = 0,
                  bg_color: str = "#ffffff",
                  size_ref: str = "max",
                  auto_grid: bool = False,
                  max_grid_cols: int = 0,
                  grid_objective: str = "area",
                  grid_order: str = "height"):
    """
    新增参数：
      - auto_grid: 是否启用自动网格布局（多行多列）以尽量减小画布
      - max_grid_cols: 搜索最大列数（0 表示最大为图片数）
      - grid_objective: 'area' | 'maxside' | 'width' | 'height'
      - grid_order: 'original'|'width'|'height'|'area'|'all'
    """
    try:
        images = open_images(files)
    except ValueError as e:
        return str(e)

    if not images:
        return None

    # 先按已有模式处理每张图片（scale/fit/stretch/none）
    widths = [im.width for im in images]
    heights = [im.height for im in images]
    max_w, max_h = max(widths), max(heights)
    min_w, min_h = min(widths), min(heights)
    processed = []

    if mode == "none":
        if len(set(widths)) > 1 or len(set(heights)) > 1:
            return "所有图片尺寸必须一致，或选择其他处理模式。"
        processed = images

    elif mode == "scale_height":
        target_h = max_h if size_ref == "max" else min_h
        for im in images:
            processed.append(resize_keep_aspect(im, target_h=target_h))

    elif mode == "scale_width":
        target_w = max_w if size_ref == "max" else min_w
        for im in images:
            processed.append(resize_keep_aspect(im, target_w=target_w))

    elif mode == "fill":
        for im in images:
            w, h = im.size
            scale = max(max_w / w, max_h / h)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            resized = im.resize(new_size, Image.LANCZOS)
            canvas = Image.new("RGB", (max_w, max_h), hex_to_rgb(bg_color))
            offset_x = (max_w - resized.width) // 2
            offset_y = (max_h - resized.height) // 2
            canvas.paste(resized, (offset_x, offset_y))
            processed.append(canvas)

    elif mode == "stretch":
        for im in images:
            processed.append(im.resize((max_w, max_h), Image.LANCZOS))
    else:
        return "未知的处理模式。"

    # 如果启用自动网格布局 -> 在 processed 上搜索最优网格
    bg_rgb = hex_to_rgb(bg_color)
    if auto_grid:
        best = find_best_grid(processed, spacing, bg_rgb, max_grid_cols, grid_objective, grid_order)
        if best is None:
            return "无法生成网格布局。"
        _, out_img, best_cols, best_w, best_h, used_order = best
        return out_img

    # 否则，按横向或纵向线性拼接（保持原逻辑）
    widths = [im.width for im in processed]
    heights = [im.height for im in processed]
    n = len(processed)

    if orientation == "horizontal":
        total_w = sum(widths) + spacing * (n - 1)
        total_h = max(heights)
        out = Image.new("RGB", (total_w, total_h), bg_rgb)
        x = 0
        for im in processed:
            y = (total_h - im.height) // 2
            out.paste(im, (x, y))
            x += im.width + spacing
    else:
        total_w = max(widths)
        total_h = sum(heights) + spacing * (n - 1)
        out = Image.new("RGB", (total_w, total_h), bg_rgb)
        y = 0
        for im in processed:
            x = (total_w - im.width) // 2
            out.paste(im, (x, y))
            y += im.height + spacing

    return out

with gr.Blocks() as demo:
    gr.Markdown("# 图片拼接小工具（支持不同尺寸 & 自动网格布局）\n上传多张图片，选择处理模式与拼接方式。")
    with gr.Row():
        file_input = gr.File(label="上传图片", file_count="multiple", type="filepath")
        mode = gr.Radio(choices=[
            ("等比缩放到相同高度", "scale_height"),
            ("等比缩放到相同宽度", "scale_width"),
            ("等比缩放并填充到最大尺寸", "fill"),
            ("拉伸到相同尺寸（可能变形）", "stretch"),
            ("不处理（要求相同尺寸）", "none")
        ], value="scale_height", label="处理模式")
    with gr.Row():
        size_ref = gr.Radio(choices=[("以最大尺寸为准", "max"), ("以最小尺寸为准", "min")], value="max", label="参考尺寸（用于缩放）")
        orientation = gr.Radio(choices=[("横向拼接", "horizontal"), ("纵向拼接", "vertical")], value="horizontal", label="拼接方向（线性）")
    with gr.Row():
        spacing = gr.Slider(minimum=0, maximum=200, value=0, step=1, label="图片间距（像素）")
        bg_color = gr.ColorPicker(value="#ffffff", label="背景颜色")
    with gr.Row():
        auto_grid = gr.Checkbox(label="启用自动网格布局（让画布尽量小）", value=False)
        max_grid_cols = gr.Slider(minimum=0, maximum=20, step=1, value=0, label="网格最大列数（0=自动到图片数）")
    with gr.Row():
        grid_objective = gr.Radio(choices=[
            ("最小面积", "area"),
            ("最小最大边（minimize max(width,height))", "maxside"),
            ("最小宽度", "width"),
            ("最小高度", "height")
        ], value="area", label="网格优化目标")
        grid_order = gr.Radio(choices=[
            ("只用当前顺序", "original"),
            ("按宽降序", "width"),
            ("按高降序", "height"),
            ("按面积降序", "area"),
            ("全部策略尝试", "all")
        ], value="height", label="排序策略")
    output = gr.Image(type="pil", label="拼接结果")
    btn = gr.Button("开始拼接")
    btn.click(fn=concat_images, inputs=[file_input, mode, orientation, spacing, bg_color, size_ref, auto_grid, max_grid_cols, grid_objective, grid_order], outputs=output)

if __name__ == "__main__":
    demo.launch()