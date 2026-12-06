import numpy as np
import re
from scipy.spatial import KDTree
import math
import cv2
import cairosvg
from collections import Counter
from typing import List, Tuple, Optional


def _component_color(component_id):
    """
    Deterministic per-class color with very low collision risk.
    Different class IDs map to different hex colors, stable across runs.
    """
    cid = int(component_id)
    # Multiplicative hashing to spread nearby ids
    x = (cid * 2654435761) & 0xFFFFFFFF
    r = 48 + ((x >> 16) & 0x7F)   # 48..175
    g = 48 + ((x >> 8) & 0x7F)    # 48..175
    b = 48 + (x & 0x7F)           # 48..175
    # Strengthen contrast a bit and avoid too-gray colors
    if abs(r - g) < 12 and abs(g - b) < 12:
        b = min(255, b + 64)
    return f"#{r:02x}{g:02x}{b:02x}"


def _component_color_light(component_id):
    """
    Lighter fill color for preview overlays.
    """
    cid = int(component_id)
    x = (cid * 2246822519) & 0xFFFFFFFF
    r = 120 + ((x >> 16) & 0x5F)  # 120..215
    g = 120 + ((x >> 8) & 0x5F)   # 120..215
    b = 120 + (x & 0x5F)          # 120..215
    if abs(r - g) < 10 and abs(g - b) < 10:
        r = min(255, r + 32)
    return f"#{r:02x}{g:02x}{b:02x}"


def cross_product(o, a, b):
    """计算向量 OA 与 OB 的叉积。返回正数表示逆时针，负数表示顺时针，0 表示共线"""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def on_segment(p, a, b):
    """判断点 p 是否在线段 ab 上"""
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def line_intersection(p1, p2, q1, q2):
    """计算两条线段 p1p2 和 q1q2 的交点，如果相交返回交点，否则返回 None"""
    d1 = cross_product(q1, q2, p1)
    d2 = cross_product(q1, q2, p2)
    d3 = cross_product(p1, p2, q1)
    d4 = cross_product(p1, p2, q2)

    if d1 * d2 < 0 and d3 * d4 < 0:  # 相交的条件
        # 计算交点
        denom = (p1[0] - p2[0]) * (q1[1] - q2[1]) - (p1[1] - p2[1]) * (q1[0] - q2[0])
        if denom == 0:  # 防止除以0
            return None
        intersect_x = ((p1[0] * p2[1] - p1[1] * p2[0]) * (q1[0] - q2[0]) - (p1[0] - p2[0]) * (
                    q1[0] * q2[1] - q1[1] * q2[0])) / denom
        intersect_y = ((p1[0] * p2[1] - p1[1] * p2[0]) * (q1[1] - q2[1]) - (p1[1] - p2[1]) * (
                    q1[0] * q2[1] - q1[1] * q2[0])) / denom
        return (intersect_x, intersect_y)
    return None


def bezier_quarters(A, B, C, D):
    """返回 1/4, 1/2, 3/4 处的点"""
    t_values = (0.25, 0.5, 0.75)
    points = []
    for t in t_values:
        u = 1 - t
        # 三阶 Bernstein 基
        b0 = u*u*u
        b1 = 3*u*u*t
        b2 = 3*u*t*t
        b3 = t*t*t
        x = b0*A[0] + b1*B[0] + b2*C[0] + b3*D[0]
        y = b0*A[1] + b1*B[1] + b2*C[1] + b3*D[1]
        points.append((x, y))
    return points


def parse_svg_path(path_str):
    """
    解析 SVG 路径字符串，转换为结构化列表

    Args:
        path_str: SVG path 字符串，如 "M 124 421 L 124 230 C 125 212..."

    Returns:
        列表，每个元素为 [命令, 参数1, 参数2, ...]，如 [["M", 124, 421], ["L", 124, 230], ...]
    """
    # 匹配命令字母和后面的数字序列
    # 命令字母：M/L/H/V/C/S/Q/T/A/Z（大小写）
    # 数字：整数或小数，支持负数
    pattern = r'([MLHVCSQTAZmlhvcsqtaz])([^MLHVCSQTAZmlhvcsqtaz]*)'

    matches = re.findall(pattern, path_str)

    result = []
    for cmd, args_str in matches:
        # 提取数字（支持正负整数和小数）
        args = re.findall(r'-?\d+\.?\d*', args_str)
        # 转换为 float 或 int
        args = [int(arg) if arg.isdigit() else float(arg) for arg in args]
        # 添加到结果
        result.append([cmd] + args)

    return result


def bezier_quarters_(A, B, C, D):
    """返回 1/4, 1/2, 3/4 处的点"""
    t_values = (0.25, 0.5, 0.75)
    points = [A]
    for t in t_values:
        u = 1 - t
        # 三阶 Bernstein 基
        b0 = u*u*u
        b1 = 3*u*u*t
        b2 = 3*u*t*t
        b3 = t*t*t
        x = b0*A[0] + b1*B[0] + b2*C[0] + b3*D[0]
        y = b0*A[1] + b1*B[1] + b2*C[1] + b3*D[1]
        points.append((x, y))
    points.append(D)
    lines = []
    for i in range(len(points) - 1):
        lines.append((points[i][0], points[i][1], points[i + 1][0], points[i + 1][1]))
    return lines


def get_outline_info(svg_path):
    key_points = []
    path_key_points = {
        "key_points": [],
        "outline": [],
        "path": []
    }
    svg_path = parse_svg_path(svg_path)
    p_x, p_y = 0, 0
    for seq in svg_path:
        # path_key_points["path"].append(seq)
        if seq[0] == "M":
            if path_key_points["key_points"] != []:
                key_points.append(path_key_points)
            path_key_points = {
                "key_points": [],
                "outline": [],
                "path": []
            }
            p_x, p_y = min(511, seq[1]), min(511, seq[2])
        elif seq[0] == "L" or seq[0] == "C":
            x, y = min(511, seq[-2]), min(511, seq[-1])
            path_key_points["key_points"].append((x, y))
            if seq[0] == "L":
                path_key_points["outline"].append((p_x, p_y, x, y))
                path_key_points["path"].append(["L", p_x, p_y, x, y])
            else:
                x1, y1 = min(511, seq[1]), min(511, seq[2])
                x2, y2 = min(511, seq[3]), min(511, seq[4])
                outline = bezier_quarters_((p_x, p_y), (x1, y1), (x2, y2), (x, y))
                path_key_points["outline"].extend(outline)
                path_key_points["path"].append(["C", p_x, p_y, x1, y1, x2, y2, x, y])
            p_x, p_y = x, y
    if path_key_points["key_points"] != []:
        key_points.append(path_key_points)
    return key_points




def get_bone_lines(stroke_bones, components):
    bone_lines = []
    for i in range(len(stroke_bones)):
        stroke_bone = stroke_bones[i]
        p_x, p_y = 0, 0
        for j in range(len(stroke_bone)):
            x, y = stroke_bone[j][0], stroke_bone[j][1]
            if j == 0:
                p_x, p_y = x, y
            else:
                no = components[i]
                a = np.array([p_x, p_y], dtype=float)
                b = np.array([x, y], dtype=float)
                ab = b - a
                normal = np.array([-ab[1], ab[0]])  # 向右旋转90°
                normal /= np.linalg.norm(normal) + 1e-12  # 单位化
                normal *= 8
                a_r, a_l = a + normal, a - normal
                b_r, b_l = b + normal, b - normal
                r, l = b_r - a_r, b_l - a_l
                m_r, m_l = a_r + r / 4, a_l + l / 4
                bone_lines.append([m_r, m_l, no])
                m_r, m_l = a_r + r * 2 / 4, a_l + l * 2 / 4
                bone_lines.append([m_r, m_l, no])
                m_r, m_l = a_r + r * 3 / 4, a_l + l * 3 / 4
                bone_lines.append([m_r, m_l, no])
                # bone_lines.append([a_r, a_l, i])
                # bone_lines.append([a_l, b_l, i])
                # bone_lines.append([b_l, b_r, i])
                # bone_lines.append([b_r, a_r, i])
                bone_lines.append([a, b, no])
                p_x, p_y = x, y
    return bone_lines


def line_intersection(p1, p2, q1, q2):
    """计算两条线段 p1p2 和 q1q2 的交点，如果相交返回交点，否则返回 None"""
    d1 = cross_product(q1, q2, p1)
    d2 = cross_product(q1, q2, p2)
    d3 = cross_product(p1, p2, q1)
    d4 = cross_product(p1, p2, q2)

    if d1 * d2 < 0 and d3 * d4 < 0:  # 相交的条件
        # 计算交点
        denom = (p1[0] - p2[0]) * (q1[1] - q2[1]) - (p1[1] - p2[1]) * (q1[0] - q2[0])
        if denom == 0:  # 防止除以0
            return None
        intersect_x = ((p1[0] * p2[1] - p1[1] * p2[0]) * (q1[0] - q2[0]) - (p1[0] - p2[0]) * (
                    q1[0] * q2[1] - q1[1] * q2[0])) / denom
        intersect_y = ((p1[0] * p2[1] - p1[1] * p2[0]) * (q1[1] - q2[1]) - (p1[1] - p2[1]) * (
                    q1[0] * q2[1] - q1[1] * q2[0])) / denom
        return (intersect_x, intersect_y)
    return None


def visualize_point_on_mask(component_mask, target_point):
    # 你的坐标逻辑
    x = target_point[0]
    y = target_point[1]

    # 转成可显示图像
    img = (component_mask.cpu().numpy().astype(np.uint8) * 255).copy()

    # 转成3通道方便画彩色
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # 画点（红色）
    cv2.circle(img, (x, y), 4, (0, 0, 255), -1)

    # 标注坐标
    cv2.putText(img, f"({x},{y})", (x+5, y-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,0), 1)

    cv2.imwrite("debug_point.png", img)


def ray_intersection(ray_origin, ray_direction, component_masks, outline_info, source_line):
    """
    输入射线原点和方向，返回该轮廓点附近所属的 component_id。
    对闭合洞轮廓，正方向可能采样到洞里，所以 +2 没命中时再尝试 -2。
    """
    norm = np.linalg.norm(ray_direction)
    if norm < 1e-8:
        return []

    ray_direction = ray_direction / norm

    def query_component_ids(offset):
        target_point = np.round(ray_origin + offset * ray_direction).astype(int)

        return_component_id = []

        for component_id, component_mask in component_masks.items():
            H, W = component_mask.shape

            x = int(np.clip(target_point[0], 0, W - 1))
            y = int(np.clip(target_point[1], 0, H - 1))

            # 注意 mask 索引是 [y][x]
            if component_mask[y][x].item() == True:
                return_component_id.append(component_id)

        return return_component_id

    # 先查正方向 +2
    return_component_id = query_component_ids(+2)

    # 如果正方向没查到，说明可能采样到了洞/背景，改查反方向 -2
    if len(return_component_id) == 0:
        return_component_id = query_component_ids(-2)

    return return_component_id



def right_normal(a, b):
    """
    a, b: 2-tuple / list / ndarray  线段端点
    return: (mid, normal)  中点坐标，右侧单位垂线向量
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    ab = b - a
    normal = np.array([-ab[1], ab[0]])          # 向右旋转90°
    normal /= np.linalg.norm(normal) + 1e-12    # 单位化
    normal = (int(normal[0] * 1024), int(normal[1] * 1024))
    return normal


def confirm_component_id(line_component_id):
    # 1. 过滤空列表并打平 (Flatten)
    flat_list = [item for sublist in line_component_id for item in sublist]

    # 2. 如果列表为空，返回 None
    if not flat_list:
        return None

    # 3. 统计并返回出现次数最多的 ID
    counts = Counter(flat_list)
    # most_common(1) 返回类似 [(457.0, 2)]，取第一个元组的第一个元素
    return counts.most_common(1)[0][0]


def vector_angle(A, B, C, D):
    # 计算线段AB和线段CD的向量
    v1_x = B[0] - A[0]
    v1_y = B[1] - A[1]

    v2_x = D[0] - C[0]
    v2_y = D[1] - C[1]

    # 计算点积
    dot_product = v1_x * v2_x + v1_y * v2_y

    # 计算模长
    magnitude_v1 = math.sqrt(v1_x ** 2 + v1_y ** 2)
    magnitude_v2 = math.sqrt(v2_x ** 2 + v2_y ** 2)

    if magnitude_v1 == 0 or magnitude_v2 == 0:
        cos_theta = float('nan')  # 或者 None / 0.0 / π/2 等，看你的业务需求
    else:
        cos_theta = dot_product / (magnitude_v1 * magnitude_v2)
        cos_theta = max(-1.0, min(1.0, cos_theta))  # 防止浮点误差导致越界

    # 由于浮动误差，确保cos_theta在[-1, 1]范围内
    cos_theta = max(-1, min(1, cos_theta))

    # 计算夹角θ
    angle = math.acos(cos_theta)  # 弧度制

    return angle


def confirm_un_stroke_no(outline_inf_):
    outlines = outline_inf_["outline"]
    path = outline_inf_["path"]
    len_ = len(outline_inf_["stroke_no"])
    all_none = True
    # 未分配的按照邻近进行分配
    for i in range(len_):
        # 判断是否为None
        if outline_inf_["stroke_no"][i] is not None:
            all_none = False
            continue
        # 去除重复线段，即点点情况（有bug）
        # if outlines[i][0] == outlines[i][2] and outlines[i][1] == outlines[i][3]:
        #     continue
        # j = (i + 1) % len_
        # while j != i and outline_inf_["stroke_no"][j] is None:
        #     j = (j + 1) % len_
        # for j in range((i+1) % len_, len_):
        #     if outline_inf_["stroke_no"][j] is not None:
        #         break
        # 需要后找一个，前找一个
        p = (i - 1) % len_
        while p != i and outline_inf_["stroke_no"][p] is None:
            p = (p - 1) % len_
        b = (i + 1) % len_
        while b != i and outline_inf_["stroke_no"][b] is None:
            b = (b + 1) % len_
        # if p == b:
        #     break
        p, b = (p + 1) % len_, (b - 1) % len_
        # print(p, b)
        if p <= b:
            flag = True
            while flag == True:
                if p == b:
                    flag = False
                p_l = (p - 1 + len_) % len_
                p_r = (p + 1 + len_) % len_
                p_l_a = vector_angle((path[p_l][1], path[p_l][2]), (path[p_l][-2], path[p_l][-1]),
                                   (path[p][1], path[p][2]), (path[p][-2], path[p][-1]))
                p_r_a = vector_angle((path[p][1], path[p][2]), (path[p][-2], path[p][-1]),
                                    (path[p_r][1], path[p_r][2]), (path[p_r][-2], path[p_r][-1]))
                if math.fabs(p_l_a) <= math.fabs(p_r_a):
                    outline_inf_["stroke_no"][p] = outline_inf_["stroke_no"][p_l]
                    p = (p + 1) % len_
                    continue
                b_l = (b - 1 + len_) % len_
                b_r = (b + 1 + len_) % len_
                b_l_a = vector_angle((outlines[b_l][1], outlines[b_l][2]), (outlines[b_l][-2], outlines[b_l][-1]),
                                   (outlines[b][1], outlines[b][2]), (outlines[b][-2], outlines[b][-1]))
                b_r_a = vector_angle((outlines[b][1], outlines[b][2]), (outlines[b][-2], outlines[b][-1]),
                                    (outlines[b_r][1], outlines[b_r][2]), (outlines[b_r][-2], outlines[b_r][-1]))
                if math.fabs(b_l_a) >= math.fabs(b_r_a):
                    outline_inf_["stroke_no"][b] = outline_inf_["stroke_no"][b_r]
                    b = (b - 1) % len_
                    continue

                if math.fabs(p_l_a) <= math.fabs(b_r_a):
                    outline_inf_["stroke_no"][p] = outline_inf_["stroke_no"][p_l]
                    p = (p + 1) % len_
                else:
                    outline_inf_["stroke_no"][b] = outline_inf_["stroke_no"][b_r]
                    b = (b - 1) % len_
        else:
            flag = True
            while flag == True:
                if p == b:
                    flag = False
                p_l = (p - 1 + len_) % len_
                p_r = (p + 1 + len_) % len_
                p_l_a = vector_angle((path[p_l][1], path[p_l][2]), (path[p_l][-2], path[p_l][-1]),
                                     (path[p][1], path[p][2]), (path[p][-2], path[p][-1]))
                p_r_a = vector_angle((path[p][1], path[p][2]), (path[p][-2], path[p][-1]),
                                     (path[p_r][1], path[p_r][2]), (path[p_r][-2], path[p_r][-1]))
                if math.fabs(p_l_a) <= math.fabs(p_r_a):
                    outline_inf_["stroke_no"][p] = outline_inf_["stroke_no"][p_l]
                    p = (p + 1) % len_
                    continue
                b_l = (b - 1 + len_) % len_
                b_r = (b + 1 + len_) % len_
                b_l_a = vector_angle((outlines[b_l][1], outlines[b_l][2]), (outlines[b_l][-2], outlines[b_l][-1]),
                                     (outlines[b][1], outlines[b][2]), (outlines[b][-2], outlines[b][-1]))
                b_r_a = vector_angle((outlines[b][1], outlines[b][2]), (outlines[b][-2], outlines[b][-1]),
                                     (outlines[b_r][1], outlines[b_r][2]), (outlines[b_r][-2], outlines[b_r][-1]))
                if math.fabs(b_l_a) >= math.fabs(b_r_a):
                    outline_inf_["stroke_no"][b] = outline_inf_["stroke_no"][b_r]
                    b = (b - 1) % len_
                    continue

                if math.fabs(p_l_a) <= math.fabs(b_r_a):
                    outline_inf_["stroke_no"][p] = outline_inf_["stroke_no"][p_l]
                    p = (p + 1) % len_
                else:
                    outline_inf_["stroke_no"][b] = outline_inf_["stroke_no"][b_r]
                    b = (b - 1) % len_
    return outline_inf_


def get_svg_code_stroke_(outline_info_, bone_lines, outline2bone_linea):
    svg_code = f"""<svg width="511" height="511" xmlns="http://www.w3.org/2000/svg">"""
    for outline_inf_ in outline_info_:
        paths = outline_inf_["path"]
        stroke_no = outline_inf_["stroke_no"]
        for i in range(len(paths)):
            if stroke_no[i] is not None:
                color = _component_color(stroke_no[i])
            else:
                color = "black"
            if paths[i][0] == "L":
                svg_code += f"""    <line x1="{paths[i][1]}" y1="{paths[i][2]}" x2="{paths[i][3]}" y2="{paths[i][4]}" stroke="{color}" stroke-width="2" />
"""
            else:
                svg_code += f"""    <path d="M {paths[i][1]} {paths[i][2]} C {paths[i][3]} {paths[i][4]} {paths[i][5]} {paths[i][6]} {paths[i][7]} {paths[i][8]}" fill="none" stroke="{color}" stroke-width="2"/>
"""

    for i in range(len(bone_lines)):
        stroke_bone = bone_lines[i]
        color = _component_color(stroke_bone[2])
        svg_code += f"""    <line x1="{stroke_bone[0][0]}" y1="{stroke_bone[0][1]}" x2="{stroke_bone[1][0]}" y2="{stroke_bone[1][1]}" stroke="{color}" stroke-width="2" />
"""

    svg_code += """</svg>"""
    generate_png = cairosvg.svg2png(
        bytestring=svg_code.encode('utf-8'),
        background_color='white'
    )
    with open(f"temp1_.png", 'wb') as output_file:
        output_file.write(generate_png)
    return svg_code


def save_resized_img(img, path, size=64, nearest=True):
    """
    保存前把 PIL Image 降到 size x size。
    nearest=True 适合 mask / glyph，避免颜色被插值混合。
    """
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)

    resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    img = img.resize((size, size), resample=resample)
    img.save(path)


def get_component_outlines(outline_info_, components):
    component_outlines = {}
    for component in components:
        if component not in component_outlines.keys():
            component_outlines[component] = {
                "closed_outline": [],
                "open_outline": [],
                "open_is_closed": []
            }
    # for i in range(max(components.values()) + 1):
    #     component_outlines.append({
    #         "closed_outline": [],
    #         "open_outline": [],
    #         "open_is_closed": []
    #     })
    for outline_inf_ in outline_info_:
        path = outline_inf_["path"]
        stroke_no = outline_inf_["stroke_no"]
        len_ = len(stroke_no)
        for i in range(0, len_):
            if stroke_no[i] >= 0:
                # 左找
                l = (i - 1 + len_) % len_
                while i != l and stroke_no[l] == stroke_no[i]:
                    stroke_no[l] = -1
                    l = (l - 1 + len_) % len_
                # 右找
                r = (i + 1 + len_) % len_
                while i != r and stroke_no[r] == stroke_no[i]:
                    stroke_no[r] = -1
                    r = (r + 1) % len_
                # l = (i + 1 + len_) % len_
                # 全员一样
                if l == i:
                    component_no = stroke_no[i]
                    component_outlines[component_no]["closed_outline"].append(path)
                    stroke_no[i] = -1
                    break
                # 全员不一样
                if l < r:
                    component_no = stroke_no[i]
                    l = (l + 1 + len_) % len_
                    component_outlines[component_no]["open_outline"].append(path[l:r])
                    component_outlines[component_no]["open_is_closed"].append(False)
                else:
                    component_no = stroke_no[i]
                    l = (l + 1 + len_) % len_
                    if l == 0:
                        component_outlines[component_no]["open_outline"].append(path[l:r])
                        component_outlines[component_no]["open_is_closed"].append(False)
                    else:
                        component_outlines[component_no]["open_outline"].append(path[l:len_] + path[0:r])
                        component_outlines[component_no]["open_is_closed"].append(False)
    return component_outlines


def hunt_nearest_open_outline(start_no, current_no, open_outline, open_is_closed):
    target_x, target_y = open_outline[current_no][-1][-2], open_outline[current_no][-1][-1]
    nearest_no = None
    for i in range(len(open_outline)):
        if i == start_no:
            if nearest_no == None:
                nearest_no = i
            else:
                if math.hypot(open_outline[nearest_no][0][1] - target_x, open_outline[nearest_no][0][2] - target_y) > \
                    math.hypot(open_outline[i][0][1] - target_x, open_outline[i][0][2] - target_y):
                    nearest_no = i
        if open_is_closed[i] == False:
            if nearest_no == None:
                nearest_no = i
            else:
                if math.hypot(open_outline[nearest_no][0][1] - target_x, open_outline[nearest_no][0][2] - target_y) > \
                    math.hypot(open_outline[i][0][1] - target_x, open_outline[i][0][2] - target_y):
                    nearest_no = i
    return nearest_no




def get_closed_outlines(component_outlines, component_masks=None):
    """
    Tangent-dominant, soft-mask-aware closure.

    Design goals:
      1) Preserve the original glyph geometry as much as possible.
      2) Prefer connectors that continue the local tangents smoothly.
      3) Use component masks only as a soft penalty, not as a hard track.
      4) Solve connections globally, instead of greedy nearest-neighbor linking.

    Interface/output remain compatible with the previous version:
      component_outline["closed_outline"] is still a list of path-segment lists.

    Practical behavior:
      - Between two open outlines, the connector is modeled as a cubic Bézier.
      - Its start/end tangents are aligned with the source/target outlines.
      - Several tangent scales are tried, and the best connector is selected.
      - The cost uses:
          * connector length
          * tangent-direction consistency
          * soft mask outside-ratio
          * curvature / control explosion penalty
      - A global assignment chooses the overall lowest-cost connection pattern.
    """
    from scipy.optimize import linear_sum_assignment

    def _mask_to_bool(mask):
        if mask is None:
            return None
        if hasattr(mask, "detach"):
            arr = mask.detach().cpu().numpy()
        elif hasattr(mask, "cpu"):
            arr = mask.cpu().numpy()
        else:
            arr = np.asarray(mask)
        return arr.astype(bool)

    def _get_component_mask(component):
        if component_masks is None:
            return None
        if component in component_masks:
            return _mask_to_bool(component_masks[component])
        ic = int(component)
        if ic in component_masks:
            return _mask_to_bool(component_masks[ic])
        return None

    def _pt(x, y):
        return np.array([float(x), float(y)], dtype=float)

    def _seg_start(seg):
        return _pt(seg[1], seg[2])

    def _seg_end(seg):
        return _pt(seg[-2], seg[-1])

    def _outline_start(outline):
        return _seg_start(outline[0])

    def _outline_end(outline):
        return _seg_end(outline[-1])

    def _unit(v):
        n = float(np.linalg.norm(v))
        if n < 1e-12:
            return np.array([0.0, 0.0], dtype=float)
        return v / n

    def _start_tangent(outline):
        seg = outline[0]
        if seg[0] == "L":
            return _unit(_pt(seg[3], seg[4]) - _pt(seg[1], seg[2]))
        p0 = _pt(seg[1], seg[2])
        c1 = _pt(seg[3], seg[4])
        c2 = _pt(seg[5], seg[6])
        p3 = _pt(seg[7], seg[8])
        v = c1 - p0
        if np.linalg.norm(v) < 1e-12:
            v = c2 - p0
        if np.linalg.norm(v) < 1e-12:
            v = p3 - p0
        return _unit(v)

    def _end_tangent(outline):
        seg = outline[-1]
        if seg[0] == "L":
            return _unit(_pt(seg[3], seg[4]) - _pt(seg[1], seg[2]))
        p0 = _pt(seg[1], seg[2])
        c1 = _pt(seg[3], seg[4])
        c2 = _pt(seg[5], seg[6])
        p3 = _pt(seg[7], seg[8])
        v = p3 - c2
        if np.linalg.norm(v) < 1e-12:
            v = p3 - c1
        if np.linalg.norm(v) < 1e-12:
            v = p3 - p0
        return _unit(v)

    def _cos_penalty(u, v):
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        c = float(np.clip(np.dot(u, v), -1.0, 1.0))
        return 1.0 - c  # 0 is best, 2 is worst

    def _sample_cubic(p0, c1, c2, p3, n=48):
        ts = np.linspace(0.0, 1.0, num=max(8, int(n)))
        pts = []
        for t in ts:
            u = 1.0 - t
            p = (
                (u ** 3) * p0
                + 3.0 * (u ** 2) * t * c1
                + 3.0 * u * (t ** 2) * c2
                + (t ** 3) * p3
            )
            pts.append(p)
        return np.asarray(pts, dtype=float)

    def _polyline_length(pts):
        if pts is None or len(pts) < 2:
            return 0.0
        diff = pts[1:] - pts[:-1]
        return float(np.linalg.norm(diff, axis=1).sum())

    def _outside_ratio(pts, mask):
        if mask is None or pts is None or len(pts) == 0:
            return 0.0
        h, w = mask.shape[:2]
        outside = 0
        for x, y in pts:
            xi = int(np.clip(round(float(x)), 0, w - 1))
            yi = int(np.clip(round(float(y)), 0, h - 1))
            if not bool(mask[yi, xi]):
                outside += 1
        return float(outside) / max(1, len(pts))

    def _curvature_penalty(pts):
        if pts is None or len(pts) < 3:
            return 0.0
        v1 = pts[1:-1] - pts[:-2]
        v2 = pts[2:] - pts[1:-1]
        total = 0.0
        count = 0
        for a, b in zip(v1, v2):
            na = float(np.linalg.norm(a))
            nb = float(np.linalg.norm(b))
            if na < 1e-9 or nb < 1e-9:
                continue
            ca = float(np.clip(np.dot(a / na, b / nb), -1.0, 1.0))
            total += (1.0 - ca)
            count += 1
        return total / max(1, count)

    def _control_explosion_penalty(p0, c1, c2, p3):
        chord = float(np.linalg.norm(p3 - p0))
        h1 = float(np.linalg.norm(c1 - p0))
        h2 = float(np.linalg.norm(p3 - c2))
        if chord < 1e-9:
            return h1 + h2
        return max(0.0, h1 / chord - 0.9) + max(0.0, h2 / chord - 0.9)

    def _soft_corridor_penalty(pts, p0, p3, t0, t1):
        """
        Encourage the connector to follow a natural tangent-guided continuation,
        without forcing it onto the mask boundary.
        """
        if pts is None or len(pts) == 0:
            return 0.0

        chord = p3 - p0
        chord_len = float(np.linalg.norm(chord))
        if chord_len < 1e-9:
            return 0.0

        chord_u = chord / chord_len
        # The connector should generally progress from p0 to p3 instead of
        # swinging sideways too much.
        penalties = []

        for p in pts[1:-1]:
            rel = p - p0
            proj = float(np.dot(rel, chord_u))
            # projected point on the direct chord
            q = p0 + np.clip(proj, 0.0, chord_len) * chord_u
            lateral = float(np.linalg.norm(p - q)) / max(1.0, chord_len)

            # Also prefer consistency with the two endpoint tangents.
            u = np.clip(proj / max(1e-9, chord_len), 0.0, 1.0)
            guide = _unit((1.0 - u) * t0 + u * t1)
            if np.linalg.norm(guide) < 1e-9:
                guide = chord_u

            step_dir = _unit(p3 - p0)
            tan_pen = _cos_penalty(guide, step_dir)

            penalties.append(lateral + 0.35 * tan_pen)

        return float(np.mean(penalties)) if penalties else 0.0

    def _make_connector_candidate(out_a, out_b, mask):
        """
        Build a cubic connector from end(out_a) -> start(out_b).

        Returns:
            connector_segments: [] or [['C', ...]]
            cost: scalar
        """
        p0 = _outline_end(out_a)
        p3 = _outline_start(out_b)
        t0 = _end_tangent(out_a)
        t1 = _start_tangent(out_b)

        chord = p3 - p0
        dist = float(np.linalg.norm(chord))

        # Already closed enough.
        if dist < 1e-8:
            return [], 2.5 * _cos_penalty(t0, t1)

        direct = _unit(chord)
        dir_pen = _cos_penalty(t0, direct) + _cos_penalty(direct, t1) + 0.4 * _cos_penalty(t0, t1)

        # Try several tangent scales and keep the best.
        scales = [0.18, 0.28, 0.40, 0.55, 0.72]
        best = None

        for s in scales:
            h = max(4.0, s * dist)
            c1 = p0 + t0 * h
            c2 = p3 - t1 * h

            pts = _sample_cubic(p0, c1, c2, p3, n=max(20, int(dist / 3.0)))
            plen = _polyline_length(pts)
            outside = _outside_ratio(pts, mask)
            curv = _curvature_penalty(pts)
            explode = _control_explosion_penalty(p0, c1, c2, p3)
            corridor = _soft_corridor_penalty(pts, p0, p3, t0, t1)

            # Tangent / geometry dominate; mask is a soft penalty only.
            cost = (
                0.55 * plen
                + 18.0 * dir_pen
                + 12.0 * corridor
                + 6.0 * curv
                + 8.0 * explode
                + 10.0 * outside
            )

            conn = [['C',
                     float(p0[0]), float(p0[1]),
                     float(c1[0]), float(c1[1]),
                     float(c2[0]), float(c2[1]),
                     float(p3[0]), float(p3[1])]]

            if best is None or cost < best[1]:
                best = (conn, float(cost))

        return best

    return_ = {}

    for component, component_outline in component_outlines.items():
        open_outline = component_outline["open_outline"]
        open_is_closed = component_outline["open_is_closed"]
        active = [i for i in range(len(open_outline)) if open_is_closed[i] is False]

        if len(active) == 0:
            return_[component] = component_outline
            continue

        comp_mask = _get_component_mask(component)

        # Only one fragment: self-close with a tangent-preserving cubic.
        if len(active) == 1:
            idx = active[0]
            out = open_outline[idx]
            connector, _cost = _make_connector_candidate(out, out, comp_mask)
            closed_line = []
            closed_line.extend(out)
            closed_line.extend(connector)
            component_outline["closed_outline"].append(closed_line)
            open_is_closed[idx] = True
            return_[component] = component_outline
            continue

        n = len(active)
        cost_matrix = np.zeros((n, n), dtype=float)
        connector_cache = {}

        for r in range(n):
            for c in range(n):
                i = active[r]
                j = active[c]
                connector, cost = _make_connector_candidate(open_outline[i], open_outline[j], comp_mask)

                # Small self-loop bias: still allowed, but not preferred unless it
                # is genuinely the cheapest smooth closure.
                if i == j:
                    cost += 2.0

                cost_matrix[r, c] = float(cost)
                connector_cache[(r, c)] = connector

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        nxt_local = {int(r): int(c) for r, c in zip(row_ind, col_ind)}

        visited = set()
        for start_local in range(n):
            if start_local in visited:
                continue

            cycle = []
            cur = start_local
            while cur not in visited:
                visited.add(cur)
                cycle.append(cur)
                cur = nxt_local[cur]

            closed_line = []
            for t in range(len(cycle)):
                a_local = cycle[t]
                b_local = cycle[(t + 1) % len(cycle)]

                a_idx = active[a_local]
                out_a = open_outline[a_idx]

                closed_line.extend(out_a)
                closed_line.extend(connector_cache[(a_local, b_local)])

            component_outline["closed_outline"].append(closed_line)

            for local_idx in cycle:
                global_idx = active[local_idx]
                open_is_closed[global_idx] = True

        return_[component] = component_outline

    return return_

def get_closed_outlines_exhaustive(component_outlines, component_masks=None):
    """
    当 L1 loss 很大时触发的安全后备闭合算法。
    遍历未闭合线条端点的所有匹配组合，用直线（L）相连。
    利用直线不交叉进行强剪枝（降低 n! 带来的运算灾难），并以连线后的 L1 Loss 为评估标准。
    """
    return_ = {}

    # 内部评估函数：快速用 cv2.fillPoly 渲染多边形并计算 L1 loss
    def evaluate_assignment(active_indices, assignment, gt_mask, open_outline):
        if gt_mask is None:
            return 0.0
            
        n = len(active_indices)
        visited = [False] * n
        contours = []

        for i in range(n):
            if not visited[i]:
                curr = i
                contour_pts = []
                while not visited[curr]:
                    visited[curr] = True
                    out_idx = active_indices[curr]
                    for seg in open_outline[out_idx]:
                        if seg[0] == "L":
                            contour_pts.append((seg[1], seg[2]))
                            contour_pts.append((seg[3], seg[4]))
                        elif seg[0] == "C":
                            for t_step in range(13): # 12步采样Bezier
                                t = t_step / 12.0
                                u = 1.0 - t
                                x = (u**3)*seg[1] + 3*(u**2)*t*seg[3] + 3*u*(t**2)*seg[5] + (t**3)*seg[7]
                                y = (u**3)*seg[2] + 3*(u**2)*t*seg[4] + 3*u*(t**2)*seg[6] + (t**3)*seg[8]
                                contour_pts.append((x, y))
                    curr = assignment[curr]
                contours.append(np.array(contour_pts, dtype=np.int32).reshape((-1, 1, 2)))

        canvas = np.zeros((512, 512), dtype=np.uint8)
        cv2.fillPoly(canvas, contours, 255)
        rendered_mask = canvas > 0
        return np.logical_xor(rendered_mask, gt_mask).sum()

    for component, component_outline in component_outlines.items():
        open_outline = component_outline["open_outline"]
        open_is_closed = component_outline["open_is_closed"]
        active = [i for i in range(len(open_outline)) if open_is_closed[i] is False]

        if len(active) == 0:
            return_[component] = component_outline
            continue

        comp_mask = None
        if component_masks is not None:
            mask_key = component if component in component_masks else int(component)
            if mask_key in component_masks:
                comp_mask = component_masks[mask_key]
                if hasattr(comp_mask, "cpu"):
                    comp_mask = comp_mask.cpu().numpy().astype(bool)
                else:
                    comp_mask = np.asarray(comp_mask).astype(bool)

        n = len(active)
        starts = []
        ends = []
        
        # 提取各个碎片的起点和终点
        for i in active:
            out = open_outline[i]
            s_seg, e_seg = out[0], out[-1]
            starts.append((float(s_seg[1]), float(s_seg[2])))
            if e_seg[0] == "L":
                ends.append((float(e_seg[3]), float(e_seg[4])))
            else:
                ends.append((float(e_seg[7]), float(e_seg[8])))

        best_cost = float('inf')
        best_assignment = None

        def dfs(idx, current_assignment, current_lines):
            nonlocal best_cost, best_assignment
            if idx == n:
                # 遍历结束，评估当前排列 L1 Loss
                cost = evaluate_assignment(active, current_assignment, comp_mask, open_outline)
                if cost < best_cost:
                    best_cost = cost
                    best_assignment = list(current_assignment)
                return

            for j in range(n):
                if j not in current_assignment:
                    p1, p2 = ends[idx], starts[j]
                    conflict = False
                    
                    # 剪枝：检查新加入的直线是否与已选直线相交
                    for (q1, q2) in current_lines:
                        if line_intersection(p1, p2, q1, q2) is not None:
                            conflict = True
                            break
                    
                    if not conflict:
                        current_assignment.append(j)
                        current_lines.append((p1, p2))
                        dfs(idx + 1, current_assignment, current_lines)
                        current_lines.pop()
                        current_assignment.pop()

        # 为防止服务端卡死，限制 n<=8 (8! = 40320 尚在极快计算范围内)
        if n > 8:
            best_assignment = [(i + 1) % n for i in range(n)]
        else:
            dfs(0, [], [])

        if best_assignment is None:
            best_assignment = [(i + 1) % n for i in range(n)]

        # 根据最优连线结果合并
        visited = [False] * n
        for start_local in range(n):
            if visited[start_local]:
                continue
            
            cycle = []
            curr = start_local
            while not visited[curr]:
                visited[curr] = True
                cycle.append(curr)
                curr = best_assignment[curr]
            
            closed_line = []
            for t in range(len(cycle)):
                a_local = cycle[t]
                b_local = cycle[(t + 1) % len(cycle)]
                a_idx = active[a_local]
                b_idx = active[b_local]
                
                closed_line.extend(open_outline[a_idx])
                
                p_end = ends[a_local]
                p_start = starts[b_local]
                # 加直线，避免重复同一点
                if math.hypot(p_end[0]-p_start[0], p_end[1]-p_start[1]) > 1e-4:
                    closed_line.append(["L", p_end[0], p_end[1], p_start[0], p_start[1]])
            
            component_outline["closed_outline"].append(closed_line)
            for local_idx in cycle:
                open_is_closed[active[local_idx]] = True

        return_[component] = component_outline

    return return_


def get_svg_code_component_(component_outlines):
    svg_code = f"""<svg width="511" height="511" xmlns="http://www.w3.org/2000/svg">"""
    svg_paths = {}
    for component, component_outline in component_outlines.items():
        color = _component_color_light(component)
        closed_outline = component_outline["closed_outline"]
        svg_path = ""
        for paths in closed_outline:
            for j in range(len(paths)):
                if j == 0:
                    svg_path += f"M {paths[j][1]} {paths[j][2]}"
                if paths[j][0] == "L":
                    svg_path += f'{paths[j][0]} {paths[j][-2]} {paths[j][-1]}'
                else:
                    svg_path += f'{paths[j][0]} {paths[j][3]} {paths[j][4]} {paths[j][5]} {paths[j][6]} {paths[j][7]} {paths[j][8]}'
        svg_path += "Z"
        svg_code += f"""<path d="{svg_path}" fill="{color}" opacity="0.5"/>"""
        svg_paths[component] = svg_path
    svg_code += """</svg>"""
    return svg_code, svg_paths


def get_svg_code_component(component_outlines, bone_lines):
    svg_code = f"""<svg width="511" height="511" xmlns="http://www.w3.org/2000/svg">"""
    for component, component_outline in component_outlines.items():
        color = _component_color(component)
        closed_outline = component_outline["closed_outline"]
        for paths in closed_outline:
            for line in paths:
                if line[0] == "L":
                    svg_code += f"""    <line x1="{line[1]}" y1="{line[2]}" x2="{line[3]}" y2="{line[4]}" stroke="{color}" stroke-width="2" />
"""
                else:
                    svg_code += f"""    <path d="M {line[1]} {line[2]} C {line[3]} {line[4]} {line[5]} {line[6]} {line[7]} {line[8]}" fill="none" stroke="{color}" stroke-width="2"/>
"""

    for i in range(len(bone_lines)):
        stroke_bone = bone_lines[i]
        color = _component_color(stroke_bone[2])
        svg_code += f"""    <line x1="{stroke_bone[0][0]}" y1="{stroke_bone[0][1]}" x2="{stroke_bone[1][0]}" y2="{stroke_bone[1][1]}" stroke="{color}" stroke-width="2" />
"""

    svg_code += """</svg>"""
    generate_png = cairosvg.svg2png(
        bytestring=svg_code.encode('utf-8'),
        background_color='white'
    )
    with open(f"temp2_.png", 'wb') as output_file:
        output_file.write(generate_png)
    return svg_code


def classify_key_points(outline_info, component_masks):
    outline2bone_linea = []
    outline_info_ = []
    # 遍历每一个轮廓线
    kk = 0
    for k in range(len(outline_info)):
        outline_inf_ = outline_info[k]
        outline_inf_["stroke_no"] = []
        paths = outline_info[k]["path"]
        outlines = outline_info[k]["outline"]
        # print(k)
        # 遍历每一个点
        for i in range(len(paths)):
            # 选出component就好
            points = []
            line_component_id = []
            if paths[i][0] == "C":
                pre_point = (paths[i][1], paths[i][2])
                mid_point = bezier_quarters((paths[i][1], paths[i][2]),
                                                  (paths[i][3], paths[i][4]),
                                                  (paths[i][5], paths[i][6]),
                                                  (paths[i][7], paths[i][8]))
                post_point = (paths[i][7], paths[i][8])
                points.append(pre_point)
                points.extend(mid_point)
                points.append(post_point)
            else:
                pre_point = (paths[i][1], paths[i][2])
                post_point = (paths[i][3], paths[i][4])
                mid_point = bezier_quarters((paths[i][1], paths[i][2]),
                                            ((paths[i][1] + paths[i][3]) / 2, (paths[i][2] + paths[i][4]) / 2),
                                            ((paths[i][1] + paths[i][3]) / 2, (paths[i][2] + paths[i][4]) / 2),
                                            (paths[i][3], paths[i][4]))
                points.append(pre_point)
                points.extend(mid_point)
                points.append(post_point)
            for j in range(len(points) - 1):
                direct = right_normal(points[j], points[j + 1])
                point = ((points[j][0] + points[j + 1][0]) / 2, (points[j][1] + points[j + 1][1]) / 2)
                point_component_id = ray_intersection(point, direct, component_masks, outline_info, outlines[i])
                line_component_id.append(point_component_id)
            stroke_no = confirm_component_id(line_component_id)
            outline_inf_["stroke_no"].append(stroke_no)
        # print(k)
        outline_inf_ = confirm_un_stroke_no(outline_inf_)
        if outline_inf_["stroke_no"][0] is None:
            continue
        outline_info_.append(outline_inf_)
        # print(k)
        kk += 1
    # print("accomplished")
    # svg_code = get_svg_code_stroke_(outline_info_, bone_lines, outline2bone_linea)
    component_outlines = get_component_outlines(outline_info_, component_masks.keys())
    component_outlines = get_closed_outlines(component_outlines, component_masks=component_masks)
    # svg_code = get_svg_code_component(component_outlines, bone_lines)
    svg_code_, svg_paths = get_svg_code_component_(component_outlines)
    return svg_code_, svg_paths

# ─────────────────────────────────────────────────────────────────────────────
# Original-first segmentation + fill only missing strokes by box/nearest
# ─────────────────────────────────────────────────────────────────────────────
#
# This redefines classify_key_points() below.
#
# Requested order:
#   1. First use the original utils_.py mask/ray assignment.
#   2. Then run the original get_component_outlines() + get_closed_outlines()
#      on the initially segmented strokes.
#   3. Only for strokes that are still not segmented, use fallback logic:
#        - optional mask-overlap fill
#        - YOLO box fill
#        - template box fill
#        - nearest-neighbor fill using the original-stage result as anchors
#   4. Re-run get_component_outlines() + get_closed_outlines() once for final SVG.
#
# The final path still comes from original SVG L/C segments, not mask tracing,
# so it avoids jagged contours.


import copy as _origfill_copy


def _of_to_numpy_bool(mask):
    if mask is None:
        return None
    if hasattr(mask, "detach"):
        arr = mask.detach().cpu().numpy()
    elif hasattr(mask, "cpu"):
        arr = mask.cpu().numpy()
    else:
        arr = np.asarray(mask)
    return arr.astype(bool)


def _of_to_numpy_array(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    if hasattr(x, "cpu"):
        return x.cpu().numpy()
    return np.asarray(x)


def _of_segment_sample_points(path_seg, curve_steps=8):
    if path_seg[0] == "C":
        A = np.array([path_seg[1], path_seg[2]], dtype=float)
        B = np.array([path_seg[3], path_seg[4]], dtype=float)
        Cc = np.array([path_seg[5], path_seg[6]], dtype=float)
        D = np.array([path_seg[7], path_seg[8]], dtype=float)

        pts = []
        for i in range(int(curve_steps) + 1):
            t = i / max(1, int(curve_steps))
            u = 1.0 - t
            p = (
                (u ** 3) * A
                + 3 * (u ** 2) * t * B
                + 3 * u * (t ** 2) * Cc
                + (t ** 3) * D
            )
            pts.append((float(p[0]), float(p[1])))
        return pts

    if path_seg[0] == "L":
        return [
            (float(path_seg[1]), float(path_seg[2])),
            (float(path_seg[3]), float(path_seg[4])),
        ]

    return []


def _of_segment_midpoint(path_seg):
    pts = _of_segment_sample_points(path_seg, curve_steps=8)
    if not pts:
        return None
    arr = np.asarray(pts, dtype=float)
    return (float(arr[:, 0].mean()), float(arr[:, 1].mean()))


def _of_original_ray_assign_segment(path_seg,
                                    component_masks,
                                    ray_offset=2.0,
                                    min_vote_ratio=0.50,
                                    curve_steps=4):
    """
    Original utils_.py style normal-ray assignment for one segment.
    """
    pts = _of_segment_sample_points(path_seg, curve_steps=max(4, int(curve_steps)))
    votes = []

    for i in range(len(pts) - 1):
        direct = right_normal(pts[i], pts[i + 1])
        mid = (
            (pts[i][0] + pts[i + 1][0]) / 2.0,
            (pts[i][1] + pts[i + 1][1]) / 2.0,
        )

        if abs(float(ray_offset) - 2.0) < 1e-6:
            ids = ray_intersection(mid, direct, component_masks, None, None)
        else:
            vec = np.asarray(direct, dtype=float)
            nrm = np.linalg.norm(vec)
            ids = []
            if nrm >= 1e-8:
                vec = vec / nrm
                for sign in (1.0, -1.0):
                    p = np.round(np.asarray(mid, dtype=float) + sign * float(ray_offset) * vec).astype(int)
                    x = int(np.clip(p[0], 0, 511))
                    y = int(np.clip(p[1], 0, 511))
                    for cls_id, mask in component_masks.items():
                        m = _of_to_numpy_bool(mask)
                        if m is not None and 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and bool(m[y, x]):
                            ids.append(int(cls_id))
                    if ids:
                        break

        for cid in ids:
            if cid is not None:
                votes.append(int(cid))

    if not votes:
        return None, 0.0

    cls_id, n = Counter(votes).most_common(1)[0]
    ratio = n / max(1, len(votes))

    if ratio < float(min_vote_ratio):
        return None, float(ratio)

    return int(cls_id), float(ratio)


def _of_segment_raster(path_seg, resolution=512, thickness=10, curve_steps=12):
    pts = _of_segment_sample_points(path_seg, curve_steps=curve_steps)
    canvas = np.zeros((resolution, resolution), dtype=np.uint8)

    if len(pts) < 2:
        return canvas.astype(bool), None

    arr = np.asarray(pts, dtype=float)
    x_min = max(0, int(np.floor(arr[:, 0].min())) - int(thickness) - 2)
    y_min = max(0, int(np.floor(arr[:, 1].min())) - int(thickness) - 2)
    x_max = min(resolution - 1, int(np.ceil(arr[:, 0].max())) + int(thickness) + 2)
    y_max = min(resolution - 1, int(np.ceil(arr[:, 1].max())) + int(thickness) + 2)

    if x_max <= x_min or y_max <= y_min:
        return canvas.astype(bool), None

    local = arr.copy()
    local[:, 0] = np.clip(local[:, 0] - x_min, 0, x_max - x_min)
    local[:, 1] = np.clip(local[:, 1] - y_min, 0, y_max - y_min)
    local_i = np.rint(local).astype(np.int32)

    crop = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=np.uint8)
    for i in range(len(local_i) - 1):
        cv2.line(crop, tuple(local_i[i]), tuple(local_i[i + 1]), 1, int(thickness))

    canvas[y_min:y_max + 1, x_min:x_max + 1] = crop
    return canvas.astype(bool), (x_min, y_min, x_max, y_max)



def _of_assign_missing_by_mask_overlap(path_seg,
                                       component_masks,
                                       resolution=512,
                                       thickness=10,
                                       curve_steps=12,
                                       min_ratio=0.12,
                                       min_gap=0.03):
    """
    Backward-compatible single-segment helper.
    Kept for compatibility; whole-curve fallback uses _of_assign_whole_inf_by_mask_overlap().
    """
    return _of_assign_whole_inf_by_mask_overlap(
        [path_seg],
        component_masks,
        resolution=resolution,
        thickness=thickness,
        curve_steps=curve_steps,
        min_ratio=min_ratio,
        min_gap=min_gap,
    )


def _of_box_contains_point(box, point):
    x, y = float(point[0]), float(point[1])
    x1, y1, x2, y2 = [float(v) for v in box]
    return x1 <= x <= x2 and y1 <= y <= y2


def _of_assign_point_by_boxes(point, boxes, classes, valid_classes=None):
    boxes_np = _of_to_numpy_array(boxes)
    classes_np = _of_to_numpy_array(classes)

    if boxes_np is None or classes_np is None or len(boxes_np) == 0:
        return None

    best_cls = None
    best_area = float("inf")

    for i in range(len(boxes_np)):
        cls_id = int(classes_np[i])
        if valid_classes is not None and cls_id not in valid_classes:
            continue

        box = boxes_np[i]
        if _of_box_contains_point(box, point):
            area = max(0.0, float(box[2] - box[0]) * float(box[3] - box[1]))
            if area < best_area:
                best_area = area
                best_cls = int(cls_id)

    return best_cls


def _of_assign_missing_by_boxes(path_seg,
                                boxes,
                                classes,
                                valid_classes=None,
                                curve_steps=8):
    """
    Backward-compatible single-segment helper.
    Kept for compatibility; whole-curve fallback uses _of_assign_whole_inf_by_boxes().
    """
    return _of_assign_whole_inf_by_boxes(
        [path_seg],
        boxes,
        classes,
        valid_classes=valid_classes,
        curve_steps=curve_steps,
    )


def _of_path_sample_points(path_list, curve_steps=8):
    pts = []
    for seg in path_list:
        seg_pts = _of_segment_sample_points(seg, curve_steps=curve_steps)
        if not seg_pts:
            continue
        if pts and seg_pts:
            prev = pts[-1]
            first = seg_pts[0]
            if abs(prev[0] - first[0]) < 1e-6 and abs(prev[1] - first[1]) < 1e-6:
                pts.extend(seg_pts[1:])
            else:
                pts.extend(seg_pts)
        else:
            pts.extend(seg_pts)
    return pts


def _of_inf_centroid(path_list, curve_steps=8):
    pts = _of_path_sample_points(path_list, curve_steps=curve_steps)
    if not pts:
        return None
    arr = np.asarray(pts, dtype=float)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def _of_path_raster(path_list, resolution=512, thickness=10, curve_steps=12):
    all_pts = []
    per_seg_pts = []

    for seg in path_list:
        pts = _of_segment_sample_points(seg, curve_steps=curve_steps)
        if len(pts) < 2:
            continue
        per_seg_pts.append(np.asarray(pts, dtype=float))
        all_pts.extend(pts)

    canvas = np.zeros((resolution, resolution), dtype=np.uint8)

    if not all_pts:
        return canvas.astype(bool), None

    arr = np.asarray(all_pts, dtype=float)
    x_min = max(0, int(np.floor(arr[:, 0].min())) - int(thickness) - 2)
    y_min = max(0, int(np.floor(arr[:, 1].min())) - int(thickness) - 2)
    x_max = min(resolution - 1, int(np.ceil(arr[:, 0].max())) + int(thickness) + 2)
    y_max = min(resolution - 1, int(np.ceil(arr[:, 1].max())) + int(thickness) + 2)

    if x_max <= x_min or y_max <= y_min:
        return canvas.astype(bool), None

    crop = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=np.uint8)

    for pts in per_seg_pts:
        local = pts.copy()
        local[:, 0] = np.clip(local[:, 0] - x_min, 0, x_max - x_min)
        local[:, 1] = np.clip(local[:, 1] - y_min, 0, y_max - y_min)
        local_i = np.rint(local).astype(np.int32)
        for i in range(len(local_i) - 1):
            cv2.line(crop, tuple(local_i[i]), tuple(local_i[i + 1]), 1, int(thickness))

    canvas[y_min:y_max + 1, x_min:x_max + 1] = crop
    return canvas.astype(bool), (x_min, y_min, x_max, y_max)


def _of_assign_whole_inf_by_mask_overlap(path_list,
                                         component_masks,
                                         resolution=512,
                                         thickness=10,
                                         curve_steps=12,
                                         min_ratio=0.12,
                                         min_gap=0.03):
    seg_mask, bbox = _of_path_raster(
        path_list,
        resolution=resolution,
        thickness=thickness,
        curve_steps=curve_steps,
    )

    if bbox is None or int(seg_mask.sum()) == 0:
        return None, 0.0

    x_min, y_min, x_max, y_max = bbox
    seg_crop = seg_mask[y_min:y_max + 1, x_min:x_max + 1]
    seg_area = int(seg_crop.sum())

    best_cls = None
    best_ratio = 0.0
    second_ratio = 0.0

    for cls_id, mask in component_masks.items():
        m = _of_to_numpy_bool(mask)
        if m is None:
            continue

        if m.shape != seg_mask.shape:
            m = cv2.resize(
                m.astype(np.uint8),
                (resolution, resolution),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        crop = m[y_min:y_max + 1, x_min:x_max + 1]
        hh = min(seg_crop.shape[0], crop.shape[0])
        ww = min(seg_crop.shape[1], crop.shape[1])
        if hh <= 0 or ww <= 0:
            continue

        ratio = int((seg_crop[:hh, :ww] & crop[:hh, :ww]).sum()) / max(1, seg_area)

        if ratio > best_ratio:
            second_ratio = best_ratio
            best_ratio = ratio
            best_cls = int(cls_id)
        elif ratio > second_ratio:
            second_ratio = ratio

    if best_cls is None:
        return None, 0.0

    if best_ratio < float(min_ratio):
        return None, float(best_ratio)

    if best_ratio - second_ratio < float(min_gap):
        return None, float(best_ratio)

    return int(best_cls), float(best_ratio)


def _of_assign_whole_inf_by_boxes(path_list,
                                  boxes,
                                  classes,
                                  valid_classes=None,
                                  curve_steps=8):
    boxes_np = _of_to_numpy_array(boxes)
    classes_np = _of_to_numpy_array(classes)

    if boxes_np is None or classes_np is None or len(boxes_np) == 0:
        return None

    pts = _of_path_sample_points(path_list, curve_steps=curve_steps)
    votes = []

    for p in pts:
        cls_id = _of_assign_point_by_boxes(
            p,
            boxes_np,
            classes_np,
            valid_classes=valid_classes,
        )
        if cls_id is not None:
            votes.append(int(cls_id))

    if not votes:
        center = _of_inf_centroid(path_list, curve_steps=curve_steps)
        if center is None:
            return None
        return _of_assign_point_by_boxes(
            center,
            boxes_np,
            classes_np,
            valid_classes=valid_classes,
        )

    counts = Counter(votes).most_common()
    best_cls, _ = counts[0]
    return int(best_cls)


def _of_template_arrays(glyph_templates):
    if not glyph_templates:
        return None, None

    keys = []
    boxes = []

    for cls_id, box in glyph_templates.items():
        keys.append(int(cls_id))
        boxes.append(np.asarray(box, dtype=np.float32))

    if not boxes:
        return None, None

    return np.stack(boxes, axis=0), np.asarray(keys, dtype=np.int32)


def _of_get_used_components(outline_info_):
    comps = set()
    for inf in outline_info_:
        for sno in inf.get("stroke_no", []):
            if sno is not None and int(sno) >= 0:
                comps.add(int(sno))
    return sorted(comps)


def _of_make_closure_safe_copy(outline_info_):
    """
    Make a copy that can be passed to original get_component_outlines().

    Do NOT use mode/majority completion here. Any remaining None means the
    outline is still unresolved and should be left out of closure rather than
    being force-filled with the most common known class.
    """
    safe = []

    for inf in outline_info_:
        copied = {
            "key_points": list(inf.get("key_points", [])),
            "outline": list(inf.get("outline", [])),
            "path": list(inf.get("path", [])),
            "stroke_no": [
                int(s) if s is not None and int(s) >= 0 else None
                for s in inf.get("stroke_no", [])
            ],
        }

        if not copied["stroke_no"]:
            continue

        # Last chance to use the restored original neighbor-continuity logic.
        # This is not majority/mode filling.
        copied = confirm_un_stroke_no(copied)

        # Original get_component_outlines() cannot accept None. If an outline is
        # still unresolved after confirm_un_stroke_no() and explicit fallback,
        # skip it instead of inventing a class by majority vote.
        if any(s is None for s in copied["stroke_no"]):
            continue

        if not any(int(s) >= 0 for s in copied["stroke_no"]):
            continue

        safe.append(copied)

    return safe


def _of_run_original_closure(outline_info_, component_masks=None):
    """
    Explicitly run original get_component_outlines + get_closed_outlines.
    Returns closed component_outlines. Used as the first-stage result and as
    references for fallback.
    """
    safe = _of_make_closure_safe_copy(outline_info_)
    used = _of_get_used_components(safe)

    if not safe or not used:
        return {}, []

    component_outlines = get_component_outlines(
        _origfill_copy.deepcopy(safe),
        used,
    )
    component_outlines = get_closed_outlines(component_outlines, component_masks=component_masks)

    return component_outlines, used


def _of_segments_all_points(segs):
    pts = []
    for seg in segs:
        pts.extend(_of_segment_sample_points(seg, curve_steps=6))
    if not pts:
        return None
    return np.asarray(pts, dtype=float)


def _of_build_nearest_refs_from_stage1(outline_info_,
                                       stage1_component_outlines=None,
                                       filtered_boxes=None,
                                       filtered_classes=None,
                                       glyph_templates=None):
    refs = []
    labels = []

    # Strong references: original-stage assigned segments.
    for inf in outline_info_:
        for seg, sno in zip(inf.get("path", []), inf.get("stroke_no", [])):
            if sno is None or int(sno) < 0:
                continue
            mid = _of_segment_midpoint(seg)
            if mid is not None:
                refs.append([float(mid[0]), float(mid[1])])
                labels.append(int(sno))

    # References from first get_component_outlines + get_closed_outlines result.
    if stage1_component_outlines:
        for comp, co in stage1_component_outlines.items():
            for segs in co.get("closed_outline", []):
                pts = _of_segments_all_points(segs)
                if pts is None or len(pts) == 0:
                    continue
                refs.append([float(pts[:, 0].mean()), float(pts[:, 1].mean())])
                labels.append(int(comp))

    # Box centers: useful as anchors only; they do not split curves.
    boxes_np = _of_to_numpy_array(filtered_boxes)
    classes_np = _of_to_numpy_array(filtered_classes)

    if boxes_np is not None and classes_np is not None:
        for box, cls_id in zip(boxes_np, classes_np):
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            refs.append([cx, cy])
            labels.append(int(cls_id))

    if glyph_templates:
        for cls_id, box in glyph_templates.items():
            cx = (float(box[0]) + float(box[2])) / 2.0
            cy = (float(box[1]) + float(box[3])) / 2.0
            refs.append([cx, cy])
            labels.append(int(cls_id))

    if not refs:
        return None, None

    return KDTree(np.asarray(refs, dtype=float)), labels


def _of_assign_whole_inf_by_nearest(path_list,
                                    tree,
                                    labels,
                                    max_dist=None,
                                    curve_steps=8):
    if tree is None:
        return None

    center = _of_inf_centroid(path_list, curve_steps=curve_steps)
    if center is None:
        return None

    _dist, idx = tree.query([center[0], center[1]])
    return int(labels[idx])


def _of_fill_missing_by_nearest(outline_info_,
                                stage1_component_outlines=None,
                                filtered_boxes=None,
                                filtered_classes=None,
                                glyph_templates=None,
                                max_dist=96.0,
                                curve_steps=8):
    tree, labels = _of_build_nearest_refs_from_stage1(
        outline_info_,
        stage1_component_outlines=stage1_component_outlines,
        filtered_boxes=filtered_boxes,
        filtered_classes=filtered_classes,
        glyph_templates=glyph_templates,
    )

    if tree is None:
        return 0

    filled = 0

    for inf in outline_info_:
        stroke_no = inf.get("stroke_no", [])
        path = inf.get("path", [])

        if not stroke_no:
            continue

        # nearest cannot split a curve; only act when the whole original subpath
        # is still unassigned after stage-1 mask/ray segmentation.
        if not all(s is None for s in stroke_no):
            continue

        new_sno = _of_assign_whole_inf_by_nearest(
            path,
            tree,
            labels,
            max_dist=max_dist,
            curve_steps=curve_steps,
        )
        if new_sno is None:
            continue

        inf["stroke_no"] = [int(new_sno)] * len(path)
        filled += len(path)

    return filled


def _of_cleanup_final_outline_info(outline_info_):
    """
    Final cleanup before original get_component_outlines().
    None cannot be passed into the original function.
    """
    return _of_make_closure_safe_copy(outline_info_)


def classify_key_points(outline_info,
                        component_masks,
                        filtered_boxes=None,
                        filtered_classes=None,
                        glyph_templates=None,
                        resolution=512,
                        original_ray_offset=2.0,
                        original_ray_min_vote=0.50,
                        original_ray_curve_steps=4,
                        fill_use_mask_overlap=False,
                        fill_segment_thickness=10,
                        fill_segment_min_overlap=0.12,
                        fill_segment_min_gap=0.03,
                        fill_segment_curve_steps=12,
                        fill_use_box=True,
                        fill_use_template_box=True,
                        fill_use_nearest=True,
                        nearest_max_dist=96.0,
                        debug=False,
                        use_exhaustive=False):
    """
    Original-first classifier.

    Rule set in this version:
      1. Stage-1 YOLO mask / ray assignment is allowed to split an original curve.
      2. Stage-2 fallback (mask-overlap / box / template-box / nearest) is only
         allowed when the WHOLE original subpath (one `inf`) is still None.
      3. Stage-2 fallback can only assign one class to the WHOLE original subpath.
         It must never split a curve.
    """
    stats = Counter()
    outline_info_stage = []

    # Stage 1: keep original per-segment mask/ray assignment.
    for src in outline_info:
        inf = {
            "key_points": list(src.get("key_points", [])),
            "outline": list(src.get("outline", [])),
            "path": list(src.get("path", [])),
            "stroke_no": [],
        }

        for seg in inf["path"]:
            sno, vote = _of_original_ray_assign_segment(
                seg,
                component_masks,
                ray_offset=original_ray_offset,
                min_vote_ratio=original_ray_min_vote,
                curve_steps=original_ray_curve_steps,
            )

            if sno is not None:
                stats["stage1_original_ray"] += 1
            else:
                stats["missing_after_original_ray"] += 1

            inf["stroke_no"].append(None if sno is None else int(sno))

        # Restore original utils_.py behavior: fill remaining unassigned
        # segments in this outline by neighboring stroke continuity.
        inf = confirm_un_stroke_no(inf)

        outline_info_stage.append(inf)

    # Stage 1.5: build closure result from the stage-1 assignments only.
    stage1_component_outlines, stage1_used = _of_run_original_closure(outline_info_stage, component_masks=component_masks)

    if debug:
        print(
            "[original_first_whole_fallback] stage1_used_components=",
            stage1_used,
            "stage1_components=",
            len(stage1_component_outlines),
        )

    valid_classes = set(int(k) for k in component_masks.keys())

    classes_np = _of_to_numpy_array(filtered_classes)
    if classes_np is not None:
        for c in classes_np:
            valid_classes.add(int(c))

    if glyph_templates:
        for c in glyph_templates.keys():
            valid_classes.add(int(c))

    tmpl_boxes, tmpl_classes = _of_template_arrays(glyph_templates)

    # Stage 2: fallback only for whole-subpath-all-None cases.
    for inf in outline_info_stage:
        stroke_no = inf.get("stroke_no", [])
        path = inf.get("path", [])

        if not stroke_no:
            continue

        # If stage-1 already assigned anything on this original curve, fallback
        # must not touch it. Otherwise fallback would split or reshape the curve.
        if not all(s is None for s in stroke_no):
            continue

        new_sno = None

        if fill_use_mask_overlap:
            new_sno, ratio = _of_assign_whole_inf_by_mask_overlap(
                path,
                component_masks,
                resolution=resolution,
                thickness=fill_segment_thickness,
                curve_steps=fill_segment_curve_steps,
                min_ratio=fill_segment_min_overlap,
                min_gap=fill_segment_min_gap,
            )
            if new_sno is not None:
                stats["fill_whole_mask_overlap"] += len(path)

        if new_sno is None and fill_use_box:
            new_sno = _of_assign_whole_inf_by_boxes(
                path,
                filtered_boxes,
                filtered_classes,
                valid_classes=valid_classes,
                curve_steps=fill_segment_curve_steps,
            )
            if new_sno is not None:
                stats["fill_whole_box"] += len(path)

        if new_sno is None and fill_use_template_box and tmpl_boxes is not None:
            new_sno = _of_assign_whole_inf_by_boxes(
                path,
                tmpl_boxes,
                tmpl_classes,
                valid_classes=None,
                curve_steps=fill_segment_curve_steps,
            )
            if new_sno is not None:
                stats["fill_whole_template_box"] += len(path)

        if new_sno is not None:
            inf["stroke_no"] = [int(new_sno)] * len(path)

    if fill_use_nearest:
        n = _of_fill_missing_by_nearest(
            outline_info_stage,
            stage1_component_outlines=stage1_component_outlines,
            filtered_boxes=filtered_boxes,
            filtered_classes=filtered_classes,
            glyph_templates=glyph_templates,
            max_dist=nearest_max_dist,
            curve_steps=fill_segment_curve_steps,
        )
        stats["fill_whole_nearest"] += int(n)

    final_outline_info = _of_cleanup_final_outline_info(outline_info_stage)

    if not final_outline_info:
        empty_svg = '<svg width="511" height="511" xmlns="http://www.w3.org/2000/svg"></svg>'
        return empty_svg, {}

    used_components = _of_get_used_components(final_outline_info)

    if not used_components:
        empty_svg = '<svg width="511" height="511" xmlns="http://www.w3.org/2000/svg"></svg>'
        return empty_svg, {}

    component_outlines = get_component_outlines(
        _origfill_copy.deepcopy(final_outline_info),
        used_components,
    )
    if use_exhaustive:
        component_outlines = get_closed_outlines_exhaustive(component_outlines, component_masks=component_masks)
    else:
        component_outlines = get_closed_outlines(component_outlines, component_masks=component_masks)

    svg_code_, svg_paths = get_svg_code_component_(component_outlines)

    if debug:
        remaining = 0
        whole_none = 0
        partial_none = 0
        for inf in outline_info_stage:
            stroke_no = inf.get("stroke_no", [])
            if any(s is None for s in stroke_no):
                remaining += sum(1 for s in stroke_no if s is None)
                if all(s is None for s in stroke_no):
                    whole_none += 1
                else:
                    partial_none += 1

        print(
            "[original_first_whole_fallback]",
            dict(stats),
            "remaining_missing=",
            remaining,
            "whole_none_infs=",
            whole_none,
            "partial_none_infs=",
            partial_none,
        )

    return svg_code_, svg_paths
