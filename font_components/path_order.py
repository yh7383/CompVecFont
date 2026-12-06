import re

def normalize_svg_with_order(svg_str):

    def parse_to_subpaths(text):
        """
        将SVG path拆分为多个闭合子路径
        支持 M/L/C/Z
        """
        pattern = re.compile('([MLCZ])([^MLCZ]*)')
        matches = pattern.findall(text)
        sub_paths = []
        current_sub = []
        for (cmd, args) in matches:
            coords = [float(x) for x in re.findall('-?\\d+\\.?\\d*', args)]
            if cmd == 'M' and current_sub:
                sub_paths.append(current_sub)
                current_sub = []
            current_sub.append({'type': cmd, 'args': coords})
        if current_sub:
            sub_paths.append(current_sub)
        return sub_paths

    def process_single_path(commands):
        """
        对单个 contour:
        1. 找最左侧anchor
        2. 重新作为M点
        """
        if not commands or commands[-1]['type'] != 'Z':
            return commands
        points = []
        curr_ptr = (commands[0]['args'][0], commands[0]['args'][1])
        points.append(curr_ptr)
        for cmd in commands[1:-1]:
            curr_ptr = (cmd['args'][-2], cmd['args'][-1])
            points.append(curr_ptr)
        min_pt = min(points, key=lambda p: (p[0], p[1]))
        min_idx = points.index(min_pt)
        if min_idx == 0:
            return commands
        new_m = {'type': 'M', 'args': [min_pt[0], min_pt[1]]}
        body = commands[1:-1]
        shifted_body = body[min_idx:] + body[:min_idx]
        return [new_m] + shifted_body + [{'type': 'Z', 'args': []}]

    def get_sort_key(commands):
        """
        contour之间排序

        修改：
        原:
            min_y,min_x

        现在:
            min_x,min_y

        即:
            从左到右排序
        """
        all_coords = []
        for c in commands:
            args = c['args']
            for i in range(0, len(args), 2):
                all_coords.append((args[i], args[i + 1]))
        if not all_coords:
            return (0, 0)
        min_x = min((p[0] for p in all_coords))
        min_y = min((p[1] for p in all_coords))
        return (min_x, min_y)
    sub_paths = parse_to_subpaths(svg_str)
    normalized_sub_paths = [process_single_path(sp) for sp in sub_paths]
    normalized_sub_paths.sort(key=get_sort_key)
    output = []
    for sub in normalized_sub_paths:
        for cmd in sub:
            args_formatted = []
            for a in cmd['args']:
                if a.is_integer():
                    args_formatted.append(str(int(a)))
                else:
                    args_formatted.append(f'{a:.2f}')
            if args_formatted:
                output.append(f"{cmd['type']} " + ' '.join(args_formatted))
            else:
                output.append(cmd['type'])
    return ' '.join(output)
