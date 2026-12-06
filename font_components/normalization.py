"""Normalize closed component contours with the existing uni_svgstart function.

Import only that function via AST: executing uni_svgstart.py would run its
hardcoded dataset conversion. Validate every directed contour, not just pixels.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import time

from .closure import close_contours


TOKEN = re.compile(r'[MLCZ]|[+-]?(?:\d+(?:\.\d*)?|\.\d+)')
ARITY = dict(M=2, L=2, C=6, Z=0)


def parse(path):
    tokens = TOKEN.findall(path)
    if TOKEN.sub('', path).replace(',', '').strip():
        raise ValueError('Unsupported SVG syntax')
    contours, current = [], []
    i = 0
    while i < len(tokens):
        cmd = tokens[i]
        if cmd not in ARITY:
            raise ValueError('Expected explicit M/L/C/Z command')
        n = ARITY[cmd]
        values = tokens[i + 1:i + 1 + n]
        if len(values) != n or any(v in ARITY for v in values):
            raise ValueError('Incomplete SVG command')
        if cmd == 'M' and current:
            contours.append(current)
            current = []
        if not current and cmd != 'M':
            raise ValueError('Contour must start with M')
        if current and current[-1][0] == 'Z':
            raise ValueError('Unexpected command after Z')
        current.append((cmd, tuple(float(v) for v in values)))
        i += n + 1
    if current:
        contours.append(current)
    if not contours or any(c[-1][0] != 'Z' for c in contours):
        raise ValueError('Expected closed contours')
    return contours


def serialize(contours):
    return ' '.join(cmd + (' ' + ' '.join(format(v, '.12g') for v in values) if values else '')
                    for contour in contours for cmd, values in contour)


def directed_signature(contours):
    """Curve and straight segments, invariant only to cyclic start and contour order."""
    result = []
    for contour in contours:
        start = point = contour[0][1]
        segments = []
        for cmd, values in contour[1:]:
            if cmd == 'Z':
                if point != start:
                    segments.append(('L', point, start))
            else:
                end = values[-2:]
                segments.append((cmd, point, values))
                point = end
        if not segments:
            result.append((('M', start),))
        else:
            # Compare actual directed edges and C control points exactly.
            # Canonical rotation preserves reversed-curve distinctions.
            smallest = min(segments)
            rotations = [tuple(segments[j:] + segments[:j]) for j, edge in enumerate(segments) if edge == smallest]
            result.append(min(rotations))
    return Counter(result)


def sort_key(contour):
    points = [values[i:i + 2] for _, values in contour for i in range(0, len(values), 2)]
    return min(p[0] for p in points), min(p[1] for p in points)


def verify_order(contours):
    keys = [sort_key(c) for c in contours]
    if keys != sorted(keys):
        raise ValueError('Contour order does not match min-x/min-y rule')
    for contour in contours:
        anchors = [contour[0][1]] + [values[-2:] for cmd, values in contour[1:] if cmd in {'L', 'C'}]
        if contour[0][1] != min(anchors):
            raise ValueError('Contour does not start at its leftmost anchor')


def load_normalizer(path):
    source = Path(path).read_text()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == 'normalize_svg_with_order')
    namespace = {'re': re}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['normalize_svg_with_order'], hashlib.sha256(source.encode()).hexdigest()


def quantize_contours(contours):
    return [[(cmd, tuple(float(min(511, max(0, int(v)))) for v in values))
             for cmd, values in contour] for contour in contours]


def normalize_path(path, normalize, quantize=False):
    closed, added_z = close_contours(path)
    before = parse(closed)
    quantized_coordinates = 0
    if quantize:
        quantized = quantize_contours(before)
        quantized_coordinates = sum(a != b for c, d in zip(before, quantized)
                                    for (_, aa), (_, bb) in zip(c, d) for a, b in zip(aa, bb))
        before = quantized
    prepared, explicit_edges = [], 0
    for contour in before:
        start = contour[0][1]
        end = next((values[-2:] for cmd, values in reversed(contour) if cmd in {'L', 'C', 'M'}), start)
        if end != start:
            # The legacy rotation omits Z's implicit straight closing edge.
            # Make that same edge explicit before rotating, preserving geometry.
            contour = contour[:-1] + [('L', start), ('Z', ())]
            explicit_edges += 1
        prepared.append(contour)
    result = normalize(serialize(prepared))
    after = parse(result)
    verify_order(after)
    if directed_signature(before) != directed_signature(after):
        raise ValueError('Directed contour geometry changed')
    if normalize(result) != result:
        raise ValueError('Normalization is not idempotent')
    return result, dict(contours=len(before), added_Z=added_z, explicit_closing_edges=explicit_edges,
                        quantized_coordinates=quantized_coordinates,
                        shifted_starts=sum(c[0][1] != min([c[0][1]] + [v[-2:] for cmd, v in c[1:] if cmd in {'L', 'C'}]) for c in before))

