"""Insert missing Z without changing existing curve commands."""
import re
COMMAND=re.compile(r"[MLCZ]")

def close_contours(path):
    if not isinstance(path, str) or not path.strip():
        raise ValueError('Expected a nonempty SVG path string')
    unsupported = set(re.findall('[A-Za-z]', path)) - set('MLCZ')
    if unsupported:
        raise ValueError(f'Unsupported path commands or markup: {sorted(unsupported)}')
    positions = []
    opened = False
    started = False
    for match in COMMAND.finditer(path):
        command = match.group()
        if command == 'M':
            if opened:
                positions.append(match.start())
            opened = True
            started = True
        elif command == 'Z':
            if not started:
                raise ValueError('Z occurs before the first M')
            opened = False
        else:
            if not started:
                raise ValueError('Drawing command occurs before the first M')
            opened = True
    if not started:
        raise ValueError('SVG path has no M command')
    if opened:
        positions.append(len(path.rstrip()))
    if not positions:
        return (path, 0)
    chunks = []
    previous = 0
    for position in positions:
        chunks.extend((path[previous:position], ' Z '))
        previous = position
    chunks.append(path[previous:])
    return (''.join(chunks), len(positions))
