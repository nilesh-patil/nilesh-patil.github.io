"""Turn the benchmark report's data/*.js files into JSON for build_charts.py and print a shallow key tree.

usage: python3 extract_report_data.py <dir with perf.js, speed.js, outcomes.js, rawperf.js> ../data
"""
import sys
import json
import os

src_dir, dst_dir = sys.argv[1], sys.argv[2]
os.makedirs(dst_dir, exist_ok=True)


def tree(obj, depth, maxdepth, prefix=''):
    if depth > maxdepth:
        return
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:40]:
            kind = type(v).__name__
            size = len(v) if isinstance(v, (dict, list, str)) else ''
            print(f'{prefix}{k}: {kind} {size}')
            tree(v, depth + 1, maxdepth, prefix + '  ')
    elif isinstance(obj, list) and obj:
        first = obj[0]
        if isinstance(first, dict):
            print(f'{prefix}[0] keys: {list(first.keys())[:25]}')


for name in sorted(os.listdir(src_dir)):
    if not name.endswith('.js'):
        continue
    text = open(os.path.join(src_dir, name), encoding='utf-8').read()
    start = text.index('] = ') + 4
    end = text.rindex('}')
    head = text[:start].strip()
    data = json.loads(text[start:end + 1])
    out = os.path.join(dst_dir, name[:-3] + '.json')
    json.dump(data, open(out, 'w'))
    print('=====', name, '| head:', head[:80])
    tree(data, 0, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
