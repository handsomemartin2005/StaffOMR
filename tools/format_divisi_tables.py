"""Highlight comparable ACL results at the precision shown in each table."""
import re
from pathlib import Path

# First metric column (zero-based), then direction per metric.
COLUMNS = {
    'main_targets': (2, '++---'), 'tab03_zeus': (1, '++--'),
    'app_readout_targets': (2, '++---'),
    'tab01_readout_comparison': (1, '++++'),
    'abl_modules': (1, '++++'), 'app_module_panels': (2, '++++++'),
    'app_branch_variants': (1, '+++++++'), 'abl_components': (1, '++++'),
    'abl_detectors': (1, '++++'), 'app_detector_audit': (2, '+---'),
    'abl_reader': (1, '++'), 'abl_similarity': (1, '++++++'),
    'tab07_source_replay': (1, '+++'), 'tab04_rest_recovery': (1, '++++'),
    'tab08_inference_views': (3, '++'), 'tab09_fifty_pages': (1, '+-'),
    'tab11_runtime': (1, '---+'),
}
# First metric, models per group, groups per row, direction.
ROWS = {
    'app_lodo_baselines': (2, 5, 1, '+'), 'tab05_cross_dataset': (2, 6, 1, '+'), 'app_resource_framing': (6, 3, 1, '-'),
    'aux_budget': (1, 3, 4, '+'), 'aux_source': (1, 2, 2, '+'),
    'tab06_label_budget': (2, 2, 2, '+'), 'aux_domains': (2, 3, 1, '+'),
    'tab10_event_counts': (3, 2, 1, '+'), 'tab12_fixed_panel': (2, 2, 1, '+'),
}


def highlight(name, source):
    # Native vocabularies are not comparable.
    if name == 'app_native_ser':
        return source
    head, body = source.split(r'\midrule', 1)
    body, tail = body.split(r'\bottomrule', 1)
    dash = r'\multicolumn{2}{c}{--}'
    lines = body.replace(dash, '-- & --').splitlines(keepends=True)
    groups = [[]]
    records = {}
    for i, line in enumerate(lines):
        if name in ('main_targets', 'app_readout_targets', 'app_module_panels') and r'\midrule' in line:
            groups.append([])
        if '&' not in line:
            continue
        cells = re.sub(r'\\textbf\{([\d,.]+)\}', r'\1', line).split('&')
        records[i] = cells
        if name != 'tab08_inference_views' or cells[0].strip() == '5':
            groups[-1].append(i)

    def rank(indices, direction):
        values = {}
        for i, j in indices:
            raw = records[i][j].rstrip().removesuffix(r'\\').strip()
            if raw != '--':
                values[i, j] = (float(raw.replace(',', '')), raw)
        if len(values) < 2:
            return
        best = (max if direction == '+' else min)(v for v, _ in values.values())
        for (i, j), (value, raw) in values.items():
            if value == best:
                records[i][j] = records[i][j].replace(raw, r'\textbf{' + raw + '}')

    if name in COLUMNS:
        start, directions = COLUMNS[name]
        for group in groups:
            for j, direction in enumerate(directions, start):
                rank(((i, j) for i in group), direction)
    else:
        start, width, count, direction = ROWS[name]
        for i in records:
            for left in range(start, start + count * width, width):
                rank(((i, j) for j in range(left, left + width)), direction)
    for i, cells in records.items():
        lines[i] = '&'.join(cells)
    body = ''.join(lines)
    if name in ('main_targets', 'tab03_zeus'):
        body = body.replace('-- & --', dash)
    return head + r'\midrule' + body + r'\bottomrule' + tail


if __name__ == '__main__':
    tables = Path(__file__).resolve().parents[1] / 'paper/acl27/tables'
    for name in (*COLUMNS, *ROWS):
        path = tables / (name + '.tex')
        source = path.read_text(encoding='utf8')
        result = highlight(name, source)
        if source != result:
            path.write_text(result, encoding='utf8')
            print(name)
