from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT / 'tables' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
for r in read('method_comparison_2025.csv'):
    tp, fp, fn, tn = (int(r[k]) for k in ('tp','fp','fn','tn'))
    assert tp+fp+fn+tn == int(r['n']) == 8672120
    assert abs(tp/(tp+fp)-float(r['precision'])) < 1e-12
    assert abs(tp/(tp+fn)-float(r['recall'])) < 1e-12
    assert abs((tp+fp)*.0001-float(r['evaluated_warning_area_km2'])) < 1e-10
    print(r['method'], 'precision', f'{tp/(tp+fp):.6%}', 'recall', f'{tp/(tp+fn):.6%}')
rows=read('training_metrics.csv')
tp=sum(int(r['tp']) for r in rows);fp=sum(int(r['fp']) for r in rows)
assert tp/(tp+fp)>=.85
assert all(int(r['tp'])/(int(r['tp'])+int(r['fp']))>=.8 for r in rows)
rules=read('selected_zone_thresholds.csv')
assert {int(r['zone']):int(r['q']) for r in rules} == {z:{1:30,2:15,5:15,7:20}.get(z,5) for z in range(1,16)}
patches=read('warning_patch_inventory_2025.csv')
assert len(patches)==23779
assert sum(int(r['pixels']) for r in patches)==133910
assert sum(int(r['pixels']) for r in read('urgency_2025.csv'))==133910
print('Included aggregate checks passed. Pixel-level proxy validation remains unavailable.')
