# QTcF positive control for ECGRDVQ, per phase2/PREREG2.md section 1.
# Reads data/raw/ecgrdvq/SCR-002.Clinical.Data.csv only (official interval
# measurements). No ECG waveforms, no age model. Operational check of the
# paired difference-in-differences pipeline against a known pharmacologic
# effect (dofetilide QTcF prolongation vs placebo).
import csv, math, os, json
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.path.join(ROOT, 'data', 'raw', 'ecgrdvq', 'SCR-002.Clinical.Data.csv')
OUT = os.path.join(ROOT, 'phase2', 'data', 'derived')
os.makedirs(OUT, exist_ok=True)

POST_TPTS = {1.5, 2.0, 2.5, 3.0}

rows = list(csv.DictReader(open(CSV, encoding='utf-8-sig')))

def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')

# subject -> treatment -> {base: [(rr,qt)...], post: {tpt: [(rr,qt)...]}}
data = {}
for r in rows:
    trt = r['EXTRT']
    if trt not in ('Dofetilide', 'Placebo'):
        continue
    s = r['RANDID']
    tpt = f(r['TPT'])
    rr, qt = f(r['RR']), f(r['QT'])
    entry = data.setdefault(s, {}).setdefault(trt, {'base': [], 'post': {}})
    if r['BASELINE'] == 'Y' and tpt == -0.5:
        entry['base'].append((rr, qt))
    elif tpt in POST_TPTS:
        entry['post'].setdefault(tpt, []).append((rr, qt))

def qtcf(rr_ms, qt_ms):
    return qt_ms / ((rr_ms / 1000.0) ** (1.0 / 3.0))

person = []
excluded = []
for s in sorted(data):
    d = {}
    ok = True
    for trt in ('Dofetilide', 'Placebo'):
        e = data[s].get(trt)
        if not e or len(e['base']) != 3:
            ok = False
            excluded.append({'randid': s, 'reason': f'{trt} base n={0 if not e else len(e["base"])}'})
            break
        posts = e['post']
        if set(posts) != POST_TPTS or any(len(v) != 3 for v in posts.values()):
            ok = False
            excluded.append({'randid': s, 'reason': f'{trt} post incomplete: {sorted(posts)}',
                             'counts': {t: len(v) for t, v in posts.items()}})
            break
        base_vals = [qtcf(rr, qt) for rr, qt in e['base'] if math.isfinite(rr) and math.isfinite(qt)]
        post_means = []
        for t in sorted(POST_TPTS):
            vals = [qtcf(rr, qt) for rr, qt in posts[t] if math.isfinite(rr) and math.isfinite(qt)]
            post_means.append(sum(vals) / len(vals) if vals else float('nan'))
        d[trt] = {'base': sum(base_vals) / len(base_vals) if base_vals else float('nan'),
                  'post': sum(post_means) / len(post_means)}
    if ok:
        person.append({'randid': s,
                       'dof_base': d['Dofetilide']['base'], 'dof_post': d['Dofetilide']['post'],
                       'pla_base': d['Placebo']['base'], 'pla_post': d['Placebo']['post'],
                       'D': (d['Dofetilide']['post'] - d['Dofetilide']['base'])
                            - (d['Placebo']['post'] - d['Placebo']['base'])})

Ds = [p['D'] for p in person]
n = len(Ds)
mean = sum(Ds) / n
sd = (sum((x - mean) ** 2 for x in Ds) / (n - 1)) ** 0.5
se = sd / math.sqrt(n)
tcrit = stats.t.ppf(0.975, n - 1)
res = {'n': n, 'mean_D_ms': mean, 'sd_D_ms': sd, 'se_ms': se,
       'ci_lo': mean - tcrit * se, 'ci_hi': mean + tcrit * se,
       'excluded': excluded,
       'dof_change_mean': sum(p['dof_post'] - p['dof_base'] for p in person) / n,
       'pla_change_mean': sum(p['pla_post'] - p['pla_base'] for p in person) / n}

with open(os.path.join(OUT, 'qtcf_positive_control_person.csv'), 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=['randid', 'dof_base', 'dof_post', 'pla_base', 'pla_post', 'D'])
    w.writeheader()
    w.writerows(person)
with open(os.path.join(OUT, 'qtcf_positive_control.json'), 'w', encoding='utf-8') as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=2))
