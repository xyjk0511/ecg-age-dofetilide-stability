# Phase 2 feasibility: ECGCIPA metadata inventory (no waveforms, no age model).
# Reads phase2/data/raw/ecgcipa/*.csv, writes pairing-structure tables to
# phase2/data/derived/. Metadata only.
import csv, collections, json, os

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'data', 'raw', 'ecgcipa')
OUT = os.path.join(ROOT, 'data', 'derived')
os.makedirs(OUT, exist_ok=True)

def read(name):
    with open(os.path.join(RAW, name), encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

adsl = read('adsl.csv')
adeg = read('adeg.csv')
adpc = read('adpc.csv')
addm = read('addm.csv')

inv = {}

# --- subject-level ---
inv['adsl_rows'] = len(adsl)
inv['subjects'] = len({r['USUBJID'] for r in adsl})
part1 = [r for r in adsl if r['USUBJID'].startswith('1')]
part2 = [r for r in adsl if r['USUBJID'].startswith('2')]
inv['part1_n'] = len(part1)
inv['part2_n'] = len(part2)
inv['part1_arms'] = dict(collections.Counter(r['TRT01P'] for r in part1))
inv['part2_seq'] = {f'{k[0]} -> {k[1]}': v for k, v in
                    collections.Counter((r['TRT01P'], r['TRT02P']) for r in part2).items()}
inv['age_range_part1'] = [min(int(r['AGE']) for r in part1), max(int(r['AGE']) for r in part1)]
inv['age_range_part2'] = [min(int(r['AGE']) for r in part2), max(int(r['AGE']) for r in part2)]
inv['sex_counts'] = dict(collections.Counter(r['SEX'] for r in adsl))

# --- ECG parameters ---
params = sorted({r['PARAMCD'] for r in adeg})
inv['adeg_rows'] = len(adeg)
inv['adeg_params'] = params
inv['adeg_subjects'] = len({r['USUBJID'] for r in adeg})
inv['adeg_timepoints'] = sorted({r['ATPT'] for r in adeg})
inv['adeg_distinct_egrefid'] = len({r['EGREFID'] for r in adeg})
inv['egrefid_per_param'] = {p: len({r['EGREFID'] for r in adeg if r['PARAMCD'] == p}) for p in params}

# ECGs per (subject, period, timepoint): rows per PARAMCD=QT group -> ECG count
qt = [r for r in adeg if r['PARAMCD'] == 'QT']
grp = collections.Counter()
key = collections.defaultdict(set)
for r in qt:
    key[(r['USUBJID'], r['APERIOD'], r['ATPT'])].add(r['EGREFID'])
for k, v in key.items():
    grp[len(v)] += 1
inv['ecg_per_subject_period_tpt'] = dict(grp)

# part-2 complete-pair check for a chosen analysis window (metadata only):
# predose baseline = ATPT '-0.5 hrs' or 'Baseline'? check baseline flags
bl = collections.Counter((r['ATPT'], r['ABLFL']) for r in adeg if r['PARAMCD'] == 'QTCF')
inv['baseline_flag_by_tpt'] = {f'{k[0]}|{k[1]}': v for k, v in sorted(bl.items())}

# For part 2 (dofetilide vs dofetilide+diltiazem crossover), count per subject
# complete (subject, period, tpt) groups with >=1 ECG, for the dofetilide-relevant
# window: baseline (-0.5 hrs? also 'Baseline' dtype) and postdose 1-6 hrs Day1.
POST_TPTS = ['0.5 hrs', '2 hrs', '2.5 hrs', '3.5 hrs', '4.5 hrs', '5 hrs', '6 hrs', '8.5 hrs', '14 hrs', '24 hrs']
BASE_TPTS = ['-1 hrs', '-0.5 hrs', '0 hrs']

per_sub = collections.defaultdict(lambda: collections.defaultdict(set))
for r in adeg:
    if r['PARAMCD'] != 'QTCF':
        continue
    per_sub[r['USUBJID']][(r['APERIOD'], r['ATPT'])].add(r['EGREFID'])

rows_out = []
for s in sorted(per_sub):
    part = 'P1' if s.startswith('1') else 'P2'
    trt = {r['USUBJID']: (r['TRT01P'], r['TRT02P']) for r in adsl}[s]
    per_period = collections.defaultdict(list)
    for (ap, t), ids in per_sub[s].items():
        per_period[ap].append((t, len(ids)))
    for ap, lst in per_period.items():
        for t, n in sorted(lst, key=lambda x: float(x[0].split(' ')[0]) if x[0] != 'Baseline' else -99):
            rows_out.append({'USUBJID': s, 'part': part, 'period': ap,
                             'trt': trt[0] if ap == '1' else trt[1],
                             'atpt': t, 'n_ecg': n})

with open(os.path.join(OUT, 'ecgcipa_pair_structure.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['USUBJID', 'part', 'period', 'trt', 'atpt', 'n_ecg'])
    w.writeheader()
    w.writerows(rows_out)

# count subjects with complete base+window groups in each part-2 period
def complete(subj, ap, base_tpts, post_tpts):
    have = per_sub[subj]
    return all((ap, t) in have for t in base_tpts + post_tpts)

# define a candidate replication window for part 2: Day-1 postdose points
# present in adeg for part 2; choose 2-8.5 hrs? we'll just count completeness
# for base (-1,-0.5,0) + a set of postdose Day1 tpts
p2_window = ['0.5 hrs', '2 hrs', '2.5 hrs', '3.5 hrs', '4.5 hrs', '5 hrs', '6 hrs', '8.5 hrs']
comp_p2 = {}
for s in sorted(set(r['USUBJID'] for r in adsl if r['USUBJID'].startswith('2'))):
    comp_p2[s] = {ap: complete(s, ap, BASE_TPTS, p2_window) for ap in ('1', '2')}
inv['part2_complete_both_periods'] = sum(1 for s, d in comp_p2.items() if all(d.values()))

with open(os.path.join(OUT, 'ecgcipa_inventory.json'), 'w', encoding='utf-8') as f:
    json.dump(inv, f, indent=2, ensure_ascii=False)
print(json.dumps(inv, indent=2, ensure_ascii=False))
