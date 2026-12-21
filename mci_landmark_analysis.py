# =============================================================================
# Two-year landmark model for progression from MCI to Alzheimer's dementia
# Analysis code for: "Development and External Validation of a Two-Year Landmark
# Model for Predicting Progression from Mild Cognitive Impairment to Alzheimer's
# Dementia Using Harmonized Cognitive Measures" (Diagnostics, manuscript 4750151)
#
# Data (not included; available under the NACC and ADNI data use agreements):
#   NACC: ADSP-PHC cognition and demographics/diagnosis files; UDS investigator file
#   ADNI: ADSP-PHC COGN and DEMODX files; ADNIMERGE; ADVERSE and RECADV logs
# Run: Kaggle notebook (Python 3.12), one cell, or locally: python mci_landmark_analysis.py
#   Set IN_ROOT (input folder) and OUT_ROOT (output folder); see README.md.
#   OUTCOME = 'AD'  -> primary analysis (non-AD dementia and death are competing events)
#   OUTCOME = 'ALL' -> all-cause dementia sensitivity analysis
# Outputs: aggregate tables (CSV/JSON) and figures (PNG) only, zipped in OUT_ROOT.
# All model choices are made on the NACC development centres only.
# =============================================================================
# On Kaggle, run first: !pip install lifelines -q   (elsewhere: pip install -r requirements.txt)
import os, glob, json, shutil, zipfile, warnings, itertools, platform
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import xgboost as xgb, sklearn, lifelines
from lifelines import CoxPHFitter, KaplanMeierFitter, AalenJohansenFitter
from lifelines.statistics import proportional_hazard_test
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, KFold
warnings.filterwarnings('ignore')

SEED, L, HOR, K = 2026, 2.0, [2.0, 4.0], 5
N_BOOT, N_REP = 1000, 10   # bootstrap resamples; repetitions of the matched experiment
print('N_BOOT =', N_BOOT, '| N_REP =', N_REP)
DEATH_GAP = 1.5   # death counts as competing event if within this many years of the last visit
IN = os.environ.get('IN_ROOT', '/kaggle/input/datasets/koko2025')
# PHC_Diagnosis (ADSP-PHC data dictionary): 1 no impairment, 2 MCI, 3 AD dementia, 4 non-AD dementia, 5 other
OUTCOME = 'AD'   # 'AD' = primary (non-AD dementia is a competing event); 'ALL' = all-cause sensitivity
EVENT_CODES = [3] if OUTCOME == 'AD' else [3, 4]
print('OUTCOME =', OUTCOME)
ROOT = os.environ.get('OUT_ROOT', f'/kaggle/working/results_{OUTCOME}')
os.makedirs(ROOT, exist_ok=True)
CODES = [-4,-9,-8,-99,-999,88,99,888,999,8888,9999,88.88,99.99]
num = lambda s: pd.to_numeric(s, errors='coerce')
COG = ['MEM','EXF','LAN']
A = [f'{k}_{s}' for s in ['b','last','slope'] for k in COG] + ['Age','Sex','Education','APOE4']
SETS = {'A': A, 'C_plus_CDRSB': A + ['CDRSB_b'], 'NoAPOE4': [f for f in A if f != 'APOE4'],
        'BaselineOnly': ['MEM_b','EXF_b','LAN_b','Age','Sex','Education','APOE4']}
def save(df, name):
    df.to_csv(f'{ROOT}/{name}.csv', index=False); print(f'\n--- {name} ---\n{df.to_string(index=False)}')
def fig(name):
    plt.tight_layout(); plt.savefig(f'{ROOT}/{name}.png', dpi=300); plt.show(); plt.close()

# ---------------- data ----------------
def adni_deaths():
    """Earliest recorded death date per participant: ADVERSE (ADNI3/4) and RECADV (ADNI1/GO/2) logs."""
    base = os.path.dirname(os.path.dirname(IN))
    for z in glob.glob(base + '/**/*.zip', recursive=True):
        if 'adverse' in z.lower(): zipfile.ZipFile(z).extractall('/tmp/adni_ae')
    out = []
    for stem in ['ADVERSE', 'RECADV']:
        fs = glob.glob(base + f'/**/{stem}_*.csv', recursive=True) or glob.glob(f'/tmp/adni_ae/**/{stem}_*.csv', recursive=True)
        assert fs, f'{stem} file not found: add the ADNI adverse-event dataset to the notebook'
        x = pd.read_csv(sorted(fs)[-1], low_memory=False, usecols=['RID', 'AEHDTHDT'])
        txt = x.AEHDTHDT.astype(str).str.strip()
        x['dd'] = pd.to_datetime(txt.where(txt.str.match(r'(19|20)\d\d-\d\d-\d\d')).str[:10], format='%Y-%m-%d', errors='coerce')
        has = x.AEHDTHDT.notna() & ~txt.isin(['-4', '-4.0', ''])
        print(f'{stem}: {os.path.basename(sorted(fs)[-1])} | death entries {int(has.sum())} | parsed dates {int(x.dd.notna().sum())}')
        assert x.dd.notna().sum() >= 0.9 * has.sum(), 'unexpected death-date format in ' + stem
        out.append(x.dropna(subset=['dd'])[['RID', 'dd']])
    d = pd.concat(out).groupby('RID').dd.min()
    print('ADNI participants with a death date (both logs):', len(d))
    return d

def load():
    phc = f'{IN}/clean-research-data-nacc-phc/Clean_Research_Data/ADSP-PHC-042026-investigator'
    rd = lambda p, **k: pd.read_csv(p, low_memory=False, **k)
    nc = rd(f'{phc}/Cognition/NACC_ADSP_PHC_Cognition_2026.02.18.csv')
    nd = rd(f'{phc}/Demographics_Diagnosis/NACC_ADSP_PHC_Demographics_Diagnosis_2026.02.18.csv')
    raw = rd(glob.glob(os.path.dirname(os.path.dirname(IN)) + '/**/investigator_nacc75.csv', recursive=True)[0],
             usecols=['NACCID','NACCVNUM','NACCADC','NACCNE4S','CDRSUM','NACCDIED','NACCYOD','NACCMOD','VISITDATE'])
    for d in (nc, nd, raw): d['NACCVNUM'] = num(d['NACCVNUM'])
    n = nc.merge(nd.drop(columns=['SUBJID','PHC_Visit'], errors='ignore'), on=['NACCID','NACCVNUM'], validate='one_to_one')
    r = raw.drop_duplicates(['NACCID','NACCVNUM'])
    n = n.merge(r[['NACCID','NACCVNUM','CDRSUM','VISITDATE']], on=['NACCID','NACCVNUM'], how='left', validate='one_to_one')
    p = raw.drop_duplicates('NACCID')[['NACCID','NACCADC','NACCNE4S','NACCDIED','NACCYOD','NACCMOD']]
    n = n.merge(p, on='NACCID', how='left', validate='many_to_one')
    n['CDRSB'] = num(n.CDRSUM).where(num(n.CDRSUM).between(0, 18)); n['APOE'] = n.NACCNE4S
    adir = f'{IN}/adni-adsp-phc-cogn-120ct2026-files'
    ac = rd(f'{adir}/ADSP_PHC_COGN_12Oct2026.csv'); ad = rd(f'{adir}/ADSP_PHC_DEMODX_12Oct2026.csv')
    key = ['RID','PHASE','VISCODE2']
    a = ac.merge(ad[key + ['PHC_Diagnosis','PHC_Age_Diagnosis','PHC_Sex','PHC_Education']], on=key, validate='one_to_one')
    am = rd(f'{IN}/nimerge-06aug2026/ADNIMERGE_06Aug2026.csv')
    ap = am.dropna(subset=['APOE4']).drop_duplicates('RID')[['RID','APOE4']].rename(columns={'APOE4':'APOE'})
    a = a.merge(ap, on='RID', how='left', validate='many_to_one'); a['d'] = pd.to_datetime(a.EXAMDATE, errors='coerce')
    b = am[['RID','EXAMDATE','CDRSB']].dropna(); b['md'] = pd.to_datetime(b.EXAMDATE, errors='coerce'); a['row'] = np.arange(len(a))
    m = a[['row','RID','d']].merge(b[['RID','md','CDRSB']], on='RID'); m['off'] = (m.md - m.d).dt.days
    m = m[m.off.between(-90, 90)]; m = m.assign(ab=m.off.abs()).sort_values(['row','ab']).drop_duplicates('row')
    a['CDRSB'] = a.row.map(m.set_index('row').CDRSB)
    a['DeathDate'] = a.RID.map(adni_deaths())
    return n, a

def landmark(v, idc, cohort):
    v = v.copy()
    x = num(v.PHC_Age_Cognition); v['PHC_Age_Cognition'] = x.mask((x < 18) | (x > 120))
    for k in COG:
        x = num(v[f'PHC_{k}']); v[f'PHC_{k}'] = x.mask(x.isin(CODES) | (x.abs() > 8))
    flow = {'Participants in merged data': v[idc].nunique()}
    v = v.dropna(subset=['PHC_Age_Cognition','PHC_Diagnosis']).sort_values([idc,'PHC_Age_Cognition'])
    flow['With valid age and diagnosis'] = v[idc].nunique()
    c = dict.fromkeys(['mci','nofu','dem','cens','rev','prior','drec','dlate','dbefore'], 0); rows = []
    for pid, g in v.groupby(idc, sort=False):
        mci = g[g.PHC_Diagnosis == 2]
        if mci.empty: continue
        c['mci'] += 1; r0 = mci.iloc[0]; a0 = r0.PHC_Age_Cognition
        if g[g.PHC_Age_Cognition < a0].PHC_Diagnosis.isin([3, 4]).any(): c['prior'] += 1; continue   # not incident MCI
        h = g[g.PHC_Age_Cognition >= a0]; h = h.assign(t=h.PHC_Age_Cognition - a0); post = h[h.t > 0]
        if post.empty: c['nofu'] += 1; continue
        dx = post[post.PHC_Diagnosis.isin([3, 4])]   # follow-up stops at the first dementia diagnosis of any type
        if len(dx): T, e = dx.t.iloc[0], int(dx.PHC_Diagnosis.iloc[0] in EVENT_CODES)
        else: T, e = h.t.max(), 0
        nonad = int(len(dx) > 0 and not e)
        if T <= L: c['dem' if len(dx) else 'cens'] += 1; continue
        w = h[h.t <= L]
        d = dict(pid=pid, time=T - L, event=int(e), reverted=int((w.PHC_Diagnosis == 1).any()),
                 n_visits=len(w), last_visit_t=w.t.max())
        for k in COG:
            ww = w.dropna(subset=[f'PHC_{k}'])
            d[f'{k}_b'] = r0[f'PHC_{k}']
            d[f'{k}_last'] = ww[f'PHC_{k}'].iloc[-1] if len(ww) else np.nan
            ok = len(ww) >= 2 and ww.t.max() - ww.t.min() >= 0.5
            d[f'{k}_slope'] = np.polyfit(ww.t, ww[f'PHC_{k}'], 1)[0] if ok else np.nan
        age = num(pd.Series([r0.get('PHC_Age_Diagnosis')])).iloc[0]
        d['Age'] = age if 18 <= age <= 120 else a0
        d['Sex'] = float(r0.PHC_Sex == 2) if r0.PHC_Sex in (1, 2) else np.nan
        ed = num(pd.Series([r0.PHC_Education])).iloc[0]; d['Education'] = ed if 0 <= ed <= 25 else np.nan
        d['APOE4'] = r0.APOE if r0.APOE in (0, 1, 2) else np.nan
        d['CDRSB_b'] = r0.CDRSB
        d['adc'] = str(r0.NACCADC) if cohort == 'NACC' else 'ADNI'
        d['status_cr'], d['time_cr'] = (2 if nonad else int(e)), T - L
        d['nonAD'], d['death'] = nonad, 0
        if cohort == 'NACC' and not e and not nonad and r0.NACCDIED == 1 and 1 <= r0.NACCMOD <= 12 and 1900 < r0.NACCYOD < 2100:
            dd = pd.Timestamp(int(r0.NACCYOD), int(r0.NACCMOD), 15)
            td = (dd - pd.to_datetime(r0.VISITDATE, errors='coerce')).days / 365.25
            if pd.notna(td) and -0.1 <= td - T <= DEATH_GAP: d['status_cr'], d['time_cr'], d['death'] = 2, max(td, T) - L + 1e-3, 1
        if cohort == 'ADNI' and pd.notna(r0.DeathDate):
            c['drec'] += 1
            td = (r0.DeathDate - pd.to_datetime(r0.EXAMDATE, errors='coerce')).days / 365.25
            if not e and not nonad and pd.notna(td):
                if -0.1 <= td - T <= DEATH_GAP: d['status_cr'], d['time_cr'], d['death'] = 2, max(td, T) - L + 1e-3, 1
                elif td - T > DEATH_GAP: c['dlate'] += 1
                else: c['dbefore'] += 1
        rows.append(d)
    out = pd.DataFrame(rows)
    flow.update({'At least one MCI visit': c['mci'], 'Excluded: no follow-up': c['nofu'],
                 'Excluded: dementia (any type) by 2 y': c['dem'], 'Excluded: follow-up ended by 2 y': c['cens'],
                 'Landmark cohort': len(out), 'Outcome events after landmark': int(out.event.sum()),
                 'Non-AD dementia after landmark (competing)': int(out.nonAD.sum()),
                 'Excluded: dementia recorded before index MCI visit': c['prior'],
                 'ADNI: landmark participants with a death date': c['drec'],
                 'ADNI: dementia-free, died > 1.5 y after last visit (censored)': c['dlate'],
                 'ADNI: dementia-free, death date precedes last visit (not counted)': c['dbefore']})
    keys = list(flow); k = 'Excluded: dementia recorded before index MCI visit'
    keys.remove(k); keys.insert(keys.index('At least one MCI visit') + 1, k)
    return out, {x: flow[x] for x in keys}

# ---------------- statistics ----------------
def cindex(t, e, r):
    c = n = 0.0
    for i in np.where(e == 1)[0]:
        m = t > t[i]; n += m.sum(); c += (r[m] < r[i]).sum() + 0.5 * (r[m] == r[i]).sum()
    return c / n if n else np.nan
def km_S(t, e, h):
    u = np.unique(t[(e == 1) & (t <= h)]); S = 1.0
    for x in u: S *= 1 - ((t == x) & (e == 1)).sum() / (t >= x).sum()
    return S
def cens_G(t, e):
    k = KaplanMeierFitter().fit(t, 1 - e); ti = k.survival_function_.index.values; s = k.survival_function_.iloc[:, 0].values
    def G(x, left=False):
        i = np.searchsorted(ti, x, side='left' if left else 'right') - 1
        return np.maximum(np.where(i >= 0, s[np.maximum(i, 0)], 1.0), 0.01)
    return G
def auc_brier(t, e, lp, p, h, G):
    case = (e == 1) & (t <= h); ctl = t > h
    w = 1 / G(t[case], left=True); sk = np.sort(lp[ctl])
    auc = np.sum(w * (np.searchsorted(sk, lp[case], 'left') + np.searchsorted(sk, lp[case], 'right')) / 2) / (w.sum() * len(sk))
    bs = lambda q: (np.sum(w * (1 - q[case]) ** 2) + np.sum(q[ctl] ** 2) / G(h)) / len(t)
    null = np.full(len(t), 1 - km_S(t, e, h))
    return auc, float(bs(p)), float(bs(null))
class Recal:
    """Cox model on the development out-of-fold score: slope + Breslow baseline hazard -> absolute risk."""
    def __init__(s, lp, t, e):
        s.mu = lp.mean(); s.m = CoxPHFitter().fit(pd.DataFrame({'lp': lp - s.mu, 't': t, 'e': e}), 't', 'e')
        s.beta = float(s.m.params_['lp'])
    def risk(s, lp, h):
        return 1 - s.m.predict_survival_function(pd.DataFrame({'lp': lp - s.mu}), times=[h]).values[0]
def cal_slope(lp_cal, t, e):
    return float(CoxPHFitter().fit(pd.DataFrame({'x': lp_cal, 't': t, 'e': e}), 't', 'e').params_['x'])

# ---------------- model ----------------
def fit_prep(df):
    sc = StandardScaler().fit(df)           # scale first, so KNN distances are comparable (NaN ignored)
    im = IterativeImputer(estimator=KNeighborsRegressor(5, weights='distance'), max_iter=10,
                          initial_strategy='median', random_state=SEED).fit(sc.transform(df))
    return sc, im
def prep(p, df):
    X = pd.DataFrame(p[1].transform(p[0].transform(df)), columns=df.columns)
    if 'APOE4' in X and 'MEM_slope' in X: X['MEM_slope_x_APOE4'] = X.MEM_slope * X.APOE4
    return X
def fit_one(kind, X, t, e, cfg):
    if kind == 'Cox':
        m = CoxPHFitter(penalizer=cfg['pen']).fit(X.assign(t=t, e=e), 't', 'e')
        return lambda Z: m.predict_log_partial_hazard(Z).values.ravel(), m
    par = dict(objective='survival:cox', tree_method='hist', seed=SEED, max_depth=cfg['depth'], eta=cfg['eta'],
               subsample=0.8, colsample_bytree=0.8, min_child_weight=20)
    m = xgb.train(par, xgb.DMatrix(X, label=np.where(e == 1, t, -t)), cfg['rounds'])
    return lambda Z: m.predict(xgb.DMatrix(Z), output_margin=True), m
GRID = {'Cox': [dict(pen=p) for p in [0.001, 0.01, 0.1]],
        'XGB-shallow': [dict(depth=2, eta=0.02, rounds=r) for r in [200, 400, 600]],
        'XGB-deep': [dict(depth=4, eta=0.02, rounds=r) for r in [150, 300, 450]]}
KINDS = list(GRID)

def develop(dev, feats):
    t, e, g = dev.time.values, dev.event.values, dev.adc.values
    folds = list(GroupKFold(K).split(dev, groups=g))
    for tr, va in folds: assert not set(dev.pid.iloc[tr]) & set(dev.pid.iloc[va])
    X = []
    for tr, va in folds:
        p = fit_prep(dev[feats].iloc[tr]); X.append((prep(p, dev[feats].iloc[tr]), prep(p, dev[feats].iloc[va])))
    cfg, oof = {}, {}
    for k in KINDS:
        best = -1
        for c in GRID[k]:
            o = np.zeros(len(dev))
            for (tr, va), (Xtr, Xva) in zip(folds, X): o[va] = fit_one(k, Xtr, t[tr], e[tr], c)[0](Xva)
            s = cindex(t, e, o)
            if s > best: best, cfg[k], oof[k] = s, c, o
    z = {k: (oof[k].mean(), oof[k].std()) for k in KINDS}
    Z = np.column_stack([(oof[k] - z[k][0]) / z[k][1] for k in KINDS])
    simplex = [np.array([i, j, 20 - i - j]) / 20 for i in range(21) for j in range(21 - i)]
    w = max(simplex, key=lambda w: cindex(t, e, Z @ w))          # non-negative, sum 1, maximise OOF C
    oof['Ensemble'] = Z @ w
    rec = {k: Recal(oof[k], t, e) for k in oof}
    p = fit_prep(dev[feats]); Xf = prep(p, dev[feats])
    mods = {k: fit_one(k, Xf, t, e, cfg[k]) for k in KINDS}
    def score(df):
        Zt = prep(p, df[feats]); lp = {k: mods[k][0](Zt) for k in KINDS}
        lp['Ensemble'] = np.column_stack([(lp[k] - z[k][0]) / z[k][1] for k in KINDS]) @ w
        return lp
    info = dict(config=cfg, weights=dict(zip(KINDS, w.tolist())), oof_C={k: cindex(t, e, oof[k]) for k in oof})
    return score, rec, info, mods['Cox'][1], Xf

# ---------------- run ----------------
nacc_v, adni_v = load()
nacc, fn = landmark(nacc_v, 'NACCID', 'NACC'); adni, fa = landmark(adni_v, 'RID', 'ADNI')
fn['Excluded: no centre identifier'] = int((nacc.adc == 'nan').sum()); fa['Excluded: no centre identifier'] = 0
nacc = nacc[nacc.adc != 'nan'].reset_index(drop=True)
fn['Analysed'] = len(nacc); fa['Analysed'] = len(adni)
centres = np.array(sorted(nacc.adc.astype(float).unique()))
held = np.random.default_rng(SEED).choice(centres, size=int(0.2 * len(centres)), replace=False)
is_h = nacc.adc.astype(float).isin(held)
dev, hold = nacc[~is_h].reset_index(drop=True), nacc[is_h].reset_index(drop=True)
assert not set(dev.pid) & set(hold.pid) and not set(dev.adc) & set(hold.adc)
COH = {'Held-out NACC': hold, 'ADNI': adni}; ALL = {'Development': dev, **COH}
save(pd.DataFrame({'Step': list(fn), 'NACC': list(fn.values()), 'ADNI': [fa[k] for k in fn]}), 'T_flow')
rows = []
for nm, d in ALL.items():
    r = dict(Cohort=nm, N=len(d), Events=int(d.event.sum()), Age=f'{d.Age.mean():.1f} ({d.Age.std():.1f})',
             Female_pct=100*d.Sex.mean(), Education=f'{d.Education.mean():.1f} ({d.Education.std():.1f})',
             APOE4_carrier_pct=100*(d.APOE4.dropna() > 0).mean(), CDRSB_mean=d.CDRSB_b.mean(),
             Reverted_by_landmark=int(d.reverted.sum()), Visits_median=d.n_visits.median(),
             Last_visit_before_1_5y_pct=100*(d.last_visit_t < 1.5).mean(),
             Slope_missing_pct=100*d.MEM_slope.isna().mean(), Deaths_competing=int(d.death.sum()), NonAD_dementia_competing=int(d.nonAD.sum()))
    k = KaplanMeierFitter().fit(d.time, 1 - d.event); r['Median_followup_after_landmark'] = k.median_survival_time_
    for h in [0, 2, 4, 6]: r[f'At_risk_{h}y'] = int((d.time > h).sum())
    rows.append(r)
save(pd.DataFrame(rows).round(2).astype(str).set_index('Cohort').T.reset_index(), 'T_characteristics')
save(pd.DataFrame([dict(Predictor=f, **{n: round(100*d[f].isna().mean(), 1) for n, d in ALL.items()}) for f in SETS['C_plus_CDRSB']]), 'T_missing')

RES = {}
for s, feats in SETS.items():
    print('Developing', s); RES[s] = develop(dev, feats)
json.dump({s: RES[s][2] for s in RES}, open(f'{ROOT}/model_settings.json', 'w'), indent=2, default=float)
print(json.dumps({s: RES[s][2] for s in RES}, indent=1, default=float))
cox, Xf = RES['A'][3], RES['A'][4]
s = cox.summary
save(s[['exp(coef)','exp(coef) lower 95%','exp(coef) upper 95%','p']].reset_index().round(4), 'T_cox_all_predictors')
ph = proportional_hazard_test(cox, Xf.assign(t=dev.time.values, e=dev.event.values), time_transform='rank')
save(ph.summary.reset_index().round(4), 'T_proportional_hazards')

SC = {s: {n: RES[s][0](d) for n, d in COH.items()} for s in SETS}
def metrics(d, s, n, m, idx):
    t, e = d.time.values[idx], d.event.values[idx]; lp = SC[s][n][m][idx]; rec = RES[s][1][m]; G = cens_G(t, e)
    out = {'C': cindex(t, e, lp), 'CalSlope': cal_slope(rec.beta * (lp - rec.mu), t, e)}
    for h in HOR:
        p = rec.risk(lp, h); auc, bs, b0 = auc_brier(t, e, lp, p, h, G); obs = 1 - km_S(t, e, h)
        out.update({f'AUC{h:g}': auc, f'Brier{h:g}': bs, f'BrierNull{h:g}': b0, f'IPA{h:g}': 1 - bs / b0,
                    f'Pred{h:g}': p.mean(), f'Obs{h:g}': obs, f'OE{h:g}': obs / p.mean(),
                    f'CITL{h:g}': np.log(obs / (1 - obs)) - np.log(p.mean() / (1 - p.mean()))})
    return out
def draws(d, cluster):
    rng = np.random.default_rng(SEED); ids = [np.where(d.adc.values == c)[0] for c in d.adc.unique()]
    for _ in range(N_BOOT):
        yield np.concatenate([ids[i] for i in rng.integers(0, len(ids), len(ids))]) if cluster else rng.integers(0, len(d), len(d))
perf, diff = [], []
for n, d in COH.items():
    boot_sets = [('participant', False)] + ([('centre-cluster', True)] if n == 'Held-out NACC' else [])
    for bname, cl in boot_sets:
        print('Bootstrap', n, bname)
        D = list(draws(d, cl)); full = np.arange(len(d)); B = {}
        jobs = [(s, 'Ensemble') for s in SETS] + [('A', k) for k in KINDS]
        for s, m in jobs:
            est = metrics(d, s, n, m, full); B[s, m] = (est, pd.DataFrame([metrics(d, s, n, m, i) for i in D]))
            for k, v in est.items():
                lo, hi = B[s, m][1][k].quantile([.025, .975])
                perf.append(dict(Cohort=n, Bootstrap=bname, Set=s, Model=m, Metric=k, Estimate=round(v, 4), Lo=round(lo, 4), Hi=round(hi, 4)))
        for other in ['C_plus_CDRSB', 'NoAPOE4', 'BaselineOnly']:
            for k in ['C','AUC2','AUC4','IPA2','IPA4']:
                x = B[other,'Ensemble'][1][k] - B['A','Ensemble'][1][k]; lo, hi = x.quantile([.025, .975])
                diff.append(dict(Cohort=n, Bootstrap=bname, Comparison=f'{other} minus A', Metric=k,
                                 Diff=round(B[other,'Ensemble'][0][k] - B['A','Ensemble'][0][k], 4), Lo=round(lo, 4), Hi=round(hi, 4)))
save(pd.DataFrame(perf), 'T_performance'); save(pd.DataFrame(diff), 'T_paired_differences')
cc = []
for n, d in COH.items():
    ok = d[A].notna().all(axis=1).values
    cc.append(dict(Cohort=n, N=int(ok.sum()), Events=int(d.event.values[ok].sum()),
                   C=round(cindex(d.time.values[ok], d.event.values[ok], SC['A'][n]['Ensemble'][ok]), 4)))
save(pd.DataFrame(cc), 'T_complete_case')

# Competing events: non-AD dementia (AD outcome) and death (NACC: UDS death fields; ADNI: adverse-event logs)
cr = []
for n, d in ALL.items():
    for h in HOR:
        aj = AalenJohansenFitter(calculate_variance=False).fit(d.time_cr, d.status_cr, event_of_interest=1)
        c = aj.cumulative_density_; cif = float(c[c.index <= h].iloc[-1, 0])
        r = dict(Cohort=n, Horizon=h, Deaths=int(d.death.sum()), NonAD_dementia=int(d.nonAD.sum()), Risk_death_censored=1 - km_S(d.time.values, d.event.values, h), Cumulative_incidence_competing=cif)
        if n in COH: r['Mean_predicted'] = RES['A'][1]['Ensemble'].risk(SC['A'][n]['Ensemble'], h).mean(); r['OE_competing'] = cif / r['Mean_predicted']
        cr.append(r)
save(pd.DataFrame(cr).round(4), 'T_competing_risk')

# Matched protocol experiment: same people, predictors and pipeline; only the partition differs
def run_split(tr, te, feats):
    assert not set(nacc.pid.iloc[tr]) & set(nacc.pid.iloc[te])
    p = fit_prep(nacc[feats].iloc[tr]); Xtr, Xte = prep(p, nacc[feats].iloc[tr]), prep(p, nacc[feats].iloc[te])
    t, e = nacc.time.values, nacc.event.values; zs = []
    for k in KINDS:
        f = fit_one(k, Xtr, t[tr], e[tr], RES['A'][2]['config'][k])[0]; a, b = f(Xtr), f(Xte); zs.append((b - a.mean()) / a.std())
    return cindex(t[te], e[te], np.mean(zs, axis=0))   # equal weights: nothing is tuned on test folds
mp = []
for rep in range(N_REP):
    print('Matched experiment repeat', rep + 1)
    rnd = [run_split(tr, te, A) for tr, te in KFold(K, shuffle=True, random_state=SEED + rep).split(nacc)]
    ids = np.random.default_rng(SEED + rep).permutation(nacc.adc.unique())
    code = nacc.adc.map({c: i % K for i, c in enumerate(ids)}).values
    cen = [run_split(np.where(code != f)[0], np.where(code == f)[0], A) for f in range(K)]
    mp.append(dict(Repeat=rep + 1, Random_participant_C=np.mean(rnd), Centre_grouped_C=np.mean(cen), Difference=np.mean(rnd) - np.mean(cen)))
mp = pd.DataFrame(mp)
mp.loc[len(mp)] = ['Mean', *mp.iloc[:, 1:].mean()]
save(mp.round(4), 'T_matched_protocol')

# ---------------- figures ----------------
col = {'A': '#1f77b4', 'C_plus_CDRSB': '#d62728'}
f1, ax = plt.subplots(2, 2, figsize=(11, 9)); f2, bx = plt.subplots(2, 2, figsize=(11, 9)); dca = []
for i, (n, d) in enumerate(COH.items()):
    t, e = d.time.values, d.event.values
    for j, h in enumerate(HOR):
        a, b = ax[i, j], bx[i, j]; obs = 1 - km_S(t, e, h); th = np.arange(0.05, 0.505, 0.01)
        for s in col:
            p = RES[s][1]['Ensemble'].risk(SC[s][n]['Ensemble'], h)
            q = pd.qcut(pd.Series(p).rank(method='first'), 10, labels=False).values
            a.plot([p[q == k].mean() for k in range(10)], [1 - km_S(t[q == k], e[q == k], h) for k in range(10)], 'o-', color=col[s], label=s)
            nb = []
            for x in th:
                pos = p >= x
                r = 1 - km_S(t[pos], e[pos], h) if pos.any() else 0
                nb.append(pos.mean() * (r - (1 - r) * x / (1 - x)))
            b.plot(th, nb, color=col[s], label=s)
            all_ = obs - (1 - obs) * th / (1 - th)
            dca += [dict(Cohort=n, Horizon=h, Set=s, Threshold=round(x, 2), NB_model=v, NB_treat_all=w, NB_treat_none=0) for x, v, w in zip(th, nb, all_)]
        a.plot([0, 1], [0, 1], 'k--', lw=1); a.set(title=f'{n}, {h:g} y', xlabel='Predicted risk', ylabel='Observed risk (KM)'); a.legend()
        b.plot(th, all_, '--', color='gray', label='Treat all'); b.axhline(0, color='k', ls=':', label='Treat none')
        b.set(title=f'{n}, {h:g} y', xlabel='Threshold probability', ylabel='Net benefit', ylim=(-0.05, obs * 1.1)); b.legend()
for ff, nm in [(f1, 'F_calibration'), (f2, 'F_decision_curves')]:
    ff.tight_layout(); ff.savefig(f'{ROOT}/{nm}.png', dpi=300)
plt.show(); plt.close('all')
save(pd.DataFrame(dca).round(4), 'T_decision_curves')
f, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, (n, d) in zip(ax, COH.items()):
    lp = SC['A'][n]['Ensemble']; cut = np.quantile(RES['A'][0](dev)['Ensemble'], [1/3, 2/3]); g = np.digitize(lp, cut); ks = []
    for k, lab in enumerate(['Low','Intermediate','High']):
        if (g == k).sum() > 4:
            km = KaplanMeierFitter(label=lab).fit(d.time[g == k], d.event[g == k]); km.plot_survival_function(ax=a, color=['#2ca02c','#ff9900','#d62728'][k]); ks.append(km)
            print(n, lab, int((g == k).sum()), '2y risk', round(1 - float(km.predict(2)), 3), '4y risk', round(1 - float(km.predict(4)), 3))
    a.set(title=n, xlabel='Years after landmark', ylabel='Dementia-free probability')
    lifelines.plotting.add_at_risk_counts(*ks, ax=a, rows_to_show=['At risk'])
fig('F_kaplan_meier')
hr = cox.summary.sort_values('exp(coef)'); y = np.arange(len(hr)); plt.figure(figsize=(8, 6))
plt.errorbar(hr['exp(coef)'], y, xerr=[hr['exp(coef)'] - hr['exp(coef) lower 95%'], hr['exp(coef) upper 95%'] - hr['exp(coef)']], fmt='o', capsize=3)
plt.yticks(y, hr.index.astype(str)); plt.axvline(1, ls='--', color='gray'); plt.xscale('log'); plt.xlabel('Hazard ratio per SD (log scale)'); fig('F_hazard_ratios')
json.dump(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
               lifelines=lifelines.__version__, xgboost=xgb.__version__, seed=SEED, outcome=OUTCOME, n_boot=N_BOOT, repeats=N_REP,
               held_out_centres=len(held), total_centres=len(centres)), open(f'{ROOT}/environment.json', 'w'), indent=2)
shutil.make_archive(ROOT, 'zip', ROOT); print('\nDONE ->', ROOT + '.zip')
