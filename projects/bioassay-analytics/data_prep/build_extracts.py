"""Rebuild Spotfire-ready extracts from the two public screening panels.

Sources (downloaded in raw/):
  Davis kinase selectivity panel, via the DeepDTA repository mirror.
  Tox21 qHTS panel, via the Molecules_Dataset_Collection mirror.

Kd values reported at the top of the tested range are right-censored
(non-binders), not measured potencies, and are flagged throughout.
"""
import pickle, numpy as np, pandas as pd, re
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

CENSOR_KD_NM = 10_000.0   # tested ceiling: values here mean "no binding detected"
HIT_KD_NM = 100.0         # conventional kinase-panel hit threshold; a reporting choice

Y = pickle.load(open('raw/Y','rb'), encoding='latin1')          # 68 x 442 Kd (nM)
ligands = [l.strip() for l in open('raw/ligands_can.txt') if l.strip()]
proteins = [l.strip() for l in open('raw/proteins.txt') if l.strip()]
# the two text files are JSON dicts keyed by id
import json
lig = json.loads(open('raw/ligands_can.txt').read())
prot = json.loads(open('raw/proteins.txt').read())
cids, smiles = list(lig.keys()), list(lig.values())
targets = list(prot.keys())
print("matrix", Y.shape, "compounds", len(cids), "targets", len(targets))

# ---- long-format activity table -------------------------------------------
rows = []
for i, cid in enumerate(cids):
    for j, tgt in enumerate(targets):
        kd = float(Y[i, j])
        if np.isnan(kd):
            continue
        rows.append((cid, tgt, kd, kd >= CENSOR_KD_NM))
act = pd.DataFrame(rows, columns=['compound_id','target_label','kd_nm','is_censored'])
act['pkd'] = -np.log10(act.kd_nm * 1e-9)
act['is_hit'] = (~act.is_censored) & (act.kd_nm <= HIT_KD_NM)

# ---- target parsing: gene, mutation, phospho ------------------------------
MUT = re.compile(r'^[A-Z]\d+[A-Z]$')
def parse(label):
    rest, phos = label, False
    if rest.endswith(')p'):
        rest, phos = rest[:-1], True
    gene, mutation, domain = rest, None, None
    m = re.match(r'^([^(]+)\((.+)\)$', rest)
    if m:
        gene, inner = m.group(1), m.group(2)
        if MUT.match(inner): mutation = inner
        else: domain = inner
    return gene, mutation, domain, phos
tg = pd.DataFrame([parse(t) for t in targets],
                  columns=['gene_symbol','mutation','domain_note','is_phosphorylated'])
tg.insert(0, 'target_label', targets)
act = act.merge(tg, on='target_label', how='left')

# ---- compound-level selectivity -------------------------------------------
g = act.groupby('compound_id')
sel = pd.DataFrame({
    'targets_tested': g.size(),
    'targets_hit': g.is_hit.sum(),
    'targets_with_binding': g.is_censored.apply(lambda s: int((~s).sum())),
    'best_kd_nm': g.kd_nm.min(),
}).reset_index()
sel['s_score'] = sel.targets_hit / sel.targets_tested   # Graczyk S-score at 100 nM
sel['smiles'] = sel.compound_id.map(lig)

def props(s):
    m = Chem.MolFromSmiles(s)
    if m is None: return pd.Series([None]*3)
    return pd.Series([Chem.MolToInchiKey(m), Descriptors.MolWt(m), Descriptors.MolLogP(m)])
sel[['inchikey','mol_weight','clogp']] = sel.smiles.apply(props)

# ---- Tox21 panel ----------------------------------------------------------
tox = pd.read_csv('raw/tox21.csv')
# 'Unnamed: 0' is the mirror's row index, not an assay; including it would
# invent a 13th assay with meaningless hit rates.
NON_ASSAY = {'smiles', 'mol_id', 'Unnamed: 0'}
assay_cols = [c for c in tox.columns if c not in NON_ASSAY]
tl = tox.melt(id_vars=[c for c in ('smiles','mol_id') if c in tox.columns],
              value_vars=assay_cols, var_name='assay_code', value_name='active')
tl = tl.dropna(subset=['active'])
tox_qc = (tl.groupby('assay_code')
            .agg(compounds_tested=('active','size'), actives=('active','sum'))
            .reset_index())
tox_qc['hit_rate_pct'] = 100 * tox_qc.actives / tox_qc.compounds_tested

# ---- cross-panel link via InChIKey ---------------------------------------
def ik(s):
    m = Chem.MolFromSmiles(s) if isinstance(s,str) else None
    return Chem.MolToInchiKey(m) if m else None
tox_ik = tox[['smiles']].drop_duplicates().copy()
tox_ik['inchikey'] = tox_ik.smiles.map(ik)
shared = set(sel.inchikey.dropna()) & set(tox_ik.inchikey.dropna())
promis = tl.groupby('smiles').active.sum().rename('tox21_actives')
tox_ik = tox_ik.merge(promis, on='smiles', how='left')
cross = (sel[sel.inchikey.isin(shared)][['compound_id','inchikey','s_score','targets_hit','best_kd_nm']]
         .merge(tox_ik[['inchikey','tox21_actives']].drop_duplicates('inchikey'), on='inchikey'))

# ---- assay-level QC for the kinase panel ---------------------------------
kin_qc = (act.groupby('target_label')
            .agg(results_measured=('kd_nm','size'), hits=('is_hit','sum'),
                 censored=('is_censored','sum'))
            .reset_index())
kin_qc['hit_rate_pct'] = 100 * kin_qc.hits / kin_qc.results_measured
kin_qc = kin_qc.merge(tg, on='target_label', how='left')

for name, df in [('activity_long', act), ('compound_selectivity', sel),
                 ('kinase_assay_qc', kin_qc), ('tox21_assay_qc', tox_qc),
                 ('cross_panel_compounds', cross)]:
    df.to_csv(f'extracts/{name}.csv', index=False)
    print(f"{name}: {len(df):,} rows")

cens = int(act.is_censored.sum())
print(f"\nkinase results {len(act):,}  censored {cens:,} ({100*cens/len(act):.1f}%)")
print(f"tox21 results {len(tl):,}  assays {len(tox_qc)}  compounds {tox.shape[0]:,}")
print(f"total measured results {len(act)+len(tl):,}")
print(f"mean pKd measured-only {act.loc[~act.is_censored,'pkd'].mean():.4f}  naive {act.pkd.mean():.4f}")
print(f"S-score max {sel.s_score.max():.4f}  max targets hit {int(sel.targets_hit.max())}")
print(f"compounds with a hit at {HIT_KD_NM:.0f} nM: {int((sel.targets_hit>0).sum())} of {len(sel)}")
print(f"tox21 hit rate min {tox_qc.hit_rate_pct.min():.2f}%  max {tox_qc.hit_rate_pct.max():.2f}%")
print(f"shared compounds across panels (full InChIKey): {len(shared)}")
skel_k = {k.split('-')[0] for k in sel.inchikey.dropna()}
skel_t = {k.split('-')[0] for k in tox_ik.inchikey.dropna()}
print(f"shared skeletons (first InChIKey block, ignores salt/stereo form): {len(skel_k & skel_t)}")
