"""Development-only expanding-window comparison; never score the historical holdout."""
import json
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from fab.data import load_real
from fab.pipeline import split

def candidates():
    def p(est,k=20,scale=None):
        return Pipeline([('impute',SimpleImputer(strategy='median')),('var',VarianceThreshold()),('scale',scale or StandardScaler()),('select',SelectKBest(f_classif,k=k)),('model',est)])
    def rf(k,leaf):
        return p(RandomForestClassifier(n_estimators=160,min_samples_leaf=leaf,class_weight='balanced',random_state=42,n_jobs=2),k)
    return {'original_rf':rf(20,5),'original_logistic':p(LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)), 'ridge_8':p(LogisticRegression(C=.1,max_iter=1000),8,RobustScaler()), 'ridge_40':p(LogisticRegression(C=.03,max_iter=1000),40,RobustScaler()), 'extra_trees_30':p(ExtraTreesClassifier(n_estimators=160,min_samples_leaf=5,random_state=42,n_jobs=2),30), 'hist_gradient_12':p(HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,l2_regularization=2,random_state=42),12), 'rf_5':rf(5,5), 'rf_10':rf(10,10), 'rf_40':rf(40,10)}

def run(data='data',out='results/research.json'):
    df,provenance=load_real(data); _,_,hold=split(df); dev=df[df.timestamp<hold.timestamp.min()].copy(); n=len(dev)
    bounds=[int(n*x) for x in (.4,.55,.7,.85,1)]; scores={k:[] for k in candidates()}; folds=[]
    for left,right in zip(bounds[:-1],bounds[1:]):
        a=dev.timestamp.iloc[left]; b=dev.timestamp.iloc[right] if right<n else hold.timestamp.min()
        tr=dev[dev.timestamp<a]; va=dev[(dev.timestamp>=a)&(dev.timestamp<b)]
        assert tr.timestamp.max()<va.timestamp.min()<=va.timestamp.max()<hold.timestamp.min()
        usable=[c for c in dev if c.startswith('sensor_') and tr[c].notna().mean()>=.5 and tr[c].nunique()>1]
        folds.append({'train':len(tr),'validation':len(va),'failures':int(va.failed.sum()),'prevalence':float(va.failed.mean()),'start':str(va.timestamp.min()),'end':str(va.timestamp.max())})
        for name,m in candidates().items():
            m.fit(tr[usable],tr.failed); pred=m.predict_proba(va[usable])[:,1]
            scores[name].append({'ap':float(average_precision_score(va.failed,pred)),'auc':float(roc_auc_score(va.failed,pred))})
    summary={k:{'mean_ap':float(np.mean([x['ap'] for x in v])),'mean_auc':float(np.mean([x['auc'] for x in v])),'folds':v} for k,v in scores.items()}
    winner=max(summary,key=lambda k:summary[k]['mean_ap']); base=summary['original_rf']['mean_ap']
    result={'scope':'Exploratory expanding-window development-only comparison; no final holdout scoring. Candidate selection is not an unbiased performance estimate.','provenance':provenance,'development_rows':n,'excluded_holdout_rows':len(hold),'folds':folds,'mean_prevalence':float(np.mean([f['prevalence'] for f in folds])),'models':summary,'selected':winner,'relative_mean_ap_change_vs_original_rf':summary[winner]['mean_ap']/base-1,'limitations':['Original holdout already inspected historically; new independent data needed for prospective confirmation.','Temporal drift, limited failures and unknown pre-inspection sensor availability.']}
    Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); return result
if __name__=='__main__': run()
