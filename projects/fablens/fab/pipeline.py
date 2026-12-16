import json, sqlite3, math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def bh(p):
    p=np.asarray(p); order=np.argsort(p); rank=np.arange(1,len(p)+1); q=np.minimum.accumulate((p[order]*len(p)/rank)[::-1])[::-1]; out=np.empty(len(p)); out[order]=np.minimum(q,1); return out

def split(df):
    a=df.timestamp.iloc[int(.6*len(df))]; b=df.timestamp.iloc[int(.8*len(df))]
    return [df[df.timestamp<a],df[(df.timestamp>=a)&(df.timestamp<b)],df[df.timestamp>=b]]

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p); k=max(1,math.ceil(.1*len(y))); idx=np.argsort(-p,kind='stable')[:k]; found=int(y[idx].sum()); pos=int(y.sum())
    return {'n':len(y),'failures':pos,'average_precision':float(average_precision_score(y,p)),'roc_auc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p)),'review_capacity':k,'failures_detected':found,'recall_at_capacity':found/pos,'precision_at_capacity':found/k,'random_expected_failures':pos*k/len(y)}

def model(est):
    return Pipeline([('impute',SimpleImputer(strategy='median')),('variance',VarianceThreshold()),('scale',StandardScaler()),('select',SelectKBest(f_classif,k=20)),('estimator',est)])

def analyze(df, provenance, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); cols=[c for c in df if c.startswith('sensor_')]; tr,va,te=split(df)
    if any(len(s)==0 or s.failed.nunique()!=2 for s in (tr,va,te)): raise ValueError('Every split requires both outcomes')
    usable=[c for c in cols if tr[c].notna().mean()>=.5 and tr[c].nunique()>1]
    if len(usable)<20: raise ValueError('Insufficient usable features')
    stats=[]
    for c in usable:
        a=tr.loc[tr.failed==0,c].dropna(); b=tr.loc[tr.failed==1,c].dropna()
        if min(len(a),len(b))>=5:
            u,p=mannwhitneyu(b,a,alternative='two-sided'); stats.append((c,float(p),float(2*u/(len(a)*len(b))-1)))
    st=pd.DataFrame(stats,columns=['sensor','p_value','rank_biserial']); st['q_value']=bh(st.p_value); st=st.sort_values('q_value'); st.to_csv(out/'sensor_tests.csv',index=False)
    candidates={'logistic':model(LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)),'random_forest':model(RandomForestClassifier(n_estimators=160,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=2))}
    val={}; fit={}
    for name,m in candidates.items():
        m.fit(tr[usable],tr.failed); fit[name]=m; val[name]=metrics(va.failed,m.predict_proba(va[usable])[:,1])
    winner=max(val,key=lambda k:val[k]['average_precision']); p=fit[winner].predict_proba(te[usable])[:,1]
    held=metrics(te.failed,p); base=metrics(te.failed,np.repeat(tr.failed.mean(),len(te))); held['ap_lift_vs_prevalence']=held['average_precision']/te.failed.mean()
    scored=te[['timestamp','failed']].copy(); scored['risk_score']=p; scored['review_flag']=0; scored.iloc[np.argsort(-p,kind='stable')[:held['review_capacity']],scored.columns.get_loc('review_flag')]=1
    scored.to_csv(out/'holdout_scores.csv',index=False)
    rows=df[['timestamp','failed']].copy(); rows['week']=rows.timestamp.dt.to_period('W').astype(str); weekly=rows.groupby('week').failed.agg(units='size',failures='sum').reset_index(); weekly['yield_rate']=1-weekly.failures/weekly.units; weekly.to_csv(out/'weekly_yield.csv',index=False)
    dq=pd.DataFrame({'sensor':cols,'missing_rate':df[cols].isna().mean().values,'train_usable':[c in usable for c in cols]}); dq.to_csv(out/'data_quality.csv',index=False)
    result={'provenance':provenance,'rows':len(df),'sensors':len(cols),'failures':int(df.failed.sum()),'yield_rate':float(1-df.failed.mean()),'missing_cells':int(df[cols].isna().sum().sum()),'train_usable_sensors':len(usable),'significant_train_associations_fdr_05':int((st.q_value<.05).sum()),'splits':{k:{'rows':len(v),'failures':int(v.failed.sum()),'start':str(v.timestamp.min()),'end':str(v.timestamp.max())} for k,v in zip(['train','validation','holdout'],[tr,va,te])},'validation':val,'selected_model':winner,'holdout':held,'constant_baseline':base,'limitations':['Historical labeled process measurements; availability before inspection is unverified.','Association is not causation.','Top 10% is a retrospective batch ranking, not an online policy.','Risk scores are uncalibrated; Brier score is descriptive only.','No production or Intel data.']}
    (out/'metrics.json').write_text(json.dumps(result,indent=2)); (out/'summary.csv').write_text('mode,rows,sensors,failures,yield_rate,holdout_ap,holdout_roc_auc,holdout_review_recall\n'+f"{provenance['mode']},{len(df)},{len(cols)},{df.failed.sum()},{1-df.failed.mean()},{held['average_precision']},{held['roc_auc']},{held['recall_at_capacity']}\n")
    with sqlite3.connect(out/'analytics.db') as con:
        for name,table in [('weekly_yield',weekly),('sensor_tests',st),('data_quality',dq),('holdout_scores',scored.assign(timestamp=scored.timestamp.astype(str)))]: table.to_sql(name,con,if_exists='replace',index=False)
    fig=make_subplots(rows=2,cols=2,subplot_titles=('Weekly observed yield','Weekly units and failures','Train-only sensor associations','Holdout risk by observed outcome'))
    fig.add_trace(go.Scatter(x=weekly.week,y=weekly.yield_rate,mode='lines+markers',name='Yield'),row=1,col=1); fig.add_trace(go.Bar(x=weekly.week,y=weekly.units,name='Units'),row=1,col=2); fig.add_trace(go.Bar(x=weekly.week,y=weekly.failures,name='Failures'),row=1,col=2)
    top=st.head(10); fig.add_trace(go.Bar(x=top.sensor,y=top.rank_biserial,name='Effect size'),row=2,col=1)
    for label in [0,1]: fig.add_trace(go.Histogram(x=scored.loc[scored.failed==label,'risk_score'],name=f'Outcome {label}',opacity=.6),row=2,col=2)
    fig.update_layout(title=f"Fab analytics | {provenance['mode']} | {len(df)} rows",height=760,barmode='overlay',template='plotly_white'); fig.write_html(out/'dashboard.html',include_plotlyjs=True)
    return result
