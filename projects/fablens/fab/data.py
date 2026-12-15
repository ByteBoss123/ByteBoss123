from pathlib import Path
import hashlib, zipfile, urllib.request
import numpy as np
import pandas as pd
URL='https://archive.ics.uci.edu/static/public/179/secom.zip'

def download(root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    z=root/'secom.zip'
    urllib.request.urlretrieve(URL,z)
    with zipfile.ZipFile(z) as f:
        for name in ('secom.data','secom_labels.data'):
            matches=[x for x in f.namelist() if Path(x).name==name]
            if len(matches)!=1: raise ValueError(f'Expected exactly one {name}')
            (root/name).write_bytes(f.read(matches[0]))

def load_real(root):
    root=Path(root); p=root/'secom.data'; q=root/'secom_labels.data'
    x=pd.read_csv(p,sep=r'\s+',header=None)
    import re
    rows=[re.fullmatch(r'\s*(-?1)\s+"?(\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}:\d{2})"?\s*',line) for line in q.read_text().splitlines() if line.strip()]
    if any(m is None for m in rows): raise ValueError('Unexpected SECOM label format')
    y=pd.DataFrame([(int(m[1]),m[2]) for m in rows],columns=['label','timestamp'])
    if x.shape!=(1567,590) or len(y)!=1567 or set(y.label)!= {-1,1} or (y.label==1).sum()!=104: raise ValueError('Unexpected SECOM dimensions or labels')
    x.columns=[f'sensor_{i:03d}' for i in range(x.shape[1])]
    x['timestamp']=pd.to_datetime(y.timestamp,format='%d/%m/%Y %H:%M:%S',errors='raise')
    x['failed']=(y.label==1).astype(int)
    return x.sort_values('timestamp',kind='stable').reset_index(drop=True),{'mode':'real_uci_secom','source':URL,'sha256':{i.name:hashlib.sha256(i.read_bytes()).hexdigest() for i in (p,q)}}

def fixture():
    rng=np.random.default_rng(2026); n=1567; d=590
    x=rng.normal(size=(n,d)); latent=x[:,0]+.65*x[:,1]-.7*x[:,2]+rng.normal(0,1,n)
    y=(latent>np.quantile(latent,.934)).astype(int)
    x[:,10:15]=0; x[rng.random(x.shape)<.05]=np.nan; x[:,20]=np.nan
    df=pd.DataFrame(x,columns=[f'sensor_{i:03d}' for i in range(d)])
    df['timestamp']=pd.date_range('2008-07-19',periods=n,freq='80min'); df['failed']=y
    return df,{'mode':'synthetic_test_fixture','source':'Seeded synthetic fixture; not semiconductor observations','seed':2026}
