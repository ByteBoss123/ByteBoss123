import argparse,json
from fab.data import download,load_real,fixture
from fab.pipeline import analyze
from fab.agent import Agent,live_agent
p=argparse.ArgumentParser(); p.add_argument('--fixture',action='store_true'); p.add_argument('--download',action='store_true'); p.add_argument('--data',default='data'); p.add_argument('--out',default='results/real'); p.add_argument('--ask'); p.add_argument('--live',action='store_true'); a=p.parse_args()
if a.ask:
    result=live_agent(a.out).invoke({'messages':[('user',a.ask)]},config={'recursion_limit':12})['messages'][-1].content if a.live else Agent(a.out).run(a.ask)
    print(json.dumps(result,indent=2)); raise SystemExit
if a.fixture and a.download: p.error('Choose fixture or download, not both')
if a.fixture and a.out=='results/real': p.error('Use --out results/fixture for fixture')
if a.download: download(a.data)
df,source=fixture() if a.fixture else load_real(a.data)
print(json.dumps(analyze(df,source,a.out),indent=2))
