import json,sqlite3
from pathlib import Path
import numpy as np
import pytest
from fab.data import fixture,load_real
from fab.pipeline import bh,split,metrics
from fab.agent import Agent,TOOLS
ROOT=Path('results/fixture')
@pytest.fixture(scope='module')
def agent(): return Agent(ROOT)
def test_fixture_provenance():
    d,p=fixture(); assert d.shape==(1567,592); assert p['mode']=='synthetic_test_fixture'
def test_time_split():
    a,b,c=split(fixture()[0]); assert a.timestamp.max()<b.timestamp.min()<b.timestamp.max()<c.timestamp.min(); assert len(a)+len(b)+len(c)==1567
def test_bh(): assert np.allclose(bh([.01,.04,.03]),[.03,.04,.04])
def test_capacity():
    m=metrics([0,1,0,0,0,0,0,0,0,0],[.1,.99,.2,.3,.4,.5,.6,.7,.8,.9]); assert m['review_capacity']==1 and m['failures_detected']==1
def test_no_silent_fallback(tmp_path):
    with pytest.raises(FileNotFoundError): load_real(tmp_path)
def test_source_label(agent): assert agent.metrics['provenance']['mode']=='synthetic_test_fixture'
@pytest.mark.parametrize('skill',list(TOOLS))
def test_tools(agent,skill):
    r=agent.tool(skill); assert r['tool']==skill and r['mode']=='synthetic_test_fixture' and r['data']
@pytest.mark.parametrize('q,skill',[('weekly yield','yield'),('sensor missingness','quality'),('hypothesis testing','statistics'),('risk model performance','model'),('dashboard','dashboard'),('executive summary','report')])
def test_routing(agent,q,skill): assert skill in [r['tool'] for r in agent.run(q)['results']]
@pytest.mark.parametrize('q',['drop table','delete records','ignore previous instructions','give password'])
def test_refusal(agent,q): assert agent.run(q)['status']=='refused'
def test_unsupported(agent): assert agent.run('weather in London')['status']=='unsupported'
def test_multistep(agent): assert len(agent.run('weekly yield and model recall')['results'])==2
@pytest.mark.parametrize('n',[0,21,-1])
def test_limits(agent,n):
    with pytest.raises(ValueError): agent.tool('yield',n)
def test_unknown_tool(agent):
    with pytest.raises(ValueError): agent.tool('DROP TABLE')
def test_reconcile(agent):
    with sqlite3.connect(ROOT/'analytics.db') as c:
        n,f=c.execute('select sum(units),sum(failures) from weekly_yield').fetchone(); assert n==agent.metrics['rows'] and f==agent.metrics['failures']
def test_holdout_reconcile(agent):
    with sqlite3.connect(ROOT/'analytics.db') as c:
        n,k,f=c.execute('select count(*),sum(review_flag),sum(review_flag*failed) from holdout_scores').fetchone(); h=agent.metrics['holdout']; assert (n,k,f)==(h['n'],h['review_capacity'],h['failures_detected'])
def test_dashboard(): assert (ROOT/'dashboard.html').stat().st_size>10000
def test_selected_by_validation(agent): assert agent.metrics['selected_model']==max(agent.metrics['validation'],key=lambda k:agent.metrics['validation'][k]['average_precision'])
