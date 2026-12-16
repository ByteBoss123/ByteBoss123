"""Time six matched analytics tasks: a real operator versus the live Azure agent.
Manual answers are typed by the operator and checked, never stored. No simulated
human timing or guessed time savings. Requires current FabLens evaluate_live.py.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

from evaluate_live import Agent, cases, digest, evaluate_case, live_agent

CASE_IDS = ('yield_02', 'quality_02', 'statistics_02', 'model_01', 'multi_01', 'multi_02')


def answer_check(answer, case, mode):
    normalized = answer.lower().replace(',', '')
    return (all(str(x).lower().replace(',', '') in normalized for x in case['fragments'])
            and mode.lower() in normalized
            and any(x in normalized for x in ('analytics.db', 'metrics.json', 'dashboard.html')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='results/real')
    p.add_argument('--report', default='evidence/productivity_benchmark.json')
    p.add_argument('--manual', action='store_true', help='Time actual human SQL/CSV/Power BI work before live agent calls')
    args = p.parse_args()
    if not all(os.environ.get(n) for n in ('AZURE_OPENAI_ENDPOINT', 'AZURE_OPENAI_DEPLOYMENT', 'AZURE_OPENAI_API_KEY')):
        p.error('Set the three Azure environment variables in this terminal. Never paste the key into a benchmark answer.')
    root = Path(args.out)
    agent = Agent(root)
    mode = agent.metrics['provenance']['mode']
    suite = {c['id']: c for c in cases(agent)}
    tasks = [suite[id] for id in CASE_IDS]
    before = digest(root)
    manual = {}
    if args.manual:
        print('MANUAL BASELINE: use the same evidence directory, via SQL, CSV, JSON or Power BI in another window.')
        print('Answer each task on one line, including exact requested values, dataset mode and evidence filename. Do not use an AI assistant or precompute answers. No raw answers are saved. Work continuously after starting each task.')
        for case in tasks:
            input('\nPress Enter when ready to start the next timed task. ')
            start = time.perf_counter()
            answer = input(case['prompt'] + '\nAnswer: ')
            elapsed = time.perf_counter() - start
            ok = answer_check(answer, case, mode)
            manual[case['id']] = {'seconds': elapsed, 'selected_checks_pass': ok}
            print('Manual:', 'PASS' if ok else 'FAIL', f'({elapsed:.2f}s)', flush=True)
    graph = live_agent(root)
    results=[]
    print('\nLIVE AZURE AGENT: same six prompts, fresh conversation for each.', flush=True)
    for case in tasks:
        start=time.perf_counter()
        try:
            check=evaluate_case(agent, graph, case)
            row={'id':case['id'], 'agent_seconds':time.perf_counter()-start, 'agent_pass':check['pass'], 'execution_path':check.get('execution_path','unknown')}
        except Exception as e:
            row={'id':case['id'], 'agent_seconds':time.perf_counter()-start, 'agent_pass':False, 'error_type':type(e).__name__}
        if args.manual:
            row.update(manual_seconds=manual[case['id']]['seconds'], manual_pass=manual[case['id']]['selected_checks_pass'])
        results.append(row)
        print(row['id'], 'PASS' if row['agent_pass'] else 'FAIL', f"{row['agent_seconds']:.2f}s", flush=True)
    passed=[r for r in results if r['agent_pass']]
    matched=[r for r in passed if r.get('manual_pass')]
    unchanged=before==digest(root)
    report={'mode':'live_azure_vs_operator' if args.manual else 'live_azure_latency_only', 'dataset':mode, 'case_count':len(tasks), 'agent_passed':len(passed), 'manual_passed':sum(r.get('manual_pass',False) for r in results) if args.manual else None, 'agent_median_seconds_all':statistics.median(r['agent_seconds'] for r in results), 'matched_correct_cases':len(matched), 'evidence_unchanged':unchanged, 'evidence_sha256':before, 'cases':results, 'limitations':'Single session and operator; fixed manual-first order, learning effects possible. Manual time includes lookup and typing; agent time includes graph, network and automated checks. Correctness checks cover selected fragments, and agent additionally validates tool payloads and limits. Not a full semantic or production productivity study.'}
    if args.manual and len(matched)==len(tasks) and unchanged:
        manual_total=sum(r['manual_seconds'] for r in matched)
        agent_total=sum(r['agent_seconds'] for r in matched)
        report['paired_total_manual_seconds']=manual_total
        report['paired_total_agent_seconds']=agent_total
        report['paired_time_reduction_pct']=100*(1-agent_total/manual_total)
    else:
        report['paired_time_reduction_pct']=None
        report['comparison_status']='No productivity claim: manual timings absent, a correctness check failed, or evidence changed.'
    dest=Path(args.report); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if len(passed)==len(tasks) and unchanged and (not args.manual or len(matched)==len(tasks)) else 1)


if __name__=='__main__':
    main()
