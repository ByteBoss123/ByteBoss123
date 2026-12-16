"""Compare indexed and original read-only analytics on identical SECOM evidence."""
import argparse, hashlib, json, platform, random, shutil, sqlite3, statistics, tempfile, time
from pathlib import Path
from contextlib import closing

QUERIES = {
    'yield': 'SELECT * FROM weekly_yield ORDER BY week DESC LIMIT ?',
    'quality': 'SELECT * FROM data_quality ORDER BY missing_rate DESC, sensor LIMIT ?',
    'statistics': 'SELECT * FROM sensor_tests ORDER BY q_value, sensor LIMIT ?',
}
INDEXES = (
    'CREATE INDEX IF NOT EXISTS idx_weekly_yield_week ON weekly_yield(week DESC)',
    'CREATE INDEX IF NOT EXISTS idx_quality_missing_sensor ON data_quality(missing_rate DESC, sensor)',
    'CREATE INDEX IF NOT EXISTS idx_statistics_q_sensor ON sensor_tests(q_value, sensor)',
)
LIMITS = (1, 3, 5, 10, 20)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)

def p95(values):
    return sorted(values)[min(len(values)-1, int(0.95*len(values)))]

def cpu_model():
    try:
        return next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/real')
    p.add_argument('--report', default='evidence/platform_benchmark.json')
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--optimized-out', help='Optional new directory for optimized evidence copy')
    args = p.parse_args()
    if args.repeats < 10: p.error('Use at least 10 repetitions.')
    root = Path(args.out).resolve()
    original = root/'analytics.db'
    before = {f:sha(root/f) for f in ('analytics.db','metrics.json')}
    metrics=json.loads((root/'metrics.json').read_text())
    tasks=[(name,limit,sql) for name,sql in QUERIES.items() for limit in LIMITS]
    rng=random.Random(42)
    with tempfile.TemporaryDirectory() as tmp:
        optimized=Path(tmp)/'analytics.db'
        shutil.copy2(original, optimized)
        with closing(sqlite3.connect(optimized)) as c:
            with c:
                for sql in INDEXES: c.execute(sql)
        with closing(connect(original)) as base, closing(connect(optimized)) as fast:
            expected={ (n,l):base.execute(sql,(l,)).fetchall() for n,l,sql in tasks}
            assert all(fast.execute(sql,(l,)).fetchall()==expected[n,l] for n,l,sql in tasks)
            plans={n:{'baseline':[r[-1] for r in base.execute('EXPLAIN QUERY PLAN '+sql,(5,))], 'indexed':[r[-1] for r in fast.execute('EXPLAIN QUERY PLAN '+sql,(5,))]} for n,sql in QUERIES.items()}
            for _ in range(5):
                for n,l,sql in tasks:
                    base.execute(sql,(l,)).fetchall(); fast.execute(sql,(l,)).fetchall()
            times={'baseline':[],'indexed':[]}; by={n:{'baseline':[],'indexed':[]} for n in QUERIES}
            for _ in range(args.repeats):
                rng.shuffle(tasks)
                for n,l,sql in tasks:
                    order=[('baseline',base),('indexed',fast)]; rng.shuffle(order)
                    for label,c in order:
                        start=time.perf_counter_ns(); rows=c.execute(sql,(l,)).fetchall(); elapsed=(time.perf_counter_ns()-start)/1000
                        assert rows==expected[n,l]
                        times[label].append(elapsed); by[n][label].append(elapsed)
        def summarize(t):
            b=statistics.median(t['baseline']); a=statistics.median(t['indexed'])
            return {'paired_tasks':len(t['baseline']), 'baseline_median_us':b,'indexed_median_us':a,'median_reduction_pct':100*(1-a/b),'baseline_p95_us':p95(t['baseline']),'indexed_p95_us':p95(t['indexed']),'baseline_total_ms':sum(t['baseline'])/1000,'indexed_total_ms':sum(t['indexed'])/1000}
        report={'mode':'local_sqlite_optimization','dataset':metrics['provenance']['mode'],'dataset_rows':metrics['rows'],'sensors':metrics['sensors'],'cpu':cpu_model(),'os':platform.platform(),'python':platform.python_version(),'sqlite':sqlite3.sqlite_version,'repetitions':args.repeats,'distinct_tasks':len(tasks),'limits':LIMITS,'exact_result_parity':True,'source_hashes':before,'original_db_bytes':original.stat().st_size,'indexed_db_bytes':optimized.stat().st_size,'overall':summarize(times),'by_query':{n:summarize(t) for n,t in by.items()},'query_plans':plans,'limitations':'Warm-cache SQL execution and row materialization only; excludes Azure, human work, Power BI and network time. Single host; timing varies. No Intel production system or semiconductor yield improvement is claimed.'}
        if args.optimized_out:
            dest=Path(args.optimized_out).resolve()
            if dest.exists(): p.error('Optimized output must be a new directory.')
            shutil.copytree(root,dest)
            shutil.copy2(optimized,dest/'analytics.db')
        report['source_evidence_unchanged']=before=={f:sha(root/f) for f in before}
        assert report['source_evidence_unchanged']
    dest=Path(args.report); dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
