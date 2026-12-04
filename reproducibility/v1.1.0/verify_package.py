"""Check package checksums and independently recompute latest summary CSVs."""
import hashlib,json,csv,math,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    h,n=line.split('  ',1)
    assert sha(root/n)==h,n
base=root/'event_statistics'
camp=base/'revision/generated/external_baselines_event_20261125'
def csvrows(name):
    with (base/'results'/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
keys=('ap','miss','fpr');cols=('AP','miss_rate','dry_pixel_FPR')
seedrows=csvrows('event_seed_metrics.csv');eventrows=csvrows('event_mean_metrics.csv');cohortrows=csvrows('cohort_metrics.csv')
assert (len(seedrows),len(eventrows),len(cohortrows))==(330,110,10)
def index(rows,fields):
    v={tuple(r[k] for k in fields):r for r in rows};assert len(v)==len(rows);return v
seed=index(seedrows,('cohort','activation','method','checkpoint_seed'))
event=index(eventrows,('cohort','activation','method'))
cohort=index(cohortrows,('cohort','method'))
def check(row,vals):
    for col,val in zip(cols,vals):assert math.isclose(float(row[col]),val,rel_tol=1e-10,abs_tol=1e-12),(col,row[col],val)
for c,n in [('impactmesh',13),('geoid',9)]:
    spec=read(camp/f'{c}.protocol.json');freeze=read(camp/f'{c}.freeze.json')
    report=read(camp/f'{c}.verified.json')
    loc=camp/f'download_{c}/external_event_baselines'
    raw=read(loc/'results.json');run=read(loc/'run.json')
    assert sha(loc/'results.json')==run['results_sha256']
    assert sha(camp/c/'run.py')==freeze['runner_sha256']
    assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==freeze['protocol_sha256']==run['spec_sha256']
    assert set(raw)==set(spec['selected'])==set(report['per_event']) and len(raw)==n
    assert run['seeds']==[0,1,2] and run['status']=='completed' and run['threshold']==.43
    assert report['verified_scores']==n*15
    methods=set(run['methods'])
    for e,row in raw.items():
        assert row['support']==spec['support'][e]
        assert set(row['methods'])=={f'{s}:{m}' for s in range(3) for m in methods}
        for k,x in row['methods'].items():
            s,m=k.split(':')
            assert [x['tp']+x['fn'],x['tn']+x['fp']]==row['support']
            assert math.isclose(x['miss'],x['fn']/row['support'][0],abs_tol=1e-12)
            assert math.isclose(x['fpr'],x['fp']/row['support'][1],abs_tol=1e-12)
            assert all(x[k]==report['per_event'][e][m][s][k] for k in keys)
        for m,ss in report['per_event'][e].items():
            assert set(ss)=={'0','1','2'}
            for s,x in ss.items():check(seed[c,e,m,s],[x[k] for k in keys])
            check(event[c,e,m],[statistics.mean(x[k] for x in ss.values()) for k in keys])
    for m in methods|{'physics'}:
        vals=[statistics.mean(statistics.mean(s[k] for s in e[m].values()) for e in report['per_event'].values()) for k in keys]
        check(cohort[c,m],vals)
        assert all(math.isclose(v,report['means'][m][k],abs_tol=1e-12) for k,v in zip(keys,vals))
    print(c,'PASS:',n*12,'baseline rows; all three seeds; prior pixel verification recorded for',n*15,'rows')
print('All checksums and summary metrics PASS (not a new pixel-level verification).')
