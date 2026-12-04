"""Offline v1.1.0 metadata and numerical summary verification.
No access to raw arrays is assumed. The completed ledgers document an earlier raw audit.
"""
from pathlib import Path
import hashlib,json,csv,math,statistics
from collections import defaultdict,Counter
root=Path(__file__).resolve().parent
b=root/'h1_h4/revision/generated'
h=b/'h4_final_verification_20261203'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def readcsv(p):
    with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def mean(v):return statistics.mean(v)
rows=readcsv(h/'evaluation_records_942.csv')
raw=readcsv(h/'raw_score_manifest_942.csv')
def key(x):return (x['campaign'],x['cohort'],x['event'],int(x['checkpoint_seed']),x['variant'])
ri={key(x):x for x in rows};mi={key(x):x for x in raw}
assert len(rows)==len(raw)==len(ri)==len(mi)==942 and set(ri)==set(mi)
closeout=load(h/'H4_CLOSEOUT.json')
export=load(h/'LEDGER_EXPORT_PROVENANCE.json')
assert closeout['rows']==942 and closeout['status']=='passed'
assert closeout['max_metric_error']<1e-7
event_groups=defaultdict(list);counts=Counter();maxerr=0
event_order={}
for campaign,folder in [('H1','binary_tta_sensitivity_20261130'),('H2','schedule_matched_controls_20261130'),('H3','development_validation_20261130/mahim2580_resubmission')]:
    p=b/folder
    ledger=load(h/f'{campaign}_FULL_RAW_LEDGER.json')
    assert ledger['complete'] and not ledger['failed'] and len(ledger['passed'])==ledger['expected']
    assert sha(h/f'{campaign}_FULL_RAW_LEDGER.json')==export['exported_ledger_sha256'][campaign]
    assert closeout['campaigns'][campaign]['ledger_sha256']==export['source_ledger_sha256'][campaign]
    found=set()
    for c in (('development',) if campaign=='H3' else ('impactmesh','geoid')):
        if campaign=='H3':
            d=p/'download/development_validation';spec=load(p/'protocol.json');freeze=load(p/'freeze.json');runner=p/'kernel/run.py'
        else:
            d=p/('results_only_'+c)/('binary_tta_sensitivity' if campaign=='H1' else 'schedule_matched_controls')
            spec=load(p/(c+'.protocol.json'));freeze=load(p/(c+'.freeze.json'));runner=p/c/'run.py'
        event_order[c]=list(spec['selected'])
        assert sha(runner)==freeze['runner_sha256']
        assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()==freeze['protocol_sha256']
        assert load(d/'protocol.json')==spec
        meta=load(d/'run.json');assert meta['status']=='completed' and meta['spec_sha256']==freeze['protocol_sha256']
        for arm,mhash in meta.get('family_manifests',meta.get('arm_manifests',{})).items():
            assert sha(d/arm/'run.json')==mhash
            assert sha(d/arm/'results.json')==load(d/arm/'run.json')['results_sha256']
            data=load(d/arm/'results.json')
            assert set(data)==set(spec['selected'])
            variants=[v['id'] for v in spec.get('sensitivity_variants',[]) if v['family']==arm] if campaign!='H2' else [arm]
            for e,item in data.items():
                pos,neg=item['support'];assert [pos,neg]==spec['support'][e]
                assert set(item['methods'])=={f'{seed}:{v}' for seed in range(3) for v in variants}
                for k,z in item['methods'].items():
                    seed,variant=k.split(':');uid=f'{c}/{arm}/{e}/{k}'
                    entry=ledger['passed'][uid];found.add(uid)
                    row=ri[campaign,c,e,int(seed),variant];m=mi[campaign,c,e,int(seed),variant]
                    assert row['score_sha256']==m['score_sha256']==entry['sha256']==z['score_sha256']
                    assert row['truth_sha256']==m['truth_sha256']==item['truth_sha256']
                    assert m['score_path']==entry['file'] and entry['pixels']==pos+neg
                    maxerr=max(maxerr,entry['max_error']);assert entry['max_error']<1e-7
                    assert z['tp']+z['fn']==pos and z['tn']+z['fp']==neg
                    for name,v in [('iou',z['tp']/(z['tp']+z['fn']+z['fp'])),('miss',z['fn']/pos),('fpr',z['fp']/neg)]:
                        close(z[name],v)
                    for name in ('ap','iou','miss','fpr','tp','fp','fn','tn'):close(row[name],z[name])
                    for j,name in enumerate(('recall_fpr02','recall_fpr05')):close(row[name],z['matched_recall'][j])
                    event_groups[campaign,c,e,variant].append(row)
                    counts[campaign,c]+=1
        assert counts[campaign,c]==freeze['expected_rows']
    assert found==set(ledger['passed'])
assert sum(counts.values())==942
close(maxerr,closeout['max_metric_error'])
metrics=('ap','iou','miss','fpr','recall_fpr02','recall_fpr05')
evrows=readcsv(h/'event_metrics_percent.csv')
ev={(r['cohort'],r['event'],r['method']):r for r in evrows}
assert len(ev)==len(evrows)
for (campaign,c,e,variant),rr in event_groups.items():
    assert len(rr)==3 and {int(x['checkpoint_seed']) for x in rr}=={0,1,2}
    if campaign=='H3':continue
    for m in metrics:close(ev[c,e,campaign+':'+variant][m],100*mean(float(x[m]) for x in rr))
# Original comparator event summaries are retained independently in v1.0.0.
orig=root/'event_statistics/revision/generated/external_baselines_event_20261125'
for c in ('impactmesh','geoid'):
    prev=load(orig/(c+'.verified.json'))['per_event']
    for e,methods in prev.items():
        for m,ss in methods.items():
            for metric in ('ap','miss','fpr'):close(ev[c,e,'H1:'+m][metric],100*mean(x[metric] for x in ss.values()))
cohortrows=readcsv(h/'cohort_metrics_percent.csv')
for r in cohortrows:
    for m in metrics:
        vals=[x[m] for (c,e,method),x in ev.items() if c==r['cohort'] and method==r['method']]
        assert vals
        if r[m]=='':assert all(v=='' for v in vals)
        else:close(r[m],mean(float(v) for v in vals))
h3rows=readcsv(h/'H3_development_metrics.csv')
select=load(b/'development_validation_20261130/mahim2580_resubmission/H3_SELECTION_VERIFIED.json')['selection']
for r in h3rows:
    fam=r['family'];v=r['variant']
    groups=[rr for (camp,c,e,var),rr in event_groups.items() if camp=='H3' and var==v]
    assert len(groups)==8
    close(r['ap'],100*mean(mean(float(x['ap']) for x in rr) for rr in groups))
    close(r['median_updates'],statistics.median(int(x['updates']) for rr in groups for x in rr))
    close(r['median_recoveries'],statistics.median(int(x['recoveries']) for rr in groups for x in rr))
    assert (r['selected']=='True')==(select[fam]['selected']==v)
for fam,d in select.items():
    assert d['selected']==max(d['scores'],key=lambda x:d['scores'][x]['mean_event_ap'])
    for v,z in d['scores'].items():
        for e,ap in z['event_ap'].items():
            close(ap,mean(float(x['ap']) for x in event_groups['H3','development',e,v]))
# Recompute paired effects, exact sign tests, Holm adjustments.
# With NumPy installed, also reproduce the original 20,000-resample percentile intervals.
try:import numpy as np
except ImportError:np=None
contrasts=readcsv(h/'paired_contrasts_pp.csv');groups=defaultdict(list)
for r in contrasts:
    c=r['cohort'];metric=r['metric']
    d=[float(ev[c,e,r['first']][metric])-float(ev[c,e,r['second']][metric]) for e in event_order[c]]
    close(r['mean'],mean(d));close(r['median'],statistics.median(d))
    w=sum(x>1e-12 for x in d);l=sum(x< -1e-12 for x in d);ties=len(d)-w-l
    assert (w,l,ties)==tuple(int(r[k]) for k in ('wins','losses','ties'))
    p=min(1.,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l)) if w+l else 1.
    close(p,r['p']);groups[r['group']].append((p,r))
    if np is not None:
        a=np.array(d);rng=np.random.default_rng(4217)
        lo,hi=np.quantile(a[rng.integers(len(a),size=(20000,len(a)))].mean(1),[.025,.975])
        close(lo,r['lo']);close(hi,r['hi'])
for group,rr in groups.items():
    prev=0.
    for i,(p,r) in enumerate(sorted(rr,key=lambda x:x[0])):
        prev=max(prev,min(1.,(len(rr)-i)*p));close(prev,r['holm_p'])
print('PASS: 942 records, five frozen runners and protocols, full ledger identities, event/cohort aggregation, H3 selection,',len(contrasts),'paired contrasts and Holm correction.')
print('Bootstrap intervals:', 'recomputed' if np is not None else 'not recomputed (install numpy to enable).')
print('This is a metadata/summary check, not a new raw-prediction audit.')
