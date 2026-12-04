"""Resumable exact raw-score audit for the frozen H1/H2/H3 campaigns.
Run with authorized owner API credentials. No training, adaptation or submission.
Example: python verify_raw_scores.py --campaign H1 --limit 24
No limit means all outstanding files. Original verified samples are preserved.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse, hashlib, json, shutil, os
import numpy as np
import requests
from sklearn.metrics import average_precision_score, roc_curve
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.services.kernels_api_service import ApiListKernelSessionOutputRequest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
H1=ROOT/'binary_tta_sensitivity_20261130'
H2=ROOT/'schedule_matched_controls_20261130'
H3=ROOT/'development_validation_20261130/mahim2580_resubmission'

def load(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def jobs(campaign):
    for c in (('development',) if campaign=='H3' else ('impactmesh','geoid')):
        if campaign=='H1':
            base=H1/('results_only_'+c)/'binary_tta_sensitivity'
            spec=load(H1/(c+'.protocol.json'))
            owner,slug='mostofaseum','px1-'+c+'-binary-tta-sensitivity'
            arms=('tent','eata','sar')
        elif campaign=='H2':
            base=H2/('results_only_'+c)/'schedule_matched_controls'
            spec=load(H2/(c+'.protocol.json'))
            owner,slug='mahim2580','px1-'+c+'-schedule-matched-controls'
            arms=spec['controls']
        else:
            base=H3/'download/development_validation'
            spec=load(H3/'protocol.json')
            owner,slug='mahim2580','px1-h3-development-validation'
            arms=('tent','eata','sar')
        for arm in arms:
            for e,row in load(base/arm/'results.json').items():
                truth=base/'truth'/f'{e}_truth.npy'
                assert sha(truth)==row['truth_sha256']
                for key,z in row['methods'].items():
                    rel=f'{base.name}/{arm}/{z["score_file"]}'
                    target=HERE/'raw_scores'/campaign/c/rel
                    paths=[target]
                    if campaign=='H1': paths.append(HERE/'h1_raw_sample'/c/rel)
                    elif campaign=='H2': paths.append(H2/('download_'+c)/rel)
                    yield dict(id=f'{c}/{arm}/{e}/{key}',cohort=c,arm=arm,event=e,seed_variant=key,owner=owner,slug=slug,relative=rel,target=target,candidates=paths,truth=truth,row=z,threshold=spec['calibration']['threshold'],support=sum(row['support']))

def verify(j,path):
    z=j['row']
    assert sha(path)==z['score_sha256'],'raw hash mismatch'
    y=np.load(j['truth'],allow_pickle=False)
    with np.load(path,allow_pickle=False) as f: p=f['scores']
    assert y.dtype==np.bool_ and p.dtype==np.float32 and p.shape==y.shape and np.isfinite(p).all() and 0<=p.min()<=p.max()<=1
    a=p>=j['threshold']
    tp,fp,fn,tn=(int(x.sum()) for x in (a&y,a&~y,~a&y,~a&~y))
    fpr,rec,_=roc_curve(y,p)
    vals=dict(ap=float(average_precision_score(y,p)),iou=tp/(tp+fp+fn),miss=fn/(tp+fn),fpr=fp/(fp+tn),matched_recall=np.interp([.02,.05],fpr,rec).tolist(),tp=tp,fp=fp,fn=fn,tn=tn,fdp=fp/(tp+fp) if tp+fp else None)
    errs=[]
    for k,v in vals.items():
        if v is None: assert z[k] is None
        else:
            err=float(np.max(np.abs(np.asarray(v)-np.asarray(z[k]))))
            assert err<1e-7,(k,err)
            errs.append(err)
    return dict(id=j['id'],cohort=j['cohort'],arm=j['arm'],event=j['event'],seed_variant=j['seed_variant'],pixels=len(y),sha256=z['score_sha256'],max_error=max(errs),file=str(path))

def retrieve(j,url):
    p=j['target'];p.parent.mkdir(parents=True,exist_ok=True)
    assert p.resolve().is_relative_to(HERE.resolve())
    for attempt in range(3):
        try:
            tmp=p.with_suffix('.npz.tmp')
            with requests.get(url,headers={'Accept-Encoding':'identity'},timeout=45,stream=True) as res:
                res.raise_for_status()
                with tmp.open('wb') as f:
                    for block in res.iter_content(1024*1024):f.write(block)
            assert sha(tmp)==j['row']['score_sha256']
            tmp.replace(p)
            return p
        except Exception:
            if attempt==2:raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--campaign',choices=['H1','H2','H3'],required=True)
    p.add_argument('--limit',type=int,default=0,help='maximum outstanding score files to attempt; 0 = all')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    alljobs=list(jobs(args.campaign))
    ledger=HERE/f'{args.campaign}_FULL_RAW_LEDGER.json'
    passed=load(ledger).get('passed',{}) if ledger.exists() else {}
    # Import exact earlier audit records only if the corresponding local file and hash are present.
    initial=HERE/f'{args.campaign}_PIXEL_AUDIT.json'
    if initial.exists():
        for x in load(initial)['passed']:
            arm=x.get('arm',x.get('family'))
            key=f'{x["cohort"]}/{arm}/{x["event"]}/{x["seed_variant"]}'
            passed.setdefault(key,x)
    eligible=[];retained={}
    for j in alljobs:
        existing=next((p for p in j['candidates'] if p.is_file() and not p.with_suffix('.npz.kaggle-partial').exists() and sha(p)==j['row']['score_sha256']),None)
        if j['id'] in passed and existing is not None and passed[j['id']]['sha256']==j['row']['score_sha256']:
            retained[j['id']]=dict(passed[j['id']],file=str(existing));continue
        eligible.append((j,existing))
    passed=retained
    # Outcome-independent prioritization: smaller score support first, then stable identifier.
    eligible.sort(key=lambda pair:(pair[1] is None,pair[0]['support'],pair[0]['id']))
    chosen=eligible[:args.limit] if args.limit else eligible
    print('Already verified',len(passed),'/',len(alljobs),'this batch',len(chosen),flush=True)
    urls={}
    if any(path is None for _,path in chosen):
        api=KaggleApi();api.authenticate()
        wanted={(j['owner'],j['slug'],j['relative']) for j,path in chosen if path is None}
        for owner,slug in sorted({(o,s) for o,s,_ in wanted}):
            status=api.kernels_status(owner+'/'+slug)
            assert 'COMPLETE' in str(status.status),(owner,slug,status.status)
            with api.build_kaggle_client() as client:
                req=ApiListKernelSessionOutputRequest();req.user_name=owner;req.kernel_slug=slug;req.page_size=100
                while True:
                    response=client.kernels.kernels_api_client.list_kernel_session_output(req)
                    for x in response.files:
                        key=(owner,slug,x.file_name)
                        if key in wanted:urls[key]=x.url
                    if not response.next_page_token:break
                    req.page_token=response.next_page_token
        assert wanted==set(urls),f'{len(wanted-set(urls))} listed outputs missing'
    assert shutil.disk_usage(HERE).free>max(1_000_000_000,sum(j['support']*4 for j,path in chosen if path is None))
    failed=[]
    def save():
        tmp=ledger.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(dict(expected=len(alljobs),passed=passed,failed=failed,remaining=len(alljobs)-len(passed),complete=len(passed)==len(alljobs) and not failed),indent=2),encoding='utf8')
        tmp.replace(ledger)
    def work(pair):
        j,path=pair
        if path is None:path=retrieve(j,urls[(j['owner'],j['slug'],j['relative'])])
        return verify(j,path)
    save()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(work,pair):pair[0] for pair in chosen}
        for f in as_completed(futures):
            try:
                v=f.result();passed[v['id']]=v
            except Exception as exc:
                # Never emit signed download URLs or credentials.
                failed.append(dict(id=futures[f]['id'],error=type(exc).__name__))
            save()
            if (len(passed)+len(failed))%6==0:print('Verified',len(passed),'/',len(alljobs),'failed',len(failed),flush=True)
    print('Final',len(passed),'/',len(alljobs),'failed',len(failed),flush=True)
    if failed:raise SystemExit(1)
if __name__=='__main__':main()
