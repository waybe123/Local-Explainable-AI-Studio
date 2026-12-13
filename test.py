import urllib.request as u,sys,time,json,base64,pathlib,statistics,math
url,key=sys.argv[1].split('#')
def api(p,d={}):
    with u.urlopen(u.Request(url+p,json.dumps(d).encode(),{'Authorization':'Bearer '+key}),timeout=60) as r:return json.load(r)
def wait():
    while (s:=api('state'))['phase'] in ('Training','Explaining'):time.sleep(.2)
    assert s['phase']=='Complete' and not s.get('error'),s
    return api('full')
def upload(p,rows):api(p,dict(ext='json',data=base64.b64encode(json.dumps(rows).encode()).decode()))
results=[]
for sample,task,models in [('iris','classification',['Logistic','Forest']),('friedman','regression',['Linear','Forest']),('mixed','classification',['Tree'])]:
    if sample=='mixed':
        upload('data',[dict(a=i if i%5 else None,b='red' if i%3 else 'green',target=i%2) for i in range(100)])
    else:api('data',dict(sample=sample))
    info=api('full')['dataset']
    cols=list(info['columns'])[:-1]
    if sample=='mixed':assert info['columns']['a']['missing']==20
    for model in models:
        config=dict(task=task,model=model,target='target',features=cols,depth=6,trees=40,folds=3,seed=42,test=20,scale=True,group='b' if sample=='mixed' else '')
        api('train',config)
        s=wait()
        r=s['result']
        print(sample,model,r['test'],r['shap']['maxError'],flush=True)
        assert len(r['permutation'])==len(cols) and r['shap']['maxError']<1e-5 and len(r['cv']['scores'])==3
        d=r['diagnostics']
        errors=[a!=b if task=='classification' else (a-b)**2 for a,b in zip(d['actual'],d['predicted'])]
        if task=='classification':assert abs(1-statistics.mean(errors)-r['test']['accuracy'])<1e-8
        else:assert abs(math.sqrt(statistics.mean(errors))-r['test']['RMSE'])<1e-8
        assert any(x['id']==r['id'] for x in s['history'])
        api('local',dict(row=0,changes={cols[0]:r['ranges'][cols[0]][1]}))
        assert wait()['local']['modified']['error']<1e-5
        results.append(dict(dataset=sample,**{k:r[k] for k in ['config','train','test','duration','cv','permutation','shap','example']}))
        pathlib.Path('results.json').write_text(json.dumps(results,indent=2))
upload('drift',[dict(a=i+500,b='blue') for i in range(50)])
assert api('full')['drift']['a']['ks']==1
api('train',config)
api('cancel')
assert api('state')['phase']=='Cancelled'
print('PASS drift, cancellation, persistence, what-if')
if 'quit' in sys.argv:api('quit')
