from base import *
import base, subprocess, hashlib, uuid, io, base64, zipfile
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import pandas as pd
import numpy as np
home=folder('LocalExplainableAIStudio')
history=home/'experiments'
history.mkdir(exist_ok=True)
lock=threading.RLock()
worker=frame=None
state={'phase':'Idle','dataset':None,'result':None,'drift':None}
def clean(x):
    return json.loads(json.dumps(x,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v),allow_nan=False))
def parse(d):
    if 'sample' in d:
        require(d['sample'] in ('iris','friedman'))
        df=pd.read_csv('samples/'+d['sample']+'.csv')
    else:
        raw=base64.b64decode(d['data'],validate=True)
        require(len(raw)<=6000000,'6 MB maximum')
        src=io.BytesIO(raw)
        if d['ext']=='csv':df=pd.read_csv(src,nrows=10001)
        elif d['ext']=='json':
            data=json.loads(raw)
            require(isinstance(data,list) and len(data)<=10000 and all(isinstance(x,dict) and all(isinstance(v,(int,float,str,type(None))) for v in x.values()) for x in data),'Use an array of flat records')
            require(len(set().union(*(r.keys() for r in data)))<=50)
            df=pd.DataFrame(data)
        elif d['ext']=='xlsx':
            with zipfile.ZipFile(src) as z:require(sum(x.file_size for x in z.infolist())<20000000,'Workbook too large')
            src.seek(0)
            df=pd.read_excel(src,nrows=10001,engine='openpyxl')
        else:raise ValueError('Use CSV, JSON or XLSX')
    require(1<=len(df)<=10000 and 1<=len(df.columns)<=50,'Limit 10,000 rows and 50 columns')
    df.columns=df.columns.astype(str)
    require(all(0<len(k)<=100 and k not in ('__proto__','constructor','prototype') for k in df))
    for k in df:
        if not pd.api.types.is_numeric_dtype(df[k]) or pd.api.types.is_bool_dtype(df[k]):
            df[k]=df[k].map(lambda v:str(v) if pd.notna(v) else np.nan)
        else:require(np.isfinite(df[k].dropna()).all(),'Infinite value')
    return df
def summary(df):
    cols={}
    for k,x in df.items():
        num=pd.api.types.is_numeric_dtype(x)
        cols[k]=dict(type='numeric' if num else 'category',missing=int(x.isna().sum()),unique=x.nunique(),stats=x.describe().dropna().to_dict(),counts=x.value_counts().head(30).to_dict())
    return clean(dict(rows=len(df),duplicates=int(df.duplicated().sum()),columns=cols,preview=json.loads(df.head(10).to_json(orient='records')),correlation=json.loads(df.corr(numeric_only=True).round(4).to_json()),hash=hashlib.sha256(df.to_json(double_precision=15).encode()).hexdigest()))
def drift(a,b):
    from scipy.stats import ks_2samp
    out={}
    for k,x in a.items():
        if k not in b:continue
        y=b[k]
        row=dict(referenceMissing=x.isna().mean(),newMissing=y.isna().mean())
        if pd.api.types.is_numeric_dtype(x):
            z=pd.to_numeric(y,errors='raise').dropna()
            x=x.dropna()
            if len(z) and len(x):
                cuts=np.unique(np.quantile(x,np.arange(.1,1,.1)))
                bins=np.r_[-np.inf,cuts,np.inf]
                f,g=[np.histogram(v,bins)[0]/len(v) for v in (x,z)]
                row.update(ks=float(ks_2samp(x,z).statistic),psi=float(((g-f)*np.log((g+1e-6)/(f+1e-6))).sum()),cuts=cuts,reference=f,current=g)
        else:
            for label,v in [('reference',x),('current',y)]:row[label]=v.value_counts(normalize=True).head(30).to_dict()
        out[k]=row
    require(out,'No matching columns')
    return clean(out)
def stop():
    global worker
    if worker and worker.poll()==None:
        worker.terminate()
        worker.wait(8)
    worker=None
def listen(p):
    for line in p.stdout:
        msg=json.loads(line)
        with lock:
            if worker!=p:return
            state.update(msg)
            if 'result' in msg:
                r=msg['result']
                save(history/(r['id']+'.json'),r)
    if p==worker and state['phase'] not in ('Error','Complete'):state.update(phase='Error',error='Worker ended. Reduce data or model size.')
def send(d):
    worker.stdin.write(json.dumps(d)+'\n')
    worker.stdin.flush()
def action(path,d):
    global frame,worker
    with lock:
        if path=='/state':return {k:v for k,v in state.items() if k in ['phase','error','step','rev']}
        if path=='/full':
            hist=[]
            for f in sorted(history.glob('*.json'),key=lambda f:f.stat().st_mtime,reverse=True)[:50]:
                r=json.loads(f.read_text())
                hist.append({k:r[k] for k in ('id','hash','config','test','duration')})
            return dict(**state,history=hist)
        if path=='/data':
            df=parse(d)
            info=summary(df)
            stop()
            frame=df
            state.update(dataset=info,phase='Idle',result=None,local=None,drift=None,error='')
        elif path=='/drift':
            require(frame is not None)
            state['drift']=drift(frame,parse(d))
        elif path=='/train':
            require(frame is not None and len(frame)>=30,'Load at least 30 rows')
            require(state['phase']!='Training','Already training')
            number(d,'seed',0,999999)
            number(d,'folds',2,5)
            number(d,'depth',1,15)
            number(d,'trees',5,150)
            number(d,'test',10,40)
            require(d['task'] in ['classification','regression'])
            require(d['target'] in frame and d['features'] and len(set(d['features']))==len(d['features']) and all(k in frame and k!=d['target'] for k in d['features']),'Check features and target')
            if d.get('group'):require(d['group'] in frame and d['group']!=d['target'] and frame[d['group']].nunique()<=30,'Select a group column with at most 30 values')
            stop()
            state.update(phase='Training',step='Initializing',error='',result=None,local=None)
            worker=subprocess.Popen([sys.executable,'train.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',creationflags=subprocess.CREATE_NO_WINDOW)
            send(dict(config=d,id=uuid.uuid4().hex[:12],hash=state['dataset']['hash'],data=frame.to_json(orient='split',double_precision=15)))
            spawn(listen,worker)
            def deadline(p):
                time.sleep(300)
                with lock:
                    if worker==p and state['phase']=='Training':
                        stop()
                        state.update(phase='Error',error='Five minute limit reached')
            spawn(deadline,worker)
        elif path=='/cancel':
            stop()
            state.update(phase='Cancelled',error='')
        elif path=='/local':
            require(worker and worker.poll()==None and state['phase']=='Complete','Train a model first')
            number(d,'row',0,len(frame)-1)
            state.update(phase='Explaining',error='')
            send(d)
        else:raise ValueError('Unknown route')
        return {}
serve(action,stop)


