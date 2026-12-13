import sys,json,time,io,traceback
def emit(**data):
    print(json.dumps(data,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)),flush=True)
import numpy as np
import pandas as pd
from sklearn import metrics as mt
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,GradientBoostingClassifier,GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.linear_model import LinearRegression,LogisticRegression,Ridge
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split,cross_val_score,learning_curve,KFold,StratifiedKFold

def check(condition,msg):
    if not condition:raise ValueError(msg)
def step(msg):emit(step=msg)
def evaluate(y,p,prob=None):
    if not classification:
        return dict(MAE=mt.mean_absolute_error(y,p),MSE=mt.mean_squared_error(y,p),RMSE=mt.root_mean_squared_error(y,p),R2=mt.r2_score(y,p))
    out=dict(accuracy=mt.accuracy_score(y,p),precision=mt.precision_score(y,p,average='macro',zero_division=0),recall=mt.recall_score(y,p,average='macro',zero_division=0),F1=mt.f1_score(y,p,average='macro',zero_division=0))
    if prob is not None and len(np.unique(y))==len(labels):
        out['ROC_AUC']=mt.roc_auc_score(y,prob[:,1] if len(labels)==2 else prob,multi_class='ovr')
    return out
def pipeline(X,c,est):
    numeric=list(X.select_dtypes(include='number'))
    cats=[k for k in X if k not in numeric]
    check(sum(X[k].nunique() for k in cats)+len(numeric)<=200,'Reduce categorical cardinality to 200 total levels')
    steps=[SimpleImputer(strategy='median',keep_empty_features=True)]
    if c['scale']:steps.append(StandardScaler())
    trans=ColumnTransformer([('number',make_pipeline(*steps),numeric),('category',make_pipeline(SimpleImputer(strategy='most_frequent',keep_empty_features=True),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cats)])
    return make_pipeline(trans,est)
def train(job):
    global classification,labels,local
    c=job['config']
    df=pd.read_json(io.StringIO(job['data']),orient='split',convert_dates=False,dtype=False)
    cols=c['features']
    X=df[cols]
    y=df[c['target']]
    check(not y.isna().any(),'Remove missing targets')
    classification=c['task']=='classification'
    seed=c['seed']
    if classification:
        y=y.astype(str)
        check(2<=y.nunique()<=20 and y.value_counts().min()>=c['folds']+2,'Use 2–20 classes with enough examples for each fold')
    else:
        y=pd.to_numeric(y)
        check(y.nunique()>1,'Constant target')
    a,b,u,v=train_test_split(X,y,test_size=c['test']/100,random_state=seed,stratify=y if classification else None)
    if classification:check(u.value_counts().min()>=c['folds'],'Too few training samples per class')
    check(all(a[k].notna().any() for k in cols),'Empty training column')
    kwargs=dict(max_depth=c['depth'],random_state=seed)
    ensemble=dict(**kwargs,n_estimators=c['trees'])
    if classification:
        options={'Logistic':LogisticRegression(max_iter=1000),'Tree':DecisionTreeClassifier(**kwargs),'Forest':RandomForestClassifier(**ensemble),'Boost':GradientBoostingClassifier(**ensemble),'SVM':SVC(probability=True,random_state=seed)}
    else:
        options={'Linear':LinearRegression(),'Ridge':Ridge(),'Tree':DecisionTreeRegressor(**kwargs),'Forest':RandomForestRegressor(**ensemble),'Boost':GradientBoostingRegressor(**ensemble)}
    check(c['model']!='SVM' or len(X)<=2500,'SVM limited to 2500 rows')
    est=options[c['model']]
    model=pipeline(a,c,est)
    cv=(StratifiedKFold if classification else KFold)(c['folds'],shuffle=True,random_state=seed)
    step('Cross-validation on training split')
    scores=cross_val_score(model,a,u,cv=cv,error_score='raise')
    step('Fitting final pipeline')
    t=time.perf_counter()
    model.fit(a,u)
    elapsed=time.perf_counter()-t
    labels=est.classes_ if classification else []
    p=model.predict(b)
    prob=model.predict_proba(b) if classification else None
    test=evaluate(v,p,prob)
    train_scores=evaluate(u,model.predict(a),model.predict_proba(a) if classification else None)
    diag=dict(gap=model.score(a,u)-model.score(b,v),rows=b.index.values,actual=v.values,predicted=p)
    if classification:
        diag.update(labels=labels,confidence=prob.max(axis=1),errors=b.index[p!=v].values,confusion=mt.confusion_matrix(v,p,labels=labels),report=mt.classification_report(v,p,output_dict=True,zero_division=0))
    else:diag.update(residuals=v.values-p)
    groups=[]
    if c.get('group') and classification:
        for g,index in df.loc[b.index].fillna({c['group']:'(missing)'}).groupby(c['group']).groups.items():
            mask=b.index.isin(index)
            truth=v[mask].values==labels[-1]
            chosen=p[mask]==labels[-1]
            tn,fp,fn,tp=mt.confusion_matrix(truth,chosen,labels=[False,True]).ravel()
            ratio=lambda x,n:float(x/n) if n else None
            groups.append(dict(group=str(g),n=len(index),accuracy=mt.accuracy_score(v[mask],p[mask]),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),selection=chosen.mean(),FPR=ratio(fp,fp+tn),FNR=ratio(fn,fn+tp)))
    step('Learning curve and permutation importance')
    sizes,tr,va=learning_curve(model,a,u,train_sizes=[.5,.75,1.],cv=cv,shuffle=True,random_state=seed,error_score=np.nan)
    diag['learning']=[[int(n),float(x.mean()),float(z.mean())] for n,x,z in zip(sizes,tr,va) if np.isfinite(x).all() and np.isfinite(z).all()]
    sample=b.iloc[:256]
    importance=permutation_importance(model,sample,v.loc[sample.index],n_repeats=3,random_state=seed)
    native={}
    if hasattr(est,'feature_importances_'):native=dict(zip(model[0].get_feature_names_out(),est.feature_importances_))
    ranges={}
    for k in cols:
        x=X[k].dropna()
        ranges[k]=[float(x.min()),float(x.max())] if pd.api.types.is_numeric_dtype(x) else sorted(x.unique().tolist())
    def output(data):
        return model.predict_proba(data)[:,-1] if classification else model.predict(data)
    pdp={}
    for k in cols:
        x=a[k].dropna()
        values=np.unique(np.quantile(x,np.linspace(0,1,9))) if pd.api.types.is_numeric_dtype(x) else x.unique()[:10]
        pdp[k]=[[value,output(sample.assign(**{k:value})).mean()] for value in values]
    step('Estimating SHAP values')
    import shap
    cats={k:list(a[k].dropna().unique()) for k in cols if not pd.api.types.is_numeric_dtype(a[k])}
    def encode(data):
        copy=data.copy()
        for k,levels in cats.items():
            copy[k]=copy[k].map(lambda v:levels.index(v) if v in levels else -1 if pd.notna(v) else np.nan)
        return copy.to_numpy(dtype=float)
    def predict(arr):
        data=pd.DataFrame(arr,columns=cols)
        for k,levels in cats.items():
            data[k]=data[k].map(lambda v:np.nan if pd.isna(v) else levels[int(v)] if v>=0 else '__unknown__')
        return output(data)
    background=encode(a.sample(min(16,len(a)),random_state=seed))
    def explain(data):
        explainer=shap.PermutationExplainer(predict,background,seed=seed)
        E=explainer(encode(data),max_evals=3*(2*len(cols)+1),silent=True)
        residual=np.abs(E.base_values+E.values.sum(axis=1)-output(data))
        check(residual.max()<1e-5,'SHAP additivity check failed')
        return E,float(residual.max())
    E,err=explain(b.iloc[:12])
    def describe(data):
        values,check_error=explain(data)
        return dict(prediction=model.predict(data)[0],probabilities=dict(zip(labels,model.predict_proba(data)[0])) if classification else None,score=output(data)[0],base=values.base_values[0],contributions=dict(zip(cols,values.values[0])),error=check_error)
    def local(row,changes={}):
        original=X.iloc[[row]]
        modified=original.copy()
        for k,value in changes.items():
            check(k in cols,'Unknown feature')
            if value is None:
                check(pd.isna(original[k].iloc[0]),'Missing edit')
                continue
            if k in cats:check(value in ranges[k],'Choose an observed category')
            else:
                value=float(value)
                check(ranges[k][0]<=value<=ranges[k][1],'Outside observed range')
                modified[k]=modified[k].astype(float)
            modified.loc[row,k]=value
        orig=describe(original)
        mod=describe(modified) if changes else orig
        return dict(row=row,actual=y.iloc[row],inputs=json.loads(original.to_json(orient='records',double_precision=15))[0],changes=changes,original=orig,modified=mod,difference=mod['score']-orig['score'])
    example=local(int(b.index[0]))
    return dict(id=job['id'],hash=job['hash'],config=c,duration=elapsed,train=train_scores,test=test,cv=dict(mean=scores.mean(),std=scores.std(),scores=scores),diagnostics=diag,groups=groups,ranges=ranges,permutation=dict(zip(cols,importance.importances_mean)),native=native,pdp=pdp,shap=dict(method='Permutation SHAP · 3 cycles · up to 16 training background rows',output=str(labels[-1]) if classification else 'Prediction',values=E.values,importance=dict(zip(cols,np.abs(E.values).mean(axis=0))),maxError=err),example=example)
if __name__=='__main__':
    try:
        result=train(json.loads(input()))
        emit(phase='Complete',result=result,local=result['example'],rev=time.time())
        for line in sys.stdin:
            try:emit(phase='Complete',local=local(**json.loads(line)),rev=time.time(),error='')
            except Exception as e:emit(phase='Complete',error=str(e)[:160],rev=time.time())
    except Exception as e:
        traceback.print_exc()
        emit(phase='Error',error=str(e)[:220])


