from sklearn.datasets import load_iris,make_friedman1
import pandas as pd
from pathlib import Path
Path('samples').mkdir(exist_ok=True)
load_iris(as_frame=True).frame.to_csv('samples/iris.csv',index=False)
X,y=make_friedman1(n_samples=500,n_features=7,noise=1,random_state=42)
pd.DataFrame(X,columns=list('ABCDEFG')).assign(target=y).to_csv('samples/friedman.csv',index=False)
