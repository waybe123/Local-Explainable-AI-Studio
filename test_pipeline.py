"""Run with the dependencies in requirements.txt and project root on sys.path."""
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from train import pipeline
a=pd.DataFrame(dict(x=[1.,2.,np.nan,3.],category=['red','blue','red',np.nan]))
b=pd.DataFrame(dict(x=[9999.],category=['unseen']))
model=pipeline(a,dict(scale=True),DecisionTreeRegressor())
model.fit(a,[1,2,3,4])
model.predict(b)
pre=model[0].named_transformers_
assert pre['number'][0].statistics_[0]==2
assert pre['number'][1].mean_[0]==2
assert 'unseen' not in pre['category'][1].categories_[0]
print('PASS training-only median, scaling and one-hot categories')
