import pandas as pd,glob
def read(x):return pd.read_csv('tables/'+x+'.csv')
l=read('leaf_summary');l['b']=l.leaf_id.str.split('.').str[0]
a=l.groupby('b').sum(numeric_only=True)
r=read('taxonomy_labels').query('depth==1').set_index('node_id')
def period(s):
 x=read('annual_'+s+'_shares');x['b']=x.branch.str.split('.').str[0]
 return pd.concat([x[x.analysis_year.between(i,j)].groupby('b').documents.sum()*100/x[x.analysis_year.between(i,j)].groupby('analysis_year').year_denominator.first().sum() for i,j in [(2016,2020),(2021,2025),(2016,2019),(2022,2025)]],axis=1,ignore_index=True)
u,v=map(period,['leaf','leaf_adjusted'])
import itertools
def loo(s):
 x=read('annual_'+s+'_shares');x=x[x.analysis_year.between(2016,2025)].copy();x['b']=x.branch.str.split('.').str[0];m=x.pivot_table(index='analysis_year',columns='b',values='documents',aggfunc='sum');d=x.groupby('analysis_year').year_denominator.first()
 def part(z):
  return [(m.loc[z].sum()-m.loc[i])*100/(d.loc[z].sum()-d.loc[i]) for i in z]
 return pd.DataFrame([j-i for i,j in itertools.product(part(list(range(2016,2021))),part(list(range(2021,2026))))])
w=pd.concat([loo('leaf'),loo('leaf_adjusted')])
