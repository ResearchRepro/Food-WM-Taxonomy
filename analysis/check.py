from calc import *
import numpy as np
from scipy import sparse
B=sparse.load_npz('B.npz')
m=read('hierarchical_term_membership').query('is_leaf')
ids=np.array(sorted(m.node_id.unique()))
L=sparse.csr_matrix((np.ones(len(m)),(m.term_id,np.searchsorted(ids,m.node_id))),shape=(3500,len(ids)))
H=(B@L).toarray()
W=((B.multiply(1+np.log(19509/(1+B.sum(axis=0).A1)))@L).toarray())/np.sqrt(L.sum(axis=0).A1)
def assign(z):
 return pd.Series(np.where(z.max(axis=1)>0,ids[z.argmax(axis=1)],'UNMAPPED'))
p,q=map(assign,[H,W])
for y,k in [(p,'primary_count'),(q,'adjusted_primary_count')]:
 print((y.value_counts().reindex(l.leaf_id,fill_value=0).values-l[k]).abs().sum())
x=p.str.split('.').str[0];y=q.str.split('.').str[0]
t=(H==H.max(axis=1)[:,None]).sum(axis=1)>1
print((p!=q).sum(),(x!=y).sum(),((x!=y)&t).sum(),((p!=q)&t).sum())
z=pd.crosstab(x,y);print(z.iloc[:5,:6]);z.to_csv('transitions.csv')
df=pd.read_csv(glob.glob('upload/D*zip')[0],low_memory=False)
yr=df['Publication Year']
for rule,ser in [('Raw',x),('Adjusted',y)]:
 for j,mask in [('CN',df.Jurisdiction=='CN'),('KR',df.Jurisdiction=='KR'),('Other',~df.Jurisdiction.isin(['CN','KR'])),('Abstract',df.Abstract.notna()),('All',yr.notna())]:
  masks=[mask&yr.between(i,i+4) for i in (2016,2021)]
  s1,s2=[ser[t].value_counts(normalize=True)*100 for t in masks]
  print(rule,j,*[t.sum() for t in masks],*(s2-s1).reindex(['F01','F02','F03']).round(2))
print('ties', (t&(p!='UNMAPPED')).sum())
assert (p!=q).sum()==6921 and (x!=y).sum()==3828
for y1,k in [(p,'primary_count'),(q,'adjusted_primary_count')]:
 assert np.array_equal(y1.value_counts().reindex(l.leaf_id,fill_value=0).values,l[k])
w.index=pd.MultiIndex.from_product([['Raw','Adjusted'],range(2016,2021),range(2021,2026)],names=['rule','omit_earlier','omit_later'])
w.to_csv('omissions.csv')
