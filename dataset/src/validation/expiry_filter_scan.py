import pandas as pd, numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py
res=[]
for crop in ['coffee','corn']:
    m=pd.read_csv(paths.INTERIM / 'market' / f'daily_{crop}_clean.csv',parse_dates=['Date']).reset_index(drop=True)
    illiq=(m.Volume<0.1*m.Volume.rolling(60,min_periods=20).median()).values
    r=list(m.index[m.is_roll_day==1]); ltd=[]
    for i in r:
        if not ltd or i-ltd[-1]>2: ltd.append(i)
    dates=m.Date.values
    for N in [0,5,10,15,20]:
        near=np.zeros(len(m),bool)
        for L in ltd:
            near[max(0,L-N):min(len(m),L+2)]=True
        cov=(near&illiq).sum()/illiq.sum()
        cs=np.concatenate([[0],np.cumsum(near)])
        for freq,h in [('daily',7),('weekly',1)]:
            d=pd.read_csv(paths.PROCESSED / f'integrated_{crop}_{freq}.csv',parse_dates=['Date'],usecols=['Date','target_binary'])
            n=len(d); s=d.Date.values; e=d.Date.shift(-h).values
            lo=np.searchsorted(dates,s,side='left'); hi=np.searchsorted(dates,e,side='right')
            hi=np.where(pd.isna(e),lo+1,hi)
            bad=(cs[hi]-cs[lo])>0
            sp=np.where(np.arange(n)<int(n*.7),'train',np.where(np.arange(n)<int(n*.8),'val','test'))
            row=dict(dataset=f'{crop}_{freq}',N=N,illiq_covered=round(cov*100,1))
            for part in ['train','val','test']:
                k=sp==part; keep=k&~bad
                row[f'{part}_kept']=int(keep.sum()); row[f'{part}_total']=int(k.sum())
                row[f'{part}_pos']=int(d.target_binary[keep].sum())
            res.append(row)
df=pd.DataFrame(res)
df.to_csv(paths.DOCS / 'label_check_20261112' / 'expiry_filter_scan.csv',index=False)
for ds in df.dataset.unique():
    print('\n'+ds)
    for _,r in df[df.dataset==ds].iterrows():
        print(f"  N={r.N:2d} | phiên thanh khoản thấp bị bắt: {r.illiq_covered:5.1f}% | val {r.val_kept}/{r.val_total} (dương {r.val_pos}) | test {r.test_kept}/{r.test_total} (dương {r.test_pos}, {r.test_pos/max(r.test_kept,1)*100:.0f}%)")
