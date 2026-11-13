import pandas as pd, numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataset/src — paths.py
import paths  # thư mục gốc và mọi thư mục: định nghĩa duy nhất trong dataset/src/paths.py
out=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s); out.append(s)
for crop in ['corn','coffee']:
    d=pd.read_csv(paths.INTERIM / 'market' / f'daily_{crop}_clean.csv',parse_dates=['Date']).reset_index(drop=True)
    d['raw_ret']=d.Close/d.Close.shift(1)-1
    d['gap']=d.Open/d.Close.shift(1)-1
    d['adj_ret']=d.Close_rolladj/d.Close_rolladj.shift(1)-1
    rolls=d.index[d.is_roll_day==1]
    # group consecutive roll flags into events
    ev=[]; 
    for i in rolls:
        if ev and i-ev[-1][-1]<=2: ev[-1].append(i)
        else: ev.append([i])
    P(f'\n===== {crop.upper()} daily: {len(d)} phiên, {len(ev)} lần roll được đánh dấu ({len(rolls)} phiên is_roll_day)')
    med=d.raw_ret.abs().median()
    # 1a. around each roll event, is the biggest overnight gap ON the flagged day?
    mis=[]
    for e in ev:
        lo,hi=max(1,e[0]-3),min(len(d)-1,e[-1]+3)
        w=d.loc[lo:hi]
        j=w.gap.abs().idxmax()
        if j not in e and abs(d.gap[j])>0.02 and abs(d.gap[j])>2*max(abs(d.gap[k]) for k in e):
            mis.append((str(d.Date[e[0]].date()),str(d.Date[j].date()),round(d.gap[j]*100,2),round(max(abs(d.gap[k]) for k in e)*100,2)))
    P(f'[1a] Lần roll mà khoảng trống qua đêm lớn nhất (±3 phiên) KHÔNG rơi vào ngày đánh dấu (>2% và gấp đôi): {len(mis)}')
    for m in mis[:20]: P('     roll đánh dấu',m[0],'| gap lớn nhất ở',m[1],f'{m[2]}% (ngày đánh dấu chỉ {m[3]}%)')
    # 1b. remaining big jumps in Close_rolladj
    big=d[d.adj_ret.abs()>0.07]
    P(f'[1b] Phiên Close_rolladj biến động >7%: {len(big)}')
    for _,r in big.iterrows():
        near=any(abs(_-k)<=3 for k in rolls)
        P(f"     {r.Date.date()} adj={r.adj_ret*100:+.2f}% raw={r.raw_ret*100:+.2f}% gần roll={near}")
    # 1c. big raw jumps not near any roll (possible missed roll)
    rawbig=d[(d.gap.abs()>0.05)]
    miss=[ (str(r.Date.date()),round(r.gap*100,2), round(r.adj_ret*100,2)) for i,r in rawbig.iterrows() if not any(abs(i-k)<=3 for k in rolls)]
    P(f'[1c] Khoảng trống qua đêm >5% không gần roll nào (có thể roll bị bỏ sót): {len(miss)}')
    for m in miss[:20]: P('     ',m)
    # 1d. by month: roll should be in contract months only
    mo=d.loc[rolls,'Date'].dt.month.value_counts().sort_index()
    P('[1d] Tháng có roll:', dict(mo))
    # 4. liquidity
    z=(d.Volume<=0).mean(); P(f'[4] Phiên Volume=0: {z*100:.1f}%  | Volume < 10% trung vị 60 phiên: {(d.Volume < 0.1*d.Volume.rolling(60,min_periods=20).median()).mean()*100:.1f}%')
    # 2. internal price sanity
    P(f"[2] High<Low: {(d.High<d.Low).sum()} | Close ngoài [Low,High]: {((d.Close>d.High*1.0001)|(d.Close<d.Low*0.9999)).sum()} | giá<=0: {(d.Close<=0).sum()} | ngày trùng: {d.Date.duplicated().sum()} | phiên đứng giá (O=H=L=C): {((d.Open==d.High)&(d.High==d.Low)&(d.Low==d.Close)).sum()}")
# 3. label alignment
P('\n===== CĂN THỜI GIAN NHÃN')
for tag,h in [('coffee_daily',7),('corn_daily',7),('coffee_weekly',1),('corn_weekly',1)]:
    d=pd.read_csv(paths.PROCESSED / f'integrated_{tag}.csv',parse_dates=['Date'])
    thr=0.015 if tag=='corn_weekly' else 0.025
    rf=d.Close_rolladj.shift(-h)/d.Close_rolladj-1
    m=d.return_future.notna()&rf.notna()
    diff=(rf[m]-d.return_future[m]).abs().max()
    lab=(rf>thr).astype(float)
    mm=d.target_binary.notna()&rf.notna()
    mis=(lab[mm]!=d.target_binary[mm]).sum()
    cal=(d.Date.shift(-h)-d.Date).dt.days.dropna()
    P(f'[3] {tag}: return_future khớp Close_rolladj.shift(-{h}) sai lệch tối đa={diff:.2e}; nhãn lệch {mis}/{mm.sum()}; khoảng lịch t→t+{h}: {int(cal.min())}–{int(cal.max())} ngày (trung vị {int(cal.median())}); thứ trong tuần của Date: {sorted(d.Date.dt.dayofweek.unique().tolist())}')
# 4b. labels touching illiquid sessions (coffee)
for crop in ['coffee','corn']:
    m=pd.read_csv(paths.INTERIM / 'market' / f'daily_{crop}_clean.csv',parse_dates=['Date'])
    m['illiq']=m.Volume<0.1*m.Volume.rolling(60,min_periods=20).median()
    d=pd.read_csv(paths.PROCESSED / f'integrated_{crop}_daily.csv',parse_dates=['Date'])
    d=d.merge(m[['Date','illiq']],on='Date',how='left')
    end=d.illiq.shift(-7).fillna(False).astype(bool)
    P(f'[4] {crop}_daily: nhãn có ngày đầu hoặc ngày cuối là phiên thanh khoản rất thấp: {((d.illiq.fillna(False).astype(bool))|end).mean()*100:.1f}%')
open(paths.DOCS / 'label_check_20261112' / 'label_check_report.txt','w').write('\n'.join(out))
