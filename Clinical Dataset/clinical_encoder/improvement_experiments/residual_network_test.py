"""Residual Cox network vs Cox regression on 5 sets of CV splits. Development patients only; the test set is never scored."""
import os,sys,time,warnings; sys.dont_write_bytecode=True; HERE=os.path.dirname(os.path.abspath(__file__)); CE=os.path.dirname(HERE); RAW=os.path.dirname(CE); sys.path.insert(0,os.path.join(CE,"shared")); warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from clin_common import *
torch.set_num_threads(1)
F5,F10=FEATURE_SETS['mmsurv5'],FEATURE_SETS['extended']
def load():
    df=build_cohort(RAW,False); sp=get_splits(df,os.path.join(CE,"shared","patient_splits.csv"))
    f=read(RAW,'follow_up'); t=pd.to_numeric(f['follow_ups.days_to_progression']).fillna(pd.to_numeric(f['follow_ups.days_to_recurrence'])).groupby(f[PID]).min().reindex(df.index)
    t=t.where(t>0); df['e2']=((df.event==1)|t.notna()).astype(int); df['t2']=np.fmin(t,df.time)
    return df,sp
agef=lambda d:np.stack([np.clip((d.age-50)/40,0,None)**2,np.clip((45-d.age)/20,0,None)],1)
def X(p,d,ab): return np.hstack([p.onehot(d)]+([agef(d)] if ab else [])).astype(np.float32)
class ResCox(nn.Module):
    """linear Cox part + small nonlinear correction; second head = progression"""
    def __init__(s,k,h=16,p=.3):
        super().__init__(); s.lin=nn.Linear(k,1,bias=False); nn.init.zeros_(s.lin.weight); s.f=nn.Sequential(nn.Linear(k,h),nn.GELU(),nn.Dropout(p)); s.o=nn.Linear(h,1,bias=False); nn.init.zeros_(s.o.weight); s.o2=nn.Linear(h,1,bias=False); s.lin2=nn.Linear(k,1,bias=False); nn.init.zeros_(s.lin2.weight); nn.init.zeros_(s.o2.weight)
    def forward(s,x): z=s.f(x); return (s.lin(x)+s.o(z)).squeeze(1),(s.lin(x)+s.lin2(x)+s.o2(z)).squeeze(1)
def train(x,d,seed,aux,lr=1e-2,wd=.1):
    x=torch.tensor(x); g=lambda c:torch.tensor(d[c].to_numpy(np.float32).copy()); t,e,t2,e2=map(g,('time','event','t2','e2'))
    a,b=train_test_split(np.arange(len(t)),test_size=.2,stratify=d.event,random_state=seed)
    def L(net,i):
        r,r2=net(x[i]); l=cox_loss(r,t[i],e[i]); return l+(aux*cox_loss(r2,t2[i],e2[i]) if aux else 0),l
    def mk(): torch.manual_seed(seed); n=ResCox(x.shape[1]); return n,torch.optim.AdamW(n.parameters(),lr=lr,weight_decay=wd)
    n,o=mk(); best,ne,w=1e9,1,0
    for ep in range(500):
        n.train(); l,_=L(n,a); o.zero_grad(); l.backward(); o.step(); n.eval()
        with torch.no_grad(): v=L(n,b)[1].item()
        if v<best-1e-4: best,ne,w=v,ep+1,0
        else:
            w+=1
            if w>=50: break
    n,o=mk(); n.train()
    for _ in range(ne): l,_=L(n,slice(None)); o.zero_grad(); l.backward(); o.step()
    n.eval(); return n
def net(ab,aux):
    def fp(tr,dfs,fs,seed):
        p=Prep(tr,fs); n=train(X(p,tr,ab),tr,seed,aux)
        with torch.no_grad(): return [n(torch.tensor(X(p,d,ab)))[0].numpy() for d in dfs]
    return fp
def cox(ab):
    def fp(tr,dfs,fs,seed):
        p=Prep(tr,fs); m=CoxPHSurvivalAnalysis(alpha=.3).fit(X(p,tr,ab),surv(tr)); return [m.predict(X(p,d,ab)) for d in dfs]
    return fp
M={'Cox5':(cox(0),F5),'Cox5+age':(cox(1),F5),'Cox10+age':(cox(1),F10),'ResCox5':(net(0,0),F5),'ResCox5+age':(net(1,0),F5),'ResCox5+age+prog':(net(1,.5),F5),'ResCox10+age+prog':(net(1,.5),F10)}
def job(a):
    torch.set_num_threads(1); rep,k=a; df,sp=load(); s=sp.copy()
    if rep:
        dev=df[sp!='test']
        for i,(_,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=100+rep).split(dev,dev.event)): s[dev.index[va]]=f'fold{i}'
    fp,fs=M[k]; r=run_cv(df,s,fs,fp,range(3) if "Res" in k else [0])['folds']; return rep,k,r.val.mean(),r.train.mean()
if __name__=='__main__':
    t=time.time(); J=[(r,k) for r in range(5) for k in M]
    with ProcessPoolExecutor(3) as ex: R=pd.DataFrame(list(ex.map(job,J)),columns=['rep','model','val','train'])
    v=R.pivot(index='model',columns='rep',values='val').loc[list(M)]; v['mean']=v.mean(1); v['train']=R.groupby('model').train.mean(); v.to_csv(os.path.join(HERE,'residual_network_results.csv')); print(v.round(3).to_string()); print('wins vs Cox5+age',{k:int((v.loc[k,range(5)]>v.loc['Cox5+age',range(5)]).sum()) for k in M}); print(round(time.time()-t),'s')
