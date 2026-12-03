import csv,json,numpy as np,collections,os
from scipy.stats import spearmanr,rankdata
def roc_auc_score(b,x):
    b=np.asarray(b,bool);r=rankdata(x);n=b.sum();m=(~b).sum();return float('nan') if n*m==0 else (r[b].sum()-n*(n+1)/2)/(n*m)
def kappa(a,b):
    po=(a==b).mean();pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean());return (po-pe)/(1-pe) if pe<1 else float('nan')
B='workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers';P=f'{B}/_data/physical_aware/bon_cands/vpfirst100_seed0_480x832x97_ncand4_stride1000'
rd=lambda f:list(csv.DictReader(open(f,newline='')))
c=rd(f'{P}/candidates.csv');pids=sorted({r['prompt_id'] for r in c});idx={p:i for i,p in enumerate(pids)}
PC=np.full((100,4),np.nan);SA=PC.copy();V2=PC.copy();S2=PC.copy()
raw={(k,r['video']):r for k in range(4) for r in rd(f'{P}/videophy_cand/c{k}/eval/videophy_per_video.csv')}
for r in c:
    i,k=idx[r['prompt_id']],int(r['cand_k']);x=raw[k,os.path.basename(r['cand_video'])];PC[i,k]=float(x['pc']);SA[i,k]=float(x['sa'])
pick={};conf=0
for a in ['base','wmreward','vjs','voe','pc_oracle','aprx_vjs_top1','aprx_vjs_top2','aprx_vjs_top4']:
    d=f'{B}/bon_{a}/ncand=4';e={r['video']:r for r in rd(f'{d}/eval/physical_aware/videophy2/first100/videophy2_per_video.csv')};pk=np.zeros(100,int)
    for r in rd(f'{d}/record/videophy/first100/selection.csv'):
        i,k=idx[r['prompt_id']],int(r['chosen_k']);pk[i]=k;v=float(e[r['video']]['pc'])
        if np.isfinite(V2[i,k]) and V2[i,k]!=v: conf+=1
        V2[i,k]=v;S2[i,k]=float(e[r['video']]['sa'])
    pick[a]=pk
mk=np.isfinite(V2);print('VP2 known',mk.sum(),'per col',mk.sum(0),'cross-arm conflicts',conf,'missing',int((~mk).sum()))
rng=np.random.default_rng(0);I=np.arange(100)
def ci(x):
    x=np.asarray(x,float);b=x[rng.integers(0,len(x),(10000,len(x)))].mean(1);return '%+.3f [%+.3f,%+.3f]'%(x.mean(),*np.percentile(b,[2.5,97.5]))
print('\n[1]')
for N in (50,100):
    print(N,'per seed PC',(PC[:N]>=.5).mean(0).round(3),'SA',(SA[:N]>=.5).mean(0).round(3),'PCraw',PC[:N].mean(0).round(3),'SAraw',SA[:N].mean(0).round(3),'| random PC %.3f SA %.3f'%((PC[:N]>=.5).mean(),(SA[:N]>=.5).mean()))
    print('   c0 - mean(c1..3)','PC',ci((PC[:N,0]>=.5)-(PC[:N,1:]>=.5).mean(1)),'SA',ci((SA[:N,0]>=.5)-(SA[:N,1:]>=.5).mean(1)),'PCraw',ci(PC[:N,0]-PC[:N,1:].mean(1)),'SAraw',ci(SA[:N,0]-SA[:N,1:].mean(1)))
    for a in pick:
        for nm,M in (('PC',PC),('SA',SA)):
            h=(M>=.5).astype(float);s=h[I,pick[a]][:N]
            print('  ',N,a,nm,'%.2f'%s.mean(),'vs random',ci(s-h.mean(1)[:N]),'vs base',ci(s-h[:N,0]),'raw vs random',ci((M[I,pick[a]]-M.mean(1))[:N]),'raw vs base',ci((M[I,pick[a]]-M[:,0])[:N]))
print('slots any/none/all pass PC',(PC>=.5).any(1).sum(),(PC<.5).all(1).sum(),(PC>=.5).all(1).sum())
print('\n[2]')
def ag(m,t):
    x,y=PC[m],V2[m];a,b=x>=.5,y>=4
    print(t,'n',len(x),'both+ %d VPonly %d VP2only %d both- %d'%((a&b).sum(),(a&~b).sum(),(~a&b).sum(),(~a&~b).sum()),'Jaccard %.2f kappa %.2f rho %.2f p=%.3g'%((a&b).sum()/(a|b).sum(),kappa(a,b),*spearmanr(x,y)),'P(VP2+|VP+) %.2f P(VP2+|VP-) %.2f P(VP+|VP2+) %.2f P(VP+|VP2-) %.2f'%(b[a].mean(),b[~a].mean(),a[b].mean(),a[~b].mean()))
    print('   AUC VP->VP2>=4 %.2f, VP2>=5 %.2f, kappa VP2>=5 %.2f'%(roc_auc_score(b,x),roc_auc_score(y>=5,x),kappa(a,y>=5)),'VP2 hist',dict(sorted(collections.Counter(y.tolist()).items())))
m0=np.zeros((100,4),bool);m0[:,0]=True;ag(m0,'c0 100 unselected');m50=m0.copy();m50[50:]=False;ag(m50,'c0 first50');ag(mk,'all known (arm-selected)')
dx=[];dy=[]
for i in range(100):
    ks=np.where(mk[i])[0]
    for u in range(len(ks)):
        for v in range(u+1,len(ks)): dx.append(PC[i,ks[u]]-PC[i,ks[v]]);dy.append(V2[i,ks[u]]-V2[i,ks[v]])
dx,dy=np.array(dx),np.array(dy);z=(dx!=0)&(dy!=0);print('within pairs',len(dx),'VP2 tied',int((dy==0).sum()),'concordant',int((dx[z]*dy[z]>0).sum()),'/',int(z.sum()))
for N in (50,100):
    k=pick['pc_oracle'];x=PC[I,k][:N]>=.5;y=V2[I,k][:N]>=4;xb=PC[:N,0]>=.5;yb=V2[:N,0]>=4
    print(N,'oracle VP+ %.2f VP2+ %.2f both %.2f | base %.2f %.2f both %.2f'%(x.mean(),y.mean(),(x&y).mean(),xb.mean(),yb.mean(),(xb&yb).mean()),'oracle-base VP',ci(x*1.-xb),'VP2',ci(y*1.-yb))
try:
    import cv2
    pr=collections.Counter()
    for r in c:
        v=cv2.VideoCapture(f"{P}/cand/{r['cand_video']}");pr[tuple(round(v.get(x),2) for x in (3,4,7,5))]+=1
    print('W,H,frames,fps',pr)
except ImportError: print('cv2 missing')
