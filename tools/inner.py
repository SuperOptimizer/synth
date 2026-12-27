"""inner.py BOX..  at 2.4 um: how dark the line is inside a sheet and between two, told apart by the fibres: outwards a sheet has its layer round the scroll first (recto, inside), then the one along it. So round -> along is inside a sheet, along -> round between two
Outwards: from the scan's middle (box.txt `real`, sizes in data/real.tsv), 0,0 for drawn boxes; checked on loose sheets"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import sys,os,json,numpy as np
from multiprocessing import Pool
sys.path.insert(0,"tools"); import measure as M
from scipy import ndimage as nd
SOL=float(os.environ.get('SOL','.75')); SZ={}
for l in open("data/real.tsv",encoding="utf-8"):
    p=l.rstrip("\n").split("\t")
    if len(p)>5 and p[2].isdigit(): SZ[p[0]+"/"+p[1]]=(int(p[3]),int(p[4]))
def one(d):
    U,um=M.boxof(d); v=np.array(U).astype(np.float32); t=boxes.head(d); org=np.array([float(x) for x in t["org"]])*1000/um
    s=nd.gaussian_filter(v,4/um); T=M.otsu(np.bincount(s[v>0].ravel()[::7].astype(np.uint8),minlength=256)); pap=np.median(s[s>=T][::11]); far=nd.minimum_filter((s<T)&(v>0),7); air=np.median(s[far][::7]) if far.sum()>5000 else np.percentile(s[v>0][::7],1); g=(s-air)/(pap-air)
    cen=np.array([0,0]) if "real" not in t else np.array(SZ[t["real"][0]])/2.; F=M.Dirs(v,2.); g2=M.down(v,3); D=M.Dirs(g2,2.); rng=np.random.default_rng(3); lim=int(330/um)+2; Q=np.argwhere((s>=T)[lim:-lim:3,lim:-lim:3,lim:-lim:3])*3+lim
    if len(Q)<3000: return d,None
    Q=Q[rng.integers(0,len(Q),6000)].astype(np.float32); N,coh=D((Q+.5)/3-.5); k=coh>.35; Q,N=Q[k],N[k]; yx=Q[:,1:]+org[1:]-cen; N*=np.sign((N[:,1:]*yx).sum(1)+1e-9)[:,None]; a,c=M.tang(N); st=5/um; tt=np.arange(-60,61)*st; O=0; X=0
    for y in (-25,0,25):
        for x in (-25,0,25):
            p=Q[:,None]+tt[None,:,None]*N[:,None]+((y*a+x*c)/um)[:,None]; _,V=F.at(p.reshape(-1,3)); e=V[:,:,0].reshape(p.shape); O=O+((e*c[:,None]).sum(2)**2-(e*a[:,None]).sum(2)**2)/9; X=X+M.samp(g,p)/9
    O=nd.gaussian_filter1d(O,1.5,axis=1); inn,bet,base,lo=[],[],[],[]; thick=[]
    for o,x in zip(O,X):
        op=x<.3   # air
        j=np.flatnonzero(abs(o)>.12); b=np.sign(o[j]); e=np.flatnonzero(b[1:]!=b[:-1]); z=[(j[i]+j[i+1])//2 for i in e]; z=np.array(z); sg=b[e] if len(e) else []
        ed=np.r_[max(j[0]-3,0) if len(j) else 0,z,min(j[-1]+3,120) if len(j) else 120].astype(int)
        # a loose sheet here: 60 um of air on both sides of the run with the middle
        m=60; l=m
        if x[m]>.5:
            while l>0 and x[l]>.4: l-=1
            r=m
            while r<120 and x[r]>.4: r+=1
            if l>=12 and r<=108 and op[l-10:l-2].all() and op[r+2:r+10].all() and 14<r-l<32:
                q1,q2=o[l+2:l+(r-l)//3+1].mean(),o[r-(r-l)//3:r-1].mean()
                if q1*q2<0 and min(abs(q1),abs(q2))>.08: lo.append(q1>0)
        for i,w in enumerate(z):
            if abs(w-60)>30 or i+2>=len(ed): continue
            A,B=x[ed[i]:w+1],x[w:ed[i+2]+1]
            if len(A)<6 or len(B)<6 or not (30<=5*(w-ed[i])<=130 and 30<=5*(ed[i+2]-w)<=130): continue
            y=x[max(w-5,0):w+6]; dip=1-y.min()/max(min(A.max(),B.max()),.3); (inn if sg[i]>0 else bet).append((dip,min(A.max(),B.max()),(lambda q: q.mean() if max(map(len,''.join('a' if k<.25 else ' ' for k in q).split()),default=0)<6 else 0)(x[max(w-40,0):w+41])))
    return d,dict(inn=inn,bet=bet,loose=(len(lo),float(np.mean(lo)) if lo else None))
if __name__=="__main__":
    with Pool(8) as p: R=p.map(one,sys.argv[1:],1)
    print(f"{'box':38s}  inside a sheet: n, solid places, all | between two: n, solid, all | loose sheets, recto inside"); AA=[]
    for d,r in R:
        if not r: print(os.path.basename(d),"-"); continue
        f=lambda L,sol: float(np.median([q[0] for q in L if not sol or q[2]>SOL])) if len([1 for q in L if not sol or q[2]>SOL])>15 else np.nan
        ns=[sum(q[2]>SOL for q in r[k]) for k in ("inn","bet")]; row=(f(r["inn"],1),f(r["inn"],0),f(r["bet"],1),f(r["bet"],0)); AA.append(row); print(f"{os.path.basename(d):38s} {ns[0]:5d}/{len(r['inn']):5d} {row[0]:.2f} {row[1]:.2f} | {ns[1]:5d}/{len(r['bet']):5d} {row[2]:.2f} {row[3]:.2f} | {r['loose']}")
    print("middle",np.nanmedian(np.array(AA),0).round(2))
