"""solid.py flip|on NAME=BOX,BOX,.. [NAME=..]     solid papyrus at 2.4 um, real and drawn beside each other, by the picture alone, no label. BOX: a folder with ct.u8 (z y x) and box.txt (n); its middle 512^3 or 384^3 is read.
flip: how strongly do the fibres' directions change from layer to layer? Across the sheets, 384 um to either side, the grey's slopes squared along the scroll's axis and along the sheet's length, each averaged over a patch in the
    sheet (150 x 77 um, two side by side); q = log2 of the one over the other. amp: the size (rms) of q's change across the pile, by what the two patches share, after a running mean over 290 um is taken off (+-a, a step function,
    has amp a); raw: with the noise. again: the way at which q repeats best. grey: the same of the grey, in greys. turned: the direction in the sheet with most amp, degrees off the axis. flat: 0 .. 1, how much the slopes agree on one normal
on: how far does a pattern of lines across the sheets go on along them? The grey across the sheets, 160 um to either side, against the same 120, 240, 360 um further along (the normal taken anew there), the best correlation over
    shifts of up to a third of the way; in brackets chance, another place of the box. The last lines: over chance, 0 .. 1
docs/bignet.md has what was found. NP: processes; PLACES (150): lines a box, for flip"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import boxes
import os, sys, numpy as np
from scipy import ndimage as nd
from multiprocessing import Pool
UM, HALF, DT, Q = 2.4, 160, 2, 32
def box(d, m):
    t = boxes.head(d); n = [int(x) for x in t["n"]]; v = np.memmap(d + "/ct.u8", "u1", "r", shape=tuple(n)); return np.asarray(v[tuple(slice((x - min(x, m)) // 2, (x - min(x, m)) // 2 + min(x, m)) for x in n)]).astype("f4")
def flip(a):
    nm,d=a; v=box(d, 512); v=nd.gaussian_filter(v,1.); g=np.gradient(v)
    def small(x): return x[1::4,1::4,1::4]   # at every fourth voxel after a mean of the squares over 4
    J={(i,j):small(nd.uniform_filter(g[i]*g[j],4)).copy() for i in range(3) for j in range(i,3)}; G=small(v).copy(); del g
    L={k:nd.gaussian_filter(x,5.) for k,x in J.items()}   # 20 voxels = 48 um
    S=G.shape; rng=np.random.default_rng(1)
    pts=np.stack(np.meshgrid(*[np.arange(18,s-18,7) for s in S],indexing='ij'),-1).reshape(-1,3)
    A=np.zeros((len(pts),3,3))
    for (i,j),x in L.items(): A[:,i,j]=A[:,j,i]=x[tuple(pts.T)]
    w,E=np.linalg.eigh(A); N=E[:,:,2]; pl=(w[:,2]-w[:,1])/(w.sum(1)+1e-9)
    z=np.zeros_like(N); z[:,0]=1; z-=(z*N).sum(1,keepdims=True)*N; ln=np.linalg.norm(z,axis=1); ok=(ln>.5)&(pl>float(os.environ.get('PLANE','.15'))); pts,N,z,pl=pts[ok].astype('f8'),N[ok],z[ok]/ln[ok][:,None],pl[ok]; u=np.cross(N,z)
    t=np.arange(-HALF,HALF+1,DT)/4.; r=np.arange(-Q,Q,4)/4+.5; TH=np.deg2rad(np.arange(0,90,10))
    def samp(x,p): return nd.map_coordinates(x,p.reshape(-1,3).T,order=1,mode='constant',cval=np.nan).reshape(p.shape[:-1])
    keep=[]; H=[]; GH=[]
    for i in rng.permutation(len(pts)):
        if len(H)>=int(os.environ.get('PLACES','150')): break
        P=pts[i]+t[:,None]*N[i]
        if ((P<Q/4*1.5)|(P>np.array(S)-1-Q/4*1.5)).any(1).mean()>.35: continue
        h=[]; gh=[]
        for s in (-1,1):   # the two halves lie side by side along the sheet's length
            p=P[:,None,None]+(r[:,None]*1.)[None,:,None]*z[i]+((r/2+s*Q/8.))[None,None,:,None]*u[i]   # each Q*2 along the axis, Q along the length
            q=p.reshape(len(t),-1,3); M={k:np.nanmean(samp(x,q),1) for k,x in J.items()}
            def quad(a,b): return sum(M[min(x,y),max(x,y)]*a[x]*b[y] for x in range(3) for y in range(3))
            h.append((quad(z[i],z[i]),quad(u[i],u[i]),quad(z[i],u[i]))); gh.append(np.nanmean(samp(G,q),1))
        H.append(h); GH.append(gh)
    if len(H)<20: return nm,d,None
    H=np.array(H); GH=np.array(GH)   # place, half, (zz uu zu), t ; place, half, t
    def flat(x,w=int(120/DT)):   # a running mean off, along the line
        k=np.isfinite(x); y=np.where(k,x,0); s=nd.uniform_filter1d(y,w,axis=-1,mode='constant'); c=nd.uniform_filter1d(k.astype('f8'),w,axis=-1,mode='constant'); return np.where(k,x-s/np.maximum(c,1e-9),np.nan)
    best=None
    for th in TH:
        c,s=np.cos(th),np.sin(th); a=H[:,:,0]*c*c+H[:,:,1]*s*s+2*H[:,:,2]*c*s; b=H[:,:,0]*s*s+H[:,:,1]*c*c-2*H[:,:,2]*c*s; q=np.log2(np.maximum(a,1e-3)/np.maximum(b,1e-3)); f=flat(q); cv=np.nanmean(f[:,0]*f[:,1])
        if best is None or cv>best[0]: best=(cv,np.rad2deg(th),f,q)
    cv,th,f,q=best; per=np.sqrt(np.maximum(np.nanmean(f[:,0]*f[:,1],axis=1),0)); m_=np.nanmean(f,1)
    T=m_.shape[1]; ac=np.array([np.nanmean(m_[:,:T-k]*m_[:,k:]) for k in range(0,T*3//4)]); ac/=ac[0]; k0=next((k for k in range(1,len(ac)-1) if ac[k]<ac[k-1] and ac[k]<=ac[k+1]),1); hi=k0+int(np.argmax(ac[k0:min(len(ac),k0+90)]))
    gf=flat(GH); sd=np.nanstd(GH.mean(1)); ga=np.sqrt(max(np.nanmean(gf[:,0]*gf[:,1]),0))
    return nm,d,(np.sqrt(max(cv,0)),np.sqrt(np.nanmean(f**2)),th,hi*DT*UM,ac[hi],ac[k0],ga,np.percentile(per,[10,50,90]),len(H),np.median(pl),np.nanmean(q))
def on(a):
    nm,d=a; v=nd.gaussian_filter(box(d, 384),1.5); g=np.gradient(v); S=np.array(v.shape); L={(i,j):nd.gaussian_filter(nd.uniform_filter(g[i]*g[j],4)[1::4,1::4,1::4],5.) for i in range(3) for j in range(i,3)}; del g; rng=np.random.default_rng(1)
    def nrm(p):
        q=np.clip(((p-1)/4).round().astype(int),0,S//4-1); A=np.zeros((len(p),3,3))
        for (i,j),x in L.items(): A[:,i,j]=A[:,j,i]=x[tuple(q.T)]
        w,E=np.linalg.eigh(A); return E[:,:,2],(w[:,2]-w[:,1])/(w.sum(1)+1e-9)
    p=rng.uniform(80,S-80,(6000,3)); N,pl=nrm(p); z=np.zeros_like(N); z[:,0]=1; z-=(z*N).sum(1)[:,None]*N; lz=np.linalg.norm(z,axis=1); k=(pl>.15)&(lz>.5); p,N,z=p[k],N[k],z[k]/lz[k][:,None]; u=np.cross(N,z); T=66; r=np.array([-6,-2,2,6.])
    def prof(p,N,z,u,h):
        t=np.arange(-h,h+1,2.); q=p[:,None,None,None]+t[None,:,None,None,None]*N[:,None,None,None]+r[None,None,:,None,None]*z[:,None,None,None]+r[None,None,None,:,None]*u[:,None,None,None]; x=nd.map_coordinates(v,q.reshape(-1,3).T,order=1,cval=np.nan).reshape(q.shape[:-1]); return x.mean((2,3))
    a=prof(p,N,z,u,T); out=[]
    def corr(a,b,m):   # b longer by m samples on either side
        best=np.full(len(a),-1.); a=a-a.mean(1)[:,None]; a/=np.linalg.norm(a,axis=1)[:,None]+1e-9; n=a.shape[1]
        for s in range(2*m+1): c=b[:,s:s+n]; c=c-c.mean(1)[:,None]; best=np.fmax(best,(a*c).sum(1)/(np.linalg.norm(c,axis=1)+1e-9))
        return best
    for w in (u,z):
        for s in (50,100,150):
            m=max(8,int(s/3/2)); q=p+s*w; ok=((q>30)&(q<S-31)).all(1); i=np.flatnonzero(ok)[:1200]; M,_=nrm(q[i]); M*=np.sign((M*N[i]).sum(1))[:,None]; zz=z[i]-(z[i]*M).sum(1)[:,None]*M; zz/=np.linalg.norm(zz,axis=1)[:,None]+1e-9; b=prof(q[i],M,zz,np.cross(M,zz),T+2*m); f=np.isfinite(b).all(1)&np.isfinite(a[i]).all(1); i,b=i[f],b[f]
            if len(i)<50: out.append((np.nan,np.nan)); continue
            out.append((corr(a[i],b,m).mean(),corr(a[rng.permutation(i)],b,m).mean()))
    return nm,d,np.array(out),len(p)
def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("flip", "on") or any("=" not in x for x in sys.argv[2:]): sys.exit(__doc__)
    np.seterr(all="ignore"); w = sys.argv[1]; J = [(x.split("=")[0], d) for x in sys.argv[2:] for d in x.split("=", 1)[1].split(",") if d]; R = {}
    with Pool(int(os.environ.get("NP", "4"))) as p:
        for x in p.imap(flip if w == "flip" else on, J):
            nm, d = x[0], os.path.basename(x[1].rstrip("/"))
            if x[2] is None: print(nm, d, "too little that lies in sheets along the axis"); continue
            if w == "flip":
                y = x[2]; R.setdefault(nm, []).append(y)
                print(f"{nm:8s} {d:8s} amp {y[0]:.2f} raw {y[1]:.2f} | places 10 50 90 %: {y[7][0]:.2f} {y[7][1]:.2f} {y[7][2]:.2f} | turned {y[2]:3.0f} | again after {y[3]:4.0f} um, {y[4]:+.2f} (valley {y[5]:+.2f}) | grey {y[6]:.1f} | {y[8]} places, flat {y[9]:.2f}, mean {y[10]:+.2f}", flush=True)
            else:
                o = x[2]; R.setdefault(nm, []).append((o[:, 0] - o[:, 1]) / (1 - o[:, 1]))
                print(f"{nm:8s} {d:8s} round, 120 240 360 um: " + " ".join("%.2f(%.2f)" % tuple(z) for z in o[:3]) + " | along: " + " ".join("%.2f(%.2f)" % tuple(z) for z in o[3:]) + f" | {x[3]}", flush=True)
    for nm, X in R.items():
        if w == "flip": a, g, f = (np.array([y[i] for y in X]) for i in (0, 6, 9)); print(f"== {nm}: {len(a)} boxes; amp, middle (least .. most): {np.median(a):.2f} ({a.min():.2f} .. {a.max():.2f}); grey {np.median(g):.1f} ({g.min():.1f} .. {g.max():.1f}); flat {np.median(f):.2f} ({f.min():.2f} .. {f.max():.2f})")
        else: X = np.array(X); print(f"== {nm}: {len(X)} boxes; over chance, middle (least .. most), round 120 240 360, along: " + "  ".join("%.2f (%.2f .. %.2f)" % (np.nanmedian(X[:, j]), np.nanmin(X[:, j]), np.nanmax(X[:, j])) for j in range(6)))
if __name__ == "__main__": main()
