"""Run on Guo's public data archive (10.5281/zenodo.20408362) or extracted arrays.
Reads only four numerical NPY members, never pickle. See README.md.
"""
import argparse, csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from geometry import grid, metrics

REFERENCE = {'specter2':(.5572746396064758,.588899552822113),
             'specter2_masked':(.5466722846031189,.5818673968315125),
             'scibert':(.8394177556037903,.8825089335441589),
             'scibert_masked':(.8422443866729736,.8824051022529602)}
SEED=20261219
M=1000
N=5093
D=768
K=10
B=512
R=128
F=128


def read_array(source,variant):
    name='ke_embeddings_'+variant+'_l2.npy'
    if source.is_dir():
        path,=source.rglob(name)
        raw=path.read_bytes()
    else:
        with zipfile.ZipFile(source) as z:
            member,=[i for i in z.infolist() if Path(i.filename).name==name]
            if member.file_size>33_000_000:
                raise ValueError('unexpected size')
            raw=z.read(member)
    x=np.load(io.BytesIO(raw),allow_pickle=False)
    assert x.shape==(2*N,D) and np.isfinite(x).all()
    x=x.astype(float)
    assert np.max(abs(np.linalg.norm(x,axis=1)-1))<1e-5
    a,b=x[::2].copy(),x[1::2].copy()
    radii=[np.linalg.norm(y-y.mean(0),axis=1).max() for y in (a,b)]
    np.testing.assert_allclose(radii,REFERENCE[variant],rtol=0,atol=3e-6)
    return a,b,hashlib.sha256(raw).hexdigest(),radii


def summary(values):
    a=np.array(values)
    return {**dict(zip(['min','p025','median','p975','max'],np.quantile(a,[0,.025,.5,.975,1]).tolist())),
            'mean':float(a.mean()),'sd':float(a.std(ddof=1)),
            'positive':int((a>0).sum()),'negative':int((a<0).sum()),'count':len(a)}


def coordinate_scores(y,draws,cols):
    # Thresholding occurs separately in each sample before selecting columns.
    # Each subset is unchanged across all paired draws.
    out=np.empty((len(draws),len(cols)))
    for j,s in enumerate(draws):
        x=y[s]
        bits=(x>=(x.min(0)+x.max(0))/2).T.copy()
        code=bits[cols[:,0]].astype(np.int32)
        for k in range(1,K):
            code*=2
            code+=bits[cols[:,k]]
        cnt=np.bincount((code+(np.arange(len(cols))<<K)[:,None]).ravel(),
                        minlength=len(cols)<<K).reshape(len(cols),-1)
        out[j]=np.log(M)-(cnt*np.log(np.maximum(cnt,1))).sum(1)/M
    return out


def frame_scores(y,draws,frames):
    out=np.empty((len(draws),len(frames)))
    for i,q in enumerate(frames):
        z=y@q
        out[:,i]=grid(z[draws])
    return out


def table(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def design():
    rng=np.random.default_rng(SEED)
    draws=np.stack([rng.choice(N,M,replace=False) for _ in range(1000)])
    cols=np.stack([rng.choice(D,K,replace=False) for _ in range(B)])
    frames=[]
    for _ in range(F):
        q,r=np.linalg.qr(rng.standard_normal((D,K)))
        frames.append(q*np.sign(np.diag(r)))
    return draws,cols,frames


def evaluate(source,out,variant):
    draws,cols,frames=design()
    a,b,sha,radii=read_array(source,variant)
    result=dict(variant=variant,sha256=sha,radii=radii)
    detailed=[]
    for label,y in [('A',a),('B',b)]:
        h=np.concatenate([grid(y[idx,:K]) for idx in np.array_split(draws,50)])
        detailed.append(h)
        result['H_'+label]=summary(h)
    result['published_axes_contrast']=float(np.median(detailed[0])-np.median(detailed[1]))
    result['paired_first']=summary(detailed[0]-detailed[1])
    table(out/(variant+'_draws.csv'),['draw','H_A','H_B'],zip(range(1000),*detailed))
    for kind,fn,bases in [('axes',coordinate_scores,cols),('frames',frame_scores,frames)]:
        aa,bb=[fn(y,draws[:R],bases) for y in (a,b)]
        am,bm=np.median(aa,0),np.median(bb,0)
        result[kind]=summary(am-bm)
        result[kind+'_paired_average']=summary((aa-bb).mean(0))
        result[kind+'_half_sign_agreement']=float(np.mean(
            np.sign(np.median(aa[:R//2],0)-np.median(bb[:R//2],0))==
            np.sign(np.median(aa[R//2:],0)-np.median(bb[R//2:],0))))
        table(out/(variant+'_'+kind+'.csv'),['basis','median_A','median_B','contrast','mean_difference'],
              zip(range(len(bases)),am,bm,am-bm,(aa-bb).mean(0)))
    result['first_R']=float(np.median(detailed[0][:R])-np.median(detailed[1][:R]))
    result['full_invariants']=[metrics(y).tolist() for y in (a,b)]
    for label,y in [('A',a),('B',b)]:
        rs=[]
        for ids in draws[:R]:
            x=y[ids]
            rs.append(np.linalg.norm(x-x.mean(0),axis=1).max())
        result['median_radius_'+label]=float(np.median(rs))
    (out/(variant+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(variant,result['published_axes_contrast'],result['axes'],result['frames'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('--out',type=Path,default=Path('results'))
    ap.add_argument('--variant',choices=list(REFERENCE))
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    table(args.out/'coordinates.csv',['basis']+['axis_'+str(k) for k in range(K)],
          ([i,*col] for i,col in enumerate(design()[1])))
    for v in ([args.variant] if args.variant else REFERENCE):
        evaluate(args.source,args.out,v)
