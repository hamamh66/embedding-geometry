"""Re-evaluate every positive screen on the other 872 resamples."""
from experiment import *
import sys
source,out=map(Path,sys.argv[1:])
draws,cols,frames=design()
rows=[]
for variant in REFERENCE:
    a,b,*_=read_array(source,variant)
    for kind in ['axes','frames']:
        scores=np.array([float(r['contrast']) for r in csv.DictReader(open(out/(variant+'_'+kind+'.csv')))])
        ids=np.flatnonzero(scores>0)
        def val(y):
            if kind=='axes':
                sub,idx=np.unique(cols[ids],return_inverse=True)
                h=coordinate_scores(y[:,sub],draws[R:],idx.reshape(-1,K))
            else:
                h=frame_scores(y,draws[R:],[frames[i] for i in ids])
            return np.median(h,0)
        held=val(a)-val(b)
        print(variant,kind,len(ids),sum(held>0),flush=True)
        rows.extend(zip([variant]*len(ids),[kind]*len(ids),ids,scores[ids],held))
table(out/'confirmed.csv',['variant','kind','basis','screen','held_out'],rows)
