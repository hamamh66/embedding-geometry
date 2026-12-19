"""Hold out draws 128 through 999, keeping selected bases fixed."""
from experiment import *
import sys
source,out=map(Path,sys.argv[1:])
draws,cols,frames=design()
rows=[]
for variant in REFERENCE:
    if not (out/(variant+'.json')).exists():continue
    a,b,*_=read_array(source,variant)
    for kind in ['axes','frames']:
        scores=np.array([float(r['contrast']) for r in csv.DictReader(open(out/(variant+'_'+kind+'.csv')))])
        for i in (scores.argmin(),scores.argmax()):
            def val(y):
                z=y[:,cols[i]] if kind=='axes' else y@frames[i]
                h=np.concatenate([grid(z[idx]) for idx in np.array_split(draws[R:],40)])
                return np.median(h)
            rows.append([variant,kind,i,scores[i],val(a)-val(b)])
table(out/'validation.csv',['variant','kind','basis','screen','held_out'],rows)
