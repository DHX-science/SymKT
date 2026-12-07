"""Summarize cohort-level power and model-occlusion contrasts."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, wilcoxon

def add(rows, cohort, name, detail, x):
    rng=np.random.default_rng(20261206)
    lo,hi=np.quantile(rng.choice(x,(20000,len(x)),replace=True).mean(1),[.025,.975])
    rows.append(dict(cohort=cohort,contrast=name,detail=detail,n=len(x),mean=x.mean(),
        low=lo,high=hi,p=wilcoxon(x).pvalue,negative=sum(x<0),positive=sum(x>0)))

def save(path, rows):
    for row,q in zip(rows,false_discovery_control([r['p'] for r in rows]),strict=True):
        row['q']=q
        print(f"{row['cohort']:19} {row['contrast']:17} {row['detail']:9} N={row['n']:3} mean={row['mean']:+.5f} CI=[{row['low']:+.5f},{row['high']:+.5f}] q={q:.5g} +{row['positive']}/-{row['negative']}")
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def load_maps(data, pattern, expected):
    paths = sorted(data.glob(pattern))
    if len(paths) != expected:
        raise ValueError(f"Expected {expected} files for {pattern}; found {len(paths)}")
    rows = []
    names = None
    for path in paths:
        with np.load(path, allow_pickle=False) as item:
            channels = item["channels"].tolist()
            if names is not None and channels != names:
                raise ValueError(f"Unexpected channel order in {path.name}")
            names = channels
            rows.append(item["maps"])
    return np.asarray(rows), names


def laterality(values, names):
    c3, c4 = (names.index(channel) for channel in ("C3", "C4"))
    left = values[..., 0, :, c4] - values[..., 0, :, c3]
    right = values[..., 1, :, c3] - values[..., 1, :, c4]
    return (left + right) / 2


def sensor(data, output):
    eeg,en=load_maps(data, 'eeg_S*.npz',104)
    laj,ln=load_maps(data, 'lajtos_P*.npz',31)
    bt,bn=load_maps(data, 'bci_A*E.npz',9)
    bs,_=load_maps(data, 'bci_A*T.npz',9)
    op,on=load_maps(data, 'open_S*.npz',54)
    groups=[('EEGMMIDB ME',eeg[:,0],en),('EEGMMIDB MI',eeg[:,1],en),
            ('Lajtos ME',laj[:,0],ln),('Lajtos MI',laj[:,1],ln),
            ('BCI IV 2a Session 1',bs,bn),('BCI IV 2a Session 2',bt,bn),('OpenBMI Session 2',op,on)]
    rows=[]
    for cohort, v, names in groups:
        d=10*np.log10(v)
        x=laterality(d,names)
        for j,band in enumerate(('mu','beta')):
            add(rows,cohort,'C3/C4 hands',band,x[:,j])
            if len(names)==22:
                z=d[:, :, j, names.index('CZ')]
                add(rows,cohort,'Cz feet vs hands',band,z[:,2]-(z[:,0]+z[:,1])/2)
    save(output, rows)

def occlusion(data, eegmmidb_occlusion, output):
    rows=[]
    for cohort,setting,number in [('BCI IV 2a','bci2a',9),('OpenBMI','cross_session',54)]:
        values=[]
        paths=sorted(data.glob(f'occlusion_{setting}_S*.npz'))
        assert len(paths)==number
        for path in paths:
            with np.load(path) as d:
                y, z = d['y'], d['loss']
                assert d['budgets'].tolist()==[6,12,18,24,30]
                values.append(((z[:,1,y==0]-z[:,0,y==0]).mean(1)+(z[:,0,y==1]-z[:,1,y==1]).mean(1))/2)
        for budget,x in zip([6,12,18,24,30],np.asarray(values).T,strict=True):
            add(rows,cohort,'EEGNet C3/C4',str(budget),x)
    values=[]
    for path in sorted(eegmmidb_occlusion.glob('S*.npz')):
        with np.load(path) as d:
            names=[s.upper() for s in d['channels']]
            c3,c4=(names.index(s) for s in ('C3','C4'))
            y,z=d['labels'],d['signed_margin_loss']
            values.append(((z[c4,y==0]-z[c3,y==0]).mean()+(z[c3,y==1]-z[c4,y==1]).mean())/2)
    assert len(values)==104
    add(rows,'EEGMMIDB','EEGNet C3/C4','100%',np.asarray(values))
    save(output, rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("sensor", "occlusion"))
    parser.add_argument("--cache", type=Path, required=True, help="Directory with participant NPZ intermediates")
    parser.add_argument("--eegmmidb-occlusion", type=Path, help="Directory with the EEGMMIDB occlusion archives")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.family == "sensor":
        sensor(args.cache, args.output)
    else:
        if args.eegmmidb_occlusion is None:
            parser.error("occlusion requires --eegmmidb-occlusion")
        occlusion(args.cache, args.eegmmidb_occlusion, args.output)


if __name__ == "__main__":
    main()
