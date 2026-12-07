"""Prepare and resume the two raw datasets. One recording per cache file."""
import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from filelock import FileLock
from threadpoolctl import threadpool_limits

from bci_data import prepare_session
from preprocessing import RATE, VERSION, clean_epochs, save_cache
from openbmi_task.data import make_mirror, split_target
from openbmi_task.io import read_json, save_json, digest_file, nested_support

HERE = Path(__file__).resolve().parent


def current(path, source):
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return None
    row = read_json(meta)
    if row.get("version")==VERSION and all(row.get(k)==v for k,v in source.items()):
        if row.get("npz_sha256")==digest_file(path):
            return row
    return None


def open_session(archive, member, subject, session, root):
    path = root/"prepared"/f"subject_{subject:02d}_session_{session}.npz"
    source = dict(member=member.filename, mat_crc32=member.CRC)
    row = current(path,source)
    if row:
        return row
    with archive.open(member) as f:
        obj = loadmat(f, variable_names=["EEG_MI_train"], simplify_cells=True)["EEG_MI_train"]
        while f.read(8 << 20):
            pass
    names = list(map(str,obj["chan"]))
    labels = np.asarray(obj["y_class"], dtype=str)
    y = (labels == "right").astype(int)
    if (set(labels)!={"left","right"} or np.bincount(y).tolist()!=[50,50]
            or not np.array_equal(obj["y_dec"],np.where(y,1,2))
            or len(set(names))!=62 or int(obj["fs"])!=1000):
        raise ValueError(f"Invalid OpenBMI metadata in {member.filename}")
    cues = np.asarray(obj["t"], int)
    eeg = obj["x"]
    epochs = obj.pop("smt")
    for i,cue in enumerate(cues):
        if not np.array_equal(eeg[cue:cue+4000],epochs[:,i,:]):
            raise ValueError(f"Original trial {i} disagrees with continuous EEG")
    del epochs,obj
    # Raw release uses microvolts. Scale in the channel loop to limit peak memory.
    x, info = clean_epochs(eeg.T,1000,names,["eeg"]*62,["Fp1","Fp2"],cues,scale=1e-6)
    ids = np.array([f"S{session}_trial_{i:03d}" for i in range(len(y))])
    save_cache(path,x=x*1e6,y=y,ids=ids,sfreq=RATE,unit="uV",channels=names,
               mirror=make_mirror(names),onsets=cues,preparation_version=VERSION)
    sha = digest_file(path)
    row = dict(subject=subject,session=session,npz_sha256=sha,wide_sha256=sha,version=VERSION,
               channels=names,ica=info,**source)
    if session==2:
        cfg=read_json(HERE/"config.json")
        pool,q=split_target(y,20,cfg["query_seed"])
        sets=nested_support(y,pool,cfg["budgets"],cfg["support_seed"])
        row.update(query_trial_ids=ids[q].tolist(),support_trial_ids={b:ids[s].tolist() for b,s in sets.items()})
    save_json(path.with_suffix(".json"),row)
    return row


def prepare_bci(raw, root, subjects):
    for person in subjects:
        for suffix in ("T","E"):
            stem=f"A{person:02d}{suffix}"
            gdf,mat=raw/(stem+".gdf"),raw/(stem+".mat")
            path=root/(stem+".npz")
            print(f"BCI2a {stem}",flush=True)
            if not current(path,dict(gdf_sha256=digest_file(gdf),label_sha256=digest_file(mat))):
                prepare_session(gdf,mat,path)


def prepare_open(raw, root, subjects):
    with zipfile.ZipFile(raw) as archive:
        records={}
        for item in archive.infolist():
            match=re.search(r"session([12])/(?:session[12]/)?s(\d+)/sess0([12])_subj(\d+)_EEG_MI\.mat$",item.filename)
            if match:
                s,p,s2,p2=map(int,match.groups())
                if (p,s) in records or (p,s)!=(p2,s2):
                    raise ValueError(item.filename)
                records[p,s]=item
        if set(records)!={(p,s) for p in range(1,55) for s in (1,2)}:
            raise ValueError("Expected 54 participants x 2 original sessions")
        rows=[]
        for p in subjects:
            for s in (1,2):
                print(f"OpenBMI {p:02d} session {s}",flush=True)
                rows.append(open_session(archive,records[p,s],p,s,root))
        meta_files=sorted((root/"prepared").glob("subject_*_session_*.json"))
        save_json(root/"audit.json",dict(version=VERSION,sessions=[read_json(f) for f in meta_files]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=["bci","open"])
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--subjects",type=int,nargs="+")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(args.out/"prepare.lock")),threadpool_limits(limits=1):
        if args.dataset=="bci":
            prepare_bci(args.raw,args.out,args.subjects or range(1,10))
        else:
            prepare_open(args.raw,args.out,args.subjects or range(1,55))

