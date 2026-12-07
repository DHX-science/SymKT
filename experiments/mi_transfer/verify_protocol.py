"""Check all 54 allocations and a numerical equivalence fixture without fitting EEG data."""
import argparse
from pathlib import Path
import numpy as np
from benchmark import PEOPLE,source_sessions
from openbmi_task.data import split_target
from openbmi_task.io import read_json,nested_support
from openbmi_task.kernels import task_predict,kernel_bank
from eegmmidb_within.private_even_confidence_residual_v34 import predict


def main(root):
    audit=read_json(root/"audit.json")
    budgets=[6,12,18,24,30]
    for p in PEOPLE:
        sessions=source_sessions("loso",p)
        assert set(sessions)=={(k,2) for k in PEOPLE if k!=p}
        assert source_sessions("cross_session",p)==[(p,1)]
        with np.load(root/"prepared"/f"subject_{p:02d}_session_2.npz") as data:
            y,ids=data["y"],data["ids"]
        pool,q=split_target(y,20,4101)
        sets=nested_support(y,pool,budgets,3101)
        row=next(v for v in audit["sessions"] if (v["subject"],v["session"])==(p,2))
        assert ids[q].tolist()==row["query_trial_ids"]
        prev=set()
        for b in budgets:
            s=sets[str(b)]
            assert ids[s].tolist()==row["support_trial_ids"][str(b)]
            assert prev<=set(s) and not (set(q)&set(s))
            assert np.bincount(y[s]).tolist()==[b,b]
            prev=set(s)
    rng=np.random.default_rng(221)
    ns,nu,nq=16,12,10
    h=rng.normal(size=(ns+nu+nq,4,3))
    ht=rng.normal(size=h.shape)
    bank=kernel_bank(h,ht,ns)
    sy=np.tile([0,1],ns//2)
    uy=np.tile([0,1],nu//2)
    expected,_,_,meta=predict(bank["odd"],bank["even"],ns,sy,uy,nu,nq)
    actual,gate=task_predict(bank,ns,sy,ns+np.arange(nu),uy,ns+nu+np.arange(nq),max_inner=36)
    np.testing.assert_allclose(actual[:,1],expected,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(gate["tau"],meta["gate_threshold"],rtol=1e-9)
    print("54 allocations x 5 budgets verified. Complete TASK matches archived binary predictor and gate.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",required=True,type=Path)
    main(parser.parse_args().data)
