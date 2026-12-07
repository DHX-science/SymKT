"""Frozen Lajtos2023 dataset adapter; no signal preprocessing or test fitting."""
from __future__ import annotations
import ast
import contextlib
import copy
import time
import uuid
from pathlib import Path
import numpy as np
from .paper_protocol import read_json,sha_file,digest,atomic_json,file_lock,runtime,code_hash
from .data import TrialSet

ROOT=Path(__file__).resolve().parents[2]
BACKBONES=('eegnet','eegconformer','eegnex','eegtcnet','atcnet','msvtnet')
KINDS=('mi_only','me_finetune','me_joint','deep_coral','dann','cdan','ea','v53v11','tqgt3','v34')
FRACTIONS=(.25,.5,.75,1.)
SUBJECTS=tuple(f'P{i:03d}' for i in range(1,32))
PRETRAINED=('me_finetune','deep_coral','dann','cdan','v53v11','tqgt3','v34')
CHANNELS=('Fp1', 'Fz', 'F3', 'F7', 'FT9', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'Pz', 'P3', 'P7', 'O1', 'Oz', 'O2', 'P4', 'P8', 'CP6', 'CP2', 'Cz', 'C4', 'T8', 'FT10', 'FC6', 'FC2', 'F4', 'F8', 'Fp2')
REFLECTION=np.array([29, 1, 27, 28, 24, 25, 26, 22, 23, 19, 20, 11, 17, 18, 16, 15, 14, 12, 13, 9, 10, 21, 7, 8, 4, 5, 6, 2, 3, 0],dtype=np.int64)

def total_folds(smoke=False, backbones=None, kinds=None, fractions=None):
    """Return the fold count for the selected matrix.

    The original Lajtos run registered seven methods.  EA is now an
    additional, independently stored supplement, so callers must be able to
    count a selected subset without changing the old result directory.
    """
    n_subject_folds = 1 if smoke else 31*5
    n_backbones = len(BACKBONES if backbones is None else backbones)
    n_kinds = len(KINDS if kinds is None else kinds)
    n_fractions = len(FRACTIONS if fractions is None else fractions)
    return n_subject_folds*n_backbones*n_kinds*n_fractions
def methods(): return [f'{b}_{k}' for b in BACKBONES for k in KINDS]

def verify_implementation():
    hashes=read_json(ROOT/'reference/eye_source_sha256.json')
    changed='src/eegmmidb_within/randomness.py'
    bridge='src/eegmmidb_within/modern_backbone_transfer.py'
    for name,h in hashes.items():
        if name not in (changed,bridge) and sha_file(ROOT/name)!=h:
            raise ValueError(f'Server method implementation changed: {name}')
    original=(ROOT/'reference/original_randomness.py').read_text(encoding='utf-8-sig')
    expected=original.replace('subject.removeprefix("S")','subject.removeprefix("S").removeprefix("P")')
    if (ROOT/changed).read_text(encoding='utf-8-sig')!=expected:
        raise ValueError('Only P subject prefix support may change in randomness.py')
    original=(ROOT/'reference/eye_modern_backbone_transfer.py').read_text(encoding='utf-8-sig')
    expected=original.replace('from .splits import train_validation_indices',
        'from .splits import train_validation_indices\nfrom .torch_compat import tensor_from_array, tensor_to_numpy')
    expected=expected.replace('return torch.as_tensor(value, dtype=dtype, device=device)',
        'return tensor_from_array(value, dtype=dtype, device=device)')
    expected=expected.replace('features.detach().cpu().numpy().astype(np.float64, copy=False)',
        'tensor_to_numpy(features).astype(np.float64, copy=False)')
    expected=expected.replace('torch.softmax(logits, dim=1).cpu().numpy()',
        'tensor_to_numpy(torch.softmax(logits, dim=1)).astype(np.float32, copy=False)')
    if (ROOT/bridge).read_text(encoding='utf-8-sig')!=expected:
        raise ValueError('Modern trainer may only change NumPy/Torch transport; training logic must remain unchanged')

def validate_config(c):
    old=read_json(ROOT/'reference/server_config.json')
    for key in ('deep_training','normalization','domain_adaptation','modern_domain_adaptation',
                'validation_fraction','low_budget_epoch_selection','split_seed'):
        if c[key]!=old[key]: raise ValueError(f'Server training protocol drift: {key}')
    for key,wanted in [('backbones',BACKBONES),('fractions',FRACTIONS),('subjects',SUBJECTS)]:
        if tuple(c[key])!=wanted: raise ValueError(f'Registered matrix drift: {key}')
    configured_kinds=tuple(c['kinds'])
    if not configured_kinds or len(set(configured_kinds))!=len(configured_kinds) or not set(configured_kinds)<=set(KINDS):
        raise ValueError('Registered method matrix drift: kinds')
    if c['outer_folds']!=5 or c['session']!='all_available_runs' or c['confirmatory_claims_allowed']:
        raise ValueError('Dataset scope changed')
    if c['expected_subject_count']!=31 or c['excluded_subjects'] or c['input_samples']!=640 or c['input_channels']!=30 or c['sampling_rate']!=160:
        raise ValueError('Frozen data scope changed')
    verify_implementation()

def expand_subjects(values):
    if not values: return list(SUBJECTS)
    chosen=set()
    for text in values:
        for part in text.split(','):
            ends=part.upper().split('-');a=int(ends[0].lstrip('P'));b=int(ends[-1].lstrip('P'))
            if len(ends)>2 or a>b: raise ValueError('Invalid subject range')
            chosen.update(f'P{i:03d}' for i in range(a,b+1))
    if not chosen or chosen-set(SUBJECTS): raise ValueError('Subject must be P001-P031')
    return [s for s in SUBJECTS if s in chosen]

def validate_split(split,mi):
    if split['trial_ids']!=mi.trial_ids.tolist() or split['labels']!=mi.y.tolist() or split['runs']!=mi.runs.tolist():
        raise ValueError('Split trial identity mismatch')
    seen=[]
    if len(split['folds'])!=5: raise ValueError('Expected five folds')
    strata=np.array([str(r)+'|'+str(y) for r,y in zip(mi.runs,mi.y)])
    for n,f in enumerate(split['folds']):
        tr,te=set(f['outer_train']),set(f['outer_test']);previous=set()
        assert f['fold']==n and len(tr)==48 and len(te)==12 and not tr&te and tr|te==set(range(60))
        assert np.bincount(mi.y[f['outer_test']],minlength=2).tolist()==[6,6]
        assert np.unique(strata[f['outer_test']],return_counts=True)[1].tolist()==[2]*6
        seen+=f['outer_test']
        for fraction in FRACTIONS:
            c=f['calibration'][f'mi_{round(100*fraction):03d}'];sel=set(c['selected'])
            assert len(sel)==len(c['selected'])==int(48*fraction) and previous<=sel<=tr
            assert np.unique(strata[c['selected']],return_counts=True)[1].tolist()==[int(8*fraction)]*6
            assert set(c['unused'])==tr-sel
            rows=c['epoch_selection']['folds'];validation=[]
            assert c['epoch_selection']['mode']==('stratified_kfold' if fraction<=.4 else 'holdout')
            assert len(rows)==(3 if fraction<=.4 else 1)
            for r in rows:
                fit,val=set(r['fit']),set(r['validation'])
                assert len(fit)==len(r['fit']) and len(val)==len(r['validation'])
                assert fit.isdisjoint(val) and fit|val==sel
                assert set(mi.y[r['fit']])=={0,1} and set(mi.y[r['validation']])=={0,1}
                validation+=r['validation']
            if fraction<=.4: assert sorted(validation)==sorted(sel)
            else: assert len(validation)==max(2,int(np.ceil(len(sel)*.1)))
            assert c['fit']==rows[0]['fit'] and c['validation']==rows[0]['validation']
            previous=sel
    assert sorted(seen)==list(range(60))

def load_subject(c,s):
    from lajtos_v53_data import load_subject as load_frozen
    data=Path(c['data_root']);manifest=read_json(ROOT/'reference/input_manifest.json')
    if sha_file(data/'protocol.json')!=manifest['protocol_sha256']: raise ValueError('Preprocessing protocol changed')
    reg=manifest['subjects'][s];trials={}
    for mod in ('ME','MI'):
        path=data/s/(mod+'.npz')
        if sha_file(path)!=reg[mod]['sha256']: raise ValueError(f'Input checksum mismatch: {path}')
        z=load_frozen(data,s,mod);x=z['x'];y=z['y'];ids=z['trial_ids'];runs=z['run_ids']
        if x.dtype!=np.float32 or y.dtype!=np.int64 or tuple(z['channel_names'].tolist())!=CHANNELS:
            raise ValueError('Input type/channels changed')
        if ids.tolist()!=reg[mod]['trial_ids'] or y.tolist()!=reg[mod]['labels'] or runs.tolist()!=reg[mod]['runs']:
            raise ValueError('Trial order/label/run mismatch')
        if len(set(ids))!=60 or np.bincount(y).tolist()!=[30,30]: raise ValueError('Invalid trial IDs/counts')
        trials[mod]=TrialSet(s,mod,x,y,runs,ids,CHANNELS,160.)
    if set(trials['ME'].trial_ids)&set(trials['MI'].trial_ids): raise ValueError('ME/MI trial ID collision')
    sp=ROOT/'reference/splits'/(s+'.json')
    if sha_file(sp)!=reg['split_sha256']: raise ValueError('Frozen split changed')
    split=read_json(sp);validate_split(split,trials['MI'])
    return trials['ME'],trials['MI'],split,digest(reg)

def local_folds(cal):
    if cal['epoch_selection']['mode']!='stratified_kfold': return None
    lookup={v:i for i,v in enumerate(cal['selected'])}
    return [(np.array([lookup[v] for v in r['fit']]),np.array([lookup[v] for v in r['validation']]))
            for r in cal['epoch_selection']['folds']]

def feature_pair(model,x,scaler,device,batch):
    from .modern_backbone_transfer import _extract_features
    original=_extract_features(model,scaler.transform(x),device,batch)
    reflected=_extract_features(model,scaler.transform(x[:,REFLECTION,:]),device,batch)
    return (original-reflected)/2.,(original+reflected)/2.

@contextlib.contextmanager
def brief_lock(path):
    # Only small manifest/summary commits wait. Subject locks reject duplicate jobs immediately.
    start=time.monotonic()
    while True:
        cm=file_lock(path)
        try: cm.__enter__();break
        except RuntimeError:
            if time.monotonic()-start>15: raise
            time.sleep(.1)
    try: yield
    finally: cm.__exit__(None,None,None)

def me_initialization(c,train_config,s,b,me,stamp,device):
    import torch
    from .deep import ChannelStandardizer
    from .modern_backbone_transfer import build_modern_model,get_me_pretrained_state
    from .paper_supervision import loss_metadata
    scaler=ChannelStandardizer.fit(me.x,c['normalization']['epsilon'])
    arch=build_modern_model(b,30,640,160.).architecture_metadata()
    identity=dict(subject=s,backbone=b,run_fingerprint=stamp,architecture=arch,
        source_trial_ids=me.trial_ids.tolist(),source_labels=me.y.tolist(),
        deep_training=train_config['deep_training'],encoder_supervision=loss_metadata(b))
    fingerprint=digest(identity);final=Path(c['output_root'])/'me_checkpoints'/b/s
    if not final.exists():
        work=Path(c['output_root'])/'checkpoint_work'/uuid.uuid4().hex
        cfg=copy.deepcopy(train_config);cfg.update(artifact_root=str(work),_config_fingerprint=fingerprint)
        print(f'ME TRAIN {s} {b}: max_epochs={cfg["deep_training"]["max_epochs"]}',flush=True)
        state,fitted,metadata=get_me_pretrained_state(cfg,s,b,me.x,me.y,160.,device,force=True)
        if fitted.to_dict()!=scaler.to_dict() or metadata['architecture']!=arch: raise ValueError('ME fit mismatch')
        staged=work/'me_pretraining'/b
        atomic_json(staged/'provenance.json',dict(identity=identity,fingerprint=fingerprint,
            checkpoint_sha256=sha_file(staged/(s+'.pt')),metadata_sha256=sha_file(staged/(s+'.json'))))
        final.parent.mkdir(parents=True,exist_ok=True);staged.rename(final)
    proof=read_json(final/'provenance.json')
    if proof['identity']!=identity or proof['fingerprint']!=fingerprint: raise ValueError('Stale ME cache')
    pt=final/(s+'.pt');jp=final/(s+'.json')
    if sha_file(pt)!=proof['checkpoint_sha256'] or sha_file(jp)!=proof['metadata_sha256']:
        raise ValueError('ME cache checksum mismatch')
    payload=torch.load(pt,map_location='cpu',weights_only=False)
    if payload['normalizer']!=scaler.to_dict(): raise ValueError('ME normalization mismatch')
    return payload['state_dict'],scaler,proof
