"""Read-only historical protocol anchors and crash-safe output handling."""
from __future__ import annotations
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKBONES = ('msvtnet','atcnet','eegnex','eegconformer','eegtcnet')
NEW_BACKBONES = ('msvtnet','eegconformer')
CHECKPOINT_POLICIES = {b: ('new-modern-protocol' if b in NEW_BACKBONES else 'require-existing') for b in BACKBONES}
BASE_KINDS = ('v53v11','ea','dann','cdan')
KINDS = BASE_KINDS + ('me_finetune','deep_coral','me_joint')
METHODS_BY_BACKBONE = {b: (KINDS if b=='msvtnet' else BASE_KINDS) for b in BACKBONES}
PRETRAINED_KINDS = ('v53v11','dann','cdan','me_finetune','deep_coral')
FRACTIONS = (0.2,0.4,1.0)

def registered_methods():
    return [f'{b}_{k}' for b in BACKBONES for k in METHODS_BY_BACKBONE[b]]

def total_folds(smoke=False):
    return len(registered_methods()) * len(FRACTIONS) * (1 if smoke else 104*5)

def selected_matrix(backbones, kinds=None):
    requested=set(KINDS if kinds is None else kinds)
    matrix={b:[k for k in METHODS_BY_BACKBONE[b] if k in requested] for b in backbones}
    available={k for values in matrix.values() for k in values}
    if kinds is not None and requested-available:
        raise ValueError(f'Methods not registered for selected backbones: {sorted(requested-available)}')
    return {b:ks for b,ks in matrix.items() if ks}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)

def runtime():
    out={'python':platform.python_version()}
    for p in ('torch','braindecode','mne','numpy','scikit-learn','scipy'):
        try: out[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError: out[p]='missing'
    return out

def code_hash():
    paths=sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'scripts').glob('*.py'))
    paths+=sorted((ROOT/'reference').rglob('*.json'))
    return digest({p.relative_to(ROOT).as_posix():sha_file(p) for p in paths})

def trialset_fingerprint(*trialsets):
    h=hashlib.sha256()
    for t in trialsets:
        header=json.dumps(dict(subject=t.subject,modality=t.modality,shape=list(t.x.shape),
             sfreq=t.sfreq,ch_names=list(t.ch_names),trial_ids=t.trial_ids.tolist(),runs=t.runs.tolist()),
             sort_keys=True,separators=(',',':')).encode('utf-8')
        h.update(len(header).to_bytes(8,'big')); h.update(header)
        h.update(np.ascontiguousarray(t.y,dtype='<i8').tobytes())
        h.update(np.ascontiguousarray(t.x,dtype='<f4').tobytes())
    return h.hexdigest()[:16]

def validate_config(c):
    ref=read_json(ROOT/'reference/modern_backbones_original_config.json')
    for key in ('protocol_version','runs','event_labels','sampling_rate','input_interval_seconds',
                'input_samples','outer_folds','split_seed','validation_fraction','low_budget_epoch_selection',
                'normalization','deep_training','excluded_subjects'):
        if c[key]!=ref[key]: raise ValueError(f'Historical protocol changed: {key}')
    if tuple(c['backbones'])!=BACKBONES or tuple(c['kinds'])!=KINDS or tuple(c['fractions'])!=FRACTIONS:
        raise ValueError('Registered backbone/kind/fraction registry changed')
    if c.get('methods_by_backbone')!={b:list(v) for b,v in METHODS_BY_BACKBONE.items()}:
        raise ValueError('Only MSVTNet has seven methods; the other four backbones retain four')
    wanted=[f'S{i:03d}' for i in range(1,110) if f'S{i:03d}' not in c['excluded_subjects']]
    if c['subjects']!=wanted or c['expected_subject_count']!=104: raise ValueError('Subject registry changed')
    if c.get('checkpoint_policies')!=CHECKPOINT_POLICIES:
        raise ValueError('Only the newly registered MSVTNet/EEG-Conformer may train new ME checkpoints')
    if c.get('data_anchor_backbones')!={b: ('eegnex' if b in NEW_BACKBONES else b) for b in BACKBONES}:
        raise ValueError('Data-only anchors do not imply historical MSVTNet/Conformer results')
    if c['domain_adaptation']!={'source_classification_weight':0.5,'dann_weight_candidates':[0.1,0.5,1.0],
        'dann_hidden_units':[128,64],'dann_dropout':0.5,'dann_schedule_gamma':10.0,
        'coral_weight_candidates':ref['domain_adaptation']['coral_weight_candidates']}: raise ValueError('DANN/CORAL specification changed')
    if c['modern_domain_adaptation']!={'source_classification_weight':0.5,'cdan_weight_candidates':[0.1,0.5,1.0],
        'domain_hidden_units':[128,64],'domain_dropout':0.5,'schedule_gamma':10.0}: raise ValueError('CDAN specification changed')

def resolve_paths(c):
    for key in ('data_root','legacy_root','output_root'):
        p=Path(c[key]); c[key]=str(p if p.is_absolute() else ROOT/p)
    legacy=Path(c['legacy_root']).resolve(); output=Path(c['output_root']).resolve(); data=Path(c['data_root']).resolve()
    for original in (legacy,data):
        if output==original or output in original.parents or original in output.parents:
            raise ValueError('Output must be outside original data / result roots')

def expand_subjects(values, c):
    if not values: return list(c['subjects'])
    chosen=set()
    for text in values:
        for item in text.split(','):
            pair=item.upper().split('-')
            a=int(pair[0].lstrip('S')); b=int(pair[-1].lstrip('S'))
            if a>b: raise ValueError('Reversed subject range')
            chosen.update(f'S{i:03d}' for i in range(a,b+1))
    invalid=chosen-set(c['subjects'])-set(c['excluded_subjects'])
    if invalid: raise ValueError(f'Unknown subjects: {sorted(invalid)}')
    chosen=[s for s in c['subjects'] if s in chosen]
    if not chosen: raise ValueError('Empty subject selection')
    return chosen

@contextlib.contextmanager
def file_lock(path):
    """OS lock releases on crashes. Never kill a process or remove a live lock."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open('a+b'); f.seek(0,2)
    if f.tell()==0: f.write(b'0'); f.flush()
    f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close(); raise RuntimeError(f'Another worker owns {path}; no duplicate worker started')
    try: yield
    finally:
        f.seek(0)
        if os.name=='nt': msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else: fcntl.flock(f,fcntl.LOCK_UN)
        f.close()

def verify_subject(c, subject, backbones, anchors, foldanchors):
    from .data import load_trials, frozen_dataset_manifest
    from .splits import validate_subject_split
    from .hesd import validate_eegmmidb_channel_order
    from .randomness import derive_seed
    split_path=ROOT/'reference/splits'/f'{subject}.json'
    split=read_json(split_path)
    legacy_split=Path(c['legacy_root'])/'splits'/f'{subject}.json'
    if read_json(legacy_split)!=split: raise ValueError(f'{subject}: legacy split differs from paper reference')
    validate_subject_split(split)
    if len(split['folds'])!=5 or sorted(x['fold'] for x in split['folds'])!=list(range(5)):
        raise ValueError('Invalid outer-fold identifiers')
    mi=load_trials(c,subject,'MI'); me=load_trials(c,subject,'ME')
    for t in (mi,me): validate_eegmmidb_channel_order(t.ch_names)
    if mi.ch_names!=me.ch_names: raise ValueError('ME/MI channel order mismatch')
    if split['trial_ids']!=mi.trial_ids.tolist() or split['labels']!=mi.y.tolist() or split['runs']!=mi.runs.tolist():
        raise ValueError(f'{subject}: trial order / labels / runs changed')
    if frozen_dataset_manifest(c,mi)!=split['dataset_manifest']:
        raise ValueError(f'{subject}: original MI FIF bytes or interpretation changed')
    data_hash=trialset_fingerprint(me,mi)
    mehash=hashlib.sha256(np.ascontiguousarray(me.x,dtype='<f4').tobytes()).hexdigest()
    for b in backbones:
        anchor_b=c['data_anchor_backbones'][b]
        ref=anchors[f'{anchor_b}/{subject}']
        if data_hash!=ref['data_fingerprint'] or mehash!=ref['me_pretraining']['data_sha256']:
            raise ValueError(f'{b}/{subject}: signal data mismatch')
        for fi,f in enumerate(FRACTIONS):
            fk=f'mi_{round(f*100):03d}'
            for fold in split['folds']:
                n=fold['fold']; cal=fold['calibration'][fk]
                want=foldanchors[f'{anchor_b}/{subject}/{fk}/{n}']
                actual=dict(seed=derive_seed(c['split_seed'],subject,n,fi),selected_trials=len(cal['selected']),
                    fit_trials=len(cal['fit']),validation_trials=len(cal['validation']),outer_test_trials=len(fold['outer_test']))
                if actual!=want: raise ValueError(f'{b}/{subject}/{fk}/{n}: seed / support counts differ')
    return me,mi,split,data_hash

def checkpoint_info(c,b,s,anchor,load=True):
    from .deep import ChannelStandardizer
    from .modern_backbone_transfer import build_modern_model
    import torch
    stem=Path(c['legacy_root'])/'me_pretraining'/b/s
    pt=stem.with_suffix('.pt'); jp=stem.with_suffix('.json')
    if not pt.is_file() or not jp.is_file():
        raise FileNotFoundError(f'Missing historical ME cache: {pt}. Copy it from the original 7-backbone run; do not substitute another experiment.')
    meta=read_json(jp)
    if meta!=anchor['me_pretraining']: raise ValueError(f'Historical ME metadata mismatch: {jp}')
    stamp=sha_file(pt)
    if not load: return None,None,stamp
    # Only load trusted, user-owned training checkpoints (torch pickle payload).
    payload=torch.load(pt,map_location='cpu',weights_only=False)
    if payload['normalizer']!=meta['normalization']: raise ValueError('Checkpoint normalizer differs from historical metadata')
    scaler=ChannelStandardizer.from_dict(payload['normalizer'])
    if scaler.to_dict()!=meta['normalization']: raise ValueError('Normalizer checksum mismatch')
    model=build_modern_model(b,64,640,160.0)
    model.load_state_dict(payload['state_dict'],strict=True)
    if model.architecture_metadata()!=meta['architecture']: raise ValueError(f'Architecture changed: {b}')
    del model
    return payload['state_dict'],scaler,stamp
