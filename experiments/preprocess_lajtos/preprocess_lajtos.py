"""Deterministic, trial-local Lajtos preprocessing. Never writes to source files."""
import argparse
import csv
import hashlib
import json
import logging
import io
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy import signal

BASE=Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent/'me_mi_dataset_review_20261008'/'audit_dependencies'))
import pyxdf


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def dump_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def dump_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def scalar(info,key):
    return info[key][0]


def make_filter(cfg):
    p=cfg['filter']
    return signal.firwin(p['numtaps'],p['cutoffs_hz'],pass_zero=False,
                         fs=cfg['source_sampling_rate_hz'],window=p['window'],scale=p['scale'])


def process_buffer(eeg_uv,eog_uv,cfg,taps):
    """Input only one trial's buffered EEG/EOG, not a run or another trial."""
    fs=cfg['source_sampling_rate_hz']; dst=cfg['target_sampling_rate_hz']
    assert eeg_uv.shape==(30,11*fs) and eog_uv.shape==(2,11*fs)
    if not np.isfinite(eeg_uv).all() or not np.isfinite(eog_uv).all():
        raise ValueError('Nonfinite buffered sample')
    # The FIR's 1.65 s half-support plus the resampling filter's 0.25 s
    # half-support fit strictly inside the 2 s buffer on either side.
    temporal=signal.fftconvolve(eeg_uv,taps[None,:],mode='same',axes=-1)
    filtered_eog=signal.fftconvolve(eog_uv,taps[None,:],mode='same',axes=-1)
    referenced=temporal-temporal.mean(axis=0,keepdims=True)
    rr=cfg['resampling']
    def resample(a):
        return signal.resample_poly(a,rr['up'],rr['down'],axis=-1,window=tuple(rr['window']),padtype=rr['padtype'])
    eeg_full=resample(referenced)[:,2*dst:9*dst]
    eog_full=resample(filtered_eog)[:,2*dst:9*dst]
    if eeg_full.shape!=(30,7*dst):
        raise ValueError(f'Unexpected output shape {eeg_full.shape}')
    q={}
    for duration in (4,7):
        sl=slice(2*fs,(2+duration)*fs)
        ptp=np.ptp(referenced[:,sl],axis=-1)
        pre_ptp=np.ptp(temporal[:,sl],axis=-1)
        large=np.flatnonzero(ptp>cfg['qc']['reject_if_any_channel_post_CAR_peak_to_peak_gt_uv'])
        low=np.flatnonzero(pre_ptp<cfg['qc']['reject_if_any_channel_pre_CAR_peak_to_peak_lt_uv'])
        reasons=[]
        if len(large): reasons.append('high_eeg_ptp')
        if len(low): reasons.append('low_variation_eeg')
        q[str(duration)]=dict(accepted=not reasons,reasons=reasons,max_eeg_ptp_uv=float(ptp.max()),
            min_pre_car_ptp_uv=float(pre_ptp.min()),
            high_ptp_channels=[cfg['channel_names'][i] for i in large],
            low_variation_channels=[cfg['channel_names'][i] for i in low],
            eog_max_ptp_uv=float(np.ptp(filtered_eog[:,sl],axis=-1).max()))
    return eeg_full.astype(np.float32),eog_full.astype(np.float32),q


def load_run(path,cfg):
    text=io.StringIO(); handler=logging.StreamHandler(text)
    logger=logging.getLogger('pyxdf'); logger.addHandler(handler)
    try:
        streams,_=pyxdf.load_xdf(path,synchronize_clocks=True,dejitter_timestamps=True)
    finally:
        logger.removeHandler(handler)
    if text.getvalue().strip():
        raise ValueError('XDF reader warning: '+text.getvalue())
    eegs=[s for s in streams if scalar(s['info'],'type').upper()=='EEG']
    markers=[s for s in streams if scalar(s['info'],'name')==cfg['event_stream']]
    if len(eegs)!=1 or len(markers)!=1: raise ValueError('Ambiguous EEG/marker streams')
    eeg,mark=eegs[0],markers[0]
    chs=eeg['info']['desc'][0]['channels'][0]['channel']
    labels=[cfg['channel_aliases'].get(scalar(c,'label'),scalar(c,'label')) for c in chs]
    idx=[labels.index(ch) for ch in cfg['channel_names']]
    eog_idx=[labels.index(ch) for ch in cfg['eog_names']]
    if any(scalar(chs[i],'unit')!='microvolts' for i in idx+eog_idx):
        raise ValueError('Unexpected signal units')
    fs=float(scalar(eeg['info'],'nominal_srate'))
    if fs!=cfg['source_sampling_rate_hz']: raise ValueError('Unexpected sampling rate')
    times=eeg['time_stamps']; dt=np.diff(times)
    if not np.isfinite(eeg['time_series']).all() or np.any(dt<=0) or np.any(dt>1.5/fs):
        raise ValueError('Invalid data values or synchronized timeline')
    classes=[v[0] for v in mark['time_series']]
    if Counter(classes)!=Counter(left=10,right=10,both=10):
        raise ValueError(f'Unexpected event counts: {Counter(classes)}')
    onsets=mark['time_stamps']
    if np.min(np.diff(onsets))<11:
        raise ValueError('Buffered trials would overlap')
    data=eeg['time_series']
    return data,times,idx,eog_idx,classes,onsets,float(eeg['info']['effective_srate'])


def write_domain(out,subject,task,records,cfg,phash):
    dest=out/subject; dest.mkdir(parents=True,exist_ok=True)
    xfull=np.stack([r.pop('x_full') for r in records])
    eog=np.stack([r.pop('eog_full') for r in records])
    keep=np.array([r['accepted_4s'] for r in records],dtype=bool)
    ids=np.array([r['trial_id'] for r in records])
    y=np.array([r['label'] for r in records],dtype=np.int64)
    run_ids=np.array([r['run'] for r in records],dtype=np.int16)
    common=dict(y=y,trial_ids=ids,run_ids=run_ids,channel_names=np.array(cfg['channel_names']),
                sfreq=np.array(160.,dtype=np.float64),units=np.array('microvolts'),
                protocol_sha256=np.array(phash))
    all_dest=out/'all_trials'/subject; all_dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(all_dest/f'{task}.npz',x=xfull,eog=eog,accepted_4s=keep,
                        accepted_7s=np.array([r['accepted_7s'] for r in records],dtype=bool),**common)
    filtered={k:(v[keep] if k in ('y','trial_ids','run_ids') else v) for k,v in common.items()}
    np.savez_compressed(dest/f'{task}.npz',x=xfull[keep,:,:640],**filtered)
    dump_json(dest/f'{task}.json',dict(subject=subject,modality=task,shape=list(xfull[keep,:,:640].shape),
        channels=cfg['channel_names'],sfreq=160,units='microvolts',label_mapping=cfg['labels'],
        window_seconds=[0,4],retained=int(keep.sum()),rejected=int((~keep).sum()),original=len(records),
        retained_trial_ids=ids[keep].tolist(),protocol_sha256=phash,
        full_duration_archive=str((all_dest/f'{task}.npz').relative_to(out)),
        channel_mirror_pairs=[[cfg['channel_names'].index(a),cfg['channel_names'].index(b)] for a,b in cfg['mirror_pairs']],
        no_training_standardization_applied=True))
    return {f'{task}_input':len(records),f'{task}_retained':int(keep.sum()),f'{task}_rejected':int((~keep).sum()),
            f'{task}_left_retained':int(np.sum(keep&(y==0))),f'{task}_right_retained':int(np.sum(keep&(y==1)))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,default=BASE/'protocol_v1.json')
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--subjects',nargs='+')
    args=parser.parse_args()
    cfg=json.loads(args.protocol.read_text(encoding='utf-8'))
    source=args.raw or Path(cfg['source_root']); out=args.output or Path(cfg['output_root'])
    if out.resolve()==source.resolve() or source.resolve() in out.resolve().parents:
        raise ValueError('Output must be outside source')
    if out.exists() and any(out.iterdir()): raise ValueError(f'Output must be empty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(args.protocol,out/'protocol_freeze.json')
    phash=sha256(args.protocol)
    phash_before=phash
    shutil.copy2(source/'rawdata'/'ParticipantInformation.csv',out/'ParticipantInformation.csv')
    with (source/'rawdata'/'ParticipantInformation.csv').open(encoding='utf-8-sig',newline='') as f:
        participants={f"P{int(r['Participant ID']):03d}":r for r in csv.DictReader(f)}
    subjects=args.subjects or sorted(participants)
    taps=make_filter(cfg)
    np.save(out/'fir_coefficients.npy',taps)
    frequencies=np.array([.1,.5,1,2,4,10,20,30,39,40,45,50,60,80,100])
    _,response=signal.freqz(taps,worN=frequencies,fs=500)
    dump_json(out/'filter_response.json',dict(frequencies_hz=frequencies.tolist(),
              amplitude_db=(20*np.log10(np.maximum(np.abs(response),1e-15))).tolist()))
    manifest=[]; counts=[]; sources=[]
    start=time.monotonic()
    try:
        for n,subject in enumerate(subjects,1):
            subject_count=dict(subject=subject,handedness=participants[subject]['Handedness'],
                               amplifier=participants[subject]['Amplifier'])
            for task in ('ME','MI'):
                records=[]
                paths=sorted((source/'rawdata').glob(f'sub-{subject}_task-{task}_run-*_eeg.xdf'))
                if len(paths)!=3: raise ValueError(f'{subject}/{task}: not 3 runs')
                for path in paths:
                    digest=sha256(path)
                    data,times,idx,eog_idx,classes,onsets,eff=load_run(path,cfg)
                    run=int(path.stem.split('_run-')[1].split('_')[0])
                    for trial,(label,onset) in enumerate(zip(classes,onsets),1):
                        if label not in cfg['labels']: continue
                        near=int(np.searchsorted(times,onset)); near=min(near,len(times)-1)
                        if near>0 and abs(times[near-1]-onset)<abs(times[near]-onset): near-=1
                        lo,hi=near-1000,near+4500
                        if lo<0 or hi>len(times): raise ValueError('Incomplete 11 s buffer')
                        if trial>1 and times[lo]<=onsets[trial-2]+7:
                            raise ValueError('Buffer overlaps previous active trial')
                        if trial<len(onsets) and times[hi-1]>=onsets[trial]:
                            raise ValueError('Buffer overlaps next active trial')
                        x,eog,q=process_buffer(data[lo:hi,idx].T.astype(np.float64),
                                               data[lo:hi,eog_idx].T.astype(np.float64),cfg,taps)
                        records.append(dict(subject=subject,task=task,run=run,trial_index=trial,
                            trial_id=f'{subject}_{task}_run{run:03d}_trial{trial:02d}',
                            source_file=path.name,source_sha256=digest,label=cfg['labels'][label],label_name=label,
                            marker_lsl_s=float(onset),sample_index=near,alignment_error_ms=float(1000*(times[near]-onset)),
                            effective_srate=eff,accepted_4s=q['4']['accepted'],accepted_7s=q['7']['accepted'],
                            reject_reasons_4s=q['4']['reasons'],reject_reasons_7s=q['7']['reasons'],
                            high_ptp_channels=q['4']['high_ptp_channels'],low_variation_channels=q['4']['low_variation_channels'],
                            max_eeg_ptp_uv=q['4']['max_eeg_ptp_uv'],min_pre_car_ptp_uv=q['4']['min_pre_car_ptp_uv'],
                            eog_max_ptp_uv=q['4']['eog_max_ptp_uv'],
                            eog_flag=q['4']['eog_max_ptp_uv']>cfg['qc']['eog_peak_to_peak_flag_gt_uv'],
                            x_full=x,eog_full=eog))
                    sources.append(dict(file=path.name,bytes=path.stat().st_size,sha256=digest,subject=subject,
                                        task=task,run=run,left=classes.count('left'),right=classes.count('right'),both=classes.count('both')))
                if len(records)!=60: raise ValueError('Expected 60 binary trials before QC')
                subject_count.update(write_domain(out,subject,task,records,cfg,phash))
                manifest.extend(records)
            counts.append(subject_count)
            dump_csv(out/'subject_trial_counts.csv',counts)
            print(f"[{n}/{len(subjects)}] {subject}: ME {subject_count['ME_retained']}/60; MI {subject_count['MI_retained']}/60; elapsed={time.monotonic()-start:.1f}s",flush=True)
        if sha256(args.protocol)!=phash_before: raise RuntimeError('Protocol changed while processing')
        dump_csv(out/'trial_manifest.csv',manifest)
        dump_csv(out/'source_manifest.csv',sources)
        mirror=np.arange(30)
        for a,b in cfg['mirror_pairs']:
            i,j=cfg['channel_names'].index(a),cfg['channel_names'].index(b)
            mirror[i],mirror[j]=j,i
        dump_json(out/'channel_mapping.json',dict(channel_names=cfg['channel_names'],
            mirror_index=mirror.tolist(),pairs=cfg['mirror_pairs'],midline=cfg['midline_channels'],
            eog_names=cfg['eog_names'],auxiliary_excluded=cfg['auxiliary_excluded']))
        summaries={task:{'input':sum(c[f'{task}_input'] for c in counts),
                         'retained':sum(c[f'{task}_retained'] for c in counts),
                         'rejected':sum(c[f'{task}_rejected'] for c in counts),
                         'left_retained':sum(c[f'{task}_left_retained'] for c in counts),
                         'right_retained':sum(c[f'{task}_right_retained'] for c in counts)} for task in ('ME','MI')}
        summary=dict(status='complete',completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            protocol_id=cfg['protocol_id'],protocol_sha256=phash,script_sha256=sha256(__file__),
            source_root=str(source),output_root=str(out),subjects=len(subjects),runs=len(sources),
            software=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pyxdf=pyxdf.__version__),
            domains=summaries,rejection_reasons=dict(Counter(reason for r in manifest for reason in r['reject_reasons_4s'])),
            eog_flagged_not_automatically_rejected=sum(r['eog_flag'] for r in manifest),
            classification_results_inspected=False,
            limitations=['No ICA/ASR/interpolation or manual review; residual ocular/muscle artifacts may remain.',
                         '150 uV screen changes class counts; trial IDs and all-trial archives are retained.',
                         'All 31 subjects exported, not the original paper 28-subject cohort.',
                         'No folds, model training, calibration, or normalization were performed.'])
        dump_json(out/'processing_summary.json',summary)
        dump_json(out/'output_checksums.json',{'files':[{"path":str(p.relative_to(out)),"sha256":sha256(p),"bytes":p.stat().st_size}
            for p in sorted(out.rglob('*.npz'))]})
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    except Exception as exc:
        dump_json(out/'FAILED.json',dict(error=repr(exc),finished_subjects=len(counts),elapsed_s=time.monotonic()-start))
        raise


if __name__=='__main__':
    main()
