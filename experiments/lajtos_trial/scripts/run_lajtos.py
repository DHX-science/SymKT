"""Lajtos2023 all runs exploratory validation; frozen modern server training protocol."""
from __future__ import annotations
import argparse
import copy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'src'))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key,'1')
os.environ.setdefault('EEGMMIDB_DISABLE_NUMBA','1')
import numpy as np
from eegmmidb_within import lajtos_protocol as ep

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('check','run','summarize'))
    p.add_argument('--config',type=Path,default=ROOT/'configs/lajtos2023.json')
    p.add_argument('--data-root');p.add_argument('--output-root')
    p.add_argument('--subjects',nargs='+');p.add_argument('--backbones',nargs='+',choices=ep.BACKBONES)
    p.add_argument('--kinds',nargs='+',choices=ep.KINDS)
    p.add_argument('--fractions',nargs='+',type=float,choices=ep.FRACTIONS)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    p.add_argument('--smoke',action='store_true',help='P001 fold0, max2 epochs; isolated _smoke results')
    p.add_argument('--allow-runtime-difference',action='store_true')
    return p

def setup(args):
    if sys.flags.optimize: raise RuntimeError('Do not use python -O: split assertions must remain active')
    if sys.version_info<(3,9): raise RuntimeError('Use Python >=3.9; server uses Python 3.11 / braindecode 1.5.0')
    c=ep.read_json(args.config);ep.validate_config(c)
    for key in ('data_root','output_root'):
        value=getattr(args,key) or c[key];path=Path(value)
        c[key]=str((path if path.is_absolute() else ROOT/path).resolve())
    if args.smoke: c['output_root']+='_smoke'
    out=Path(c['output_root']);data=Path(c['data_root'])
    protected=[data,ROOT/'src',ROOT/'reference',ROOT/'configs',ROOT/'scripts']
    for original in protected:
        original=original.resolve()
        if out==original or out in original.parents or original in out.parents:
            raise ValueError(f'Output overlaps protected input/source: {original}')
    subjects=ep.expand_subjects(args.subjects)
    if args.smoke:
        if args.subjects and subjects!=['P001']: raise ValueError('Smoke uses P001 only')
        subjects=['P001']
    if args.shard_count<1 or not 0<=args.shard_index<args.shard_count: raise ValueError('Invalid shard')
    subjects=subjects[args.shard_index::args.shard_count]
    if not subjects: raise ValueError('Empty shard')
    out.mkdir(parents=True,exist_ok=True)
    for key,folder in [('_MNE_FAKE_HOME_DIR','mne'),('MPLCONFIGDIR','mpl'),('NUMBA_CACHE_DIR','numba')]:
        path=out/'runtime'/folder;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    runtime=ep.runtime();reference=ep.read_json(ROOT/'reference/server_runtime.json')
    differences={k:{'server_reference':reference.get(k),'current':v} for k,v in runtime.items() if reference.get(k)!=v}
    identity={k:v for k,v in c.items() if k not in ('data_root','output_root')}
    identity.update(code_sha256=ep.code_hash(),runtime=runtime,smoke=args.smoke)
    stamp=ep.digest(identity)
    manifest=dict(identity=identity,run_fingerprint=stamp,
        total_folds=ep.total_folds(args.smoke, kinds=c['kinds']),
        runtime_differences=differences,allow_runtime_difference=args.allow_runtime_difference,
        checkpoint_policy='All six backbones train new all_available_runs ME checkpoints, shared within subject/backbone',
        source_package='lajtos2023_v53v11_server_20261009',
        evaluation_role='exploratory_external_validation',confirmatory_claims_allowed=False)
    mp=out/'run_manifest.json'
    if args.command=='summarize':
        if not mp.exists(): raise FileNotFoundError('No run manifest; run check first')
        manifest=ep.read_json(mp)
        if any(manifest['identity'].get(k)!=v for k,v in identity.items() if k!='runtime'): raise ValueError('Code/reference changed since run')
        stamp=manifest['run_fingerprint']
        if manifest['identity']['smoke']!=args.smoke: raise ValueError('Smoke mismatch')
    else:
        if runtime['braindecode']!='1.5.0' and (not args.smoke or (args.backbones or list(ep.BACKBONES))!=['eegnet']):
            raise RuntimeError('braindecode==1.5.0 required except isolated EEGNet engineering smoke')
        if differences and not args.allow_runtime_difference:
            raise RuntimeError('Runtime differs from saved server reference: '+json.dumps(differences)+
                '\nUse the matching environment, or explicitly --allow-runtime-difference (recorded).')
        with ep.brief_lock(out/'.locks/manifest.lock'):
            if mp.exists():
                old=ep.read_json(mp)
                if old['run_fingerprint']!=stamp: raise ValueError('Output has a different code/runtime/protocol. Choose NEW output root.')
            else: ep.atomic_json(mp,manifest)
    return c,subjects,stamp,manifest

def path_for(c,method,s,f,n):
    return Path(c['output_root'])/'predictions'/method/s/f'mi_{round(f*100):03d}'/f'fold_{n}.csv'

def complete(path,signature):
    if not path.exists() or not path.with_suffix('.json').exists(): return False
    meta=ep.read_json(path.with_suffix('.json'))
    if meta.get('fold_fingerprint')!=ep.digest(signature): raise ValueError(f'Stale result: {path}')
    if meta.get('csv_sha256')!=ep.sha_file(path): raise ValueError(f'Corrupt prediction: {path}')
    return True

def worker_status(out,worker,**fields):
    ep.atomic_json(out/'workers'/(worker+'.json'),dict(pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),**fields))

def execute(args,c,subjects,stamp,manifest):
    import torch
    import pandas as pd
    from eegmmidb_within.modern_backbone_transfer import build_modern_model,fit_predict_modern,_extract_features
    from eegmmidb_within.paper_domain_transfer import fit_predict_domain_baseline
    from eegmmidb_within.paper_v53v11 import predict_v53v11
    from eegmmidb_within import private_even_confidence_residual_v34 as v34
    from eegmmidb_within.v34_orbit import orbit_kernels,source_bandwidths
    from eegmmidb_within.paper_supervision import loss_metadata
    from eegmmidb_within.deep import ChannelStandardizer
    from eegmmidb_within.randomness import derive_seed,seed_everything
    from eegmmidb_within.metrics import classification_metrics
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if args.command=='run' and not args.smoke and device.type!='cuda':
        raise ValueError('Formal run requires cuda:N; no CPU fallback')
    if device.type=='cuda':
        if device.index is None or not torch.cuda.is_available() or device.index>=torch.cuda.device_count():
            raise RuntimeError('Requested CUDA GPU unavailable')
        torch.empty(1,device=device);print('GPU:',torch.cuda.get_device_name(device),str(device),flush=True)
    bones=args.backbones or list(c['backbones']);kinds=args.kinds or list(c['kinds']);fractions=args.fractions or list(c['fractions'])
    target=(1 if args.smoke else len(subjects)*5)*len(bones)*len(kinds)*len(fractions)
    print(f'Target {target} outputs; subjects={len(subjects)}; {bones}; {kinds}; {fractions}',flush=True)
    train_config=copy.deepcopy(c)
    if args.smoke: train_config['deep_training'].update(max_epochs=2,patience=1)
    out=Path(c['output_root']);worker=f'pid{os.getpid()}_{args.device.replace(":","_")}'
    probed=set()
    try:
        for si,s in enumerate(subjects,1):
            with ep.file_lock(out/'.locks'/(s+'.lock')):
                print(f'[{si}/{len(subjects)}] VERIFY {s}',flush=True)
                me,mi,split,datahash=ep.load_subject(c,s)
                splitsha=ep.sha_file(ROOT/'reference/splits'/(s+'.json'))
                ep.atomic_json(out/'splits'/(s+'.json'),split)
                ep.atomic_json(out/'audit'/(s+'.json'),dict(subject=s,run_fingerprint=stamp,data_fingerprint=datahash,
                    split_sha256=splitsha,ME_trials=len(me.y),MI_trials=len(mi.y),session='all_available_runs',
                    input_shape=[30,640],input_unit='volt',no_repeated_preprocessing=True,
                    channels=list(ep.CHANNELS),reflection=ep.REFLECTION.tolist()))
                if args.command=='check':
                    for b in bones:
                        if b in probed: continue
                        seed_everything(derive_seed(c['split_seed'],s,91))
                        model=build_modern_model(b,30,640,160.).to(device).eval()
                        with torch.inference_mode():
                            x=torch.zeros(2,30,640,device=device);z=model.forward_features(x);logits=model(x)
                            if z.ndim!=3 or logits.shape!=(2,2) or not torch.isfinite(logits).all(): raise ValueError('Model interface mismatch')
                        ep.atomic_json(out/'audit'/('model_'+b+'.json'),dict(architecture=model.architecture_metadata(),
                            feature_shape=list(z.shape),device=str(device),runtime=ep.runtime(),no_training=True))
                        del model;probed.add(b)
                    print(f'PASS {s}: frozen inputs/splits verified; no training',flush=True);continue
                for b in bones:
                    state=None;proof=None;ckpt=None;orbit=None;latent=None;v34_orbit_cache=None
                    scaler=ChannelStandardizer.fit(me.x,c['normalization']['epsilon']) if any(k!='mi_only' for k in kinds) else None
                    if set(kinds)&set(ep.PRETRAINED):
                        worker_status(out,worker,state='ME_pretraining_or_cache',subject=s,backbone=b,device=str(device))
                        seed_everything(derive_seed(c['split_seed'],s,91))
                        state,scaler,proof=ep.me_initialization(c,train_config,s,b,me,stamp,str(device))
                        ckpt=proof['checkpoint_sha256']
                    for kind in kinds:
                        method=f'{b}_{kind}'
                        for f in fractions:
                            fk=f'mi_{round(f*100):03d}';fi=ep.FRACTIONS.index(f)
                            for fold in split['folds']:
                                n=fold['fold']
                                if args.smoke and n!=0: continue
                                cal=fold['calibration'][fk]
                                selected=np.array(cal['selected']);fit=np.array(cal['fit']);val=np.array(cal['validation']);test=np.array(fold['outer_test'])
                                seed=derive_seed(c['split_seed'],s,n,fi)
                                signature=dict(run_fingerprint=stamp,method=method,subject=s,mi_fraction=f,fold=n,seed=seed,
                                    data_fingerprint=datahash,split_sha256=splitsha,checkpoint_sha256=ckpt if kind in ep.PRETRAINED else None,
                                    selected_trial_ids=mi.trial_ids[selected].tolist(),outer_test_trial_ids=mi.trial_ids[test].tolist())
                                path=path_for(c,method,s,f,n)
                                if complete(path,signature): print(f'SKIP {s} {method} {fk} fold={n}',flush=True);continue
                                worker_status(out,worker,state='running',subject=s,method=method,fraction=f,fold=n,device=str(device))
                                print(f'RUN {s} {method} {fk} fold={n}',flush=True)
                                if kind=='v53v11':
                                    if orbit is None:
                                        model=build_modern_model(b,30,640,160.);model.load_state_dict(state,strict=True);model.to(device).eval()
                                        # Fixed eval-only transform. No MI moments fitted; query independence tested.
                                        so,se=ep.feature_pair(model,me.x,scaler,device,c['deep_training']['batch_size'])
                                        to,te=ep.feature_pair(model,mi.x,scaler,device,c['deep_training']['batch_size'])
                                        orbit=so,se,to,te;del model
                                    so,se,to,te=orbit
                                    scores,training=predict_v53v11(so,se,to[selected],te[selected],to[test],te[test],me.y,mi.y[selected])
                                    pred=(scores>=0).astype(np.int64);p1=1/(1+np.exp(-2*np.clip(scores,-350,350)))
                                    probs=np.column_stack([1-p1,p1])
                                    training.update(initialization='frozen shared all_available_runs ME checkpoint',
                                        reflection='raw channel permutation BEFORE fixed ME standardization',
                                        normalization_fit_scope='all same-subject all_available_runs ME; zero MI',
                                        calibration_fit_scope='selected MI support only; strict support LOO',
                                        probability_note='sigmoid of decision score; not validated probability calibration')
                                elif kind=='v34':
                                    if v34_orbit_cache is None:
                                        model=build_modern_model(b,30,640,160.)
                                        model.load_state_dict(state,strict=True);model.to(device).eval()
                                        with torch.inference_mode():
                                            source_odd,source_even=ep.feature_pair(
                                                model,me.x,scaler,device,c['deep_training']['batch_size'])
                                            target_odd,target_even=ep.feature_pair(
                                                model,mi.x,scaler,device,c['deep_training']['batch_size'])
                                        v34_orbit_cache=(source_odd,source_even,target_odd,target_even)
                                        del model
                                    source_odd,source_even,target_odd,target_even=v34_orbit_cache
                                    target_odd_fold=np.concatenate([target_odd[selected],target_odd[test]],axis=0)
                                    target_even_fold=np.concatenate([target_even[selected],target_even[test]],axis=0)
                                    odd_bandwidth=source_bandwidths(source_odd)
                                    even_bandwidth=source_bandwidths(source_even)
                                    ko,ke=orbit_kernels(
                                        source_odd,source_even,target_odd_fold,target_even_fold,
                                        odd_bandwidth,even_bandwidth)
                                    scores,odd_scores,even_scores,training=v34.predict(
                                        ko,ke,len(me.y),me.y,mi.y[selected],len(selected),len(test))
                                    scores=np.asarray(scores,dtype=np.float64)
                                    pred=(scores>=0.0).astype(np.int64)
                                    p1=1/(1+np.exp(-2*np.clip(scores,-350,350)))
                                    probs=np.column_stack([1-p1,p1])
                                    training.update(
                                        backbone=b,
                                        method_role='complete_v34',
                                        feature_input='frozen latent orbit odd/even maps',
                                        odd_reference_not_saved=True,
                                        shared_odd_kernel_unchanged=True,
                                        normalization_fit_scope='all same-subject all_available_runs ME; zero MI',
                                        outer_test_labels_used_for_fit=False,
                                        probability_note='sigmoid of signed V34 score; not validated probability calibration',
                                    )
                                elif kind in ('mi_only','me_finetune','me_joint','deep_coral'):
                                    probs,training=fit_predict_modern(method,me.x if kind!='mi_only' else None,me.y if kind!='mi_only' else None,
                                        mi.x[fit],mi.y[fit],mi.x[val],mi.y[val],mi.x[selected],mi.y[selected],mi.x[test],160.,
                                        train_config,seed,str(device),me_state=state if kind in ep.PRETRAINED else None,
                                        me_standardizer=scaler if kind!='mi_only' else None,epoch_selection_folds=ep.local_folds(cal))
                                    pred=np.argmax(probs,axis=1);scores=probs[:,1]
                                else:
                                    def factory(ch,t,sf):
                                        model=build_modern_model(b,ch,t,sf);model.flatten_features=lambda z:z.flatten(1)
                                        return model
                                    probs,training=fit_predict_domain_baseline('eegnet_'+kind,me.x,me.y,
                                        mi.x[fit],mi.y[fit],mi.x[val],mi.y[val],mi.x[selected],mi.y[selected],mi.x[test],160.,
                                        train_config,seed,str(device),state,scaler,ep.local_folds(cal),model_factory=factory)
                                    pred=np.argmax(probs,axis=1);scores=probs[:,1]
                                training.update(backbone=b,encoder_supervision=loss_metadata(b),
                                    inner_selection=cal['epoch_selection'],input_session='all_available_runs')
                                probs=np.asarray(probs);scores=np.asarray(scores)
                                if probs.shape!=(12,2) or not np.isfinite(probs).all() or not np.isfinite(scores).all(): raise ValueError('Invalid predictions')
                                if (probs<0).any() or (probs>1).any() or not np.allclose(probs.sum(1),1,atol=1e-6): raise ValueError('Invalid probabilities')
                                metrics=classification_metrics(mi.y[test],pred,scores)
                                frame=pd.DataFrame(dict(method=method,subject=s,mi_fraction=f,fold=n,trial_id=mi.trial_ids[test],
                                    run_id=mi.runs[test],y_true=mi.y[test],y_pred=pred,probability_0=probs[:,0],probability_1=probs[:,1],score=scores,seed=seed))
                                path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(f'.{os.getpid()}.tmp')
                                frame.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(path)
                                ep.atomic_json(path.with_suffix('.json'),dict(signature=signature,fold_fingerprint=ep.digest(signature),
                                    run_fingerprint=stamp,csv_sha256=ep.sha_file(path),training=training,metrics=metrics,
                                    smoke=args.smoke,device=str(device),runtime=ep.runtime(),confirmatory_claims_allowed=False))
                                print(f'DONE {s} {method} {fk} fold={n} acc={metrics["accuracy"]:.4f}',flush=True)
                    del state,orbit
        worker_status(out,worker,state='finished' if args.command=='run' else 'check_complete',device=str(device),subjects=subjects)
    except Exception as e:
        worker_status(out,worker,state='failed',device=str(device),error=str(e),traceback=traceback.format_exc())
        raise

def summarize(args,c,stamp,manifest):
    import pandas as pd
    from eegmmidb_within.metrics import classification_metrics,mean_confidence_interval
    out=Path(c['output_root']);accepted=[];rejected=[];groups={};splits={};inventory=ep.read_json(ROOT/'reference/input_manifest.json')
    smoke=manifest['identity']['smoke'];need=1 if smoke else 5;population=1 if smoke else 31
    selected_backbones=args.backbones or list(c['backbones'])
    selected_kinds=args.kinds or list(c['kinds'])
    selected_fractions=args.fractions or list(c['fractions'])
    selected_methods={f'{b}_{k}' for b in selected_backbones for k in selected_kinds}
    expected_folds=ep.total_folds(smoke, selected_backbones, selected_kinds, selected_fractions)
    for jp in sorted((out/'predictions').glob('*/*/mi_*/fold_*.json')):
        path=jp.with_suffix('.csv')
        try:
            m=ep.read_json(jp);s=m['signature'];method=s['method'];subject=s['subject'];f=s['mi_fraction'];n=s['fold']
            if method not in selected_methods or subject not in ep.SUBJECTS or f not in selected_fractions or n not in range(5): raise ValueError('Unregistered condition')
            if smoke and (subject!='P001' or n!=0): raise ValueError('Non-smoke output')
            if path!=path_for(c,method,subject,f,n): raise ValueError('Path mismatch')
            if s['run_fingerprint']!=stamp or m['run_fingerprint']!=stamp or m['smoke']!=smoke: raise ValueError('Stale run')
            if ep.digest(s)!=m['fold_fingerprint'] or ep.sha_file(path)!=m['csv_sha256']: raise ValueError('Checksum mismatch')
            reg=inventory['subjects'][subject]
            if s['data_fingerprint']!=ep.digest(reg) or s['split_sha256']!=reg['split_sha256']: raise ValueError('Data/split signature mismatch')
            if subject not in splits: splits[subject]=ep.read_json(ROOT/'reference/splits'/(subject+'.json'))
            split=splits[subject];fold=split['folds'][n];sel=fold['calibration'][f'mi_{round(f*100):03d}']['selected']
            ids=[split['trial_ids'][i] for i in fold['outer_test']];labels=[split['labels'][i] for i in fold['outer_test']]
            if s['selected_trial_ids']!=[split['trial_ids'][i] for i in sel] or s['outer_test_trial_ids']!=ids: raise ValueError('Support/test identity mismatch')
            frame=pd.read_csv(path)
            if frame.trial_id.tolist()!=ids or frame.y_true.tolist()!=labels or len(frame)!=12: raise ValueError('Test rows mismatch')
            for key,value in [('method',method),('subject',subject),('mi_fraction',f),('fold',n),('seed',s['seed'])]:
                if not (frame[key]==value).all(): raise ValueError('CSV condition mismatch')
            b,k=next((b,k) for b in ep.BACKBONES for k in ep.KINDS if method==f'{b}_{k}')
            if k in ep.PRETRAINED:
                proof=ep.read_json(out/'me_checkpoints'/b/subject/'provenance.json')
                if s['checkpoint_sha256']!=proof['checkpoint_sha256'] or proof['identity']['run_fingerprint']!=stamp: raise ValueError('Checkpoint identity mismatch')
            accepted.append(dict(method=method,subject=subject,mi_fraction=f,fold=n))
            groups.setdefault((method,subject,f),[]).append(frame)
        except (OSError,ValueError,KeyError,StopIteration) as e: rejected.append(dict(path=str(jp),error=str(e)))
    records=[]
    for (method,s,f),frames in groups.items():
        if len(frames)!=need: continue
        frame=pd.concat(frames,ignore_index=True)
        if frame.trial_id.nunique()!=12*need: raise ValueError('Duplicate OOF trial')
        metric=classification_metrics(frame.y_true.to_numpy(),frame.y_pred.to_numpy(),frame.score.to_numpy())
        records.append(dict(method=method,subject=s,mi_fraction=f,**metric))
    rows=[]
    for method in sorted(selected_methods):
        for f in selected_fractions:
            done=sum(r['method']==method and r['mi_fraction']==f for r in accepted)
            values=[r for r in records if r['method']==method and r['mi_fraction']==f]
            row=dict(method=method,mi_fraction=f,completed_folds=done,total_folds=population*need,
                progress_percent=100*done/(population*need),n_subjects=len(values))
            for metric in ('accuracy','balanced_accuracy','macro_f1','kappa','roc_auc'):
                if values:
                    v=np.array([r[metric] for r in values]);mean,lo,hi=mean_confidence_interval(v)
                    row.update({metric+'_mean':mean,metric+'_std':float(v.std(ddof=1)) if len(v)>1 else 0.,metric+'_ci95_low':lo,metric+'_ci95_high':hi})
            rows.append(row)
    with ep.brief_lock(out/'.locks/summary.lock'):
        dest=out/'results';dest.mkdir(parents=True,exist_ok=True)
        for name,data in [('progress',rows),('subject_metrics',records),('group_summary',[r for r in rows if r['n_subjects']])]:
            tmp=dest/f'{name}.{os.getpid()}.tmp';pd.DataFrame(data).to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(dest/(name+'.csv'))
        status=dict(completed_folds=len(accepted),total_folds=expected_folds,progress_percent=100*len(accepted)/expected_folds,
            rejected_pairs=rejected,smoke=smoke,
            experiment_complete=not smoke and len(accepted)==expected_folds and not rejected,
            smoke_complete=smoke and len(accepted)==expected_folds and not rejected,
            interim_results_not_population_conclusions=smoke or len(accepted)!=expected_folds or bool(rejected),
            statistics=('Smoke: P001 fold0 only; engineering check, not scientific results' if smoke else
                        'Pool five OOF folds within each COMPLETE subject, then equal-weight subject mean'),
            confirmatory_claims_allowed=False)
        ep.atomic_json(dest/'status.json',status)
    print(json.dumps(status,ensure_ascii=False),flush=True)
    print(pd.DataFrame(rows)[['method','mi_fraction','completed_folds','total_folds','n_subjects']+(['accuracy_mean'] if records else [])].to_string(index=False),flush=True)
    return status

def main():
    args=parser().parse_args();c,subjects,stamp,manifest=setup(args)
    if args.command=='summarize': summarize(args,c,stamp,manifest)
    else: execute(args,c,subjects,stamp,manifest)
    return 0

if __name__=='__main__': raise SystemExit(main())
