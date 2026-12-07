"""Cross-run EEGNet benchmark: complete V34 plus registered baselines.

Each episode holds out one complete MI run. ME is R03/R07/R11. Target
support is selected only from the other two MI runs. The held-out run is
never used for normalization, validation, hyperparameter selection, fitting,
or statistics.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
from typing import Any
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]; SRC=PACKAGE/'src'; RUNTIME=PACKAGE/'runtime'; REFERENCE=PACKAGE/'reference'/'cross_run_splits'
# The frozen EEGNet checkpoint uses the Braindecode 0.8.1 parameter layout.
# The bundled EEGNet compatibility model preserves the checkpoint parameter layout.
sys.path.insert(0,str(PACKAGE/'src_runtime')); sys.path.insert(0,str(SRC))
os.environ.setdefault('EEGMMIDB_DISABLE_NUMBA','1'); os.environ.setdefault('OPENBLAS_NUM_THREADS','1'); os.environ.setdefault('MKL_NUM_THREADS','1'); os.environ.setdefault('MPLCONFIGDIR',str(RUNTIME/'mpl')); os.environ.setdefault('_MNE_FAKE_HOME_DIR',str(RUNTIME/'mne')); os.environ.setdefault('NUMBA_CACHE_DIR',str(RUNTIME/'numba')); os.environ.setdefault('TMP',str(RUNTIME/'tmp')); os.environ.setdefault('TEMP',str(RUNTIME/'tmp'))
for q in (RUNTIME/'mpl',RUNTIME/'mne',RUNTIME/'numba',RUNTIME/'tmp'): q.mkdir(parents=True,exist_ok=True)
import pandas as pd
import torch
import orbit_core as core
from eegmmidb_within import private_even_confidence_residual_v34 as v34
from eegmmidb_within.config import expected_subjects
from eegmmidb_within.data import load_trials
from eegmmidb_within.deep import ChannelStandardizer, fit_predict_deep, predict_probabilities
from eegmmidb_within.domain_baselines import fit_predict_domain_baseline
from eegmmidb_within.hesd import validate_eegmmidb_channel_order
from eegmmidb_within.metrics import bh_fdr_adjust, classification_metrics, paired_wilcoxon_summary

PROTOCOL='1.0.0-modern-backbones-sacre-cal-cross-run-v2'; ME_RUNS=('R03','R07','R11'); MI_RUNS=('R04','R08','R12'); FRACTIONS=(0.2,0.4,0.6,0.8,1.0)
METHODS=('eegnet_v53_private_even_v34','eegnet_me_finetune','eegnet_me_joint','eegnet_dann','eegnet_deep_coral','eegnet_cdan','eegnet_ea','eegnet_mi_only')
METHOD_SEED_OFFSETS={'eegnet_me_finetune':101,'eegnet_me_joint':202,'eegnet_dann':303,'eegnet_deep_coral':404,'eegnet_cdan':505,'eegnet_ea':606,'eegnet_mi_only':707}
TOTAL_SUBJECTS=104; OUTER_FOLDS=3

def sha256_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def write_json(path:Path,value:dict[str,Any])->None:
 path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+'.tmp'); t.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8'); t.replace(path)
def fraction_key(v:float)->str: return f'mi_{int(round(float(v)*100)):03d}'
def parse_subjects(values:list[str]|None,config:dict[str,Any])->list[str]:
 reg=expected_subjects(config)
 if not values:return reg
 selected=set()
 for raw in values:
  t=str(raw).upper()
  if '-' in t:
   a,b=t.split('-',1); selected.update(f'S{i:03d}' for i in range(int(a.removeprefix('S')),int(b.removeprefix('S'))+1))
  else:selected.add(f'S{int(t.removeprefix("S")):03d}')
 bad=selected-set(reg)
 if bad:raise ValueError(f'Unknown or excluded subjects: {sorted(bad)}')
 return [s for s in reg if s in selected]
def load_protocol(path:Path,data_root:Path)->dict[str,Any]:
 c=json.loads(path.read_text(encoding='utf-8')); c['data_root']=str(data_root)
 if c.get('protocol_version')!=PROTOCOL:raise RuntimeError(f'Unexpected protocol_version: {c.get("protocol_version")!r}')
 if tuple(c.get('runs',{}).get('ME',()))!=ME_RUNS or tuple(c.get('runs',{}).get('MI',()))!=MI_RUNS:raise RuntimeError('Run registry drifted')
 if int(c.get('sampling_rate'))!=160 or int(c.get('input_samples'))!=640:raise RuntimeError('Sampling protocol drifted')
 if tuple(float(x) for x in c.get('mi_fractions',()))!=FRACTIONS:raise RuntimeError('MI fractions drifted')
 if tuple(c.get('methods',()))!=METHODS:raise RuntimeError('Method registry drifted')
 return c
def load_reference_split(subject:str):
 path=REFERENCE/f'{subject}.json'
 if not path.is_file():raise FileNotFoundError(f'Missing frozen cross-run split: {path}')
 doc=json.loads(path.read_text(encoding='utf-8'))
 if doc.get('protocol_version')!=PROTOCOL or doc.get('subject')!=subject:raise RuntimeError(f'Cross-run reference manifest mismatch: {subject}')
 return doc,sha256_file(path)
def reference_indices(doc,mi,fold:int,fraction:float):
 if doc.get('mi_trial_ids')!=mi.trial_ids.astype(str).tolist() or doc.get('mi_labels')!=mi.y.astype(int).tolist() or doc.get('mi_runs')!=mi.runs.astype(str).tolist():raise RuntimeError(f'MI identity mismatch: {doc.get("subject")}')
 spec=next((x for x in doc.get('folds',[]) if int(x.get('fold',-1))==int(fold)),None)
 if spec is None:raise RuntimeError(f'Missing held-out fold {fold}: {doc.get("subject")}')
 key=fraction_key(fraction); fs=spec.get('fractions',{}).get(key)
 if fs is None:raise RuntimeError(f'Missing fraction {key}: {doc.get("subject")}')
 positions={str(t):i for i,t in enumerate(mi.trial_ids.astype(str).tolist())}
 support=np.asarray([positions[str(t)] for t in fs['selected_trial_ids']],dtype=np.int64); test=np.asarray([positions[str(t)] for t in spec['outer_test_trial_ids']],dtype=np.int64)
 fit=np.asarray([positions[str(t)] for t in fs['inner_fit_trial_ids']],dtype=np.int64); val=np.asarray([positions[str(t)] for t in fs['inner_validation_trial_ids']],dtype=np.int64)
 heldout=str(spec['heldout_run'])
 if np.intersect1d(support,test).size or np.intersect1d(fit,val).size or set(fit)|set(val)!=set(support) or not np.all(mi.runs[test].astype(str)==heldout) or np.any(mi.runs[support].astype(str)==heldout):raise RuntimeError(f'Cross-run leakage: {doc.get("subject")} {heldout} {key}')
 # Manifest fit/validation IDs are global MI indices. Training receives arrays
 # indexed by the selected support set, so convert them to support-local IDs.
 support_local={int(global_index):local_index for local_index,global_index in enumerate(support.tolist())}
 try:
  fit_local=np.asarray([support_local[int(index)] for index in fit],dtype=np.int64)
  val_local=np.asarray([support_local[int(index)] for index in val],dtype=np.int64)
 except KeyError as error:
  raise RuntimeError(f'Inner split is not contained in support: {doc.get("subject")} {heldout} {key}') from error
 return support,test,fit_local,val_local,fs.get('support_counts',{}),int(fs.get('selection_seed',0)),heldout
def checkpoint_candidates(root:Path,subject:str):
 return [(root/f'{subject}.pt',root/f'{subject}.json'),(root/'me_pretraining'/'eegnet'/f'{subject}.pt',root/'me_pretraining'/'eegnet'/f'{subject}.json'),(root/'me_checkpoints'/'eegnet'/subject/f'{subject}.pt',root/'me_checkpoints'/'eegnet'/subject/f'{subject}.json'),(root/'new_me'/'eegnet'/subject/f'{subject}.pt',root/'new_me'/'eegnet'/subject/f'{subject}.json'),(root/'eegnet'/subject/f'{subject}.pt',root/'eegnet'/subject/f'{subject}.json')]
def find_checkpoint(root:Path,subject:str):
 for pt,meta in checkpoint_candidates(root,subject):
  if pt.is_file():return pt,meta if meta.is_file() else None
 raise FileNotFoundError(f'No EEGNet checkpoint for {subject}; checked: '+', '.join(str(p) for p,_ in checkpoint_candidates(root,subject)))
def load_frozen_checkpoint(root:Path,subject:str,me_x:np.ndarray):
 pt,mp=find_checkpoint(root,subject); meta=json.loads(mp.read_text(encoding='utf-8')) if mp else None; payload=torch.load(pt,map_location='cpu',weights_only=False)
 if isinstance(payload,dict) and isinstance(payload.get('state_dict'),dict):state=payload['state_dict'];norm=payload.get('normalizer')
 elif isinstance(payload,dict) and isinstance(payload.get('model_state_dict'),dict):state=payload['model_state_dict'];norm=payload.get('normalizer')
 elif isinstance(payload,dict) and all(torch.is_tensor(v) for v in payload.values()):state=payload;norm=None
 else:raise RuntimeError(f'Unsupported checkpoint payload: {pt}')
 if norm is None and meta:norm=meta.get('normalization');norm=norm.get('final') if isinstance(norm,dict) and isinstance(norm.get('final'),dict) else norm
 if not isinstance(norm,dict):raise RuntimeError(f'Checkpoint lacks normalization metadata: {pt}')
 if meta and meta.get('data_sha256'):
  d=hashlib.sha256(np.ascontiguousarray(me_x,dtype='<f4').tobytes()).hexdigest()
  if d!=meta['data_sha256']:raise RuntimeError(f'ME checkpoint/data mismatch: {subject}')
 plain={str(k).removeprefix('network.'):v for k,v in state.items()}; core_state={f'network.{k}':v for k,v in plain.items()}
 return plain,core_state,ChannelStandardizer.from_dict(norm),sha256_file(pt)
def fold_output(root:Path,method:str,subject:str,fraction:float,fold:int)->Path:return root/'predictions'/method/subject/fraction_key(fraction)/f'fold_{fold}.csv'
def fold_complete(root:Path,subject:str,fraction:float,fold:int,script_hash:str)->bool:
 paths=[fold_output(root,m,subject,fraction,fold) for m in METHODS]
 return all(p.is_file() and p.with_suffix('.json').is_file() and json.loads(p.with_suffix('.json').read_text(encoding='utf-8')).get('script_sha256')==script_hash for p in paths)
def write_fold(path:Path,frame:pd.DataFrame,meta:dict[str,Any])->None:
 path.parent.mkdir(parents=True,exist_ok=True);t=path.with_suffix('.csv.tmp');frame.to_csv(t,index=False,encoding='utf-8-sig');t.replace(path);write_json(path.with_suffix('.json'),meta)
def build_training_config(config):return config
def run_subject(subject,config,checkpoint_root:Path,output_root:Path,fractions,folds,device,script_hash):
 me=load_trials(config,subject,'ME');mi=load_trials(config,subject,'MI');validate_eegmmidb_channel_order(me.ch_names);validate_eegmmidb_channel_order(mi.ch_names)
 reference,reference_hash=load_reference_split(subject);plain_state,core_state,scaler,checkpoint_hash=load_frozen_checkpoint(checkpoint_root,subject,me.x)
 model=core.ExactEEGNetAdapter(me.x.shape[1],me.x.shape[2],me.sfreq);model.load_state_dict(core_state,strict=True);model.to(device).eval();reflect=np.asarray(core.reflection_index(),dtype=np.int64)
 if not np.array_equal(reflect[reflect],np.arange(len(reflect))):raise RuntimeError('Reflection mapping is not involutive')
 batch=int(config['batch_size']);_,source_odd,source_even=core.orbit_features(model,me.x,scaler,reflect,device,batch);_,target_odd,target_even=core.orbit_features(model,mi.x,scaler,reflect,device,batch);del model
 odd_bw=core.source_bandwidths(source_odd);even_bw=core.source_bandwidths(source_even);n_source=len(me.y)
 for fraction in fractions:
  for fold in folds:
   heldout=MI_RUNS[int(fold)]
   if fold_complete(output_root,subject,float(fraction),int(fold),script_hash):continue
   support,test,fit_local,val_local,counts,selection_seed,heldout_ref=reference_indices(reference,mi,int(fold),float(fraction))
   if heldout_ref!=heldout:raise RuntimeError(f'Reference held-out run mismatch: {subject} fold={fold}')
   # V34 uses the same frozen support and never sees the held-out run.
   combined=np.concatenate([support,test]);ko,ke=core.orbit_kernels(source_odd,source_even,target_odd[combined],target_even[combined],odd_bw,even_bw);query=np.arange(len(support),len(combined),dtype=np.int64);support_local=np.arange(len(support),dtype=np.int64);target_labels=np.concatenate([mi.y[support],np.zeros(len(test),dtype=np.int64)])
   odd_scores=core.multitask_scores(ko,np.zeros_like(ke),n_source,me.y,target_labels,support_local,query);v34_scores,returned_odd,even_scores,meta_v34=v34.predict(ko,ke,n_source,me.y,mi.y[support],len(support),len(test))
   if not np.allclose(odd_scores,returned_odd,rtol=1e-7,atol=1e-9):raise RuntimeError('V34 odd component diverged')
   predictions={'eegnet_v53_private_even_v34':(np.asarray(v34_scores),{'method_role':'complete_v34','v34_metadata':meta_v34,'odd_query_scores':np.asarray(returned_odd).tolist(),'even_residual_scores':np.asarray(even_scores).tolist()})}
   x_support=mi.x[support];y_support=mi.y[support];x_test=mi.x[test]; y_test=mi.y[test]; x_fit=mi.x[support[fit_local]];y_fit=mi.y[support[fit_local]];x_val=mi.x[support[val_local]];y_val=mi.y[support[val_local]]; inner=[(fit_local,val_local)]
   seed=int(config['training_seed'])+int(subject[1:])*100000+int(fold)*1000+int(round(float(fraction)*100))
   if 'eegnet_me_finetune' in METHODS:
    p,md=fit_predict_deep('eegnet',x_fit,y_fit,x_val,y_val,x_support,y_support,x_test,mi.sfreq,config,seed,str(device),initial_state=plain_state,source_standardizer=scaler,learning_rate=float(config['deep_training']['finetune_learning_rate']),epoch_selection_folds=inner);predictions['eegnet_me_finetune']=(p[:,1]*2-1,{'method_role':'me_finetune','training_metadata':md})
   if 'eegnet_mi_only' in METHODS:
     p,md=fit_predict_deep('eegnet',x_fit,y_fit,x_val,y_val,x_support,y_support,x_test,mi.sfreq,config,seed+METHOD_SEED_OFFSETS['eegnet_mi_only'],str(device),initial_state=None,source_standardizer=None,learning_rate=float(config['deep_training']['learning_rate']),epoch_selection_folds=inner);predictions['eegnet_mi_only']=(p[:,1]*2-1,{'method_role':'mi_only','training_metadata':md})
   for method,domain_name,init in [('eegnet_me_joint','eegnet_me_joint',None),('eegnet_dann','eegnet_dann',plain_state),('eegnet_deep_coral','eegnet_deep_coral',plain_state),('eegnet_cdan','eegnet_cdan',plain_state),('eegnet_ea','eegnet_ea',None)]:
     p,md=fit_predict_domain_baseline(domain_name,me.x,me.y,x_fit,y_fit,x_val,y_val,x_support,y_support,x_test,mi.sfreq,config,seed+METHOD_SEED_OFFSETS[method],str(device),init,scaler,epoch_selection_folds=inner);predictions[method]=(p[:,1]*2-1,{'method_role':method.removeprefix('eegnet_'),'training_metadata':md})
   for method,(scores,extra) in predictions.items():
    y_pred=(scores>=0).astype(np.int64);metrics=classification_metrics(y_test,y_pred,scores);frame=pd.DataFrame({'method':method,'subject':subject,'mi_fraction':float(fraction),'fold':int(fold),'heldout_run':heldout,'adaptation_runs':','.join(r for r in MI_RUNS if r!=heldout),'trial_id':mi.trial_ids[test].astype(str),'run':mi.runs[test].astype(str),'y_true':y_test,'y_pred':y_pred,'score':scores})
    meta={'method':method,'subject':subject,'mi_fraction':float(fraction),'fold':int(fold),'heldout_run':heldout,'adaptation_runs':[r for r in MI_RUNS if r!=heldout],'support_selection_seed':selection_seed,'support_counts':counts,'support_count':int(len(support)),'inner_fit_count':int(len(fit_local)),'inner_validation_count':int(len(val_local)),'outer_test_count':int(len(test)),'support_trial_ids':mi.trial_ids[support].tolist(),'inner_fit_trial_ids':mi.trial_ids[support[fit_local]].tolist(),'inner_validation_trial_ids':mi.trial_ids[support[val_local]].tolist(),'outer_test_trial_ids':mi.trial_ids[test].tolist(),'protocol_version':config['protocol_version'],'reference_split_sha256':reference_hash,'checkpoint_sha256':checkpoint_hash,'script_sha256':script_hash,'outer_test_labels_used_for_fitting':False,'outer_test_features_used_for_statistics':False,'outer_test_used_for_model_selection':False,'device':str(device),**extra,**metrics}
    write_fold(fold_output(output_root,method,subject,float(fraction),int(fold)),frame,meta)
   print(f'{subject} heldout={heldout} {fraction_key(fraction)} support={len(support)} test={len(test)} methods={len(predictions)}',flush=True)
def collect_frames(root:Path):
 frames=[]
 for m in METHODS:
  q=root/'predictions'/m
  if q.is_dir():
   for p in q.rglob('fold_*.csv'):
    try:frames.append(pd.read_csv(p))
    except Exception:pass
 return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
def _reference_total_rows() -> int:
 total=0
 for path in sorted(REFERENCE.glob('S*.json')):
  doc=json.loads(path.read_text(encoding='utf-8'))
  total += sum(len(spec['outer_test_trial_ids']) for spec in doc['folds'])
 return total * len(FRACTIONS) * len(METHODS)

def _bootstrap_mean_ci(values:np.ndarray,seed:int=20261102,resamples:int=10000)->tuple[float,float]:
 values=np.asarray(values,dtype=float); values=values[np.isfinite(values)]
 if len(values)==0:return float('nan'),float('nan')
 if len(values)==1:return float(values[0]),float(values[0])
 rng=np.random.default_rng(seed); means=np.empty(resamples,dtype=float)
 for i in range(resamples): means[i]=rng.choice(values,size=len(values),replace=True).mean()
 return float(np.quantile(means,0.025)),float(np.quantile(means,0.975))

def summarize(root:Path):
 df=collect_frames(root);results=root/'results';results.mkdir(parents=True,exist_ok=True);total=TOTAL_SUBJECTS*len(FRACTIONS)*OUTER_FOLDS*len(METHODS);total_rows=_reference_total_rows()
 status={'method_family':'eegnet_cross_run_full_v34_plus_baselines','methods':list(METHODS),'completed_prediction_rows':int(len(df)),'total_prediction_rows':int(total_rows),'completed_episode_outputs':int(len(df.drop_duplicates(['method','subject','mi_fraction','fold'])) if not df.empty else 0),'total_episode_outputs':int(total),'confirmatory_claims_allowed':False,'outer_unit':'held-out complete MI run'}
 if df.empty:write_json(results/'status.json',status);print(json.dumps(status,ensure_ascii=False));return
 df.to_csv(results/'fold_metrics.csv',index=False,encoding='utf-8-sig'); rows=[]
 for (m,s,f),g in df.groupby(['method','subject','mi_fraction']):rows.append({'method':m,'subject':s,'mi_fraction':f,**classification_metrics(g.y_true.to_numpy(),g.y_pred.to_numpy(),g.score.to_numpy())})
 sub=pd.DataFrame(rows);sub.to_csv(results/'subject_metrics.csv',index=False,encoding='utf-8-sig');run_summary=df.groupby(['method','mi_fraction','heldout_run'],as_index=False).agg(accuracy=('y_pred',lambda x:float(np.mean(x==df.loc[x.index,'y_true']))),n_trials=('y_true','size'));run_summary.to_csv(results/'run_summary.csv',index=False,encoding='utf-8-sig');summary=sub.groupby(['method','mi_fraction'],as_index=False)[['accuracy','balanced_accuracy','macro_f1','kappa','roc_auc']].agg(['mean','std']);summary.columns=['_'.join(c).strip('_') if isinstance(c,tuple) else c for c in summary.columns];summary.to_csv(results/'group_summary.csv',index=False,encoding='utf-8-sig')
 paired=[]
 for fraction in FRACTIONS:
  pivot=sub[sub['mi_fraction'].astype(float)==float(fraction)].pivot(index='subject',columns='method',values='accuracy')
  if 'eegnet_v53_private_even_v34' not in pivot.columns: continue
  pending=[]
  for method in METHODS:
   if method=='eegnet_v53_private_even_v34' or method not in pivot.columns: continue
   pair=pivot[['eegnet_v53_private_even_v34',method]].dropna()
   if len(pair)<2: continue
   v34=pair['eegnet_v53_private_even_v34'].to_numpy(dtype=float); other=pair[method].to_numpy(dtype=float); diff=other-v34
   test=paired_wilcoxon_summary(other,v34)
   low,high=_bootstrap_mean_ci(diff,seed=20261102+int(round(float(fraction)*1000))+METHOD_SEED_OFFSETS.get(method,0))
   pending.append({'mi_fraction':float(fraction),'baseline':'eegnet_v53_private_even_v34','method':method,'n_subjects':int(len(diff)),'mean_accuracy_difference':float(diff.mean()),'median_accuracy_difference':float(np.median(diff)),'bootstrap_ci95_low':low,'bootstrap_ci95_high':high,'win_rate':float(np.mean(diff>0)),'p_raw':float(test['p_raw']),'wilcoxon_statistic':float(test['wilcoxon_statistic']),'rank_biserial':float(test['rank_biserial'])})
  paired.extend(pending)
 if paired:
  adjusted=bh_fdr_adjust(np.asarray([x['p_raw'] for x in paired],dtype=float))
  for row,p in zip(paired,adjusted): row['q_bh_fdr_global']=float(p)
  pd.DataFrame(paired).sort_values(['mi_fraction','method']).to_csv(results/'paired_vs_v34.csv',index=False,encoding='utf-8-sig')
 status['group_summary']=summary.to_dict(orient='records');status['paired_comparison']='paired_vs_v34.csv';write_json(results/'status.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
def check(args,config,subjects,fractions,folds):
 for s in subjects:
  me=load_trials(config,s,'ME');mi=load_trials(config,s,'MI');validate_eegmmidb_channel_order(me.ch_names);validate_eegmmidb_channel_order(mi.ch_names);ref,_=load_reference_split(s);_,core_state,scaler,h=load_frozen_checkpoint(args.checkpoint_root,s,me.x)
  model=core.ExactEEGNetAdapter(me.x.shape[1],me.x.shape[2],me.sfreq);model.load_state_dict(core_state,strict=True);del model
  if len(scaler.mean_uv)!=me.x.shape[1]:raise RuntimeError(f'Checkpoint channel mismatch: {s}')
  for fold in folds:
   for fraction in fractions:reference_indices(ref,mi,int(fold),float(fraction))
  print(f'PASS {s}: cross-run splits, support/validation partitions, and EEGNet checkpoint verified; no training',flush=True)
 print(json.dumps({'checked_subjects':len(subjects),'subjects':subjects,'fractions':fractions,'heldout_folds':folds,'methods':METHODS,'smoke':args.smoke},ensure_ascii=False),flush=True)
def parser():
 p=argparse.ArgumentParser();p.add_argument('action',choices=('check','run','summarize'));p.add_argument('--config',type=Path,default=PACKAGE/'configs'/'cross_run_v34_server.json');p.add_argument('--data-root',type=Path);p.add_argument('--checkpoint-root',type=Path);p.add_argument('--output-root',type=Path,default=PACKAGE/'artifacts'/'cross_run_v34_full');p.add_argument('--device',default='cuda:0');p.add_argument('--subjects',nargs='*');p.add_argument('--fractions',type=float,nargs='+',default=list(FRACTIONS));p.add_argument('--folds',type=int,nargs='+',default=list(range(OUTER_FOLDS)));p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1);p.add_argument('--smoke',action='store_true');return p
def main():
 a=parser().parse_args()
 if a.action=='summarize':summarize(a.output_root);return 0
 if a.data_root is None or a.checkpoint_root is None:raise ValueError('check/run require --data-root and --checkpoint-root')
 c=load_protocol(a.config,a.data_root);subs=parse_subjects(a.subjects,c);subs=[s for i,s in enumerate(subs) if i%a.shard_count==a.shard_index];frac=tuple(float(x) for x in a.fractions);folds=tuple(int(x) for x in a.folds)
 if not set(frac)<=set(FRACTIONS) or len(set(frac))!=len(frac):raise ValueError(f'Fractions must be in {FRACTIONS}')
 if not set(folds)<=set(range(OUTER_FOLDS)):raise ValueError('folds must be 0,1,2')
 if a.smoke:subs,frac,folds=subs[:1],frac[:1],folds[:1]
 if not subs:raise RuntimeError('No subjects assigned to this shard')
 sh=sha256_file(Path(__file__));print(json.dumps({'action':a.action,'protocol_version':c['protocol_version'],'method_family':'eegnet_cross_run_full_v34_plus_baselines','device':a.device,'subjects':len(subs),'fractions':frac,'heldout_runs':[MI_RUNS[i] for i in folds],'methods':METHODS,'shard':f'{a.shard_index}/{a.shard_count}','total_episode_outputs':len(subs)*len(frac)*len(folds)*len(METHODS),'confirmatory_claims_allowed':False},ensure_ascii=False),flush=True)
 if a.action=='check':check(a,c,subs,frac,folds);return 0
 if not a.smoke and (not torch.cuda.is_available() or not a.device.startswith('cuda:')):raise RuntimeError('Formal run requires explicit CUDA device')
 dev=torch.device(a.device)
 for i,s in enumerate(subs,1):print(f'[{i}/{len(subs)}] RUN {s}',flush=True);run_subject(s,c,a.checkpoint_root,a.output_root,frac,folds,dev,sh);summarize(a.output_root)
 summarize(a.output_root);return 0
if __name__=='__main__':raise SystemExit(main())
