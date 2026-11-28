"""Frozen discovery inference and blinded replication technical checks only."""
import sys, json, hashlib, datetime as dt, platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from ecg_pipeline import ROOT, read_signal, preprocess_lima, load_lima, predict, configure
import torch, scipy, wfdb

OUT=ROOT/'data/derived'
VARIANTS={'primary':(2,False),'scale1':(1,False),'highpass':(2,True)}

def verify_prereg():
    seal=json.loads((OUT/'prereg_seal.json').read_text())
    assert hashlib.sha256((ROOT/'PREREG.md').read_bytes()).hexdigest()==seal['prereg_sha256'],'PREREG changed after freeze'
    return seal

def published_checksums(ds):
    result={}
    for line in (ROOT/f'data/raw/{ds}/SHA256SUMS.txt').read_text().splitlines():
        sha,name=line.split(maxsplit=1);result[name.lstrip('*').removeprefix('./')]=sha
    return result

def process(item):
    ds,row,checks=item
    record=f'raw/{row.RANDID}/{row.EGREFID}'
    path=ROOT/f'data/raw/{ds}/{record}'
    audit={'EGREFID':row.EGREFID,'ok':False,'reason':''}
    try:
        for ext in ['hea','dat']:
            rel=f'{record}.{ext}'
            assert hashlib.sha256((ROOT/f'data/raw/{ds}/{rel}').read_bytes()).hexdigest()==checks[rel],f'published checksum mismatch: {ext}'
        x,fs,names,r=read_signal(path)
        # Independent int16 -> physical mV probe; catches baseline/gain mistakes.
        digital=np.fromfile(path.with_suffix('.dat'),dtype='<i2').reshape(r.sig_len,r.n_sig)
        assert len(set(r.fmt))==1 and r.fmt[0]=='16'
        physical=(digital.astype('float64')-np.array(r.baseline))/np.array(r.adc_gain)
        unit_factor=np.array([1. if u=='mV' else .001 if u in ['uV','µV'] else 1000. for u in r.units])
        manual_error=float(np.max(abs(physical*unit_factor-x.T)))
        assert manual_error<1e-10,'manual decoder differs from WFDB'
        sums=digital.astype(np.int64).sum(axis=0)%65536
        assert np.array_equal(sums,np.array(r.checksum)%65536),'WFDB signal checksum mismatch'
        ys={name:preprocess_lima(x,fs,names,scale,high) for name,(scale,high) in VARIANTS.items()}
        audit.update(ok=True,fs=fs,samples=r.sig_len,lead_order='|'.join(r.sig_name),units='|'.join(r.units),
                     min_ptp_mV=float(np.min(np.ptp(x,axis=1))),max_abs_mV=float(np.max(abs(x))),
                     manual_decoder_max_error=manual_error)
        return audit,ys
    except Exception as exc:
        audit['reason']=str(exc);return audit,None

def run_discovery(model,device):
    ds='ecgrdvq';d=pd.read_csv(OUT/f'{ds}_selected.csv')
    checks=published_checksums(ds)
    audits=[];buffers={k:[] for k in VARIANTS};good=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index,(audit,ys) in enumerate(pool.map(process,[(ds,row,checks) for row in d.itertuples()]),1):
            audits.append(audit)
            if ys is not None:
                good.append(audit['EGREFID'])
                for k in VARIANTS:buffers[k].append(ys[k])
            if index%200==0:print('preprocess',index,'/',len(d),flush=True)
    pd.DataFrame(audits).to_csv(OUT/'ecgrdvq_qc.csv',index=False)
    values={}
    for variant,x in buffers.items():
        preds=[]
        for start in range(0,len(x),32):preds.extend(predict(model,x[start:start+32],device).tolist())
        values[variant]=preds
        assert np.isfinite(preds).all()
    result=pd.DataFrame({'EGREFID':good,**values})
    result.to_csv(OUT/'ecgrdvq_predictions.csv',index=False)
    # Official evaluate.py receives exactly these frozen preprocessed inputs.
    import h5py
    with h5py.File(OUT/'official_evaluate_probe.h5','w') as f:
        f.create_dataset('tracings',data=np.array(buffers['primary'][:8]).transpose(0,2,1))
    result.head(8).to_csv(OUT/'official_evaluate_probe_expected.csv',index=False)
    summary={'selected':len(d),'processed':len(result),'failed':len(d)-len(result),
             'manual_decoder_max_error':max(a.get('manual_decoder_max_error',0) for a in audits)}
    return summary

def run_locked_technical(model,device):
    ds='ecgdmmld';d=pd.read_csv(OUT/f'{ds}_selected.csv')
    checks=published_checksums(ds)
    n_ok=0;n_finite=0;failures=[]
    # No predicted values, participant-linked QC, treatment summaries, or effects are written.
    for row in d.itertuples():
        audit,ys=process((ds,row,checks))
        if ys is None:failures.append(audit['reason']);continue
        n_ok+=1
        prediction=predict(model,[ys['primary']],device)
        n_finite+=int(np.isfinite(prediction).all())
        del prediction
    summary={'selected_without_treatment_or_time':len(d),'participants_sampled':int(d.RANDID.nunique()),
             'processed':n_ok,'finite_output_records':n_finite,'failure_reasons':failures,
             'predictions_saved':False,'treatment_effects_computed':False}
    (OUT/'ecgdmmld_technical_LOCKED.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    seal=verify_prereg()
    reproduction=json.loads((OUT/'model_reproduction.json').read_text())
    assert reproduction.get('lima_validation_max_absolute_error',float('inf'))<0.02,'Author golden-output reproduction must pass before trial inference'
    device=configure();model=load_lima(device)
    report={'started':dt.datetime.now().astimezone().isoformat(),'prereg':seal,'device':device,
            'gpu':torch.cuda.get_device_name() if device=='cuda' else None,
            'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'torch':torch.__version__,'wfdb':wfdb.__version__}}
    report['discovery']=run_discovery(model,device)
    report['replication_technical_only']=run_locked_technical(model,device)
    report['finished']=dt.datetime.now().astimezone().isoformat()
    (OUT/'inference_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
