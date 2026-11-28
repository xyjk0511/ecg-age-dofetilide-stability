"""Pinned official model/preprocessing adapters. No treatment-effect code."""
from pathlib import Path
import importlib.util, sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'data/pythonlibs'))
import numpy as np
import scipy.signal as signal
import torch
import wfdb

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

prep=load_module('official_preprocessing',ROOT/'data/models/preprocessing/ecgprep/preprocess.py')
LEADS=['DI','DII','DIII','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']

def read_signal(path,trial=True):
    r=wfdb.rdrecord(str(path))
    names=[{'I':'DI','II':'DII','III':'DIII'}.get(x.upper(),x.upper()) for x in r.sig_name]
    assert len(names)==len(set(names)), 'duplicate lead names'
    assert set(names)==set(LEADS) if trial else set(names).issubset(set(LEADS))
    x=r.p_signal.T.copy()
    for j,unit in enumerate(r.units):
        if unit=='mV': pass
        elif unit in ['uV','µV']:x[j]/=1000
        elif unit=='V':x[j]*=1000
        else:raise ValueError(f'Unsupported unit: {unit}')
    assert np.isfinite(x).all(), 'nonfinite sample'
    if trial:
        assert r.fs==1000 and r.sig_len==10000,'unexpected sampling/duration'
        assert np.all(np.ptp(x,axis=1)>=0.01),'flat or near-flat lead (<0.01 mV peak-to-peak)'
        assert np.max(np.abs(x))<=20,'absolute amplitude >20 mV'
    return x,r.fs,names,r

def preprocess_lima(x,fs,names,scale=2,remove_baseline=False):
    y,_,outnames=prep.preprocess_ecg(x,int(fs),names,new_freq=400,new_len=4096,scale=scale,
                                    use_all_leads=True,remove_baseline=remove_baseline)
    assert outnames==LEADS and y.shape==(12,4096) and np.isfinite(y).all()
    return y.astype('float32')

def load_lima(device):
    import json
    folder=ROOT/'data/models/lima/weights/model'
    cfg=json.loads((folder/'config.json').read_text())
    module=load_module('lima_official_resnet',ROOT/'data/models/lima/source/resnet.py')
    model=module.ResNet1d(input_dim=(12,cfg['seq_length']),blocks_dim=list(zip(cfg['net_filter_size'],cfg['net_seq_lengh'])),
                         n_classes=1,kernel_size=cfg['kernel_size'],dropout_rate=cfg['dropout_rate'])
    # Official, checksum-verified author artifact; contains training optimizer metadata.
    ckpt=torch.load(folder/'model.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model'],strict=True)
    return model.to(device).eval()

def predict(model,x,device):
    with torch.inference_mode():return model(torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)).cpu().numpy().reshape(-1)

def configure():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return 'cuda' if torch.cuda.is_available() else 'cpu'
