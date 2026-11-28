"""Discovery-only participant inference. No code path accepts replication data."""
import json,hashlib,datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats,optimize

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/derived'
TIMES=[1.5,2.,2.5,3.]

def numeric_summary(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    n=len(x);mean=float(np.mean(x));sd=float(np.std(x,ddof=1));se=sd/np.sqrt(n)
    half=float(stats.t.ppf(.975,n-1)*se)
    return {'n':n,'mean':mean,'sd':sd,'se':float(se),'ci95_low':mean-half,'ci95_high':mean+half,'ci95_halfwidth':half}

def power(n,sd,effect=5):
    crit=stats.t.ppf(.975,n-1);nc=effect*np.sqrt(n)/sd
    return float(stats.nct.cdf(-crit,n-1,nc)+stats.nct.sf(crit,n-1,nc))

def main_contrast(d,column):
    cell=d.groupby(['RANDID','EXTRT','TPT'],sort=True)[column].agg(['mean','count']).reset_index()
    rows=[]
    for subject,g in cell.groupby('RANDID'):
        row={'RANDID':int(subject)}
        complete=True
        for arm,label in [('Dofetilide','drug'),('Placebo','placebo')]:
            a=g[g.EXTRT.eq(arm)].set_index('TPT')
            required=[-.5,*TIMES]
            if not set(required).issubset(a.index) or not a.loc[required,'count'].eq(3).all():
                complete=False;break
            pre=float(a.loc[-.5,'mean']);post=float(a.loc[TIMES,'mean'].mean())
            row.update({f'{label}_pre':pre,f'{label}_post':post,f'{label}_delta':post-pre})
        if complete:
            row['D']=row['drug_delta']-row['placebo_delta'];rows.append(row)
    people=pd.DataFrame(rows)
    assert people.RANDID.is_unique
    return people,numeric_summary(people.D)

def noise_and_domain(d):
    keys=['RANDID','EXTRT','TPT']
    plac=d[d.EXTRT.eq('Placebo')].copy()
    means=plac.groupby(keys).primary.transform('mean')
    groups=plac.groupby(keys).size()
    df_replicate=int(np.sum(groups-1));sigma=float(np.sqrt(np.sum((plac.primary-means)**2)/df_replicate))
    tmean=plac.groupby(['RANDID','TPT']).primary.mean().unstack()
    assert tmean.notna().all().all()
    subject_demeaned=tmean.sub(tmean.mean(axis=1),axis=0)
    sigma_time=float(np.sqrt(np.sum(subject_demeaned.to_numpy()**2)/(tmean.shape[0]*(tmean.shape[1]-1))))
    residual=tmean.sub(tmean.mean(axis=1),axis=0).sub(tmean.mean(axis=0),axis=1)+tmean.to_numpy().mean()
    sigma_time_detrended=float(np.sqrt(np.sum(residual.to_numpy()**2)/((tmean.shape[0]-1)*(tmean.shape[1]-1))))
    base=d[d.BASELINE.eq('Y') & d.TPT.eq(-.5)].groupby(['RANDID','VISIT']).primary.mean().reset_index()
    basedemean=base.primary-base.groupby('RANDID').primary.transform('mean')
    basedf=len(base)-base.RANDID.nunique();base_sigma=float(np.sqrt(np.sum(basedemean**2)/basedf))
    placebo_delta=tmean[TIMES].mean(axis=1)-tmean[-.5]
    sigma_d_placebo=float(np.sqrt(2)*placebo_delta.std(ddof=1))
    noise={'placebo_records':len(plac),'placebo_timepoint_groups':len(groups),'replicate_residual_df':df_replicate,
           'single_record_replicate_sd':sigma,'triplicate_mean_replicate_se_assuming_independence':sigma/np.sqrt(3),
           'placebo_timepoint_mean_within_subject_sd_24h':sigma_time,
           'placebo_timepoint_mean_residual_sd_removing_shared_time_trend':sigma_time_detrended,
           'cross_period_baseline_cells':len(base),'cross_period_baseline_df':basedf,'cross_period_baseline_within_subject_sd':base_sigma,
           'placebo_delta':numeric_summary(placebo_delta),'noise_based_D_sd_assuming_independent_equal_variance_periods':sigma_d_placebo,
           'power5_from_placebo_assumption':power(tmean.shape[0],sigma_d_placebo)}
    domain=[];domain_metrics={}
    for label,pred in [('all_period_predose',base.groupby('RANDID').primary.mean()),('placebo_all_times',tmean.mean(axis=1))]:
        age=d.groupby('RANDID').AGE.first().reindex(pred.index).astype(float)
        err=pred-age
        r=stats.pearsonr(age.to_numpy(),pred.to_numpy())
        rci=r.confidence_interval(.95)
        domain_metrics[label]={'n':len(age),'age_min':float(age.min()),'age_max':float(age.max()),'age_mean':float(age.mean()),
                               'age_sd':float(age.std(ddof=1)),'predicted_mean':float(pred.mean()),'predicted_min':float(pred.min()),
                               'predicted_max':float(pred.max()),'bias':numeric_summary(err),'mae':float(np.mean(abs(err))),
                               'pearson_r':float(r.statistic),'pearson_ci95':[float(rci.low),float(rci.high)]}
        domain.extend([{'source':label,'RANDID':int(i),'age':float(age.loc[i]),'prediction':float(p),'error':float(p-age.loc[i])} for i,p in pred.items()])
    pd.DataFrame(domain).to_csv(OUT/'domain_person_means.csv',index=False)
    return noise,domain_metrics

if __name__=='__main__':
    seal=json.loads((OUT/'prereg_seal.json').read_text())
    assert hashlib.sha256((ROOT/'PREREG.md').read_bytes()).hexdigest()==seal['prereg_sha256'],'PREREG changed after freeze'
    audit=OUT/'effect_access.json'
    if not audit.exists():
        audit.write_text(json.dumps({'first_effect_computation_started':dt.datetime.now().astimezone().isoformat(),
                                    'dataset':'ecgrdvq','replication_effects_permitted':False,'prereg':seal,
                                    'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2),encoding='utf-8')
    meta=pd.read_csv(OUT/'ecgrdvq_selected.csv')
    predictions=pd.read_csv(OUT/'ecgrdvq_predictions.csv')
    assert meta.EGREFID.is_unique and predictions.EGREFID.is_unique
    d=meta.merge(predictions,on='EGREFID',how='inner',validate='one_to_one')
    assert len(d)>0
    result={'timestamp':dt.datetime.now().astimezone().isoformat(),'dataset':'ecgrdvq','primary_times':TIMES,'primary':None,'sensitivity':{}}
    for variant in ['primary','scale1','highpass']:
        people,summary=main_contrast(d,variant)
        people.to_csv(OUT/f'person_contrast_{variant}.csv',index=False)
        if variant=='primary':
            result['primary']=summary
            result['primary']['power_for_true_5_year_effect']=power(summary['n'],summary['sd'])
            result['primary']['minimum_effect_80pct_power']=float(optimize.brentq(lambda x:power(summary['n'],summary['sd'],x)-.8,1e-5,200))
        else:result['sensitivity'][variant]=summary
    result['noise'],result['domain']=noise_and_domain(d)
    eligible=meta.EXTRT.isin(['Dofetilide','Placebo']) & meta.TPT.isin([-.5,*TIMES])
    result['coverage']={'selected_records':len(meta),'predicted_records':len(d),'selected_success_fraction':len(d)/len(meta),
                        'primary_eligible_records':int(eligible.sum()),'primary_processed_records':int((d.EXTRT.isin(['Dofetilide','Placebo']) & d.TPT.isin([-.5,*TIMES])).sum()),
                        'metadata_participants':int(meta.RANDID.nunique()),'primary_participants':result['primary']['n']}
    (OUT/'analysis_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
