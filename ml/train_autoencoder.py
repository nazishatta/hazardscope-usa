"""Local, CPU-only reconstruction experiment. Run from final-project root.
No network access, no existing artifact replacement, no Git operations.
"""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

EXPECTED = 'd71210cfa4efda3f9e91cab7d75a1e3091113fb245d7b9c738d9eeb391e31797'
SEEDS = (42, 43, 44, 45, 46)

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2,8), nn.Tanh(), nn.Linear(8,1))
        self.decoder = nn.Sequential(nn.Linear(1,8), nn.Tanh(), nn.Linear(8,2))
    def forward(self,x):
        return self.decoder(self.encoder(x))

def experiment(df, out, epochs=100):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df = df.copy().sort_values(['time','id']).reset_index(drop=True)
    t = pd.to_datetime(df.time, utc=True, format='ISO8601', errors='raise')
    assert not t.isna().any() and df.id.notna().all() and df.id.is_unique
    assert t.ge(pd.Timestamp('2018-01-01',tz='UTC')).all() and t.lt(pd.Timestamp('2025-01-01',tz='UTC')).all()
    x = np.column_stack([df.magnitude.astype(float), np.log1p(np.maximum(df.depth_km.astype(float),0))])
    assert np.isfinite(x).all()
    fit = (t < pd.Timestamp('2022-01-01',tz='UTC')).to_numpy()
    dev = (t < pd.Timestamp('2023-01-01',tz='UTC')).to_numpy()
    val = dev & ~fit
    test = ~dev
    assert min(fit.sum(),val.sum(),test.sum()) > 0
    scaler = StandardScaler().fit(x[fit])
    z = scaler.transform(x).astype(np.float32)
    zt = torch.from_numpy(z)
    pca = PCA(n_components=1,svd_solver='full').fit(z[fit])
    pca_scores = np.mean((z-pca.inverse_transform(pca.transform(z)))**2,axis=1)
    result = df[['id','time','magnitude','depth_km','lat','lon']].copy()
    result['split'] = np.where(fit,'fit',np.where(val,'internal_validation','holdout'))
    result['pca_score'] = pca_scores
    history=[]; summaries=[]
    def summary(scores):
        threshold=float(np.quantile(scores[dev],.95))
        flags=scores>=threshold
        return {'threshold':threshold,'development_flagged':int(flags[dev].sum()),'holdout_flagged':int(flags[test].sum()),'holdout_flag_rate':float(flags[test].mean()),'holdout_median_score':float(np.median(scores[test]))},flags
    pca_summary, result['pca_flagged'] = summary(pca_scores)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Autoencoder(); opt=torch.optim.Adam(model.parameters(),lr=.003)
        best=float('inf'); state=None; best_epoch=0; patience=0
        for epoch in range(1,epochs+1):
            model.train()
            indices=torch.randperm(int(fit.sum()))
            xf=zt[fit]
            for idx in indices.split(128):
                batch=xf[idx]; opt.zero_grad(); loss=(model(batch)-batch).square().mean(); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                tl=float((model(zt[fit])-zt[fit]).square().mean()); vl=float((model(zt[val])-zt[val]).square().mean())
            assert np.isfinite([tl,vl]).all()
            history.append({'seed':seed,'epoch':epoch,'fit_loss':tl,'validation_loss':vl})
            if vl<best-1e-7:
                best=vl; best_epoch=epoch; state={k:v.detach().clone() for k,v in model.state_dict().items()}; patience=0
            else: patience+=1
            if patience>=15: break
        model.load_state_dict(state); model.eval()
        with torch.no_grad():
            reconstructed=model(zt).numpy(); latent=model.encoder(zt).numpy().ravel()
        errors=(z-reconstructed)**2; scores=errors.mean(axis=1)
        assert np.isfinite(scores).all()
        report, flags=summary(scores); report.update(seed=seed,best_epoch=best_epoch,validation_loss=best); summaries.append(report)
        result[f'ae_score_{seed}']=scores; result[f'ae_flagged_{seed}']=flags
        if seed==42:
            result['latent_1']=latent; result['reconstructed_magnitude']=scaler.inverse_transform(reconstructed)[:,0]; result['reconstructed_log_depth']=scaler.inverse_transform(reconstructed)[:,1]; result['magnitude_squared_error']=errors[:,0]; result['log_depth_squared_error']=errors[:,1]
            weights={k:v.numpy().tolist() for k,v in state.items()}
            def linear(a,k): return a@np.asarray(weights[k+'.weight'],dtype=np.float32).T+np.asarray(weights[k+'.bias'],dtype=np.float32)
            portable=linear(np.tanh(linear(linear(np.tanh(linear(z,'encoder.0')),'encoder.2'),'decoder.0')),'decoder.2')
            np.testing.assert_allclose(portable,reconstructed,rtol=1e-5,atol=2e-6)
            (out/'portable_model.json').write_text(json.dumps({'model_version':'seismic-autoencoder-v0.1','architecture':[2,8,1,8,2],'activation':'tanh','features':['magnitude','log1p_clipped_depth_km'],'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'weights':weights,'threshold':report['threshold'],'development_scores_sorted':np.sort(scores[dev]).tolist(),'portable_max_abs_error':float(np.max(np.abs(portable-reconstructed)))},indent=2))
        print(f'Seed {seed}: epoch {best_epoch}, holdout flagged {report["holdout_flagged"]}/{test.sum()}',flush=True)
    result.to_csv(out/'reconstruction_scores.csv',index=False)
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    primary=result['ae_flagged_42'].to_numpy(); pf=result['pca_flagged'].to_numpy()
    report={'model_version':'seismic-autoencoder-v0.1','created_utc':datetime.now(timezone.utc).isoformat(),'fit_count':int(fit.sum()),'internal_validation_count':int(val.sum()),'holdout_count':int(test.sum()),'development_count':int(dev.sum()),'primary_seed':42,'max_epochs':epochs,'early_stopping_patience':15,'learning_rate':.003,'batch_size':128,'threshold_policy':'95th percentile of all 2018–2022 development scores, including internal validation; no holdout calibration','pca':pca_summary,'autoencoder_runs':summaries,'pca_ae_holdout_agreement':float((primary[test]==pf[test]).mean()),'versions':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'limitations':'Descriptive novelty, not forecast skill or accuracy. No verified anomaly labels. Negative depths clipped to zero. PCA and AE fit on 2018–2021; existing Isolation Forest fit on all 2018–2022, so its comparison is not a strictly identical fitting protocol.'}
    (out/'evaluation_report.json').write_text(json.dumps(report,indent=2)); return report

def main():
    root=Path(__file__).resolve().parents[1]
    src=root/'data/reference_v04/earthquake_only_4019.csv'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==EXPECTED,'Dataset checksum mismatch'
    df=pd.read_csv(src,dtype={'id':str}); assert len(df)==4019
    t=pd.to_datetime(df.time,utc=True,format='ISO8601',errors='raise'); assert int((t<pd.Timestamp('2023-01-01',tz='UTC')).sum())==3266
    assert df.usgs_current_event_type.eq('earthquake').all()
    out=root/'artifacts/autoencoder_v01/reference'; out.mkdir(parents=True,exist_ok=False)
    report=experiment(df,out); report['dataset_sha256']=EXPECTED
    (out/'evaluation_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); print('OUTPUT:',out)

if __name__=='__main__': main()
