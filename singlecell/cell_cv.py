"""Nested-CV fitting primitives. Outer-test ages never enter these functions."""
import json
import pickle
import time
import warnings
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from clock.provenance import write_json
from singlecell.baselines import AgeMIL,pseudo_cells,bag_indices
from singlecell.cache import cell_scaler,tensor_bag,evaluate

SEED=1102
MIL={'seed':SEED,'max_epochs':40,'cap_per_type':256,'evaluation_draws':10,
     'lr':.001,'weight_decay':.001,'dropout':.1,'hidden':[64,32,16]}


def fit_pseudo(path,bags,fit,validation,training_ages,panel,genes,types,candidates,en_settings):
    assert set(training_ages)==set(fit) and not set(fit)&set(validation)
    gpos={g:i for i,g in enumerate(genes)};predictions=[];logs=[];models={};draws={}
    for ci,(ct,part) in enumerate(panel.groupby('cell_type',sort=True)):
        columns=[gpos[g] for g in part.gene_id];ctid=types.index(ct);xs={}
        for m in fit+validation:
            x,t=bags[m];rows=np.flatnonzero(t==ctid)
            if len(rows)<20:continue
            # Mouse-local seed: evaluation ordering cannot affect training draws.
            rng=np.random.default_rng(np.random.SeedSequence([SEED,ci,int(m)]))
            xs[m],sample=pseudo_cells(x[rows][:,columns],rng,n_pseudo=100,size=15)
            draws[f't{ci}_m{m}']=rows[sample]
        available=[m for m in fit if m in xs]
        assert len(available)>=max(2,int(np.ceil(len(fit)/2)))
        scaler=StandardScaler().fit(np.vstack([xs[m] for m in available]))
        x=scaler.transform(np.vstack([xs[m] for m in available]))
        y=np.repeat([training_ages[m] for m in available],100)
        for alpha,ratio in candidates:
            tick=time.perf_counter()
            model=ElasticNet(alpha=alpha,l1_ratio=ratio,max_iter=en_settings['max_iter'],tol=en_settings['tol'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning);model.fit(x,y)
            converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
            logs.append({'cell_type':ct,'alpha':alpha,'l1_ratio':ratio,'converged':converged,
                         'n_iter':int(model.n_iter_),'seconds':time.perf_counter()-tick,'fit_mice':len(available)})
            models[(ct,alpha,ratio)]={'scaler':scaler,'model':model,'genes':part.gene_id.tolist(),'fit_mice':available}
            for m in validation:
                if m not in xs:continue
                values=model.predict(scaler.transform(xs[m]))
                predictions.extend({'mouse_id':m,'cell_type':ct,'alpha':alpha,'l1_ratio':ratio,
                                    'pseudo_index':i,'predicted_age':float(v)} for i,v in enumerate(values))
        print('pseudo',path.name,ct,flush=True)
        pd.DataFrame(logs).to_csv(path/'pseudo_fit_log.csv',index=False)
    individual=pd.DataFrame(predictions)
    individual.to_csv(path/'pseudo_individual_predictions.csv.gz',index=False)
    organ=individual.groupby(['mouse_id','alpha','l1_ratio']).predicted_age.median().reset_index()
    assert len(organ)==len(validation)*len(candidates) and set(organ.mouse_id)==set(validation)
    assert np.isfinite(organ.predicted_age).all()
    organ.to_csv(path/'pseudo_predictions.csv',index=False)
    with (path/'pseudo_models.pkl').open('wb') as stream:pickle.dump(models,stream)
    np.savez_compressed(path/'pseudo_draws.npz',**draws)
    # Independent disk reload on one type and one evaluation mouse.
    with (path/'pseudo_models.pkl').open('rb') as stream:loaded=pickle.load(stream)
    ct,alpha,ratio=next(key for key in loaded if key[0] in set(individual.cell_type))
    entry=loaded[(ct,alpha,ratio)]
    subset=individual[(individual.cell_type==ct)&individual.alpha.eq(alpha)&individual.l1_ratio.eq(ratio)]
    m=str(subset.iloc[0].mouse_id);ci=sorted(panel.cell_type.unique()).index(ct)
    sample=draws[f't{ci}_m{m}'];columns=[gpos[g] for g in entry['genes']]
    values=np.stack([np.asarray(bags[m][0][idx][:,columns].mean(0)).ravel() for idx in sample]).astype('float32')
    reloaded=entry['model'].predict(entry['scaler'].transform(values))
    saved=subset[subset.mouse_id.eq(m)].sort_values('pseudo_index').predicted_age.to_numpy()
    np.testing.assert_allclose(reloaded,saved,rtol=1e-6,atol=1e-6)
    write_json(path/'pseudo_reload.json',{'max_absolute_error':float(np.max(abs(reloaded-saved)))})
    return organ,pd.DataFrame(logs)


def choose_pseudo(predictions,logs,training_ages):
    """Select ONE shared hyperparameter pair by mouse-level inner OOF MAE."""
    assert set(predictions.mouse_id)==set(training_ages)
    rows=[]
    for (alpha,ratio),part in predictions.groupby(['alpha','l1_ratio'],sort=True):
        assert len(part)==len(training_ages) and part.mouse_id.is_unique
        fitlog=logs[logs.alpha.eq(alpha)&logs.l1_ratio.eq(ratio)]
        ok=bool(fitlog.converged.all()) and len(fitlog)>0
        score=float(np.mean([abs(r.predicted_age-training_ages[r.mouse_id]) for r in part.itertuples()]))
        rows.append({'alpha':float(alpha),'l1_ratio':float(ratio),'inner_mouse_mae':score,'eligible':ok})
    table=pd.DataFrame(rows)
    eligible=table[table.eligible].sort_values(['inner_mouse_mae','alpha','l1_ratio'],kind='stable')
    if eligible.empty:raise ValueError('No fully converged pseudo-cell EN candidate; stop, do not tune using test ages')
    best=eligible.iloc[0]
    return (float(best.alpha),float(best.l1_ratio)),table


def fit_mil(path,bags,fit,validation,training_ages,genes,types,arch,epochs,validation_ages=None):
    assert set(training_ages)==set(fit) and not set(fit)&set(validation)
    if validation_ages is not None:assert set(validation_ages)==set(validation)
    device=torch.device('cuda:0');torch.set_num_threads(2);torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    mean,scale=cell_scaler(bags,fit)
    y=np.array([training_ages[m] for m in fit]);ym=float(y.mean());ys=float(y.std());assert ys>0
    model=AgeMIL(len(genes),arch=='hierarchical',MIL['dropout']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=MIL['lr'],weight_decay=MIL['weight_decay'])
    draws={m:[bag_indices(bags[m][1],np.random.default_rng(np.random.SeedSequence([7000,int(m),j])),cap=MIL['cap_per_type'])
              for j in range(MIL['evaluation_draws'])] for m in validation}
    np.savez_compressed(path/f'{arch}_draws.npz',**{f'm{m}_d{j}':idx for m,items in draws.items() for j,idx in enumerate(items)})
    np.savez_compressed(path/f'{arch}_scaler.npz',mean=mean,scale=scale,age_mean=ym,age_scale=ys)
    logs=[];best=float('inf');best_epoch=epochs;best_state=None;started=time.perf_counter()
    for epoch in range(1,epochs+1):
        tick=time.perf_counter();model.train();rng=np.random.default_rng(SEED+epoch);losses=[];gradients=[]
        for m in rng.permutation(fit):
            idx=bag_indices(bags[m][1],rng,cap=MIL['cap_per_type'])
            xb,tb=tensor_bag(bags,m,idx,mean,scale,device)
            target=torch.tensor((training_ages[m]-ym)/ys,device=device,dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True);loss=(model(xb,tb)-target)**2
            assert torch.isfinite(loss);loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.));assert np.isfinite(grad)
            optimizer.step();losses.append(float(loss.detach().cpu()));gradients.append(grad)
        row={'epoch':epoch,'training_loss':float(np.mean(losses)),'gradient_median':float(np.median(gradients))}
        if validation_ages is not None:
            prediction=evaluate(model,bags,validation,draws,mean,scale,device,ym,ys)
            mae=float(np.mean(abs(prediction-np.array([validation_ages[m] for m in validation]))))
            row['validation_mae']=mae
            if mae<best:
                best=mae;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row['seconds']=time.perf_counter()-tick;logs.append(row)
        pd.DataFrame(logs).to_csv(path/f'{arch}_training_log.csv',index=False)
        print(path.parent.name,path.name,arch,epoch,row,flush=True)
    if validation_ages is not None:model.load_state_dict(best_state)
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    torch.save({'state_dict':state,'genes':genes,'types':types,'fit_mice':fit,'epochs':best_epoch,
                'arch':arch,'settings':MIL},path/f'{arch}_model.pt')
    predictions=evaluate(model,bags,validation,draws,mean,scale,device,ym,ys)
    loaded=torch.load(path/f'{arch}_model.pt',map_location='cpu',weights_only=True)
    reloaded=AgeMIL(len(genes),arch=='hierarchical',MIL['dropout']).to(device)
    reloaded.load_state_dict(loaded['state_dict'])
    again=evaluate(reloaded,bags,validation,draws,mean,scale,device,ym,ys)
    assert np.array_equal(predictions,again) and np.isfinite(predictions).all()
    pd.DataFrame({'mouse_id':validation,'predicted_age':predictions}).to_csv(path/f'{arch}_predictions.csv',index=False)
    result={'epochs':best_epoch,'seconds':time.perf_counter()-started,'fit_mice':fit,'evaluation_mice':validation,
            'validation_used_for_epoch_selection':validation_ages is not None,'reload_max_error':float(max(abs(predictions-again)))}
    write_json(path/f'{arch}_summary.json',result)
    return result
