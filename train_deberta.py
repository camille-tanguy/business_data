"""DeBERTa development experiment. Never reads the independent test set."""
import argparse, copy, hashlib, importlib.metadata, json, math, platform, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
LABELS = ['permission', 'condition', 'limitation']
MODEL = 'microsoft/deberta-v3-base'
SEED = 42

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu','mps'], default='cpu')
    p.add_argument('--smoke-only', action='store_true')
    p.add_argument('--run-name', default='deberta_robust')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not args.run_name.isidentifier(): p.error('run-name must be an identifier')
    if args.threads < 1: p.error('threads must be positive')
    if args.device == 'mps' and not torch.backends.mps.is_available(): p.error('MPS unavailable')
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    def seed():
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    seed()
    paths = [ROOT/'results'/n for n in ('development_train.csv','validation.csv')]
    train, val = [pd.read_csv(x) for x in paths]
    for df, n in [(train,313),(val,96)]:
        cols = ['sentence_id','family','text','label','licence']
        if len(df)!=n or not set(cols)<=set(df): raise ValueError('Unexpected split size/schema')
        if df[cols].isna().any().any() or df.sentence_id.duplicated().any(): raise ValueError('Missing values or duplicate IDs')
        if set(df.label)!=set(LABELS) or not df.text.map(lambda x:isinstance(x,str) and bool(x.strip())).all(): raise ValueError('Invalid labels/text')
    for col in ['family','sentence_id','licence']:
        if set(train[col]) & set(val[col]): raise ValueError(f'Split overlap: {col}')
    if set(train.text.str.strip().str.casefold()) & set(val.text.str.strip().str.casefold()): raise ValueError('Exact text overlap')
    out = ROOT/'results'/args.run_name
    if not args.smoke_only and out.exists(): raise FileExistsError(f'{out} exists; choose a new --run-name')
    tok = AutoTokenizer.from_pretrained(MODEL)
    for name,df in [('train',train),('validation',val)]:
        lengths = [len(tok(t, truncation=False).input_ids) for t in df.text]
        print(name, 'maximum tokens:',max(lengths),flush=True)
        if max(lengths)>512: raise ValueError('Unexpected truncation; review inputs')
    def build():
        seed()
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={s:i for i,s in enumerate(LABELS)}, dtype=torch.float32).to(device)
        decay, no_decay = [], []
        for name,param in model.named_parameters():
            (no_decay if name.endswith('bias') or param.ndim==1 else decay).append(param)
        opt = torch.optim.AdamW([{'params':decay,'weight_decay':.01},{'params':no_decay,'weight_decay':0.}],lr=2e-5,foreach=False,fused=False)
        steps = math.ceil(len(train)/16)*5
        scheduler = get_linear_schedule_with_warmup(opt, num_warmup_steps=math.ceil(steps*.1),num_training_steps=steps)
        return model,opt,scheduler
    def batch(df):
        x=tok(df.text.tolist(),padding=True,truncation=False,return_tensors='pt').to(device)
        y=torch.tensor([LABELS.index(s) for s in df.label],dtype=torch.long,device=device)
        return x,y
    def update(model,opt,scheduler,group):
        model.train(); opt.zero_grad(set_to_none=True); total=0.
        for j in range(0,len(group),4):
            micro=group.iloc[j:j+4]; x,y=batch(micro)
            loss=model(**x,labels=y).loss
            if not torch.isfinite(loss).item(): raise RuntimeError(f'Nonfinite forward loss; IDs: {micro.sentence_id.tolist()}')
            total+=loss.item()*len(micro)
            (loss*len(micro)/len(group)).backward()
        try:
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
        except RuntimeError as e:
            bad=[n for n,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all().item()]
            raise RuntimeError(f'Gradient check failed; nonfinite parameters: {bad}; IDs: {group.sentence_id.tolist()}') from e
        opt.step(); scheduler.step()
        return total,float(norm)
    def evaluate(model):
        model.eval(); preds=[]; start=time.perf_counter()
        with torch.inference_mode():
            for i in range(len(val)):
                x,_=batch(val.iloc[i:i+1]); logits=model(**x).logits
                if not torch.isfinite(logits).all().item(): raise RuntimeError('Nonfinite validation logits')
                preds.append(LABELS[logits.argmax(-1).item()])
        if args.device=='mps': torch.mps.synchronize()
        return dict(macro_f1=f1_score(val.label,preds,labels=LABELS,average='macro',zero_division=0),accuracy=accuracy_score(val.label,preds),seconds=time.perf_counter()-start,per_label=classification_report(val.label,preds,labels=LABELS,output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(val.label,preds,labels=LABELS).tolist()),preds
    print('Smoke test:',device,'FP32',flush=True)
    model,opt,scheduler=build()
    shuffled=train.sample(frac=1,random_state=SEED+1).reset_index(drop=True)
    # Exercise nonzero learning rates and multiple optimizer updates.
    for i in range(3):
        loss,norm=update(model,opt,scheduler,shuffled.iloc[i*16:(i+1)*16])
        bad=[n for n,p in model.named_parameters() if not torch.isfinite(p).all().item()]
        if bad: raise RuntimeError(f'Nonfinite weights after update: {bad}')
        print(f'Smoke update {i+1}: loss={loss/16:.4f}, grad_norm={norm:.4f}',flush=True)
    print('Smoke test passed',flush=True)
    if args.smoke_only: return
    del model,opt,scheduler
    if args.device=='mps': torch.mps.empty_cache()
    model,opt,scheduler=build() # Fresh initialization; smoke test does not affect training.
    out.mkdir(parents=True,exist_ok=False)
    dest=out/'checkpoint'
    def save_json(name,obj):
        path=out/name; tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)
    save_json('config.json',dict(model=MODEL,revision=getattr(model.config,'_commit_hash',None),device=args.device,precision='float32',seed=SEED,epochs=5,patience=2,lr=2e-5,warmup=.1,micro_batch=4,effective_batch=16,labels=LABELS,platform=platform.platform(),python=platform.python_version(),versions={n:importlib.metadata.version(n) for n in ['torch','transformers','pandas','numpy','scikit-learn','sentencepiece']},split_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in paths}))
    best=-1.; stale=0; history=[]; best_preds=None
    for epoch in range(1,6):
        shuffled=train.sample(frac=1,random_state=SEED+epoch).reset_index(drop=True); total=0.
        for start in range(0,len(train),16):
            loss,norm=update(model,opt,scheduler,shuffled.iloc[start:start+16]); total+=loss
            print(f'Epoch {epoch} | {min(start+16,len(train))}/{len(train)} | loss {total/min(start+16,len(train)):.4f} | grad {norm:.3f}',flush=True)
        metrics,preds=evaluate(model); metrics.update(epoch=epoch,train_loss=total/len(train)); history.append(metrics); save_json('history.json',history)
        print('Validation:',epoch,metrics['macro_f1'],metrics['accuracy'],flush=True)
        if metrics['macro_f1']>best:
            best=metrics['macro_f1']; stale=0; best_preds=preds
            model.save_pretrained(dest); tok.save_pretrained(dest)
            save_json('metrics.json',metrics); val.assign(prediction=preds).to_csv(out/'predictions.csv',index=False)
        else:
            stale+=1
            if stale>=2: break
    del model,opt,scheduler
    if args.device=='mps': torch.mps.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(dest,dtype=torch.float32).to(device)
    metrics,preds=evaluate(model)
    agreement=sum(a==b for a,b in zip(preds,best_preds))
    save_json('reload_verification.json',dict(agreement=agreement,total=len(val),metrics=metrics))
    if agreement!=len(val): raise RuntimeError('Checkpoint reload prediction mismatch')
    print('Checkpoint verified:',agreement,'/',len(val),flush=True)
    print('FINAL BEST:',(out/'metrics.json').read_text(),flush=True)

if __name__=='__main__': main()
