import json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
LABELS=['permission','condition','limitation']
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
# FP32 avoids FP16 gradient underflow on MPS; still small enough for this model.
DTYPE=torch.float32

def family(s):
    if s.startswith(('GPL-','LGPL-','AGPL-','SSPL-')): return 'copyleft'
    if s.startswith('CC-'): return 'creative-commons'
    if s.startswith('Llama-'): return 'llama'
    if 'OpenRAIL' in s or 'DeepSeek' in s: return 'rail'
    if s.startswith(('ODbL','ODC-By')): return 'open-data'
    if s.startswith(('BSD-','0BSD')): return 'bsd'
    return s

df=pd.read_csv(ROOT/'data/train.csv'); df['family']=df.licence.map(family)
assert len(df)==440 and not df.isna().any().any()
assert set(df.label)==set(LABELS)
# Select split by size and class balance only, never model scores.
real=df[df.source=='real']; target=real.label.value_counts(normalize=True).reindex(LABELS)
candidates=[]
for a,b in GroupShuffleSplit(n_splits=200,test_size=.25,random_state=SEED).split(df,groups=df.family):
    v=df.iloc[b]; r=v[v.source=='real']; counts=r.label.value_counts().reindex(LABELS,fill_value=0)
    if counts.min()<8 or df.iloc[a].label.nunique()!=3: continue
    score=abs(len(r)/len(real)-.25)+abs(counts/len(r)-target).sum()
    candidates.append((score,a,b))
_,a,b=min(candidates,key=lambda x:x[0]); train=df.iloc[a].copy(); val=df.iloc[b].copy(); val=val[val.source=='real'].copy()
# Character TF-IDF screening, not necessarily the same similarity as Ines's audit.
x=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5)).fit_transform(df.text)
sim=(x[b]@x[a].T).toarray(); near=np.argwhere(sim>=.70)
pd.DataFrame([{'validation_id':df.iloc[b[i]].sentence_id,'training_id':df.iloc[a[j]].sentence_id,'similarity':sim[i,j]} for i,j in near],columns=['validation_id','training_id','similarity']).to_csv(OUT/'development_overlap.csv',index=False)
# Remove overlapping validation rows before any prediction, including synthetic matches.
blocked=set(df.iloc[b[np.unique(near[:,0])]].sentence_id) if len(near) else set()
val=val[~val.sentence_id.isin(blocked)]
assert val.label.nunique()==3
train.to_csv(OUT/'development_train.csv',index=False); val.to_csv(OUT/'validation.csv',index=False)
print('Train:',len(train),'Validation real:',len(val),'Removed overlapping validation rows:',len(blocked),flush=True)
print(val.label.value_counts(),flush=True)
rule=(ROOT/'labelling_rulebook.md').read_text().split('## Generated sentences')[0]
tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=DTYPE).to(DEVICE)

def prompt(text,detailed=False):
    instruction='Classify the following licence clause as permission, condition or limitation. Return only the label.'
    if detailed: instruction+='\nUse these labelling rules:\n'+rule
    return [{'role':'user','content':instruction+'\n\n'+text}]

def evaluate(name,detailed=False):
    model.eval(); preds=[]; start=time.perf_counter()
    for i,text in enumerate(val.text):
        ids=tok.apply_chat_template(prompt(text,detailed),tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(DEVICE)
        with torch.inference_mode(): out=model.generate(**ids,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
        answer=tok.decode(out[0,ids['input_ids'].shape[1]:],skip_special_tokens=True).strip().lower().rstrip('.')
        preds.append(answer if answer in LABELS else 'invalid')
        if (i+1)%20==0: print(name,i+1,'/',len(val),flush=True)
    result=val.copy(); result['prediction']=preds; result.to_csv(OUT/f'{name}_predictions.csv',index=False)
    metrics={'accuracy':accuracy_score(val.label,preds),'macro_f1':f1_score(val.label,preds,labels=LABELS,average='macro',zero_division=0),'invalid':preds.count('invalid'),'seconds':time.perf_counter()-start,'per_label':classification_report(val.label,preds,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(val.label,preds,labels=LABELS+['invalid']).tolist()}
    (OUT/f'{name}_metrics.json').write_text(json.dumps(metrics,indent=2)); print(name,metrics['macro_f1'],flush=True)
    return metrics

results={'simple':evaluate('simple'),'rulebook':evaluate('rulebook',True)}
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
model.print_trainable_parameters(); model.config.use_cache=False
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
# Answer-only loss; no truncation of the original clauses.
examples=[]
for row in train.itertuples():
    prefix = tok.apply_chat_template(
    prompt(row.text),
    tokenize=True,
    add_generation_prompt=True,
    return_dict=False
)
    answer=tok(row.label,add_special_tokens=False).input_ids+[tok.eos_token_id]
    examples.append((prefix+answer,[-100]*len(prefix)+answer))
print('Longest training sequence:',max(len(x[0]) for x in examples),flush=True)
for epoch in range(3):
    model.train(); random.shuffle(examples); opt.zero_grad(); total=0
    for i,(ids,labels) in enumerate(examples):
        batch=torch.tensor([ids],device=DEVICE); y=torch.tensor([labels],device=DEVICE)
        loss=model(input_ids=batch,labels=y).loss
        if not torch.isfinite(loss): raise RuntimeError('Non-finite training loss')
        total+=loss.item(); group=min(8,len(examples)-(i//8)*8); (loss/group).backward()
        if (i+1)%8==0 or i+1==len(examples):
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); opt.zero_grad()
        if (i+1)%40==0: print('Epoch',epoch+1,'step',i+1,'loss',round(total/(i+1),4),flush=True)
    print('Epoch',epoch+1,'mean loss',total/len(examples),flush=True)
    model.save_pretrained(ROOT/'adapters'); tok.save_pretrained(ROOT/'adapters')
model.config.use_cache=True
results['lora']=evaluate('lora')
print(json.dumps({k:{'macro_f1':v['macro_f1'],'accuracy':v['accuracy']} for k,v in results.items()},indent=2))
