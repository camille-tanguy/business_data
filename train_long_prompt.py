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
OUT=ROOT/'results'
ADAPTER=ROOT/'adapters_long_prompt'
if ADAPTER.exists(): raise FileExistsError(f'{ADAPTER} already exists; rename it before restarting to preserve checkpoints.')
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
LABELS=['permission','condition','limitation']
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE='mps' if torch.backends.mps.is_available() else 'cpu'
# Retain FP32 for comparability; checkpointing reduces activation memory.
DTYPE=torch.float32

train=pd.read_csv(OUT/'development_train.csv')
val=pd.read_csv(OUT/'validation.csv')
assert len(train)==313 and len(val)==96
assert set(train.family).isdisjoint(val.family)
assert set(train.sentence_id).isdisjoint(val.sentence_id)
print('Reusing frozen development split:',len(train),len(val),flush=True)
rule=(ROOT/'labelling_rulebook.md').read_text().split('## Generated sentences')[0]
tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=DTYPE).to(DEVICE)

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

results={}
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
model.print_trainable_parameters()
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
print("Gradient checkpointing enabled", flush=True)
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4)
# Answer-only loss; no truncation of the original clauses.
examples=[]
for row in train.itertuples():
    prefix=tok.apply_chat_template(prompt(row.text,True),tokenize=True,add_generation_prompt=True,return_dict=False)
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
        if i == 0 or (i+1)%5 == 0:
            print('Epoch',epoch+1,'step',i+1,'/',len(examples),'loss',round(total/(i+1),4),flush=True)
            if DEVICE == 'mps':
                print('MPS allocated memory:',round(torch.mps.current_allocated_memory()/1024**3,2),'GiB',flush=True)
                print('MPS driver memory:',round(torch.mps.driver_allocated_memory()/1024**3,2),'GiB',flush=True)
    print('Epoch',epoch+1,'mean loss',total/len(examples),flush=True)
    model.save_pretrained(ADAPTER); tok.save_pretrained(ADAPTER)
model.gradient_checkpointing_disable()
model.config.use_cache=True
results['lora_long_trained']=evaluate('lora_long_trained',True)
original=json.loads((OUT/'lora_metrics.json').read_text())
print('Original short-trained Macro F1:',original['macro_f1'])
print('Long-trained Macro F1:',results['lora_long_trained']['macro_f1'])
print(json.dumps({k:{'macro_f1':v['macro_f1'],'accuracy':v['accuracy']} for k,v in results.items()},indent=2))
