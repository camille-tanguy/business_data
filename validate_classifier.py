import json, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
LABELS=['permission','condition','limitation']
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
val=pd.read_csv(OUT/'validation.csv')
assert len(val)==96 and val.sentence_id.is_unique
rule=(ROOT/'labelling_rulebook.md').read_text().split('## Generated sentences')[0]
device='mps' if torch.backends.mps.is_available() else 'cpu'
tok=AutoTokenizer.from_pretrained(ROOT/'adapters')
base=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32)
model=PeftModel.from_pretrained(base,ROOT/'adapters').to(device).eval()
model.config.use_cache=True

def evaluate(name,detailed):
    preds=[]; start=time.perf_counter()
    for i,text in enumerate(val.text):
        instruction='Classify the following licence clause as permission, condition or limitation. Return only the label.'
        if detailed: instruction+='\nUse these labelling rules:\n'+rule
        ids=tok.apply_chat_template([{'role':'user','content':instruction+'\n\n'+text}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(device)
        with torch.inference_mode(): out=model.generate(**ids,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
        answer=tok.decode(out[0,ids['input_ids'].shape[1]:],skip_special_tokens=True).strip().lower().rstrip('.')
        preds.append(answer if answer in LABELS else 'invalid')
        if (i+1)%20==0: print(name,i+1,'/',len(val),flush=True)
    result=val.copy(); result['prediction']=preds
    result.to_csv(OUT/f'{name}_predictions.csv',index=False)
    metrics={'accuracy':accuracy_score(val.label,preds),'macro_f1':f1_score(val.label,preds,labels=LABELS,average='macro',zero_division=0),'invalid':preds.count('invalid'),'seconds':time.perf_counter()-start,'per_label':classification_report(val.label,preds,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(val.label,preds,labels=LABELS+['invalid']).tolist()}
    (OUT/f'{name}_metrics.json').write_text(json.dumps(metrics,indent=2))
    return result

# Reload verification: repeat short-prompt inference and compare with saved predictions.
original=pd.read_csv(OUT/'lora_predictions.csv')
assert original.sentence_id.tolist()==val.sentence_id.tolist()
reloaded=evaluate('lora_reload',False)
print('Reload prediction agreement:',(original.prediction==reloaded.prediction).sum(),'/',len(val),flush=True)
evaluate('lora_rulebook',True)
rows=[]
for name in ['simple','rulebook','lora','lora_reload','lora_rulebook']:
    m=json.loads((OUT/f'{name}_metrics.json').read_text())
    rows.append({'configuration':name,'macro_f1':m['macro_f1'],'accuracy':m['accuracy'],'invalid':m['invalid'],'seconds':m['seconds'],**{label+'_f1':m['per_label'][label]['f1-score'] for label in LABELS}})
summary=pd.DataFrame(rows); summary.to_csv(OUT/'validation_comparison.csv',index=False)
print(summary.to_string(index=False))
for name in ['lora_reload','lora_rulebook']:
    p=pd.read_csv(OUT/f'{name}_predictions.csv'); errors=p[p.label!=p.prediction]
    errors.to_csv(OUT/f'{name}_errors.csv',index=False)
    print('\n',name,'confusion matrix (rows=true, columns=predicted):')
    print(pd.crosstab(p.label,p.prediction).reindex(index=LABELS,columns=LABELS+['invalid'],fill_value=0))
