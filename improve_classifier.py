import gc, json, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from scipy.stats import binomtest
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
LABELS=['permission','condition','limitation']
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
val=pd.read_csv(OUT/'validation.csv')
assert len(val)==96 and val.sentence_id.is_unique
rule=(ROOT/'labelling_rulebook.md').read_text().split('## Generated sentences')[0]
device='mps' if torch.backends.mps.is_available() else 'cpu'

def saved(name):
    p=pd.read_csv(OUT/f'{name}_predictions.csv').set_index('sentence_id').loc[val.sentence_id].reset_index()
    assert p.label.tolist()==val.label.tolist() and p.text.tolist()==val.text.tolist()
    return p.prediction.tolist()

short=saved('lora'); long=saved('lora_long_trained')
errors=val.copy(); errors['short_prediction']=short; errors['long_prediction']=long
errors=errors[(errors.label!=errors.short_prediction)|(errors.label!=errors.long_prediction)]
errors.to_csv(OUT/'paired_validation_errors.csv',index=False)
print('\nERROR ANALYSIS (at least one model incorrect)')
print(errors[['licence','text','label','short_prediction','long_prediction']].to_string(index=False),flush=True)
rows=[]
def report(name,preds,seconds):
    m={'macro_f1':f1_score(val.label,preds,labels=LABELS,average='macro',zero_division=0),'accuracy':accuracy_score(val.label,preds),'invalid':preds.count('invalid'),'seconds':seconds,'per_label':classification_report(val.label,preds,labels=LABELS,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(val.label,preds,labels=LABELS+['invalid']).tolist()}
    rows.append({'configuration':name,'macro_f1':m['macro_f1'],'accuracy':m['accuracy'],'seconds':seconds,**{l+'_f1':m['per_label'][l]['f1-score'] for l in LABELS}})
    return m
for name,preds in [('lora',short),('lora_long_trained',long)]:
    report(name,preds,json.loads((OUT/f'{name}_metrics.json').read_text())['seconds'])
for adapter,detailed,original,name in [('adapters',False,short,'short_scored'),('adapters_long_prompt',True,long,'long_scored')]:
    tok=AutoTokenizer.from_pretrained(ROOT/adapter)
    base=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32)
    model=PeftModel.from_pretrained(base,ROOT/adapter).to(device).eval()
    candidates=[tok(l,add_special_tokens=False).input_ids+[tok.eos_token_id] for l in LABELS]
    print('\n',name,'candidate token IDs:',dict(zip(LABELS,candidates)),flush=True)
    preds=[]; scores=[]; start=time.perf_counter()
    with torch.inference_mode():
        for i,text in enumerate(val.text):
            instruction='Classify the following licence clause as permission, condition or limitation. Return only the label.'
            if detailed: instruction+='\nUse these labelling rules:\n'+rule
            prefix=tok.apply_chat_template([{'role':'user','content':instruction+'\n\n'+text}],tokenize=True,add_generation_prompt=True,return_dict=False)
            s=[]
            for answer in candidates:
                ids=torch.tensor([prefix+answer[:-1]],device=device)
                # Only answer positions need vocabulary logits. Includes EOS as in training.
                logits=model(input_ids=ids,use_cache=False,logits_to_keep=len(answer)).logits[0].float()
                target=torch.tensor(answer,device=device)
                score=logits.log_softmax(-1).gather(-1,target[:,None]).sum().item()
                s.append(score)
            scores.append(s); preds.append(LABELS[max(range(len(s)),key=s.__getitem__)])
            if (i+1)%10==0: print(name,i+1,'/ 96',flush=True)
    if device=='mps': torch.mps.synchronize()
    elapsed=time.perf_counter()-start
    p=val.copy(); p['prediction']=preds
    for j,l in enumerate(LABELS): p['logprob_'+l]=[s[j] for s in scores]
    p.to_csv(OUT/f'{name}_predictions.csv',index=False)
    m=report(name,preds,elapsed)
    a=[x==y for x,y in zip(original,val.label)]; b=[x==y for x,y in zip(preds,val.label)]
    old_only=sum(x and not y for x,y in zip(a,b)); new_only=sum(y and not x for x,y in zip(a,b))
    m['paired_vs_greedy']={'greedy_only':old_only,'scored_only':new_only,'exact_mcnemar_p':binomtest(old_only,old_only+new_only,.5).pvalue if old_only+new_only else 1.0}
    (OUT/f'{name}_metrics.json').write_text(json.dumps(m,indent=2))
    print(name,m['paired_vs_greedy'],flush=True)
    del model,base,ids,logits,target
    gc.collect()
    if device=='mps': torch.mps.empty_cache()
summary=pd.DataFrame(rows); summary.to_csv(OUT/'scoring_comparison.csv',index=False)
print('\nFINAL COMPARISON\n',summary.to_string(index=False),flush=True)
