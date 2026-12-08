"""V2 short-prompt LoRA; fixed development split, no test access."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import random
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from audit_dataset import ROOT, load_development

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["permission", "condition", "limitation"]
SEED = 42

def prompt(text):
    return [{"role": "user", "content": "Classify the following licence clause as permission, condition or limitation. Return only the label.\n\n" + text}]

def encode(tok, text, label):
    prefix = tok.apply_chat_template(prompt(text), tokenize=True, add_generation_prompt=True, return_dict=False)
    answer = tok(label, add_special_tokens=False).input_ids + [tok.eos_token_id]
    return prefix + answer, [-100] * len(prefix) + answer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    device = torch.device(args.device)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    _, train, val = load_development()
    out = ROOT / "results" / "lora_v2"
    if not args.smoke_only and out.exists():
        raise FileExistsError(out)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    revision = getattr(base.config, "_commit_hash", None)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")).to(device)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01, foreach=False, fused=False)
    epochs, batch_size = 5, 8
    steps = math.ceil(len(train)/batch_size)*epochs
    scheduler = get_linear_schedule_with_warmup(opt, math.ceil(.1*steps), steps)
    examples = [encode(tok, r.text, r.label) for r in train.itertuples()]
    if max(len(ids) for ids,_ in examples) > model.config.max_position_embeddings:
        raise ValueError("Sequence exceeds context")
    def update(group):
        model.train()
        model.config.use_cache = False
        opt.zero_grad(set_to_none=True)
        total = 0.
        for ids, labels in group:
            loss = model(input_ids=torch.tensor([ids],device=device), labels=torch.tensor([labels],device=device)).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite loss")
            total += loss.item()
            (loss/len(group)).backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True,foreach=False)
        opt.step()
        scheduler.step()
        if not all(torch.isfinite(p).all().item() for p in params):
            raise RuntimeError("Nonfinite adapter weights")
        return total, float(norm)
    def evaluate(current):
        current.eval()
        current.config.use_cache = True
        preds = []
        start = time.perf_counter()
        with torch.inference_mode():
            for text in val.text:
                inputs = tok.apply_chat_template(prompt(text),tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt").to(device)
                output = current.generate(**inputs,max_new_tokens=8,do_sample=False,pad_token_id=tok.eos_token_id)
                answer = tok.decode(output[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip().lower().rstrip(".")
                preds.append(answer if answer in LABELS else "invalid")
        if args.device == "mps":
            torch.mps.synchronize()
        return dict(macro_f1=f1_score(val.label,preds,labels=LABELS,average="macro",zero_division=0),accuracy=accuracy_score(val.label,preds),invalid=preds.count("invalid"),seconds=time.perf_counter()-start,per_label=classification_report(val.label,preds,labels=LABELS,output_dict=True,zero_division=0),confusion_matrix=confusion_matrix(val.label,preds,labels=LABELS+["invalid"]).tolist()), preds
    if args.smoke_only:
        for i in range(3):
            loss,norm=update(examples[i*8:(i+1)*8])
            print("Smoke update",i+1,"loss",loss/8,"gradient norm",norm,flush=True)
        return
    out.mkdir(parents=True,exist_ok=False)
    def save(name,data):
        (out/name).write_text(json.dumps(data,indent=2))
    save("config.json",dict(model=MODEL,revision=revision,seed=SEED,device=args.device,precision="float32",rank=16,alpha=32,dropout=.05,target_modules=["q_proj","v_proj"],lr=1e-4,warmup=.1,epochs=epochs,patience=2,batch_size=batch_size,versions={n:importlib.metadata.version(n) for n in ["torch","transformers","peft","scikit-learn","pandas","numpy"]},split_sha256={n:hashlib.sha256((ROOT/"results"/n).read_bytes()).hexdigest() for n in ["development_train.csv","validation.csv"]}))
    best, stale, history = -1.,0,[]
    for epoch in range(1,epochs+1):
        random.shuffle(examples)
        total=0.
        for i in range(0,len(examples),batch_size):
            loss,norm=update(examples[i:i+batch_size])
            total+=loss
            if (i//batch_size+1)%5==0:
                print("Epoch",epoch,"rows",min(i+batch_size,len(examples)),"loss",total/min(i+batch_size,len(examples)),"grad",norm,flush=True)
        metrics,preds=evaluate(model)
        metrics.update(epoch=epoch,train_loss=total/len(examples))
        history.append(metrics)
        save("history.json",history)
        print("Validation",epoch,metrics["macro_f1"],metrics["accuracy"],flush=True)
        if metrics["macro_f1"]>best:
            best,stale=metrics["macro_f1"],0
            best_preds=preds
            model.save_pretrained(out/"checkpoint")
            tok.save_pretrained(out/"checkpoint")
            save("metrics.json",metrics)
            val.assign(prediction=preds).to_csv(out/"predictions.csv",index=False)
        else:
            stale+=1
            if stale>=2: break
    del opt,scheduler,params,model,base
    if args.device=="mps": torch.mps.empty_cache()
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=revision,dtype=torch.float32)
    reloaded=PeftModel.from_pretrained(base,out/"checkpoint").to(device)
    _,preds=evaluate(reloaded)
    agreement=sum(a==b for a,b in zip(preds,best_preds))
    save("reload_verification.json",dict(agreement=agreement,total=len(val)))
    if agreement!=len(val): raise RuntimeError("Reload mismatch")
    print("Checkpoint verified",agreement,"/",len(val),flush=True)
    print((out/"metrics.json").read_text())

if __name__=="__main__":
    main()
