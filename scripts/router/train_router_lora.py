#!/usr/bin/env python3
"""LoRA SFT for Qwen3.5-2B router on a single 24GB GPU (bf16 base + small LoRA)."""
import argparse, json, os, random, time
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForImageTextToText, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

SYSTEM = (
    "You are the router of a small multi-expert system. There are two experts:\n"
    "- math: arithmetic, algebra, geometry, probability, proofs, word problems, formula derivation.\n"
    "- code: programming, debugging, algorithms, complexity analysis, API/library usage, writing or fixing code.\n"
    "Given the user's question, decide which expert(s) to call and output ONLY a JSON object, no markdown, with keys:\n"
    '  "route": one of "math", "code", "mixed", "fallback"\n'
    '  "tasks": ordered list of {"expert":"math"|"code","goal":"..."} to execute\n'
    '  "verify": "answer" for math, "sandbox" for code/mixed, "none" for fallback\n'
    '  "confidence": number between 0 and 1\n'
    "Rules: pure math -> route math, one math task, verify answer. Pure coding -> route code, one code task, verify sandbox. "
    "If solving requires BOTH mathematical derivation/formula AND writing/running code -> route mixed, tasks [math then code], verify sandbox. "
    "General chat, knowledge questions, translation, writing, opinions, or anything unrelated -> route fallback, tasks [], verify none."
)

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--model_path', default='/root/models/Qwen3.5-2B')
    p.add_argument('--train_file', default='/root/data/router_train.jsonl')
    p.add_argument('--output_dir', default='/root/outputs/qwen35_2b_router_sft')
    p.add_argument('--max_len', type=int, default=1024)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--grad_accum', type=int, default=8)
    p.add_argument('--epochs', type=float, default=3.0)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--warmup_steps', type=int, default=30)
    p.add_argument('--save_steps', type=int, default=200)
    p.add_argument('--logging_steps', type=int, default=10)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()

class RouterDataset(Dataset):
    def __init__(self, path, tok, max_len, limit=0, seed=42):
        rows=[json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
        random.Random(seed).shuffle(rows)
        if limit>0: rows=rows[:limit]
        self.rows=rows; self.tok=tok; self.max_len=max_len
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        prompt=self.tok.apply_chat_template(
            [{'role':'system','content':SYSTEM},{'role':'user','content':r['query']}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        target=r['answer']+'<|im_end|>\n'
        p_ids=self.tok(prompt, add_special_tokens=False)['input_ids']
        t_ids=self.tok(target, add_special_tokens=False)['input_ids']
        ids=p_ids+t_ids; labels=[-100]*len(p_ids)+list(t_ids)
        if len(ids)>self.max_len:
            ids=ids[:self.max_len]; labels=labels[:self.max_len]
        return {'input_ids':torch.tensor(ids,dtype=torch.long),'labels':torch.tensor(labels,dtype=torch.long)}

class PadCollator:
    def __init__(self,pad_id): self.pad_id=pad_id
    def __call__(self,features):
        m=max(len(f['input_ids']) for f in features)
        ids=[]; lab=[]; att=[]
        for f in features:
            n=len(f['input_ids']); pad=m-n
            ids.append(torch.cat([f['input_ids'],torch.full((pad,),self.pad_id,dtype=torch.long)]))
            lab.append(torch.cat([f['labels'],torch.full((pad,),-100,dtype=torch.long)]))
            att.append(torch.cat([torch.ones(n,dtype=torch.long),torch.zeros(pad,dtype=torch.long)]))
        return {'input_ids':torch.stack(ids),'attention_mask':torch.stack(att),'labels':torch.stack(lab)}

def main():
    args=parse_args(); print('ARGS',vars(args),flush=True)
    os.makedirs(args.output_dir,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token_id=tok.eos_token_id
    ds=RouterDataset(args.train_file,tok,args.max_len,args.limit,args.seed)
    # sample formatted prompt/target for sanity
    r=ds.rows[0]
    prompt=tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':r['query']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    print('SAMPLE PROMPT TAIL:',repr(prompt[-160:]),flush=True)
    print('SAMPLE TARGET:',repr(r['answer']+'<|im_end|>\n'),flush=True)
    try:
        model=AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True, use_kernels=False)
    except Exception as e:
        print('load use_kernels=False failed',repr(e)[:150],flush=True)
        model=AutoModelForImageTextToText.from_pretrained(args.model_path, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
    model.config.use_cache=False
    # freeze vision tower before LoRA
    for n,p in model.named_parameters():
        if any(k in n.lower() for k in ('visual','vision')): p.requires_grad=False
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',target_modules='all-linear')
    model=get_peft_model(model,lora)
    model.print_trainable_parameters()
    model.to('cuda')
    if hasattr(model,'enable_input_require_grads'):
        try: model.enable_input_require_grads()
        except Exception as e: print('enable_input_require_grads warn',repr(e)[:150],flush=True)
    targs=TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type='cosine',
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        bf16=True,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_steps=args.save_steps,
        save_strategy='steps',
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        seed=args.seed,
        optim='adamw_torch',
        include_num_input_tokens_seen=True,
    )
    trainer=Trainer(model=model,args=targs,train_dataset=ds,data_collator=PadCollator(tok.pad_token_id))
    print('START TRAIN',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
    t0=time.time(); trainer.train(); print('TRAIN DONE',round(time.time()-t0,1),'s',flush=True)
    adapter_dir=os.path.join(args.output_dir,'adapter')
    trainer.save_model(adapter_dir); tok.save_pretrained(adapter_dir); print('SAVED ADAPTER',adapter_dir,flush=True)
    # merge and save full merged model
    try:
        merged=model.merge_and_unload()
        final_dir=os.path.join(args.output_dir,'final')
        merged.save_pretrained(final_dir)
        tok.save_pretrained(final_dir)
        print('SAVED MERGED',final_dir,flush=True)
    except Exception as e:
        print('MERGE FAILED',repr(e)[:300],flush=True)
if __name__=='__main__': main()
