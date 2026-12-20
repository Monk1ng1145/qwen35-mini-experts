#!/usr/bin/env python3
import argparse, json, re, gc, time
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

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
EXPECT_TASKS={'math':['math'],'code':['code'],'mixed':['math','code'],'fallback':[]}

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--model', default='/root/outputs/qwen35_2b_router_sft/final')
    p.add_argument('--test', default='/root/data/router_test50.jsonl')
    p.add_argument('--out', default='/root/router_eval_results.json')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--max_new', type=int, default=192)
    return p.parse_args()

def extract_json(text):
    t=text.strip()
    t=re.sub(r'^```(?:json)?\s*','',t); t=re.sub(r'\s*```$','',t)
    i=t.find('{'); j=t.rfind('}')
    if i<0 or j<=i: return None
    try: return json.loads(t[i:j+1])
    except Exception: return None

def main():
    args=parse_args(); print('ARGS',vars(args),flush=True)
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True,local_files_only=True)
    try:
        model=AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.bfloat16,trust_remote_code=True,local_files_only=True,use_kernels=False).to('cuda')
    except Exception as e:
        print('load with use_kernels=False failed',repr(e)[:150],flush=True)
        model=AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.bfloat16,trust_remote_code=True,local_files_only=True).to('cuda')
    model.eval(); tok.padding_side='left'
    rows=[json.loads(l) for l in open(args.test,encoding='utf-8') if l.strip()]
    preds=[]; t0=time.time()
    for k in range(0,len(rows),args.batch):
        batch=rows[k:k+args.batch]; prompts=[]; exps=[]
        for r in batch:
            p=tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':r['query']}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            prompts.append(p); exps.append(json.loads(r['answer']))
        enc=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        with torch.no_grad():
            out=model.generate(**enc,max_new_tokens=args.max_new,do_sample=False,use_cache=True,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        texts=tok.batch_decode(out[:,enc['input_ids'].shape[1]:],skip_special_tokens=True)
        for r,ex,txt in zip(batch,exps,texts):
            obj=extract_json(txt)
            exp_route=ex['route']; exp_tasks=EXPECT_TASKS[exp_route]
            valid=isinstance(obj,dict) and isinstance(obj.get('route'),str) and isinstance(obj.get('tasks'),list) and isinstance(obj.get('verify'),str)
            pr=obj.get('route') if isinstance(obj,dict) else None
            pt=[t.get('expert') for t in obj.get('tasks',[]) if isinstance(t,dict)] if isinstance(obj,dict) else None
            route_ok=(pr==exp_route)
            tasks_ok=(pt==exp_tasks)
            preds.append({'query':r['query'],'expected_route':exp_route,'pred_route':pr,'expected_tasks':exp_tasks,'pred_tasks':pt,'route_ok':route_ok,'tasks_ok':tasks_ok,'schema_ok':valid,'raw':txt,'parsed':obj})
        print(f'{min(k+args.batch,len(rows))}/{len(rows)} elapsed={time.time()-t0:.1f}s',flush=True)
    n=len(preds); valid=sum(p['schema_ok'] for p in preds); racc=sum(p['route_ok'] for p in preds); tacc=sum(p['tasks_ok'] for p in preds)
    summary={'n':n,'schema_ok':valid,'route_acc':racc/n,'task_acc':tacc/n,'by_route':{}}
    for rt in ['math','code','mixed','fallback']:
        rs=[p for p in preds if p['expected_route']==rt]
        if rs: summary['by_route'][rt]={'n':len(rs),'route_acc':sum(p['route_ok'] for p in rs)/len(rs),'task_acc':sum(p['tasks_ok'] for p in rs)/len(rs)}
    print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)
    wrong=[p for p in preds if not (p['schema_ok'] and p['route_ok'] and p['tasks_ok'])]
    for p in wrong:
        print('WRONG exp',p['expected_route'],'pred',p['pred_route'],'schema',p['schema_ok'],'Q:',p['query'][:90],'RAW:',repr(p['raw'][:160]),flush=True)
    json.dump({'summary':summary,'results':preds},open(args.out,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('WROTE',args.out,flush=True)
if __name__=='__main__': main()
