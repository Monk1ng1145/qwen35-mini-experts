#!/usr/bin/env python3
import argparse, json, gc, re, time, math, random
import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--base', default='/root/models/Qwen3.5-0.8B')
    p.add_argument('--sft', default='/root/outputs/qwen35_08b_math_sft_ep1/final')
    p.add_argument('--dev', default='/root/data/math_sft_dev.jsonl')
    p.add_argument('--gsm', default='/root/data/gsm8k/main/test-00000-of-00001.parquet')
    p.add_argument('--n_dev', type=int, default=40)
    p.add_argument('--n_gsm', type=int, default=60)
    p.add_argument('--max_new', type=int, default=1024)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--out', default='/root/eval_results.json')
    p.add_argument('--mode', default='both')
    return p.parse_args()

def extract_boxed(s):
    idx=s.rfind('\\boxed{')
    if idx<0: return None
    i=idx+len('\\boxed{'); depth=1; out=[]
    while i<len(s) and depth>0:
        c=s[i]
        if c=='{': depth+=1; out.append(c)
        elif c=='}':
            depth-=1
            if depth>0: out.append(c)
        else: out.append(c)
        i+=1
    return ''.join(out).strip() if depth==0 else None

def norm(s):
    if s is None: return ''
    s=s.replace('\n',' ').replace('\\,','').replace('\\!','').replace('\\ ','')
    s=s.replace('\\left','').replace('\\right','').replace('\\displaystyle','').replace('$','')
    s=re.sub(r'\s+',' ',s).strip()
    s=s.rstrip('.,; ')
    return s

def gsm_num(s):
    if s is None: return None
    t=s.replace(',','').replace('$','').strip()
    m=re.search(r'-?\d+(?:\.\d+)?', t)
    if not m: return None
    try: return float(m.group(0))
    except: return None

def gold_gsm(ans):
    if '####' in ans: ans=ans.split('####')[-1]
    return gsm_num(ans)

def load_items(args):
    rows=[json.loads(l) for l in open(args.dev) if l.strip()]
    aops=[r for r in rows if r['source']=='AoPS']; mse=[r for r in rows if r['source']!='AoPS']
    random.Random(1).shuffle(aops); random.Random(2).shuffle(mse)
    half=max(1,args.n_dev//2); sel=aops[:half]+mse[:args.n_dev-half]
    dev=[{'kind':'dev','id':f'dev_{i}','source':r['source'],'prompt':r['prompt'],'ref':r.get('target',''),'gold':extract_boxed(r.get('target',''))} for i,r in enumerate(sel)]
    import pyarrow.parquet as pq
    t=pq.read_table(args.gsm).to_pylist()
    random.Random(3).shuffle(t)
    gsm=[]
    for i,r in enumerate(t[:args.n_gsm]):
        user=r['question'].strip()+"\nPlease reason step by step, and put your final answer within \\boxed{}."
        gsm.append({'kind':'gsm8k','id':f'gsm_{i}','source':'gsm8k','question':user,'ref':r['answer'],'gold':str(gold_gsm(r['answer']))})
    return dev, gsm

@torch.no_grad()
def run_model(path, tok, items, args, tag):
    print(f'=== loading {tag}: {path}', flush=True)
    model=AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True, use_kernels=False).to('cuda')
    model.eval()
    results=[]
    t0=time.time()
    for k in range(0,len(items),args.batch):
        batch=items[k:k+args.batch]
        prompts=[]
        for it in batch:
            if 'prompt' in it: prompts.append(it['prompt'])
            else:
                prompts.append(tok.apply_chat_template([{'role':'user','content':it['question']}], tokenize=False, add_generation_prompt=True, enable_thinking=True))
        tok.padding_side='left'
        enc=tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        out=model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        new=out[:, enc['input_ids'].shape[1]:]
        texts=tok.batch_decode(new, skip_special_tokens=True)
        for it, txt in zip(batch,texts):
            box=extract_boxed(txt)
            rec={'id':it['id'],'kind':it['kind'],'source':it['source'],'pred_box':box,'len':len(txt),'gen':txt[-3000:]}
            if it['kind']=='dev':
                rec['gold_box']=it['gold']; rec['correct']= (norm(box)!='' and norm(box)==norm(it['gold']))
            else:
                pn=gsm_num(box); gn=gsm_num(it['gold']); rec['gold_num']=gn; rec['pred_num']=pn
                rec['correct']= (pn is not None and gn is not None and abs(pn-gn)<1e-4)
            results.append(rec)
        print(f'{tag} {min(k+args.batch,len(items))}/{len(items)} elapsed={time.time()-t0:.0f}s last_box={box!r}', flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    return results

def summarize(results):
    out={}
    for kind in ['dev','gsm8k']:
        rs=[r for r in results if r['kind']==kind]
        if rs:
            out[kind]={'n':len(rs),'acc':sum(r['correct'] for r in rs)/len(rs),'boxed_rate':sum(bool(r['pred_box']) for r in rs)/len(rs)}
    for src in sorted(set(r['source'] for r in results if r['kind']=='dev')):
        rs=[r for r in results if r['kind']=='dev' and r['source']==src]
        out['dev_'+src]={'n':len(rs),'acc':sum(r['correct'] for r in rs)/len(rs)}
    return out

def main():
    args=parse_args()
    tok=AutoTokenizer.from_pretrained(args.base, trust_remote_code=True, local_files_only=True)
    dev,gsm=load_items(args)
    items=dev+gsm
    all_res={}
    t0=time.time()
    if args.mode in ('both','base'):
        r=run_model(args.base,tok,items,args,'base'); all_res['base']={'summary':summarize(r),'results':r}; print('BASE',all_res['base']['summary'],flush=True)
    if args.mode in ('both','sft'):
        r=run_model(args.sft,tok,items,args,'sft'); all_res['sft']={'summary':summarize(r),'results':r}; print('SFT',all_res['sft']['summary'],flush=True)
    out={'args':vars(args),'elapsed':time.time()-t0,'res':all_res}
    json.dump(out,open(args.out,'w'),ensure_ascii=False,indent=1)
    print('WROTE',args.out,flush=True)
if __name__=='__main__': main()
