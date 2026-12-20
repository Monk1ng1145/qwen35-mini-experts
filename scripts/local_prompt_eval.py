#!/usr/bin/env python3
import json, os, re, random, time, urllib.request, sys
TEST=r"C:\Users\Administrator\Desktop\pod_work\data\gsm8k_test.jsonl"
OUT=r"C:\Users\Administrator\Desktop\pod_work\data\local_prompt_results.jsonl"
URL="http://127.0.0.1:11434/api/generate"; MODEL="qwen35-08b-q4km"
N=int(sys.argv[1]) if len(sys.argv)>1 else 20
BUDGET=int(sys.argv[2]) if len(sys.argv)>2 else 2048
VARIANTS=['concise_rule','no_thinking','system_concise','direct_no_think']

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

def gsm_num(s):
    if s is None: return None
    m=re.search(r'-?\d+(?:\.\d+)?', s.replace(',','').replace('$','').strip())
    return float(m.group(0)) if m else None

def gold_num(ans):
    if '####' in ans: ans=ans.split('####')[-1]
    return gsm_num(ans)

rows=[json.loads(l) for l in open(TEST,encoding='utf-8') if l.strip()]
random.Random(3).shuffle(rows); rows=rows[:N]

def make_prompt(v,q):
    base_inst="Please reason step by step, and put your final answer within \\boxed{}."
    if v=='concise_rule':
        user=q.strip()+"\nSolve this problem. Be concise: think in at most 6 short steps. Do not repeat the question or second-guess yourself. As soon as you have the answer, stop thinking and write the final answer as \\boxed{number}."
        return "<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n<think>\n"
    if v=='no_thinking':
        user=q.strip()+"\nPlease reason step by step, and put your final answer within \\boxed{}."
        return "<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if v=='system_concise':
        user=q.strip()+"\n"+base_inst
        return "<|im_start|>system\nYou are a careful, concise math solver. Never repeat the question or check your work endlessly. After at most a few steps, output the final answer as \\boxed{} and stop.<|im_end|>\n<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n<think>\n"
    if v=='direct_no_think':
        user=q.strip()+"\nAnswer with a short explanation and the final number only."
        return "<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n"

done=set()
if os.path.exists(OUT):
    for l in open(OUT,encoding='utf-8'):
        try:
            r=json.loads(l); done.add((r['variant'],r['qid'],r['budget']))
        except: pass
print('items',len(rows),'done',len(done),flush=True)
for v in VARIANTS:
    t0=time.time(); okn=boxn=stopn=0; n=0
    for qid,r in enumerate(rows):
        if (v,qid,BUDGET) in done: continue
        prompt=make_prompt(v,r['question'])
        body={"model":MODEL,"prompt":prompt,"raw":True,"stream":False,"options":{"num_predict":BUDGET,"temperature":0,"top_p":1,"num_ctx":4096 if BUDGET<=2048 else 8192,"stop":["<|im_end|>"]}}
        req=urllib.request.Request(URL,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        try:
            resp=json.load(urllib.request.urlopen(req,timeout=300)); text=resp.get('response','')
            box=extract_boxed(text); pn=gsm_num(box); gn=gold_num(r['answer']); ok=pn is not None and gn is not None and abs(pn-gn)<1e-4
            rec={'variant':v,'budget':BUDGET,'qid':qid,'question':r['question'],'gold':gn,'response':text,'box':box,'pred':pn,'correct':ok,'eval_count':resp.get('eval_count'),'done_reason':resp.get('done_reason')}
        except Exception as e: rec={'variant':v,'budget':BUDGET,'qid':qid,'error':repr(e),'correct':False}
        with open(OUT,'a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
        n+=1; okn+=int(bool(rec.get('correct'))); boxn+=int(bool(rec.get('box'))); stopn+=int(rec.get('done_reason')=='stop')
        print(f'{v} {qid+1}/{len(rows)} ok={int(bool(rec.get("correct")))} box={bool(rec.get("box"))} tokens={rec.get("eval_count")} reason={rec.get("done_reason")} elapsed={time.time()-t0:.1f}s',flush=True)
    print(f'=== {v} @{BUDGET}: correct {okn}/{n} boxed {boxn}/{n} stop {stopn}/{n} elapsed {time.time()-t0:.1f}s',flush=True)
