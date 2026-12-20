#!/usr/bin/env python3
"""Evaluate local Ollama Qwen3.5-0.8B (Q4_K_M GGUF) on a fixed GSM8K test subset
under several num_predict (token budget) values."""
import json, os, re, random, time, urllib.request, sys

TEST = r"C:\Users\Administrator\Desktop\pod_work\data\gsm8k_test.jsonl"
OUT = r"C:\Users\Administrator\Desktop\pod_work\data\local_budget_results.jsonl"
URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen35-08b-q4km"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
BUDGETS = [int(x) for x in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['512','1024','1536','2048','4096','8192'])]

def extract_boxed(s):
    idx = s.rfind('\\boxed{')
    if idx < 0:
        return None
    i = idx + len('\\boxed{'); depth = 1; out = []
    while i < len(s) and depth > 0:
        c = s[i]
        if c == '{':
            depth += 1; out.append(c)
        elif c == '}':
            depth -= 1
            if depth > 0: out.append(c)
        else:
            out.append(c)
        i += 1
    return ''.join(out).strip() if depth == 0 else None

def gsm_num(s):
    if s is None: return None
    t = s.replace(',', '').replace('$', '').strip()
    m = re.search(r'-?\d+(?:\.\d+)?', t)
    if not m: return None
    try: return float(m.group(0))
    except: return None

def gold_num(ans):
    if '####' in ans: ans = ans.split('####')[-1]
    return gsm_num(ans)

rows = []
with open(TEST, encoding='utf-8') as f:
    for line in f:
        if line.strip(): rows.append(json.loads(line))
random.Random(3).shuffle(rows)
rows = rows[:N]

done = set()
if os.path.exists(OUT):
    with open(OUT, encoding='utf-8') as f:
        for line in f:
            try:
                r = json.loads(line); done.add((r['budget'], r['qid']))
            except: pass

print(f'items={len(rows)} budgets={BUDGETS} done_pairs={len(done)}', flush=True)
for budget in BUDGETS:
    t0 = time.time(); n_done = 0; n_ok = 0; n_box = 0
    for qid, r in enumerate(rows):
        if (budget, qid) in done:
            # load cached for summary
            continue
        user = r['question'].strip() + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        prompt = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        num_ctx = 2048 if budget <= 1024 else (4096 if budget <= 2048 else (8192 if budget <= 4096 else 16384))
        body = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False,
                "options": {"num_predict": budget, "temperature": 0, "top_p": 1, "num_ctx": num_ctx, "stop": ["<|im_end|>"]}}
        req = urllib.request.Request(URL, data=json.dumps(body).encode('utf-8'), headers={'Content-Type': 'application/json'})
        try:
            resp = json.load(urllib.request.urlopen(req, timeout=600))
            text = resp.get('response', ''); box = extract_boxed(text)
            pn = gsm_num(box); gn = gold_num(r['answer'])
            ok = pn is not None and gn is not None and abs(pn - gn) < 1e-4
            rec = {'budget': budget, 'qid': qid, 'question': r['question'], 'gold': gn, 'response': text, 'box': box, 'pred': pn, 'correct': ok,
                   'eval_count': resp.get('eval_count'), 'done_reason': resp.get('done_reason'),
                   'eval_duration_s': (resp.get('eval_duration') or 0) / 1e9, 'total_s': round(time.time() - t0, 1)}
        except Exception as e:
            rec = {'budget': budget, 'qid': qid, 'error': repr(e), 'correct': False}
        with open(OUT, 'a', encoding='utf-8') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        n_done += 1
        if rec.get('correct'): n_ok += 1
        if rec.get('box'): n_box += 1
        print(f'budget={budget} {qid+1}/{len(rows)} ok={int(bool(rec.get("correct")))} boxed={bool(rec.get("box"))} eval_count={rec.get("eval_count")} reason={rec.get("done_reason")} elapsed={time.time()-t0:.1f}s', flush=True)
    print(f'=== budget {budget}: correct {n_ok}/{n_done} boxed {n_box}/{n_done} elapsed {time.time()-t0:.1f}s', flush=True)

# final summary over all saved records
allr = [json.loads(l) for l in open(OUT, encoding='utf-8') if l.strip()]
print('=== SUMMARY ===', flush=True)
for b in BUDGETS:
    rs = [r for r in allr if r['budget'] == b and r['qid'] < len(rows)]
    if rs:
        print(f'budget {b}: n={len(rs)} acc={sum(bool(r.get("correct")) for r in rs)/len(rs):.3f} boxed={sum(bool(r.get("box")) for r in rs)/len(rs):.3f} avg_eval_tokens={sum(r.get("eval_count") or 0 for r in rs)/len(rs):.1f}', flush=True)
