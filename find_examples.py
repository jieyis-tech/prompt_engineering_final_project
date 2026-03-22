import json, sys, pathlib
sys.stdout.reconfigure(encoding='utf-8')

base = pathlib.Path(r'c:\学习资料\研1\mini3\prompt engineering\final project\Replicate\results\runs')
llama_dir = base / 'together_meta-llama-Meta-Llama-3.1-8B-Instruct-Turbo_n9_m1100'

def load_with_correct(jsonl_path):
    records = []
    for line in jsonl_path.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if not r.get('skipped'):
            r['correct'] = str(r['pred']).strip() == str(r['gold']).strip()
            records.append(r)
    return records

sc_file = sorted(llama_dir.glob('gsm8k*self-consistency*.jsonl'))[0]
cot_file = sorted(llama_dir.glob('gsm8k*cot*.jsonl'))[0]

sc_records = load_with_correct(sc_file)
cot_records = load_with_correct(cot_file)

print(f"SC total: {len(sc_records)}, correct: {sum(r['correct'] for r in sc_records)}")
print(f"CoT total: {len(cot_records)}, correct: {sum(r['correct'] for r in cot_records)}")

# match by idx
cot_by_idx = {r['idx']: r for r in cot_records}

# SC correct, CoT wrong
print("\n=== POSITIVE EXAMPLE: SC helped (SC correct, CoT wrong) ===")
found = 0
for r in sc_records:
    cot = cot_by_idx.get(r['idx'])
    if not cot:
        continue
    if r['correct'] and not cot['correct'] and found < 1:
        q = r['paths'][0].split('\n')[0].replace('Q: ','')
        print(f"Question: {q}")
        print(f"Gold answer: {r['gold']}")
        print(f"CoT (wrong) pred: {cot['pred']}")
        print(f"SC (correct) pred: {r['pred']}")
        print(f"SC reasoning path (first):\n{r['paths'][0][:500]}")
        found += 1

# SC wrong, CoT correct
print("\n=== NEGATIVE EXAMPLE: SC hurt (SC wrong, CoT correct) ===")
found2 = 0
for r in sc_records:
    cot = cot_by_idx.get(r['idx'])
    if not cot:
        continue
    if not r['correct'] and cot['correct'] and found2 < 1:
        q = r['paths'][0].split('\n')[0].replace('Q: ','')
        print(f"Question: {q}")
        print(f"Gold answer: {r['gold']}")
        print(f"CoT (correct) pred: {cot['pred']}")
        print(f"SC (wrong) pred: {r['pred']}")
        found2 += 1
