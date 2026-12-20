"""Reconstruct aligned iCorpus sentences. Dry run by default, --write creates a new directory."""
from difflib import SequenceMatcher
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata as ud
from bisect import bisect_left
from collections import Counter
from pathlib import Path

from rapidfuzz import fuzz, process

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "reconstructed"
SEED = 42
LIMITS = [20, 40, 60, 80, 100]
inputs = []


def norm(x):
    return ''.join(ud.normalize('NFC', x).split())


def key(x):
    return ''.join(c for c in norm(x) if not ud.category(c).startswith('P')).replace('台', '臺')


def load(path):
    inputs.append(path)
    return path.read_text(encoding='utf-8-sig').splitlines()


def raw(name):
    return [''] + list(map(norm, load(next((DATA / 'raw').rglob(name + '.txt')))))


z, t = raw('原始華語'), raw('自動標人工改漢字')
assert len(z) == len(t) == 64111
test = list(map(json.loads, load(DATA / 'splits/test.jsonl')))
assert len(test) == 100
safe = set()
for r in csv.DictReader(load(DATA / 'processed/icorpus_leakage_filtered.csv')):
    i = int(r['pair_id'])
    assert (z[i], t[i]) == (norm(r['source_zh']), norm(r['target_nan']))
    if r['is_length_outlier'] == 'False':
        safe.add(i)
for file, prefix in [('dev_review_log', ''), ('pool_review_log', 'pool_')]:
    for r in csv.DictReader(load(DATA / 'splits' / (file + '.csv'))):
        if r[prefix + 'review_decision'] != 'keep':
            safe.discard(int(r['pair_id']))


def grams(x, n=10):
    return {x[i:i+n] for i in range(len(x)-n+1)}


def fields(row):
    return key(row['source_zh']), key(row['target_nan'])


def bucket(row):
    return bisect_left(LIMITS, len(norm(row['source_zh'])))


def counts(rows):
    return [sum(bucket(r) == b for r in rows) for b in range(6)]


def aligned(x, y):
    if not x or not y or x[-1] != y[-1] or re.search('[*⿰-⿻�]', x+y):
        return False
    if re.findall('[0-9０-９]+', x) != re.findall('[0-9０-９]+', y):
        return False
    a, b = key(x), key(y)
    return bool(a and b and 0.68 <= len(b)/len(a) <= 1.6 and
                sum((Counter(a) & Counter(b)).values()) >= 0.22 * min(len(a), len(b)))


def balanced(x):
    return all(x.count(l) == x.count(r) for l, r in ['「」','『』','（）','《》','【】','()'])


# Byline markers are proxies, not genuine article identifiers.
groups = [0]
for i, x in enumerate(z[1:], 1):
    groups.append(i if x.endswith('報導') else groups[-1])
testgrams = set().union(*(grams(k) for r in test for k in fields(r)))
blocked = set()
for i in range(1, len(z)):
    if any(grams(key(v[i])) & testgrams for v in (z,t)):
        blocked.add(groups[i])

for i in range(1, len(z)-1):
    if any(grams(key(v[i][-9:]+v[i+1][:9])) & testgrams for v in (z,t)):
        blocked.update(groups[i:i+2])

end = ('。', '！', '？')
rows = []
start = 1
for i in range(1, len(z)):
    if not z[i].endswith(end):
        continue
    lo, start = start, i+1
    ids = list(range(lo, i+1))
    if not (lo > 1 and t[lo-1].endswith(end) and groups[i] not in blocked
            and groups[lo] == groups[i] and all(j in safe for j in ids)
            and all(z[j].endswith(('，','、','；','：')) for j in ids[:-1])
            and all(aligned(z[j], t[j]) for j in ids)):
        continue
    x, y = ''.join(z[lo:i+1]), ''.join(t[lo:i+1])
    if not (6 <= len(x) <= 186 and balanced(x) and balanced(y) and x != y):
        continue
    rows.append(dict(id=lo, original_pair_ids=ids, group_id=groups[i],
                     source_zh=x, target_nan=y, source_length=len(x)))
print('preliminary', counts(rows), len(blocked))



def edits(i):
    x, y = key(z[i]), key(t[i])
    return [(x[a:b], y[c:d]) for op,a,b,c,d in SequenceMatcher(None, x, y).get_opcodes()
            if op != 'equal']


freq = Counter(e for i in safe for e in edits(i))
risks = {}
for r in rows:
    changes = [e for i in r['original_pair_ids'] for e in edits(i)]
    risks[r['id']] = [a+'→'+b for a,b in changes if freq[a,b] < 3 and max(len(a),len(b)) >= 2]
rows = [r for r in rows if all(max(map(len, e.split('→'))) <= 4 for e in risks[r['id']]) and not re.search('[a-zA-Z]{2,}[0-9]|福挲鴨媽|內蚵沐捎', r['target_nan'])]
print('supported', counts(rows))

# Conservative exclusions after inspecting rare substitutions in pilot draws.
suspect = {29578,24463,26767,30838,47900,5684,17552,5310,4239,3317,27756,24555,
26188,27631,20707,551,24326,25726,17585,21926,49748,21708,49117,44706,49938,
27878,10181,29703,22155,62567,21380,28681,50822,26496,29822,25699,1135,28506,
31672,31722,19060,46459,48839,21884,28885,24652,48487,26693,23536,6077,20655,
6015,16000,21906,44340,18871,38885,10643,20273,31204,30376,31179,25789,28830,11163,53418,21203,10191,30695,23612,25172,25272,21079,2257,30126,24953,40228,16831,15193,21738,32801,541,37165,29338,5674,20565}
rows = [r for r in rows if r['id'] not in suspect]

def conflict(k, refs):
    return (any(k in ref or ref in k for ref in refs)
            or process.extractOne(k, refs, scorer=fuzz.partial_ratio, score_cutoff=80) is not None)


def index(records):
    keys = list(zip(*map(fields, records)))
    chunks = set().union(*(grams(k) for pair in keys for k in pair))
    return keys, chunks


def matches(row, idx):
    refs, chunks = idx
    return any(grams(k) & chunks or conflict(k, other)
               for k, other in zip(fields(row), refs))


test_index = index(test)
candidates = [r for r in rows if not matches(r, test_index)]
print('after test', counts(candidates))
rng = random.Random(SEED)
used = set()
seen = [set(), set()]
chosen_chunks = set()


def pick(scale, forbidden=None):
    selected = []
    targets = [len(norm(r['source_zh'])) for r in test]*scale
    rng.shuffle(targets)
    targets.sort(key=lambda x: [0,5,4,3,2,1].index(bisect_left(LIMITS,x)))
    bins = [[] for _ in range(6)]
    for r in candidates:
        bins[bucket(r)].append(r)
    for length in targets:
        choices = bins[bisect_left(LIMITS, length)]
        def cost(r):
            return abs(length-r['source_length']) + sum(len(e)-2 for e in risks[r['id']])*20 + noise[r['id']]*3
        choices.sort(key=cost, reverse=True)
        while choices:
            r = choices.pop()
            pair = fields(r)
            group = r['group_id']
            chunks = grams(pair[0]) | grams(pair[1])
            if (group in used or chunks & chosen_chunks or any(k in s for k,s in zip(pair,seen))
                    or (forbidden and matches(r, forbidden))):
                continue
            if forbidden and any(any(conflict(k, refs) for k, refs in zip((key(z[i]),key(t[i])), forbidden[0]) if len(k)>=6)
                                 for i in r['original_pair_ids']):
                continue
            selected.append(r)
            used.add(group)
            chosen_chunks.update(chunks)
            for k,s in zip(pair,seen):
                s.add(k)
            break
        else:
            raise ValueError(('insufficient candidates', length, counts(selected)))
    rng.shuffle(selected)
    return selected


noise = {r['id']:random.Random(SEED+r['id']).random() for r in candidates}
dev = pick(1)
pool = pick(10, index(dev))
for sample in (dev,pool):
    print(counts(sample), sum(r['source_length'] for r in sample)/len(sample),
          sum(bool(risks[r['id']]) for r in sample))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(name, rows):
    with (OUT / (name+'.jsonl')).open('x', encoding='utf8') as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)


assert counts(dev) == counts(test) and counts(pool) == [10*n for n in counts(test)]
assert len(used) == len(dev)+len(pool) == 1100
assert not ({i for r in dev for i in r['original_pair_ids']} &
            {i for r in pool for i in r['original_pair_ids']})
if __name__ == '__main__' and sys.argv[1:] == ['--write']:
    OUT.mkdir(exist_ok=False)
    write_jsonl('candidates', candidates)
    write_jsonl('development', dev)
    write_jsonl('example_pool', pool)
    for name, field in [('inputs','source_zh'),('references','target_nan')]:
        write_jsonl('development_'+name, [dict(id=r['id'], **{field:r[field]}) for r in dev])
    with (OUT/'review.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split','id','source_zh','target_nan','rare_edits','status','note'])
        for name, records in [('development', dev), ('example_pool',pool)]:
            for r in sorted(records,key=lambda x:-len(risks[x['id']])):
                writer.writerow([name,r['id'],*map(r.get,['source_zh','target_nan']),
                                 '|'.join(risks[r['id']]),'pending',''])
    meta = dict(seed=SEED, length_upper_bounds=LIMITS+['above 100'],
                counts={k:counts(v) for k,v in [('test',test),('candidates',candidates),
                                                ('development',dev),('example_pool',pool)]},
                group='Nearest preceding 報導 line, heuristic only. One selection per group.',
                leakage='No cross-split normalized substring, 10-gram or partial_ratio >=80 on full source and target. Test lengths used for sampling.',
                alignment='Automatic filters only. Review pending. Candidates include selected rows. Do not use old splits together with these.',
                inputs={p.relative_to(DATA).as_posix():digest(p) for p in inputs},
                script=digest(Path(__file__)), outputs={p.name:digest(p) for p in sorted(OUT.iterdir())})
    with (OUT/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
