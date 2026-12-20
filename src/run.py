"""Unified experiment entry point. Run python src/run.py --help."""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['test', 'cross_model', 'shots', 'reverse'], required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('backend', ROOT/'src/core.py')
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    config = json.loads((ROOT/'configs/experiments.json').read_text()) [args.experiment]
    source = ROOT/'data'/config['data']
    pool_path = ROOT/'data/reconstructed_v3/example_pool.jsonl'
    rows = backend.read_jsonl(source)
    if args.experiment == 'reverse':
        pool_path = ROOT/'data/reconstructed_v3/example_pool.jsonl'
        rows = [dict(id=r['id'],source_zh=r['target_nan']) for r in rows]
        pool = [dict(r,source_zh=r['target_nan'],target_nan=r['source_zh']) for r in backend.read_jsonl(pool_path)]
        backend.SYSTEM = backend.SYSTEM.replace('華語至臺灣台語','臺灣台語至華語').replace('華語原文','臺灣台語原文').replace('以漢字為主的臺灣台語','華語')
        raise SystemExit('Reverse experiment remains available under archive/experiments/v3_dev_r0_r4/v3_dev_r0_r4/run_v3_r.py. It has not been migrated to the unified entry point.')
    else:
        rows = [dict(id=r['id'],source_zh=r['source_zh']) for r in rows]
        pool = backend.read_jsonl(pool_path)
    pool.sort(key=lambda r:r['id'])
    arms = {k:tuple(v) for k,v in config['arms'].items()}
    jobs = backend.make_jobs(rows,pool,arms)
    print('Verified',len(rows),'inputs,',len(pool),'examples,',len(jobs),'jobs')
    if args.dry_run:
        return
    if not args.model:
        parser.error('--model required')
    args.model = args.model.resolve()
    output = ROOT/'results/runs'
    output.mkdir(parents=True,exist_ok=True)
    args.output = output/f'{args.experiment}_{args.model.name}.jsonl'
    import hashlib
    backend.hashes = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,pool_path)}
    backend.run(args,jobs,arms)

if __name__ == '__main__':
    main()
