from importlib import util
from pathlib import Path
import json
import sys

PICKS = (1802, 5765)
ROOT = Path.home() / 'agentic-rl-task01-data'

def import_file(name, path):
    spec = util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load pinned demo source')
    mod = util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

local = import_file('task01_local_data', ROOT / 'run-grpo-local.py')

def selected_train():
    data = local.local_train()
    assert len(data) == 7473 and all(1 < i < len(data) for i in PICKS)
    data = data.select([*PICKS, *(i for i in range(len(data)) if i not in PICKS)])
    return data

if sys.argv[1:] == ['--check-data']:
    ds = selected_train()
    assert ds[0]['answer'].rsplit('####', 1)[1].strip() == '207'
    assert ds[1]['answer'].rsplit('####', 1)[1].strip() == '25'
    print(f'Data check passed: picks={PICKS}; reference work steps={[ds[i]["answer"].count("<<") for i in (0, 1)]}; total={len(ds)}')
    sys.exit(0)

demo = import_file('task01_grpo_selected', local.DEMO)
config = demo.parse_args()
assert (config.base_model, config.steps, config.batch_size, config.group_size, config.max_tokens, config.seed, config.loss_fn, config.swanlab_mode, config.all_data) == ('Qwen/Qwen3.5-4B', 1, 2, 4, 512, 42, 'importance_sampling', 'online', False)
demo.load_gsm8k_train = selected_train
base_rollout = demo.run_rollout_group
n = 0

def log_group(*args, **kwargs):
    global n
    group = base_rollout(*args, **kwargs)
    print('GROUP_METRICS ' + json.dumps({'row': PICKS[n], 'rewards': [r.reward for r in group], 'advantages': [r.advantage for r in group], 'completion_tokens': [len(r.tokens) for r in group]}), flush=True)
    n += 1
    return group

demo.run_rollout_group = log_group
demo.main(config)
