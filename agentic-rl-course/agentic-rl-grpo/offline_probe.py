"""Exercise the pinned GRPO demo with synthetic samples, never the PyTRIO API."""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace


def load_demo(path):
    spec = importlib.util.spec_from_file_location("demo_sync", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_reward(demo):
    # The only sampler in this script returns fixtures in memory.
    examples = [
        (r"first \boxed{120}, then \boxed{12}", 1.0),
        (r"final \boxed{120}", 0.0),
        (r"final \boxed{12.}", 1.0),
        (r"final \boxed{12.0}", 0.0),
        ("final 12", 0.0),
    ]
    for text, expected in examples:
        assert demo.grade_answer(text, "12") == expected, text

    def fixture_group(texts):
        result = SimpleNamespace(sequences=[
            SimpleNamespace(text=text, tokens=[3, 4], logprobs=[-1.0, -1.1])
            for text in texts
        ])

        def sample(**kwargs):
            assert kwargs["num_samples"] == len(texts)
            return SimpleNamespace(result=lambda: result)

        return demo.run_rollout_group(
            SimpleNamespace(sample=sample), None, [1, 2], "12",
            demo.trio.SamplingParams(max_tokens=2), len(texts),
        )

    mixed = fixture_group([examples[i][0] for i in (0, 1, 2, 4)])
    degenerate = fixture_group([examples[0][0]] * 4)
    rewards = [s.reward for s in mixed]
    advantages = [s.advantage for s in mixed]
    assert rewards == [1.0, 0.0, 1.0, 0.0]
    assert advantages == [0.5, -0.5, 0.5, -0.5]
    assert [s.advantage for s in degenerate] == [0.0] * 4
    datum = demo.build_grpo_datum([1, 2], mixed[0])
    mask = demo.get_float_tensor_values(datum, "advantages")
    assert mask == [0.0, 0.5, 0.5]
    return {
        "grade_answer": [{"text": t, "reward": r} for t, r in examples],
        "mixed_reward": rewards, "mixed_advantage": advantages,
        "all_correct_advantage": [s.advantage for s in degenerate],
        "prompt_and_completion_token_advantage": mask,
    }


def check_loss(demo):
    # IS/PPO are textbook reference objectives, NOT the server implementations.
    # CISPO calls the actual course function, with the same synthetic logprobs.
    torch = demo.torch
    ratios = [1.4, 1.4, 0.6, 0.6, 1.0, 6.0, 1.0]
    advantages = [1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 0.0]
    expected = {
        "is": [-1.4, 1.4, -0.6, 0.6, -1.0, -6.0, 0.0],
        "ppo_0.8_1.2": [0.0, 1.4, -0.6, 0.0, -1.0, 0.0, 0.0],
        "cispo_0.8_1.2": [-1.2, 1.2, -0.8, 0.8, -1.0, -1.2, 0.0],
        "cispo_0_4_default": [-1.4, 1.4, -0.6, 0.6, -1.0, -4.0, 0.0],
    }
    old = [-3.0 - math.log(r) for r in ratios]
    target = torch.full((len(ratios),), -3.0, requires_grad=True)
    relative = torch.exp(target - torch.tensor(old))
    adv = torch.tensor(advantages)
    is_loss = -(relative * adv).sum()
    ppo_loss = -torch.minimum(relative * adv, relative.clamp(0.8, 1.2) * adv).sum()
    grads = {
        "is": torch.autograd.grad(is_loss, target, retain_graph=True)[0].tolist(),
        "ppo_0.8_1.2": torch.autograd.grad(ppo_loss, target)[0].tolist(),
    }
    cispo_stats = {}
    for name, low, high, clip_fraction in (
        ("cispo_0.8_1.2", 0.8, 1.2, 5 / 6),
        ("cispo_0_4_default", 0.0, 4.0, 1 / 6),
    ):
        actual_cispo = demo.make_cispo_loss_fn([old], [advantages], low, high)
        loss, stats = actual_cispo([None], [target])
        grads[name] = torch.autograd.grad(loss, target)[0].tolist()
        assert stats["cispo/train_tokens"] == 6
        assert math.isclose(stats["cispo/clip_fraction"], clip_fraction, abs_tol=1e-6)
        cispo_stats[name] = {key: round(val, 6) for key, val in stats.items()}
    for key, observed in grads.items():
        for current, ref in zip(observed, expected[key], strict=True):
            assert math.isclose(current, ref, abs_tol=1e-5), (key, observed)
    return {
        "ratio": ratios, "advantage": advantages,
        "d_loss_d_current_logprob": {k: [round(x, 5) for x in v] for k, v in grads.items()},
        "cispo_metrics": cispo_stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_demo", type=Path)
    args = parser.parse_args()
    demo = load_demo(args.upstream_demo.resolve())
    print(json.dumps({
        "status": "passed",
        "scope": "offline CPU, synthetic inputs; no API or training calls",
        "reward_probe": check_reward(demo),
        "loss_probe": check_loss(demo),
    }, indent=2))


if __name__ == "__main__":
    main()
