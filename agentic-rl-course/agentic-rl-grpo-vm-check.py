"""Run from the course repo with its VM venv. Uses fixed replies, no cloud calls."""

import runpy
from statistics import mean, pstdev
from types import SimpleNamespace


class FixedSampler:
    """Returns the same shape of result as a sampler, without calling PyTRIO."""

    def __init__(self, replies):
        self.replies = replies

    def sample(self, *, prompt, num_samples, sampling_params, return_text):
        assert num_samples == len(self.replies) and return_text
        sequences = [
            SimpleNamespace(text=reply, tokens=[21, 22], logprobs=[-0.8, -1.2])
            for reply in self.replies
        ]
        return SimpleNamespace(result=lambda: SimpleNamespace(sequences=sequences))


def main():
    demo = runpy.run_path("experiments/grpo/01-demo-sync.py")
    trio = demo["trio"]
    prompt = [11, 12, 13]
    params = trio.SamplingParams(max_tokens=2)

    def rollout(replies):
        return demo["run_rollout_group"](
            sampling_client=FixedSampler(replies),
            tokenizer=None,  # Every fixed sequence already includes its text.
            prompt_tokens=prompt,
            ground_truth="1000",
            sampling_params=params,
            group_size=len(replies),
        )

    samples = rollout([r"\boxed{7} ... \boxed{1,000}", r"\boxed{1000.}", r"\boxed{1000}", "1000"])
    rewards = [sample.reward for sample in samples]
    advantages = [sample.advantage for sample in samples]
    sigma = pstdev(rewards)
    print("rewards =", rewards, "group mean =", mean(rewards))
    print("course advantages =", advantages)
    print("std-normalized =", [round(a / sigma, 3) for a in advantages] if sigma else [0.0] * len(advantages))

    datum = demo["build_grpo_datum"](prompt, samples[0])
    assert datum.model_input == trio.ModelInput.from_ints([11, 12, 13, 21])
    print("model_input =", [11, 12, 13, 21])
    for key, tensor in datum.loss_fn_inputs.items():
        print(key, "=", [round(x, 4) if isinstance(x, float) else x for x in tensor.data])

    correct, wrong = r"\boxed{1000}", r"\boxed{0}"
    # Two batches with the same overall reward but different within-group rewards.
    for label, groups in (
        ("three all-correct groups and one all-wrong group", [[correct] * 8] * 3 + [[wrong] * 8]),
        ("four groups with six correct each", [[correct] * 6 + [wrong] * 2] * 4),
    ):
        datums = []
        group_means = []
        degenerate = 0
        for replies in groups:
            samples = rollout(replies)
            group_means.append(mean(s.reward for s in samples))
            if all(s.advantage == 0.0 for s in samples):
                degenerate += 1
                continue
            datums.extend(demo["build_grpo_datum"](prompt, s) for s in samples)
        print(
            f"{label}: reward={mean(group_means):.3f}, "
            f"frac_degenerate={degenerate / len(groups):.0%}, "
            f"datums={len(datums)}, train_tokens={demo['count_train_tokens'](datums)}"
        )


if __name__ == "__main__":
    main()
