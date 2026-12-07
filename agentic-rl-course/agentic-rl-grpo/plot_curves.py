"""Render three aligned views of the audited course metrics as an SVG."""

import argparse
import csv
from pathlib import Path

METHODS = {
    "importance_sampling": ("Importance sampling", "#0756a4", ""),
    "ppo": ("PPO", "#a94b00", "8 4"),
    "cispo": ("CISPO", "#08755a", "2 4"),
}


def render(runs):
    max_step = max(int(row["step"]) for rows in runs.values() for row in rows)
    max_train = max(int(row["train_tokens"]) for rows in runs.values() for row in rows)
    token_tick = max(1, (max_train + 1999) // 2000) * 1000
    panels = (
        ("Training rollout reward", "reward", 1.0, (0.0, 0.5, 1.0), lambda n: f"{n:.0%}"),
        ("Degenerate groups", "degenerate_percent", 100.0, (0.0, 50.0, 100.0), lambda n: f"{n:g}%"),
        ("Nonzero-advantage tokens", "train_tokens", 2 * token_tick,
         (0, token_tick, 2 * token_tick), lambda n: f"{n:,}"),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 642" role="img" aria-labelledby="title desc">',
        '<title id="title">GRPO: rollout reward and usable training signal</title>',
        '<desc id="desc">Compare training rollout reward, degenerate groups and training tokens on a common step axis. These are not held-out scores.</desc>',
        '<rect width="900" height="642" fill="#ffffff"/>',
        '<g font-family="system-ui, sans-serif" fill="#17243b">',
        '<text x="30" y="37" font-size="23" font-weight="700">GRPO: rollout reward and usable training signal</text>',
        '<text x="30" y="62" font-size="14" fill="#435369">GSM8K train · 4 prompts × 8 completions per step · not a held-out evaluation</text>',
    ]
    for index, loss in enumerate(runs):
        label, color, dash = METHODS[loss]
        x = 34 + index * 228
        svg.append(f'<path d="M{x},92 h30" stroke="{color}" stroke-width="3" stroke-dasharray="{dash or "none"}"/>')
        svg.append(f'<text x="{x+39}" y="97" font-size="14">{label}</text>')

    def x_pos(step):
        return 102 + 753 * step / max(1, max_step)

    for panel, (title, key, ymax, ticks, format_tick) in enumerate(panels):
        top = 144 + panel * 155
        base = top + 103

        def y_pos(value):
            return base - 103 * value / ymax

        svg.append(f'<text x="102" y="{top-15}" font-size="15" font-weight="650">{title}</text>')
        svg.append(f'<rect x="102" y="{top}" width="753" height="103" fill="#f9fbfe"/>')
        for tick in ticks:
            y = y_pos(tick)
            svg.append(f'<line x1="102" x2="855" y1="{y}" y2="{y}" stroke="#dfe5ee"/>')
            svg.append(f'<text x="91" y="{y+4}" font-size="12" text-anchor="end">{format_tick(tick)}</text>')
        for step in range(max_step + 1):
            x = x_pos(step)
            svg.append(f'<line x1="{x}" x2="{x}" y1="{top}" y2="{base}" stroke="#e8edf4"/>')
            if panel == len(panels) - 1:
                svg.append(f'<text x="{x}" y="{base+21}" font-size="12" text-anchor="middle">{step}</text>')
        for loss, rows in runs.items():
            _, color, dash = METHODS[loss]
            points = [(x_pos(int(row["step"])), y_pos(float(row[key]))) for row in rows]
            xy = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash or "none"}"/>')
            for x, y in points:
                if loss == "importance_sampling":
                    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')
                elif loss == "ppo":
                    svg.append(f'<rect x="{x-2.8:.2f}" y="{y-2.8:.2f}" width="5.6" height="5.6" fill="white" stroke="{color}" stroke-width="1.6"/>')
                else:
                    svg.append(f'<path d="M{x:.2f},{y-3.5:.2f} l3.5,3.5 -3.5,3.5 -3.5,-3.5 z" fill="white" stroke="{color}" stroke-width="1.6"/>')
    svg.append('<text x="480" y="605" text-anchor="middle" font-size="13">Step (zero-indexed; each step uses a new 4-prompt batch)</text>')
    svg.append('</g></svg>')
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("steps", type=Path, nargs="+")
    args = parser.parse_args()
    runs = {}
    for path in args.steps:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        losses = {row["loss"] for row in rows}
        if len(losses) != 1:
            raise ValueError(f"Expected one nonempty run: {path}")
        loss = next(iter(losses))
        if loss not in METHODS or loss in runs:
            raise ValueError(f"Unexpected or repeated loss: {loss}")
        runs[loss] = rows
    args.out.write_text(render(runs), encoding="utf-8")


if __name__ == "__main__":
    main()
