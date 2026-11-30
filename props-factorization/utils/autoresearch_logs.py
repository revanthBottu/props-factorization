"""Read completed ProPS runs and maintain Autoresearch session files."""

import csv
import json
import math
from pathlib import Path
from statistics import mean


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def new_session(base: Path) -> Path:
    base.parent.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        session = base.with_name(f"{base.name}_{index}")
        try:
            session.mkdir()
        except FileExistsError:
            index += 1
        else:
            return session


def _read_episode_log(path: Path) -> tuple[str, str]:
    prompt, separator, reply = path.read_text(encoding="utf-8").partition("\n\n\nLLM:\n")
    if not separator or not prompt.startswith("system:\n"):
        raise ValueError(f"Expected a rendered prompt and LLM reply in {path}")
    return prompt.removeprefix("system:\n").strip(), reply.strip()


def read_run(logdir: Path, config: dict) -> dict:
    with (logdir / "overall_log.txt").open(encoding="utf-8", newline="") as file:
        reward_records = list(csv.DictReader(file, skipinitialspace=True))

    episodes = []
    for index, record in enumerate(reward_records):
        if int(record["Iteration"]) != index + 1:
            raise ValueError(f"Unexpected iteration sequence in {logdir}")
        reward = float(record["Total Reward"])
        matrix_file = logdir / f"episode_{index}" / "parameters.txt"
        header, _, weights = matrix_file.read_text(encoding="utf-8").partition("\n")
        matrix = [list(map(float, row.split(","))) for row in weights.splitlines() if row.strip()]
        if (header.strip() != "Weights:" or len(matrix) != config["dim_states"]
                or any(len(row) != config["dim_actions"] for row in matrix)):
            raise ValueError(f"Unexpected matrix format in {matrix_file}")
        entries = [value for row in matrix for value in row]
        if not math.isfinite(reward) or not all(map(math.isfinite, entries)):
            raise ValueError(f"Nonfinite reward or matrix in {logdir / f'episode_{index}'}")
        episodes.append((index, reward, entries))

    if len(episodes) != config["num_episodes"]:
        raise ValueError(f"Expected {config['num_episodes']} completed episodes in {logdir}, "
                         f"found {len(episodes)}")

    best_index, best_reward, _ = max(episodes, key=lambda episode: episode[1])
    first_prompt, _ = _read_episode_log(logdir / "episode_0/parameters_reasoning.txt")
    _, best_reply = _read_episode_log(logdir / f"episode_{best_index}/parameters_reasoning.txt")
    return {
        "summary": {
            "seed": config["seed"],
            "episodes": len(episodes),
            "best_episode": best_index,
            "best_reward": best_reward,
            "mean_reward": mean(episode[1] for episode in episodes),
            "last_reward": episodes[-1][1],
        },
        "first_episode_prompt": first_prompt,
        "best_episode_reply": best_reply,
        "evaluated_episodes": episodes,
    }


def initial_guidance(prompt: str) -> str:
    _, separator, guidance = prompt.partition("# Remember:\n")
    rules, reward_heading, feedback = guidance.partition("\n# Reward Delta Signals:")
    if not separator or not reward_heading or not rules.strip():
        raise ValueError("The initial ProPS prompt is missing its optimizer guidance")
    # The default template also has an exploration instruction after the deltas.
    for line in feedback.splitlines():
        if line.startswith("Use the above reward deltas"):
            return f"{rules.strip()}\n\n{line.strip()}"
    return rules.strip()
