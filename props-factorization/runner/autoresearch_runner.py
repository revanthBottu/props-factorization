"""Run ProPS evaluations and review each completed prompt version."""

from contextlib import nullcontext
import os
from pathlib import Path
from statistics import mean

from agent.autoresearch_reviewer import review_prompt, reviewer_from_environment
from runner.autoresearch_config import (
    PROPS_DIR, load_environment, load_trainer_config, training_config, validate_settings,
)
from utils.autoresearch_logs import initial_guidance, new_session, read_run, write_json


def run_autoresearch(golf: dict, settings: dict, *, train, reviewer, reviewer_model: str) -> Path:
    """Train every prompt on the same seed set, then review its completed runs."""
    validate_settings(golf, settings)
    root = new_session(PROPS_DIR / settings["logdir"])
    manifest = {
        "status": "running",
        "settings": settings,
        "trainer_model": golf["llm_model_name"],
        "reviewer_model": reviewer_model,
        "seeds": [golf["seed"] + index for index in range(settings["runs_per_prompt"])],
        "prompts": [],
    }
    manifest_path = root / "manifest.json"
    write_json(manifest_path, manifest)
    write_json(root / "golf_config.json", golf)
    print(f"Autoresearch logs: {root}", flush=True)

    guidance = None
    stage = run = None
    try:
        for version in range(settings["prompt_revisions"] + 1):
            name = f"prompt_{version}" if version else "init_prompt"
            stage_dir = root / name
            stage_dir.mkdir()
            stage = {"name": name, "status": "running", "runs": []}
            manifest["prompts"].append(stage)
            write_json(manifest_path, manifest)
            prompt_path = stage_dir / "optimizer_prompt.txt"
            if guidance is not None:
                prompt_path.write_text(guidance + "\n", encoding="utf-8")

            runs = []
            for index, seed in enumerate(manifest["seeds"], start=1):
                logdir = stage_dir / f"run_{index}" if settings["runs_per_prompt"] == 2 else stage_dir
                logdir.mkdir(exist_ok=True)
                config = training_config(golf, settings, logdir, seed, guidance)
                run = {"run": index, "seed": seed, "logdir": str(logdir.relative_to(root)),
                       "status": "running"}
                stage["runs"].append(run)
                write_json(manifest_path, manifest)
                print(f"{name} run {index}: {config['num_episodes']} episodes, seed {seed}", flush=True)
                train(**config)
                evidence = read_run(logdir, config)
                runs.append({"run": index, **evidence})
                (logdir / "prompt.txt").write_text(evidence["first_episode_prompt"] + "\n",
                                                   encoding="utf-8")
                run.update(evidence["summary"], status="complete")
                write_json(manifest_path, manifest)

            if guidance is None:
                guidance = initial_guidance(runs[0]["first_episode_prompt"])
                prompt_path.write_text(guidance + "\n", encoding="utf-8")
            stage["best_reward"] = max(item["best_reward"] for item in stage["runs"])
            stage["mean_run_best_reward"] = mean(item["best_reward"] for item in stage["runs"])
            if version < settings["prompt_revisions"]:
                stage["status"] = "reviewing"
                write_json(manifest_path, manifest)
                print(f"Reviewing completed {name} runs", flush=True)
                evidence = {
                    "prompt_version": name,
                    "optimizer_prompt": guidance,
                    "task_description": settings["task_description"],
                    "matrix_shape": [golf["dim_states"], golf["dim_actions"]],
                    "warmup_matrix": golf.get("initial_matrix"),
                    "episode_record_format": ["zero-based episode", "total reward", "matrix in row-major order"],
                    "previous_versions": [
                        {key: previous[key] for key in ("name", "best_reward", "mean_run_best_reward")}
                        for previous in manifest["prompts"][:-1]
                    ],
                    "runs": runs,
                }
                write_json(stage_dir / "review_input.json", evidence)
                review = review_prompt(reviewer, reviewer_model, evidence, stage_dir)
                write_json(stage_dir / "review.json", review)
                guidance = review["optimizer_prompt"]

            stage["status"] = "complete"
            write_json(manifest_path, manifest)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest.update(status=status, error_type=type(exc).__name__)
        if stage is not None and stage["status"] != "complete":
            stage["status"] = status
        if run is not None and run["status"] == "running":
            run["status"] = status
        write_json(manifest_path, manifest)
        raise

    best = max(manifest["prompts"], key=lambda item: item["best_reward"])
    manifest.update(status="complete", best_prompt=best["name"], best_reward=best["best_reward"])
    write_json(manifest_path, manifest)
    return root


def run_from_config(settings: dict) -> Path:
    """Connect the configured trainer and reviewer for the ProPS CLI."""
    load_environment()
    golf = load_trainer_config(settings)
    validate_settings(golf, settings)
    if golf["llm_model_name"].startswith("asu/") and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Set the trainer's OPENAI_API_KEY in props-factorization/.env or the shell")

    from runner.llm_num_optim_runner import run_training_loop

    reviewer, model = reviewer_from_environment() if settings["prompt_revisions"] else (None, "")
    reviewer_context = reviewer if reviewer is not None else nullcontext()
    with reviewer_context:
        root = run_autoresearch(golf, settings, train=run_training_loop,
                                reviewer=reviewer, reviewer_model=model)
    print(f"Autoresearch complete: {root / 'manifest.json'}")
    return root
