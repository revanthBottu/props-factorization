"""Load Autoresearch's trainer configuration and build individual runs."""

from pathlib import Path

from dotenv import load_dotenv
import yaml


PROPS_DIR = Path(__file__).resolve().parents[1]


def load_environment() -> None:
    """Prefer shell settings, then ProPS .env, then the original golf .env."""
    load_dotenv(PROPS_DIR / ".env", override=False)
    load_dotenv(PROPS_DIR.parent / "simulationsetup" / ".env", override=False)


def load_trainer_config(settings: dict) -> dict:
    """Load the regular ProPS YAML referenced by the experiment."""
    trainer_config = settings.get("trainer_config")
    if not isinstance(trainer_config, str) or not trainer_config.strip():
        raise ValueError("trainer_config must point to a ProPS YAML file")
    config_path = PROPS_DIR / trainer_config
    trainer = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    trainer["template_dir"] = str(PROPS_DIR / trainer["template_dir"])
    return trainer


def validate_settings(trainer: dict, settings: dict) -> None:
    for key, minimum in (("episodes_per_run", 1), ("prompt_revisions", 0)):
        if type(settings.get(key)) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if type(settings.get("runs_per_prompt")) is not int or settings["runs_per_prompt"] not in (1, 2):
        raise ValueError("runs_per_prompt must be 1 or 2")
    description = settings.get("task_description")
    if settings["prompt_revisions"] and not (isinstance(description, str) and description.strip()):
        raise ValueError("task_description must be nonempty text for the reviewer")
    if (trainer["task"] != "cont_space_llm_num_optim" or trainer["use_factorized_policy"]
            or trainer["bias"] or trainer["llm_si_template_name"] != "num_optim.j2"):
        raise ValueError("Autoresearch requires the regular ProPS policy and num_optim.j2")


def training_config(trainer: dict, settings: dict, logdir: Path, seed: int,
                    guidance: str | None) -> dict:
    return {
        **trainer,
        "num_episodes": settings["episodes_per_run"],
        "seed": seed,
        "logdir": str(logdir),
        "warmup_dir": None,
        "task_context": "",
        "optimizer_prompt": guidance,
    }
