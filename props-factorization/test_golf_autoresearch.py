"""Exercise the prompt revision loop without calling either model API."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from main import main
from runner.autoresearch_config import PROPS_DIR, load_environment, load_trainer_config
from runner.autoresearch_runner import run_autoresearch


AUTORESEARCH_CONFIG = PROPS_DIR / "configs/golf/golf_autoresearch.yaml"


def write_run(config, rewards):
    directory = Path(config["logdir"])
    prompt = config["optimizer_prompt"] or "Explore each joint."
    log = ["Iteration, Total Reward"]
    for episode, reward in enumerate(rewards):
        log.append(f"{episode + 1}, {reward}")
        folder = directory / f"episode_{episode}"
        folder.mkdir()
        row = f"{episode / 10}, 0, 0, 0, 0\n"
        (folder / "parameters.txt").write_text("Weights:\n" + row * 10, encoding="utf-8")
        (folder / "parameters_reasoning.txt").write_text(
            f"system:\nTask\n\n# Remember:\n{prompt}\n\n# Reward Delta Signals:\n"
            "- Latest delta: N/A\n\n\nLLM:\nCandidate reply", encoding="utf-8",
        )
    (directory / "overall_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


class GolfAutoresearchTests(unittest.TestCase):
    def setUp(self):
        self.settings = yaml.safe_load(AUTORESEARCH_CONFIG.read_text(encoding="utf-8"))
        self.golf = load_trainer_config(self.settings)

    def test_main_dispatches_the_autoresearch_config(self):
        with patch.object(sys, "argv", ["main.py", "--config", str(AUTORESEARCH_CONFIG)]), \
             patch("runner.autoresearch_runner.run_from_config") as run:
            main()
        run.assert_called_once_with(self.settings)
        self.assertTrue(Path(self.golf["template_dir"]).is_absolute())

    def test_environment_prefers_shell_and_props_with_legacy_fallback(self):
        with TemporaryDirectory() as folder:
            props = Path(folder) / "props-factorization"
            simulation = props.parent / "simulationsetup"
            props.mkdir()
            simulation.mkdir()
            (props / ".env").write_text("AUTORESEARCH_MODEL=props\nOPENAI_API_KEY=props\n", encoding="utf-8")
            (simulation / ".env").write_text(
                "AUTORESEARCH_MODEL=legacy\nOPENAI_API_KEY=legacy\nAUTORESEARCH_API_KEY=legacy\n",
                encoding="utf-8",
            )
            with patch("runner.autoresearch_config.PROPS_DIR", props), \
                 patch.dict(os.environ, {"OPENAI_API_KEY": "shell"}, clear=True):
                load_environment()
                self.assertEqual(os.environ["OPENAI_API_KEY"], "shell")
                self.assertEqual(os.environ["AUTORESEARCH_MODEL"], "props")
                self.assertEqual(os.environ["AUTORESEARCH_API_KEY"], "legacy")

    def test_two_completed_runs_before_each_review(self):
        self.assertEqual(self.settings["episodes_per_run"], 150)
        revisions = ["Try shoulder and wrist independently.", "Refine the best wrist timing."]
        seen = []
        training_configs = []

        def train(**config):
            self.assertEqual(config["task_context"], "")
            training_configs.append(config)
            write_run(config, [0, len(training_configs)])

        def review(*, model, messages):
            index = len(seen)
            self.assertEqual(model, "reviewer-test")
            self.assertEqual(len(training_configs), (index + 1) * 2)
            evidence = json.loads(messages[1]["content"])
            self.assertEqual(evidence["optimizer_prompt"],
                             revisions[index - 1] if index else "Explore each joint.")
            self.assertEqual(evidence["matrix_shape"], [10, 5])
            self.assertEqual(evidence["task_description"], self.settings["task_description"])
            self.assertEqual(len(evidence["runs"]), 2)
            for run in evidence["runs"]:
                self.assertEqual(len(run["evaluated_episodes"]), 2)
                self.assertEqual(run["evaluated_episodes"][1][2], [0.1, 0, 0, 0, 0] * 10)
                self.assertEqual(run["summary"]["best_episode"], 1)
                self.assertIn(evidence["optimizer_prompt"], run["first_episode_prompt"])
            seen.append(evidence)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps({"optimizer_prompt": revisions[index], "rationale": "Run comparison"})
            ))])

        reviewer = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=review)))
        with TemporaryDirectory() as folder:
            base = Path(folder) / "autoresearch_log"
            base.with_name("autoresearch_log_1").mkdir()
            settings = dict(self.settings, logdir=str(base), episodes_per_run=2,
                            runs_per_prompt=2, prompt_revisions=2)
            root = run_autoresearch(self.golf, settings, train=train, reviewer=reviewer,
                                    reviewer_model="reviewer-test")
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(root.name, "autoresearch_log_2")
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["best_prompt"], "prompt_2")
            self.assertEqual(manifest["best_reward"], 6)
            self.assertTrue((root / "init_prompt/run_2/episode_1/parameters.txt").is_file())
            self.assertTrue((root / "prompt_1/review_input.json").is_file())
            self.assertEqual((root / "prompt_2/optimizer_prompt.txt").read_text().strip(), revisions[-1])
        seed = self.golf["seed"]
        self.assertEqual([config["seed"] for config in training_configs], [seed, seed + 1] * 3)
        self.assertEqual([config["optimizer_prompt"] for config in training_configs],
                         [None, None, revisions[0], revisions[0], revisions[1], revisions[1]])

    def test_incomplete_run_is_never_reviewed(self):
        with TemporaryDirectory() as folder:
            base = Path(folder) / "autoresearch_log"
            settings = dict(self.settings, logdir=str(base), episodes_per_run=2)
            with self.assertRaisesRegex(ValueError, "Expected 2 completed episodes"):
                run_autoresearch(self.golf, settings, train=lambda **config: write_run(config, [0]),
                                 reviewer=None, reviewer_model="reviewer-test")
            root = base.with_name("autoresearch_log_1")
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertTrue((root / "init_prompt/episode_0/parameters.txt").is_file())
            self.assertFalse((root / "init_prompt/review_input.json").exists())


if __name__ == "__main__":
    unittest.main()
