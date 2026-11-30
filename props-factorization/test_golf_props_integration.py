"""Exercise the golf task through the shared ProPS runner without an API call."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gymnasium as gym
import numpy as np
import yaml
from jinja2 import Template

from agent.llm_num_optim_linear_policy import LLMNumOptimAgent
from agent.policy.llm_brain_linear_policy import LLMBrain
from main import main
from runner.llm_num_optim_runner import run_training_loop


HERE = Path(__file__).resolve().parent


class GolfPropsIntegrationTests(unittest.TestCase):
    def test_asu_provider_uses_openai_compatible_chat(self):
        completion = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="params[0]: 1.1")
        )])
        fake_client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: completion)
        ))
        with patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-only",
            "OPENAI_BASE_URL": "https://openai.rc.asu.edu/v1",
        }), \
             patch("agent.policy.llm_brain_linear_policy.OpenAI", return_value=fake_client) as client:
            brain = LLMBrain(Template(""), Template(""), "asu/gemma4-31b-it")
            brain.add_llm_conversation("test prompt", "user")
            self.assertEqual(brain.query_llm(), "params[0]: 1.1")
        self.assertEqual(brain.model_group, "asu")
        self.assertEqual(client.call_args.kwargs["api_key"], "test-only")
        self.assertEqual(client.call_args.kwargs["base_url"],
                         "https://openai.rc.asu.edu/v1")

    def test_golf_config_uses_shared_runner_and_log_layout(self):
        config = yaml.safe_load(
            (HERE / "configs/golf/golf_props.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(config["task"], "cont_space_llm_num_optim")
        self.assertFalse(config["use_factorized_policy"])
        self.assertEqual(config["llm_si_template_name"], "num_optim.j2")
        self.assertEqual(config["max_traj_length"], 500)
        with gym.make(config["gym_env_name"]) as env:
            self.assertEqual(env.observation_space.shape, (config["dim_states"],))
            self.assertEqual(env.action_space.shape, (config["dim_actions"],))
        matrix = np.asarray(config["initial_matrix"], dtype=float)
        self.assertEqual(matrix.shape, (10, 5))

        values = matrix.reshape(-1).copy()
        values[5] += 0.1  # ProPS rejects an exact repeat of the warmup matrix.
        reply = ", ".join(
            f"params[{index}]: {value}" for index, value in enumerate(values)
        ) + "\nExplore a small second-one relative rotation for joint1."

        with tempfile.TemporaryDirectory() as folder:
            config["logdir"] = folder
            config["num_episodes"] = 1
            config["optimizer_prompt"] = "Probe one joint at a time. {{ literal_text }}"
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"}), \
                 patch.object(LLMBrain, "query_llm", return_value=reply), \
                 patch.object(LLMNumOptimAgent, "record_best_episode"):
                run_training_loop(**config)

            root = Path(folder)
            self.assertTrue((root / "overall_log.txt").is_file())
            self.assertTrue((root / "warmup/warmup_rollout_0.txt").is_file())
            episode = root / "episode_0"
            for name in (
                "parameters.txt", "parameters_reasoning.txt",
                "training_rollout.txt", "reward_progress.png",
                "policy_heatmap_ep0.png",
            ):
                self.assertTrue((episode / name).is_file(), name)
            self.assertTrue((root / "policy_heatmaps.gif").is_file())
            self.assertIn("Iteration, CPU Time, API Time", (root / "overall_log.txt").read_text())
            prompt_log = (episode / "parameters_reasoning.txt").read_text()
            self.assertIn("MAX_STEPS (1)", prompt_log)
            self.assertIn("[-0.75, 0.75]", prompt_log)
            self.assertNotIn("# Task context:", prompt_log)
            self.assertIn("Probe one joint at a time. {{ literal_text }}", prompt_log)
            self.assertIn("# Reward Delta Signals:", prompt_log)

    def test_autoresearch_uses_real_runner_logs_for_next_prompt(self):
        settings = yaml.safe_load((HERE / "configs/golf/golf_autoresearch.yaml").read_text(encoding="utf-8"))

        revision = "Each row represents one second. Test distinct shoulder and elbow directions."
        values = [0.1] + [0] * 49
        proposal = ", ".join(f"params[{i}]: {value}" for i, value in enumerate(values)) + "\nTest a single joint."

        def review(**request):
            evidence = json.loads(request["messages"][1]["content"])
            self.assertIn("Do not propose previously seen params", evidence["optimizer_prompt"])
            self.assertIn("Use the above reward deltas", evidence["optimizer_prompt"])
            self.assertNotIn("Next, you will see", evidence["optimizer_prompt"])
            self.assertEqual(evidence["runs"][0]["evaluated_episodes"][0][2], values)
            self.assertEqual(evidence["task_description"], settings["task_description"])
            self.assertIn("10-by-5 open-loop schedule", evidence["task_description"])
            initial_prompt = evidence["runs"][0]["first_episode_prompt"]
            self.assertIn("MAX_STEPS (1)", initial_prompt)
            self.assertNotIn("10-by-5 open-loop schedule", initial_prompt)
            self.assertNotIn("# Task context:", initial_prompt)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps({"optimizer_prompt": revision, "rationale": "Test a joint pair."})
            ))])

        reviewer = MagicMock()
        reviewer.chat.completions.create.side_effect = review
        credentials = {"OPENAI_API_KEY": "test-trainer", "AUTORESEARCH_API_KEY": "test-reviewer-key",
                       "AUTORESEARCH_MODEL": "test-reviewer", "AUTORESEARCH_BASE_URL": "https://reviewer.example/v1"}
        with tempfile.TemporaryDirectory() as folder:
            config_file = Path(folder) / "experiment.yaml"
            config_file.write_text(yaml.safe_dump(dict(
                settings, logdir=str(Path(folder) / "autoresearch_log"), episodes_per_run=1,
                runs_per_prompt=1, prompt_revisions=1,
            )), encoding="utf-8")
            with patch.object(sys, "argv", ["main.py", "--config", str(config_file)]), \
                 patch.dict(os.environ, credentials), \
                 patch("runner.autoresearch_runner.load_environment"), \
                 patch("agent.autoresearch_reviewer.OpenAI", return_value=reviewer) as client, \
                 patch.object(LLMBrain, "query_llm", return_value=proposal), \
                 patch.object(LLMNumOptimAgent, "record_best_episode"):
                main()
            client.assert_called_once_with(api_key="test-reviewer-key", base_url="https://reviewer.example/v1")
            root = Path(folder) / "autoresearch_log_1"
            rendered = (root / "prompt_1/prompt.txt").read_text(encoding="utf-8")
            self.assertIn(revision, rendered)
            self.assertIn("params[49]", rendered)
            self.assertNotIn("10-by-5 open-loop schedule", rendered)
            self.assertNotIn("# Task context:", rendered)


if __name__ == "__main__":
    unittest.main()
