from agent.policy.linear_policy_no_bias import LinearPolicy as LinearPolicyNoBias
from agent.policy.linear_policy import LinearPolicy
from agent.policy.replay_buffer import EpisodeRewardBufferNoBias
from agent.policy.llm_brain_linear_policy import LLMBrain
from world.base_world import BaseWorld
import random
try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False
import numpy as np
import re
import time
import matplotlib.pyplot as plt
import seaborn as sns
import os
import platform

# Enable headless rendering for video recording on servers without display
# Only use 'egl' on Linux; Windows uses 'glfw' by default
if platform.system() == 'Linux':
    os.environ['MUJOCO_GL'] = 'egl'

import gymnasium as gym
from gymnasium.wrappers import RecordVideo


class LLMNumOptimAgent:
    def __init__(
        self,
        logdir,
        dim_action,
        dim_state,
        max_traj_count,
        max_traj_length,
        llm_si_template,
        llm_output_conversion_template,
        llm_model_name,
        num_evaluation_episodes,
        bias,
        optimum,
        search_step_size,
        use_factorized_policy=False,
        factor_rank=None,
        decomposition_type: str = "lu",
        frozen_factor=None,
        enable_alternating_lu_schedule: bool = False,
        lu_schedule_l_episodes: int = 5,
        lu_schedule_u_iterations: int = 3,
        matrix_init_mode: str = "near_zero",
        near_zero_init_scale: float = 0.15,
        near_zero_init_min_abs: float = 0.02,
        near_zero_init_decimals: int = 2,
        enable_force_new_matrix_exploration: bool = False,
        force_new_matrix_reward_threshold: float = None,
        force_exploration_min_index_delta: float = 0.35,
        force_exploration_reference_count: int = 5,
        force_exploration_max_llm_attempts: int = 3,
        enable_limit_matrix_delta: bool = False,
        matrix_delta_limit: float = 0.2,
        enable_matrix_delta_signal: bool = False,
        enable_reward_dip_reset_to_best: bool = False,
        reward_dip_reset_threshold: float = None,
        enable_reward_delta_reset_to_best: bool = False,
        reward_delta_prev_reset_threshold: float = None,
        reward_delta_best_reset_threshold: float = None,
        enable_matrix_quality_soft_penalty_signal: bool = False,
        enable_matrix_structural_validation: bool = False,
        enable_svd_phase_freezing: bool = False,
        svd_phase_window: int = 15,
        svd_phase1_variance_threshold: float = 50.0,
        svd_phase2_variance_threshold: float = 200.0,
        svd_phase2_mean_drop_threshold: float = 100.0,
        enable_elite_buffer: bool = False,
        elite_buffer_size: int = 5,
        reward_clip_floor: float = None,
        seed: int = None,
        matrix_row_labels=None,
        matrix_column_labels=None,
    ):
        self.start_time = time.process_time()
        self.api_call_time = 0
        self.total_steps = 0
        self.total_episodes = 0
        self.dim_action = dim_action
        self.dim_state = dim_state
        self.matrix_row_labels = matrix_row_labels
        self.matrix_column_labels = matrix_column_labels
        if (matrix_row_labels is not None
                and len(matrix_row_labels) != dim_state):
            raise ValueError("matrix_row_labels must match dim_state")
        if (matrix_column_labels is not None
                and len(matrix_column_labels) != dim_action):
            raise ValueError("matrix_column_labels must match dim_action")
        self.bias = bias
        self.optimum = optimum
        self.search_step_size = search_step_size
        self.use_factorized_policy = use_factorized_policy
        self.matrix_init_mode = str(matrix_init_mode).strip().lower()
        self.decomposition_type = str(decomposition_type or "lu").lower()
        self.allowed_factor_names = {
            "lu": ("L", "U"),
            "qr": ("Q", "R"),
            "svd": ("U", "S", "Vt"),
        }
        if self.decomposition_type not in self.allowed_factor_names:
            raise ValueError(
                "decomposition_type must be one of "
                f"{tuple(self.allowed_factor_names.keys())}, got: {decomposition_type!r}"
            )

        self.frozen_factor = self._canonicalize_factor_name(frozen_factor)
        if self.frozen_factor is not None and self.frozen_factor not in self.allowed_factor_names[self.decomposition_type]:
            raise ValueError(
                f"frozen_factor={frozen_factor!r} is invalid for decomposition_type={self.decomposition_type!r}. "
                f"Allowed: {self.allowed_factor_names[self.decomposition_type]} or None"
            )

        self.near_zero_init_scale = float(near_zero_init_scale)
        self.near_zero_init_min_abs = float(near_zero_init_min_abs)
        self.near_zero_init_decimals = int(near_zero_init_decimals)
        if self.near_zero_init_scale <= 0:
            raise ValueError(f"near_zero_init_scale must be > 0, got: {self.near_zero_init_scale}")
        if self.near_zero_init_min_abs <= 0:
            raise ValueError(f"near_zero_init_min_abs must be > 0, got: {self.near_zero_init_min_abs}")
        if self.near_zero_init_decimals < 0:
            raise ValueError(f"near_zero_init_decimals must be >= 0, got: {self.near_zero_init_decimals}")

        self.enable_force_new_matrix_exploration = bool(enable_force_new_matrix_exploration)
        self.force_new_matrix_reward_threshold = float(force_new_matrix_reward_threshold) if force_new_matrix_reward_threshold is not None else None
        self.force_exploration_min_index_delta = float(force_exploration_min_index_delta)
        self.force_exploration_reference_count = int(force_exploration_reference_count)
        self.force_exploration_max_llm_attempts = int(force_exploration_max_llm_attempts)
        self.svd_sigma_reset_threshold = -100.0
        self.svd_uv_reset_threshold = -1000.0
        if self.force_exploration_reference_count <= 0:
            raise ValueError(
                f"force_exploration_reference_count must be > 0, got: {self.force_exploration_reference_count}"
            )
        if self.force_exploration_max_llm_attempts <= 0:
            raise ValueError(
                f"force_exploration_max_llm_attempts must be > 0, got: {self.force_exploration_max_llm_attempts}"
            )

        self.enable_limit_matrix_delta = bool(enable_limit_matrix_delta)
        self.matrix_delta_limit = float(matrix_delta_limit)
        if self.matrix_delta_limit <= 0:
            raise ValueError(f"matrix_delta_limit must be > 0, got: {self.matrix_delta_limit}")

        self.enable_matrix_delta_signal = bool(enable_matrix_delta_signal)

        self.enable_reward_dip_reset_to_best = bool(enable_reward_dip_reset_to_best)
        self.reward_dip_reset_threshold = float(reward_dip_reset_threshold) if reward_dip_reset_threshold is not None else None
        self.enable_reward_delta_reset_to_best = bool(enable_reward_delta_reset_to_best)
        self.reward_delta_prev_reset_threshold = float(reward_delta_prev_reset_threshold) if reward_delta_prev_reset_threshold is not None else None
        self.reward_delta_best_reset_threshold = float(reward_delta_best_reset_threshold) if reward_delta_best_reset_threshold is not None else None
        if self.reward_delta_prev_reset_threshold is not None and self.reward_delta_prev_reset_threshold > 0:
            raise ValueError(
                "reward_delta_prev_reset_threshold must be <= 0 "
                f"(drop threshold), got: {self.reward_delta_prev_reset_threshold}"
            )
        if self.reward_delta_best_reset_threshold is not None and self.reward_delta_best_reset_threshold > 0:
            raise ValueError(
                "reward_delta_best_reset_threshold must be <= 0 "
                f"(drop threshold), got: {self.reward_delta_best_reset_threshold}"
            )

        if self.enable_reward_dip_reset_to_best and self.reward_dip_reset_threshold is None:
            raise ValueError("reward_dip_reset_threshold must be provided when enable_reward_dip_reset_to_best=True")
        if self.enable_reward_delta_reset_to_best and (self.reward_delta_prev_reset_threshold is None or self.reward_delta_best_reset_threshold is None):
            raise ValueError("reward_delta_prev_reset_threshold and reward_delta_best_reset_threshold must be provided when enable_reward_delta_reset_to_best=True")

        self.enable_matrix_quality_soft_penalty_signal = bool(
            enable_matrix_quality_soft_penalty_signal
        )
        self.enable_matrix_structural_validation = bool(enable_matrix_structural_validation)

        self.enable_svd_phase_freezing = bool(enable_svd_phase_freezing)
        self.svd_phase_window = int(svd_phase_window)
        self.svd_phase1_variance_threshold = float(svd_phase1_variance_threshold)
        self.svd_phase2_variance_threshold = float(svd_phase2_variance_threshold)
        self.svd_phase2_mean_drop_threshold = float(svd_phase2_mean_drop_threshold)
        if self.enable_svd_phase_freezing and str(decomposition_type or "lu").lower() != "svd":
            raise ValueError("enable_svd_phase_freezing requires decomposition_type='svd'")
        if self.svd_phase_window < 2:
            raise ValueError(f"svd_phase_window must be >= 2, got: {self.svd_phase_window}")

        self.enable_elite_buffer = bool(enable_elite_buffer)
        self.elite_buffer_size = int(elite_buffer_size)
        if self.elite_buffer_size < 1:
            raise ValueError(f"elite_buffer_size must be >= 1, got: {self.elite_buffer_size}")

        self.enable_alternating_lu_schedule = bool(enable_alternating_lu_schedule)
        self.lu_schedule_l_episodes = int(lu_schedule_l_episodes)
        self.lu_schedule_u_iterations = int(lu_schedule_u_iterations)
        if self.enable_alternating_lu_schedule:
            if not self.use_factorized_policy:
                raise ValueError("enable_alternating_lu_schedule requires use_factorized_policy=True")
            if self.decomposition_type != "lu":
                raise ValueError("enable_alternating_lu_schedule currently supports decomposition_type='lu' only")
            if self.lu_schedule_l_episodes <= 0 or self.lu_schedule_u_iterations <= 0:
                raise ValueError("lu_schedule_l_episodes and lu_schedule_u_iterations must both be positive integers")
        # Deterministic seed for episode rollouts. If None, default to 42.
        self.seed = seed if seed is not None else 42

        # Reward clipping floor for LLM prompts and logs (None means no clipping)
        self.reward_clip_floor = float(reward_clip_floor) if reward_clip_floor is not None else None

        if not self.bias:
            param_count = dim_action * dim_state
        else:
            param_count = dim_action * dim_state + dim_action
        self.rank = param_count
        
        # Setup factor rank for two-matrix policy representation
        print(
            "[DEBUG] "
            f"use_factorized_policy={use_factorized_policy}, "
            f"factor_rank={factor_rank}, dim_state={dim_state}, dim_action={dim_action}, "
            f"decomposition_type={self.decomposition_type}, frozen_factor={self.frozen_factor}, "
            f"matrix_init_mode={self.matrix_init_mode}, "
            f"enable_limit_matrix_delta={self.enable_limit_matrix_delta}, "
            f"matrix_delta_limit={self.matrix_delta_limit}, "
            f"svd_sigma_reset_threshold={self.svd_sigma_reset_threshold}, "
            f"svd_uv_reset_threshold={self.svd_uv_reset_threshold}, "
            "enable_reward_dip_reset_to_best="
            f"{self.enable_reward_dip_reset_to_best}, "
            f"reward_dip_reset_threshold={self.reward_dip_reset_threshold}, "
            "enable_reward_delta_reset_to_best="
            f"{self.enable_reward_delta_reset_to_best}, "
            f"reward_delta_prev_reset_threshold={self.reward_delta_prev_reset_threshold}, "
            f"reward_delta_best_reset_threshold={self.reward_delta_best_reset_threshold}, "
            "enable_matrix_quality_soft_penalty_signal="
            f"{self.enable_matrix_quality_soft_penalty_signal}, "
            "enable_matrix_structural_validation="
            f"{self.enable_matrix_structural_validation}"
        )
        if use_factorized_policy:
            if factor_rank is None:
                self.factor_rank = max(1, min(dim_state, dim_action) // 2)
            else:
                self.factor_rank = factor_rank
        else:
            self.factor_rank = None
        print(f"[DEBUG] self.factor_rank set to {self.factor_rank}")

        if not self.bias:
            self.policy = LinearPolicyNoBias(
                dim_actions=dim_action,
                dim_states=dim_state,
                matrix_init_mode=self.matrix_init_mode,
                near_zero_init_scale=self.near_zero_init_scale,
                near_zero_init_min_abs=self.near_zero_init_min_abs,
                near_zero_init_decimals=self.near_zero_init_decimals,
            )
        else:
            self.policy = LinearPolicy(
                dim_actions=dim_action, 
                dim_states=dim_state,
                use_factorized_policy=use_factorized_policy,
                factor_rank=self.factor_rank,
                decomposition_type=self.decomposition_type,
                matrix_init_mode=self.matrix_init_mode,
                near_zero_init_scale=self.near_zero_init_scale,
                near_zero_init_min_abs=self.near_zero_init_min_abs,
                near_zero_init_decimals=self.near_zero_init_decimals,
            )
        self.replay_buffer = EpisodeRewardBufferNoBias(max_size=max_traj_count)
        self.llm_brain = LLMBrain(
            llm_si_template, llm_output_conversion_template, llm_model_name
        )
        self.logdir = logdir
        self.num_evaluation_episodes = num_evaluation_episodes
        self.training_episodes = 0
        
        # Track rewards for visualization - separate warmup and training
        self.warmup_rewards = []
        self.training_rewards = []

        # SVD phase freezing state
        self._svd_phase = 1          # 1 = all factors editable; 2 = only S editable
        self._svd_phase2_peak_mean = float('-inf')
        # Track best-performing factors from each SVD phase
        self._svd_phase1_best_reward = float('-inf')
        self._svd_phase1_best_components = None
        self._svd_phase2_best_reward = float('-inf')
        self._svd_phase2_best_components = None

        # Elite buffer: maintain top-N best factors/rewards for prompt context
        # Each entry is (reward, factors_dict)
        self._elite_buffer = []

        # Track best reward for conditional video recording
        self.best_reward = -float('inf')

        # Alternating LU schedule state:
        # keep the best-performing candidate within each phase and use it when
        # switching phases to decide which matrix should be frozen next.
        self._lu_schedule_prev_phase = None
        self._lu_phase_best_reward = float('-inf')
        self._lu_phase_best_components = None

        # Quality shaping metadata from the most recently parsed factor proposal.
        self._current_matrix_structure_penalty = 0.0
        self._current_matrix_quality_notes = []
        self._last_matrix_quality_notes = []
        self._last_matrix_delta_signal = None
        self._last_invalid_matrix_reason = None
        self._best_payload = None
        self._best_payload_reward = float('-inf')

        if self.bias:
            self.dim_state += 1

    def _is_groq_mode(self) -> bool:
        return getattr(self.llm_brain, "model_group", None) == "groq"

    def _clip_reward(self, r):
        r = float(r)
        return max(r, self.reward_clip_floor) if self.reward_clip_floor is not None else r

    def _canonicalize_factor_name(self, factor_name):
        if factor_name is None:
            return None

        if not self.use_factorized_policy:
            return None

        if hasattr(self, "policy") and hasattr(self.policy, "canonicalize_factor_name"):
            normalized = self.policy.canonicalize_factor_name(factor_name)
            if normalized is not None:
                return normalized

        stripped = str(factor_name).strip()
        if stripped in self.allowed_factor_names.get(self.decomposition_type, ()):
            return stripped

        lowered = stripped.lower()
        for candidate in self.allowed_factor_names.get(self.decomposition_type, ()): 
            if lowered == candidate.lower():
                return candidate
        return None

    def _factor_names(self):
        if not self.use_factorized_policy:
            return []
        return list(self.allowed_factor_names[self.decomposition_type])

    def _factor_shapes(self):
        if not self.use_factorized_policy:
            return {}
        return self.policy.get_factor_shapes()

    def _factor_is_matrix(self, factor_name):
        shape = self._factor_shapes().get(factor_name)
        return isinstance(shape, tuple) and len(shape) == 2

    def _select_prompt_replay_entries(self, replay_buffer: EpisodeRewardBufferNoBias):
        """Select replay entries for prompting.

        For Groq, keep only the latest 4 entries and the top 3 by reward.
        For other providers, keep the full replay buffer.
        """
        entries = list(replay_buffer.buffer)
        if not self._is_groq_mode() or len(entries) <= 7:
            return entries

        recent_keep = 4
        best_keep = 3
        total = len(entries)

        recent_indices = set(range(max(0, total - recent_keep), total))

        scored_indices = []
        for idx, entry in enumerate(entries):
            reward = float("-inf")
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                try:
                    reward = float(entry[1])
                except Exception:
                    reward = float("-inf")
            scored_indices.append((reward, idx))

        scored_indices.sort(key=lambda x: (x[0], x[1]), reverse=True)
        best_indices = {idx for _, idx in scored_indices[:best_keep]}

        selected_indices = sorted(recent_indices | best_indices)
        return [entries[idx] for idx in selected_indices]

    def _prune_replay_buffer_for_groq(self):
        """Preserve full replay history; prompt selection handles provider budgets."""
        return

    def _extract_reward_sequence(self, replay_entries):
        rewards = []
        for entry in replay_entries:
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                try:
                    rewards.append(float(entry[1]))
                except Exception:
                    continue
        return rewards

    def _latest_recorded_reward(self):
        if len(self.replay_buffer.buffer) == 0:
            return None

        latest_entry = self.replay_buffer.buffer[-1]
        if not isinstance(latest_entry, (tuple, list)) or len(latest_entry) < 2:
            return None

        try:
            return float(latest_entry[1])
        except Exception:
            return None

    def _is_svd_factorized_policy(self):
        return bool(self.use_factorized_policy and self.decomposition_type == "svd")

    def _should_force_new_matrix_exploration(self):
        if self._is_svd_factorized_policy():
            return False
        if not self.enable_force_new_matrix_exploration:
            return False
        if self.force_new_matrix_reward_threshold is None:
            return False
        latest_reward = self._latest_recorded_reward()
        return latest_reward is not None and latest_reward <= self.force_new_matrix_reward_threshold

    def _sample_near_zero_factor_values(self, shape):
        if hasattr(self.policy, "_sample_near_zero_nonzero"):
            return np.array(self.policy._sample_near_zero_nonzero(shape), copy=True)

        raw = np.random.uniform(-self.near_zero_init_scale, self.near_zero_init_scale, size=shape)
        return np.round(raw, self.near_zero_init_decimals)

    def _reset_policy_to_near_zero_baseline(self, effective_frozen_factor=None):
        if self.use_factorized_policy:
            factor_shapes = self._factor_shapes()
            current_components = self.policy.get_parameters(return_factors=True)
            reset_components = {}

            for factor_name in self._factor_names():
                if self._frozen_check(factor_name, effective_frozen_factor):
                    reset_components[factor_name] = np.array(current_components[factor_name], copy=True)
                    continue
                reset_components[factor_name] = self._sample_near_zero_factor_values(factor_shapes[factor_name])

            if hasattr(self.policy, "bias") and self.policy.bias is not None:
                reset_components["bias"] = np.array(self.policy.bias, copy=True)

            self.policy.update_policy(factor_components=reset_components)
            return

        if hasattr(self.policy, "_sample_near_zero_nonzero"):
            weight = self.policy._sample_near_zero_nonzero((self.policy.dim_states, self.policy.dim_actions))
            if hasattr(self.policy, "bias") and self.policy.bias is not None:
                bias = self.policy._sample_near_zero_nonzero((1, self.policy.dim_actions))
                merged = np.concatenate((weight, bias), axis=0)
                self.policy.update_policy(merged)
            else:
                self.policy.update_policy(weight)

    def _maybe_reset_svd_factors_on_low_reward(self):
        context = {
            "svd_reset_active": False,
            "svd_reset_latest_reward": None,
            "svd_reset_sigma": False,
            "svd_reset_uv": False,
            "svd_sigma_reset_threshold": self.svd_sigma_reset_threshold,
            "svd_uv_reset_threshold": self.svd_uv_reset_threshold,
        }
        if not self._is_svd_factorized_policy():
            return context

        latest_reward = self._latest_recorded_reward()
        if latest_reward is None:
            return context

        latest_reward = float(latest_reward)
        context["svd_reset_latest_reward"] = latest_reward

        reset_sigma = latest_reward <= self.svd_sigma_reset_threshold
        reset_uv = latest_reward <= self.svd_uv_reset_threshold
        if not reset_sigma and not reset_uv:
            return context

        current_components = self.policy.get_parameters(return_factors=True)
        next_components = {
            "U": np.array(current_components["U"], copy=True),
            "S": np.array(current_components["S"], copy=True),
            "Vt": np.array(current_components["Vt"], copy=True),
            "bias": np.array(self.policy.bias, copy=True),
        }
        factor_shapes = self._factor_shapes()

        if reset_uv:
            next_components["U"] = self._sample_near_zero_factor_values(factor_shapes["U"])
            next_components["Vt"] = self._sample_near_zero_factor_values(factor_shapes["Vt"])

        if reset_sigma:
            next_components["S"] = self._sample_near_zero_factor_values(factor_shapes["S"])

        self.policy.update_policy(factor_components=next_components)

        context["svd_reset_active"] = True
        context["svd_reset_sigma"] = bool(reset_sigma)
        context["svd_reset_uv"] = bool(reset_uv)

        reset_targets = []
        if reset_sigma:
            reset_targets.append("S")
        if reset_uv:
            reset_targets.append("U and Vt")

        print(
            "[SVD Reset] "
            f"latest reward={latest_reward:.2f}. "
            f"Reset near-zero baseline for {', '.join(reset_targets)}. "
            "The next LLM call is explicitly signaled about this reset."
        )
        return context

    def _clone_policy_payload(self, payload):
        if isinstance(payload, dict):
            cloned = {}
            for key, value in payload.items():
                cloned[key] = np.array(value, copy=True)
            return cloned
        return np.array(payload, copy=True)

    def _capture_current_policy_payload(self):
        if self.use_factorized_policy:
            current_components = self.policy.get_parameters(return_factors=True)
            payload = {
                factor_name: np.array(current_components[factor_name], copy=True)
                for factor_name in self._factor_names()
                if factor_name in current_components
            }
            if hasattr(self.policy, "bias") and self.policy.bias is not None:
                payload["bias"] = np.array(self.policy.bias, copy=True)
            return payload
        return np.array(self.policy.get_parameters(), copy=True)

    def _apply_policy_payload(self, payload):
        if payload is None:
            return

        if isinstance(payload, dict):
            self.policy.update_policy(factor_components=self._clone_policy_payload(payload))
            return

        self.policy.update_policy(np.array(payload, copy=True))

    def _get_best_payload_from_replay(self):
        best_payload = None
        best_reward = float('-inf')
        for entry in self.replay_buffer.buffer:
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                continue
            payload, reward = entry[0], entry[1]
            try:
                reward_value = float(reward)
            except Exception:
                continue
            if reward_value > best_reward:
                best_reward = reward_value
                best_payload = self._clone_policy_payload(payload)

        return best_payload, best_reward

    def _record_best_payload(self, payload, reward):
        try:
            reward_value = float(reward)
        except Exception:
            return

        if payload is None:
            return

        if reward_value > self._best_payload_reward:
            self._best_payload_reward = reward_value
            self._best_payload = self._clone_policy_payload(payload)

    def _maybe_reset_policy_to_best_on_reward_dip(self):
        context = {
            "reward_dip_reset_to_best_active": False,
            "reward_dip_reset_threshold": self.reward_dip_reset_threshold,
            "reward_dip_reset_reason": None,
            "reward_dip_latest_reward": None,
            "reward_dip_best_reward": None,
            "reward_delta_reset_to_best_enabled": self.enable_reward_delta_reset_to_best,
            "reward_delta_prev_reset_threshold": self.reward_delta_prev_reset_threshold,
            "reward_delta_best_reset_threshold": self.reward_delta_best_reset_threshold,
            "reward_dip_delta_from_prev": None,
            "reward_dip_delta_from_best": None,
        }
        if not self.enable_reward_dip_reset_to_best and not self.enable_reward_delta_reset_to_best:
            return context

        rewards = self._extract_reward_sequence(list(self.replay_buffer.buffer))
        if not rewards:
            return context

        latest_reward = float(rewards[-1])
        context["reward_dip_latest_reward"] = latest_reward

        previous_reward = float(rewards[-2]) if len(rewards) >= 2 else None
        best_reward_seen = float(max(rewards))

        if previous_reward is not None:
            context["reward_dip_delta_from_prev"] = latest_reward - previous_reward
        context["reward_dip_delta_from_best"] = latest_reward - best_reward_seen

        reset_reasons = []
        if self.enable_reward_dip_reset_to_best and latest_reward <= self.reward_dip_reset_threshold:
            reset_reasons.append(
                f"latest reward {latest_reward:.2f} <= dip threshold {self.reward_dip_reset_threshold:.2f}"
            )

        if self.enable_reward_delta_reset_to_best:
            if previous_reward is not None:
                delta_from_prev = latest_reward - previous_reward
                if delta_from_prev <= self.reward_delta_prev_reset_threshold:
                    reset_reasons.append(
                        "delta vs previous "
                        f"{delta_from_prev:+.2f} <= threshold {self.reward_delta_prev_reset_threshold:+.2f}"
                    )

            delta_from_best = latest_reward - best_reward_seen
            if delta_from_best <= self.reward_delta_best_reset_threshold:
                reset_reasons.append(
                    "delta vs best "
                    f"{delta_from_best:+.2f} <= threshold {self.reward_delta_best_reset_threshold:+.2f}"
                )

        if not reset_reasons:
            return context

        best_payload = self._best_payload
        best_reward = self._best_payload_reward
        if best_payload is None:
            best_payload, best_reward = self._get_best_payload_from_replay()
            if best_payload is not None:
                self._best_payload = self._clone_policy_payload(best_payload)
                self._best_payload_reward = float(best_reward)

        if best_payload is None:
            return context

        self._apply_policy_payload(best_payload)
        context["reward_dip_reset_to_best_active"] = True
        context["reward_dip_reset_reason"] = " | ".join(reset_reasons)
        context["reward_dip_best_reward"] = float(best_reward)
        print(
            "[Reward Baseline Reset] "
            f"trigger={context['reward_dip_reset_reason']}. "
            f"Resetting policy to best-so-far reward={float(best_reward):.2f} and building from there."
        )
        return context

    def _flatten_editable_values(self, payload, effective_frozen_factor=None):
        if isinstance(payload, dict):
            flat_parts = []
            for factor_name in self._factor_names():
                if self._frozen_check(factor_name, effective_frozen_factor):
                    continue
                if factor_name not in payload:
                    return None
                flat_parts.append(np.asarray(payload[factor_name], dtype=float).reshape(-1))

            if not flat_parts:
                return np.array([], dtype=float)
            return np.concatenate(flat_parts)

        vector = np.asarray(payload, dtype=float).reshape(-1)
        # For full-parameter policies, compare matrix indices only (exclude bias tail).
        if self.bias and vector.size >= self.dim_action:
            vector = vector[:-self.dim_action]
        return vector

    def _proposal_exact_match_current(
        self,
        candidate_components,
        current_components,
        effective_frozen_factor=None,
        candidate_bias=None,
        current_bias=None,
    ):
        """Return True when all editable factors (and optional bias) are exactly unchanged."""
        if not isinstance(candidate_components, dict) or not isinstance(current_components, dict):
            return False

        for factor_name in self._factor_names():
            if self._frozen_check(factor_name, effective_frozen_factor):
                continue

            if factor_name not in candidate_components or factor_name not in current_components:
                return False

            candidate_values = np.asarray(candidate_components[factor_name], dtype=float)
            current_values = np.asarray(current_components[factor_name], dtype=float)
            if candidate_values.shape != current_values.shape:
                return False
            if not np.array_equal(candidate_values, current_values):
                return False

        if candidate_bias is not None and current_bias is not None:
            cand_bias = np.asarray(candidate_bias, dtype=float)
            curr_bias = np.asarray(current_bias, dtype=float)
            if cand_bias.shape != curr_bias.shape:
                return False
            if not np.array_equal(cand_bias, curr_bias):
                return False

        return True

    def _apply_matrix_delta_limit(self, candidate_payload, effective_frozen_factor=None):
        max_delta = float(self.matrix_delta_limit)

        if isinstance(candidate_payload, dict):
            if not self.use_factorized_policy:
                return candidate_payload, None

            current_components = self.policy.get_parameters(return_factors=True)
            entries_exceeding_limit = 0
            max_abs_delta = 0.0

            for factor_name in self._factor_names():
                if factor_name not in candidate_payload:
                    continue

                candidate_values = np.asarray(candidate_payload[factor_name], dtype=float)
                current_values = np.asarray(current_components[factor_name], dtype=float)

                # Frozen factors should not be altered in this step.
                if self._frozen_check(factor_name, effective_frozen_factor):
                    continue

                if candidate_values.shape != current_values.shape:
                    continue

                delta = candidate_values - current_values
                abs_delta = np.abs(delta)
                entries_exceeding_limit += int(np.count_nonzero(abs_delta > max_delta))
                if abs_delta.size > 0:
                    max_abs_delta = max(max_abs_delta, float(np.max(abs_delta)))

            return candidate_payload, {
                "enabled": True,
                "limit": max_delta,
                "entries_exceeding_limit": int(entries_exceeding_limit),
                "max_abs_delta": float(max_abs_delta),
                "has_large_changes": bool(entries_exceeding_limit > 0),
            }

        candidate_vector = np.asarray(candidate_payload, dtype=float).reshape(-1)
        current_vector = np.asarray(self.policy.get_parameters(), dtype=float).reshape(-1)
        if candidate_vector.size != current_vector.size:
            return candidate_payload, None

        matrix_size = current_vector.size
        if self.bias and matrix_size >= self.dim_action:
            matrix_size -= self.dim_action

        matrix_delta = candidate_vector[:matrix_size] - current_vector[:matrix_size]
        abs_delta = np.abs(matrix_delta)
        entries_exceeding_limit = int(np.count_nonzero(abs_delta > max_delta))
        max_abs_delta = float(np.max(abs_delta)) if abs_delta.size > 0 else 0.0
        return candidate_payload, {
            "enabled": True,
            "limit": max_delta,
            "entries_exceeding_limit": int(entries_exceeding_limit),
            "max_abs_delta": float(max_abs_delta),
            "has_large_changes": bool(entries_exceeding_limit > 0),
        }

    def _validate_forced_exploration_candidate(self, candidate_payload, effective_frozen_factor=None):
        candidate_vector = self._flatten_editable_values(candidate_payload, effective_frozen_factor)
        if candidate_vector is None:
            return False, "candidate payload is missing editable factor values"
        if candidate_vector.size == 0:
            return False, "candidate has no editable indices to validate"

        reference_entries = list(self.replay_buffer.buffer)[-self.force_exploration_reference_count:]
        if len(reference_entries) == 0:
            return True, "no references available"

        threshold = float(self.force_exploration_min_index_delta)

        for ref_pos, entry in enumerate(reference_entries, start=1):
            if not isinstance(entry, (tuple, list)) or len(entry) < 1:
                continue

            reference_payload = entry[0]
            reference_vector = self._flatten_editable_values(reference_payload, effective_frozen_factor)
            if reference_vector is None or reference_vector.size != candidate_vector.size:
                continue

            abs_diff = np.abs(candidate_vector - reference_vector)
            close_indices = np.where(abs_diff < threshold)[0]
            if close_indices.size > 0:
                first_index = int(close_indices[0])
                return (
                    False,
                    f"index {first_index} delta={abs_diff[first_index]:.4f} < "
                    f"required {threshold:.4f} against recent reference #{ref_pos}",
                )

        return True, "candidate passed strict index-wise uniqueness"

    def _build_reward_delta_context(self, replay_buffer: EpisodeRewardBufferNoBias):
        """Build prompt context for latest reward deltas.

        Deltas are computed from the full replay history so they reflect
        all previous matrix proposals and rewards. All rewards are clipped
        to reward_clip_floor for LLM display.
        """
        rewards = self._extract_reward_sequence(list(replay_buffer.buffer))

        context = {
            "last_reward": None,
            "delta_from_prev_reward": None,
            "delta_from_best_reward": None,
            "delta_from_zero_reward": None,
            "distance_below_zero": None,
            "delta_toward_zero_from_prev": None,
        }
        if not rewards:
            return context

        last_reward = self._clip_reward(rewards[-1])
        best_reward = self._clip_reward(max(rewards))
        context["last_reward"] = f"{last_reward:.2f}"
        context["delta_from_zero_reward"] = f"{last_reward:+.2f}"
        context["distance_below_zero"] = f"{max(0.0, -last_reward):.2f}"
        if len(rewards) >= 2:
            prev_reward = self._clip_reward(rewards[-2])
            context["delta_from_prev_reward"] = f"{(last_reward - prev_reward):+.2f}"
            prev_below_zero_gap = max(0.0, -prev_reward)
            curr_below_zero_gap = max(0.0, -last_reward)
            context["delta_toward_zero_from_prev"] = f"{(prev_below_zero_gap - curr_below_zero_gap):+.2f}"
        context["delta_from_best_reward"] = f"{(last_reward - best_reward):+.2f}"
        return context

    def _dominant_value_ratio(self, vector, decimals=2):
        vector = np.asarray(vector, dtype=float)
        if vector.size == 0:
            return 0.0
        rounded = np.round(vector, decimals=decimals)
        _, counts = np.unique(rounded, return_counts=True)
        return float(np.max(counts) / rounded.size)

    def _cosine_similarity(self, vec_a, vec_b):
        vec_a = np.asarray(vec_a, dtype=float)
        vec_b = np.asarray(vec_b, dtype=float)
        norm_product = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
        if norm_product < 1e-8:
            return 1.0 if np.linalg.norm(vec_a - vec_b) < 1e-8 else 0.0
        similarity = float(np.dot(vec_a, vec_b) / norm_product)
        return float(np.clip(similarity, -1.0, 1.0))

    def _assess_matrix_structure(self, matrix, matrix_name):
        """Assess matrix structure with hard invalidation and soft penalties."""
        matrix = np.asarray(matrix, dtype=float)
        hard_issues = []
        soft_notes = []
        penalty_score = 0.0

        def _dominance_threshold(length):
            if length >= 6:
                return 0.75
            if length >= 4:
                return 0.80
            if length == 3:
                return 1.00
            return 1.10  # effectively disabled for vectors shorter than 3

        def _inspect_axis(vectors, axis_name):
            nonlocal penalty_score
            vector_count = len(vectors)

            for idx, vec in enumerate(vectors):
                vec = np.asarray(vec, dtype=float)
                if vec.size >= 3:
                    dominant_ratio = self._dominant_value_ratio(vec)
                    threshold = _dominance_threshold(vec.size)
                    if dominant_ratio >= threshold:
                        hard_issues.append(
                            f"{matrix_name} {axis_name} {idx} is too repetitive "
                            f"(dominant value ratio {dominant_ratio:.2f}, threshold {threshold:.2f})."
                        )

                vec_scale = max(1.0, float(np.max(np.abs(vec))))
                vec_relative_std = float(np.std(vec) / vec_scale)
                if (
                    self.enable_matrix_quality_soft_penalty_signal
                    and vec.size >= 3
                    and vec_relative_std < 0.08
                ):
                    penalty_score += float((0.08 - vec_relative_std) * 2.0)
                    soft_notes.append(
                        f"{matrix_name} {axis_name} {idx} is close to flat "
                        f"(relative std {vec_relative_std:.3f})."
                    )

            for i in range(vector_count):
                vec_i = np.asarray(vectors[i], dtype=float)
                for j in range(i + 1, vector_count):
                    vec_j = np.asarray(vectors[j], dtype=float)
                    mean_abs_diff = float(np.mean(np.abs(vec_i - vec_j)))
                    cosine = self._cosine_similarity(vec_i, vec_j)

                    if np.allclose(vec_i, vec_j, atol=1e-12, rtol=0.0):
                        hard_issues.append(
                            f"{matrix_name} {axis_name}s {i} and {j} are exactly repeated."
                        )
                    elif cosine >= 0.995 and mean_abs_diff <= 0.20:
                        soft_notes.append(
                            f"{matrix_name} {axis_name}s {i} and {j} are very similar "
                            f"(cos {cosine:.3f}, mean abs diff {mean_abs_diff:.3f})."
                        )
                    elif (
                        self.enable_matrix_quality_soft_penalty_signal
                        and cosine >= 0.96
                        and mean_abs_diff <= 0.35
                    ):
                        soft_notes.append(
                            f"{matrix_name} {axis_name}s {i} and {j} show repeating structure "
                            f"(cos {cosine:.3f})."
                        )

        row_vectors = [matrix[idx, :] for idx in range(matrix.shape[0])]
        col_vectors = [matrix[:, idx] for idx in range(matrix.shape[1])]
        _inspect_axis(row_vectors, "row")
        _inspect_axis(col_vectors, "column")

        if matrix.shape[0] >= 2:
            zero_tolerance = 0.05
            row_sign_patterns = []
            for row in row_vectors:
                signs = np.where(row > zero_tolerance, 1, np.where(row < -zero_tolerance, -1, 0))
                row_sign_patterns.append(tuple(signs.tolist()))

            unique_patterns = len(set(row_sign_patterns))
            pattern_diversity = unique_patterns / float(len(row_sign_patterns))
            if self.enable_matrix_quality_soft_penalty_signal and pattern_diversity < 0.50:
                penalty_score += float((0.50 - pattern_diversity) * 4.0)
                soft_notes.append(
                    f"{matrix_name} row sign patterns lack diversity "
                    f"({unique_patterns}/{len(row_sign_patterns)} unique)."
                )

        global_scale = max(1.0, float(np.max(np.abs(matrix))))
        global_relative_std = float(np.std(matrix) / global_scale)
        if self.enable_matrix_quality_soft_penalty_signal and global_relative_std < 0.12:
            penalty_score += float((0.12 - global_relative_std) * 6.0)
            soft_notes.append(
                f"{matrix_name} has low global variance (relative std {global_relative_std:.3f})."
            )

        if matrix.shape[0] >= 2:
            row_relative_std = np.std(matrix, axis=1) / global_scale
            flat_row_ratio = float(np.mean(row_relative_std < 0.08))
            if self.enable_matrix_quality_soft_penalty_signal and flat_row_ratio >= 0.50:
                penalty_score += float((flat_row_ratio - 0.50) * 5.0)
                soft_notes.append(
                    f"{matrix_name} has many flat rows ({flat_row_ratio:.0%})."
                )

        if matrix.shape[1] >= 2:
            col_relative_std = np.std(matrix, axis=0) / global_scale
            flat_col_ratio = float(np.mean(col_relative_std < 0.08))
            if self.enable_matrix_quality_soft_penalty_signal and flat_col_ratio >= 0.50:
                penalty_score += float((flat_col_ratio - 0.50) * 5.0)
                soft_notes.append(
                    f"{matrix_name} has many flat columns ({flat_col_ratio:.0%})."
                )

        if matrix.shape[0] == matrix.shape[1] and matrix.shape[0] >= 2:
            denom = float(np.mean(np.abs(matrix))) + 1e-8
            asymmetry = float(np.mean(np.abs(matrix - matrix.T)) / denom)
            symmetry_score = max(0.0, 1.0 - asymmetry)
            if self.enable_matrix_quality_soft_penalty_signal and symmetry_score >= 0.92:
                penalty_score += float((symmetry_score - 0.92) * 6.0)
                soft_notes.append(
                    f"{matrix_name} is close to symmetric (score {symmetry_score:.3f})."
                )

        # Keep logs compact and deterministic.
        hard_issues = list(dict.fromkeys(hard_issues))
        soft_notes = list(dict.fromkeys(soft_notes))
        if len(hard_issues) > 8:
            hard_issues = hard_issues[:8]
        if len(soft_notes) > 10:
            soft_notes = soft_notes[:10]

        return {
            "is_valid": len(hard_issues) == 0,
            "hard_issues": hard_issues,
            "penalty_score": float(min(12.0, max(0.0, penalty_score))),
            "soft_notes": soft_notes,
        }

    def _scale_structure_penalty(self, penalty_score, raw_reward):
        if penalty_score <= 0:
            return 0.0
        try:
            optimum_abs = abs(float(self.optimum))
        except Exception:
            optimum_abs = 0.0

        # Keep penalties meaningful across environments with different reward scales.
        reward_scale = max(1.0, optimum_abs / 200.0)
        scaled_penalty = float(penalty_score) * reward_scale

        # Avoid overwhelming the true environment signal.
        raw_scale = max(1.0, abs(float(raw_reward)))
        return float(min(scaled_penalty, raw_scale * 0.25))

    def _clone_factor_components(self, factor_components):
        if not isinstance(factor_components, dict):
            return None

        cloned = {}
        for factor_name in self._factor_names():
            if factor_name in factor_components:
                cloned[factor_name] = np.array(factor_components[factor_name], copy=True)

        if "bias" in factor_components:
            cloned["bias"] = np.array(factor_components["bias"], copy=True)

        return cloned

    def _apply_phase_best_on_switch(self, current_phase):
        """If phase changed, freeze the best matrix from the previous phase."""
        if self._lu_schedule_prev_phase == current_phase:
            return

        previous_phase = self._lu_schedule_prev_phase
        if previous_phase is not None and self._lu_phase_best_components is not None:
            if previous_phase == "update_L_freeze_U":
                # Previous phase optimized L; freeze the best L when moving to U updates.
                self.policy.factors['L'] = np.array(self._lu_phase_best_components['L'], copy=True)
                print(
                    "[LU Schedule] Phase switch: freezing best L from previous phase "
                    f"(best_reward={self._lu_phase_best_reward:.2f})."
                )
            elif previous_phase == "update_U_freeze_L":
                # Previous phase optimized U; freeze the best U when moving to L updates.
                self.policy.factors['U'] = np.array(self._lu_phase_best_components['U'], copy=True)
                print(
                    "[LU Schedule] Phase switch: freezing best U from previous phase "
                    f"(best_reward={self._lu_phase_best_reward:.2f})."
                )

            self.policy.reconstruct_weight_from_factors()

        self._lu_schedule_prev_phase = current_phase
        self._lu_phase_best_reward = float('-inf')
        self._lu_phase_best_components = None

    def _update_phase_best_components(self, phase_name, reward, factor_components):
        """Track the best-performing factor components in the current phase."""
        if self._lu_schedule_prev_phase != phase_name:
            return
        if not isinstance(factor_components, dict):
            return

        if reward > self._lu_phase_best_reward:
            self._lu_phase_best_reward = reward
            self._lu_phase_best_components = self._clone_factor_components(factor_components)
            print(
                "[LU Schedule] New phase best: "
                f"phase={phase_name}, reward={reward:.2f}"
            )

    def _update_elite_buffer(self, reward, factor_components):
        """Add to elite buffer if reward is among the top N best."""
        if not self.enable_elite_buffer or not isinstance(factor_components, dict):
            return

        cloned = self._clone_factor_components(factor_components)
        self._elite_buffer.append((float(reward), cloned))
        # Sort by reward (descending) and keep only top N
        self._elite_buffer.sort(key=lambda x: x[0], reverse=True)
        if len(self._elite_buffer) > self.elite_buffer_size:
            self._elite_buffer = self._elite_buffer[:self.elite_buffer_size]

        print(
            f"[Elite Buffer] Added reward {reward:.2f}. "
            f"Buffer size: {len(self._elite_buffer)}/{self.elite_buffer_size}"
        )

    def _format_elite_buffer_for_prompt(self):
        """Format elite buffer examples for inclusion in the LLM prompt."""
        if not self.enable_elite_buffer or not self._elite_buffer:
            return ""

        factor_names = self._factor_names()

        def _display_factor_label(name):
            if self._is_svd_factorized_policy():
                if name == "U":
                    return "A matrix"
                if name == "S":
                    return "s vector"
                if name == "Vt":
                    return "B matrix"
            return f"{name} factor"

        def _format_factor_block(name, value):
            value = np.asarray(value)
            block = f"{_display_factor_label(name)}:\n"
            if value.ndim == 1:
                block += ", ".join([f"{x:.2f}" for x in value]) + "\n"
            else:
                for row in value:
                    block += ", ".join([f"{x:.2f}" for x in row]) + "\n"
            return block

        text = "\n[ELITE BUFFER - TOP PERFORMING CONFIGURATIONS]\n"
        text += f"These are the {len(self._elite_buffer)} best configurations found so far:\n"
        text += "=" * 60 + "\n\n"

        for rank, (reward, factors) in enumerate(self._elite_buffer, 1):
            clipped_reward = self._clip_reward(reward)
            text += f"Elite #{rank}:\n"

            for factor_name in factor_names:
                if factor_name in factors:
                    text += _format_factor_block(factor_name, factors[factor_name])

            text += f"Reward: {clipped_reward:.2f}\n\n"

        text += "=" * 60 + "\n"
        return text

    @staticmethod
    def _frozen_check(factor_name, frozen_spec):
        """Return True if factor_name is in the frozen specification (string or set)."""
        if frozen_spec is None:
            return False
        if isinstance(frozen_spec, (set, frozenset)):
            return factor_name in frozen_spec
        return factor_name == frozen_spec

    def _compute_rolling_stats(self):
        """Return (mean, variance) of the last svd_phase_window training rewards, or (None, None)."""
        if len(self.training_rewards) < 2:
            return None, None
        rewards = [self._clip_reward(r) for r in self.training_rewards[-self.svd_phase_window:]]
        return float(np.mean(rewards)), float(np.var(rewards))

    def _update_svd_phase(self):
        """Check rolling stats and transition between SVD phases if conditions are met."""
        if not self.enable_svd_phase_freezing or not self._is_svd_factorized_policy():
            return
        if len(self.training_rewards) < self.svd_phase_window:
            return
        mean_r, var_r = self._compute_rolling_stats()
        if mean_r is None:
            return
        if self._svd_phase == 1:
            if var_r < self.svd_phase1_variance_threshold:
                print(
                    f"[SVD Phase] 1 -> 2: rolling_var={var_r:.2f} < "
                    f"threshold={self.svd_phase1_variance_threshold:.2f}. "
                    f"Features stable — freezing U and Vt, optimizing S only. "
                    f"Best phase 1 reward: {self._svd_phase1_best_reward:.2f}"
                )
                # Note: best factors from phase 1 already saved incrementally during training
                self._svd_phase = 2
                self._svd_phase2_peak_mean = mean_r
        elif self._svd_phase == 2:
            if mean_r > self._svd_phase2_peak_mean:
                self._svd_phase2_peak_mean = mean_r
            reward_dropping = mean_r < self._svd_phase2_peak_mean - self.svd_phase2_mean_drop_threshold
            if var_r > self.svd_phase2_variance_threshold and reward_dropping:
                print(
                    f"[SVD Phase] 2 -> 1: rolling_var={var_r:.2f} > "
                    f"threshold={self.svd_phase2_variance_threshold:.2f}, "
                    f"mean_drop={self._svd_phase2_peak_mean - mean_r:.2f} > "
                    f"{self.svd_phase2_mean_drop_threshold:.2f}. "
                    f"Stuck in bad region — unfreezing U and Vt. "
                    f"Best phase 2 reward: {self._svd_phase2_best_reward:.2f}"
                )
                # Restore best factors from phase 1 when returning to phase 1
                if self._svd_phase1_best_components is not None:
                    for factor_name in ['U', 'Vt']:
                        if factor_name in self._svd_phase1_best_components:
                            self.policy.factors[factor_name] = np.array(
                                self._svd_phase1_best_components[factor_name], copy=True
                            )
                    self.policy.reconstruct_weight_from_factors()
                    print(
                        f"[SVD Phase] Restored best U and Vt from phase 1 "
                        f"(best_reward={self._svd_phase1_best_reward:.2f})."
                    )
                else:
                    print(
                        "[SVD Phase] Warning: No saved best phase 1 components to restore."
                    )
                self._svd_phase = 1
                self._svd_phase2_peak_mean = float('-inf')

    def _build_rolling_phase_context(self):
        """Return a dict of rolling stats and phase info for the LLM prompt."""
        mean_r, var_r = self._compute_rolling_stats()
        window = self.svd_phase_window
        rewards_window = self.training_rewards[-window:] if self.training_rewards else []
        peak_mean = self._svd_phase2_peak_mean
        return {
            "svd_phase_freezing_enabled": bool(self.enable_svd_phase_freezing),
            "svd_current_phase": self._svd_phase,
            "svd_phase_window": window,
            "svd_rolling_mean": f"{mean_r:.2f}" if mean_r is not None else None,
            "svd_rolling_variance": f"{var_r:.2f}" if var_r is not None else None,
            "svd_phase1_variance_threshold": self.svd_phase1_variance_threshold,
            "svd_phase2_variance_threshold": self.svd_phase2_variance_threshold,
            "svd_phase2_mean_drop_threshold": self.svd_phase2_mean_drop_threshold,
            "svd_phase2_peak_mean": f"{peak_mean:.2f}" if peak_mean != float('-inf') else None,
            "svd_rolling_rewards": [f"{self._clip_reward(r):.2f}" for r in rewards_window],
        }

    def _get_frozen_set_for_phase(self):
        """Return a frozenset of factor names that are frozen given the current phase."""
        if self.enable_svd_phase_freezing and self._is_svd_factorized_policy():
            if self._svd_phase == 2:
                return frozenset(["U", "Vt"])
            # Phase 1: all editable (fall through to static frozen_factor below)
        if self.frozen_factor is not None:
            return frozenset([self.frozen_factor])
        return frozenset()

    def _save_rolling_stats(self):
        """Append current rolling stats and phase to <logdir>/rolling_stats.csv."""
        mean_r, var_r = self._compute_rolling_stats()
        if mean_r is None:
            return
        stats_path = f"{self.logdir}/rolling_stats.csv"
        write_header = not os.path.exists(stats_path)
        with open(stats_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("episode,phase,rolling_mean,rolling_variance,window\n")
            f.write(
                f"{self.training_episodes},{self._svd_phase},"
                f"{mean_r:.4f},{var_r:.4f},{self.svd_phase_window}\n"
            )

    def rollout_episode(self, world: BaseWorld, logging_file, record=True):
        # Ensure deterministic behavior for this episode
        self._set_global_seed(self.seed)
        state = world.reset(seed=self.seed)
        state = np.expand_dims(state, axis=0)
        
        # Get parameters for logging
        params = self.policy.get_parameters()
        if isinstance(params, dict):
            # For factorized policy, log the reconstructed weight
            logging_file.write(
                f"Weight matrix ({self.policy.get_factor_equation()}):\n{self.policy.weight}\n"
            )
            logging_file.write(f"Bias: {self.policy.bias}\n")
        else:
            logging_file.write(
                f"{', '.join([str(x) for x in params.reshape(-1)])}\n"
            )
        logging_file.write(f"parameter ends\n\n")
        logging_file.write(f"state | action | reward\n")
        done = False
        step_idx = 0
        while not done:
            action = self.policy.get_action(state.T)
            action = np.reshape(action, (1, self.dim_action))
            if world.discretize:
                action = np.argmax(action)
                action = np.array([action])
            next_state, reward, done = world.step(action)
            logging_file.write(f"{state.T[0]} | {action[0]} | {reward}\n")
            state = next_state
            step_idx += 1
            self.total_steps += 1
        clipped_total_reward = self._clip_reward(world.get_accu_reward())
        logging_file.write(f"Total reward: {clipped_total_reward}\n")
        self.total_episodes += 1
        if record:
            self.replay_buffer.add(
                self.policy.get_parameters(), clipped_total_reward
            )
        return clipped_total_reward

    def record_best_episode(self, world: BaseWorld, logdir):
        """Record a video of the best performing policy."""
        try:
            # Create videos directory
            video_dir = f"{logdir}/best_videos"
            os.makedirs(video_dir, exist_ok=True)
            
            # Create a new environment with video recording wrapper
            env = gym.make(world.gym_env_name, render_mode="rgb_array")
            env = RecordVideo(
                env, 
                video_dir,
                episode_trigger=lambda x: True,  # Record every episode
                name_prefix=f"best_episode_{self.training_episodes}_reward_{self.best_reward:.0f}"
            )
            
            # Run one episode with the current policy
            # Seed the recording environment for deterministic playback
            if hasattr(env, 'reset'):
                try:
                    state, _ = env.reset(seed=self.seed)
                except TypeError:
                    state, _ = env.reset()
            else:
                state, _ = env.reset()
            state = np.expand_dims(state, axis=0)
            done = False
            total_reward = 0
            
            while not done:
                action = self.policy.get_action(state.T)
                action = np.reshape(action, (1, self.dim_action))
                if world.discretize:
                    action = np.argmax(action)
                    action = np.array([action])
                
                next_state, reward, terminated, truncated, _ = env.step(action[0])
                total_reward += reward
                done = terminated or truncated
                state = np.expand_dims(next_state, axis=0)
            
            env.close()
            print(f"Video saved to {video_dir}/ (reward: {total_reward:.2f})")
            
        except Exception as e:
            print(f"Warning: Could not record video: {e}")

    def _set_global_seed(self, seed: int):
        """Set seeds for Python, NumPy, Torch (if available)."""
        try:
            random.seed(seed)
        except Exception:
            pass
        try:
            np.random.seed(seed)
        except Exception:
            pass
        if TORCH_AVAILABLE:
            try:
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except Exception:
                pass

    def random_warmup(self, world: BaseWorld, logdir, num_episodes,
                      initial_matrix=None):
        for episode in range(num_episodes):
            if episode == 0 and initial_matrix is not None:
                candidate = np.asarray(initial_matrix, dtype=float)
                expected = (self.dim_state, self.dim_action)
                if candidate.shape != expected or not np.all(np.isfinite(candidate)):
                    raise ValueError(f"initial_matrix must be a finite {expected} matrix")
                self.policy.update_policy(candidate)
            else:
                self.policy.initialize_policy()
            # Run the episode and collect the trajectory
            print(f"Rolling out warmup episode {episode}...")
            logging_filename = f"{logdir}/warmup_rollout_{episode}.txt"
            with open(logging_filename, "w", encoding="utf-8") as logging_file:
                result = self.rollout_episode(world, logging_file)
            print(f"Result: {result}")
            
            # Track warmup rewards
            self.warmup_rewards.append(result)
            
            # Save heatmap for warmup episodes
            if episode == num_episodes - 1:  # Save visualization after last warmup
                self.plot_reward_progress(logdir)
                self.plot_policy_heatmap(logdir)

    def train_policy(self, world: BaseWorld, logdir):

        effective_frozen_factor = self.frozen_factor
        reward_dip_reset_context = self._maybe_reset_policy_to_best_on_reward_dip()
        svd_low_reward_reset_context = self._maybe_reset_svd_factors_on_low_reward()
        force_new_matrix_exploration = self._should_force_new_matrix_exploration()
        if svd_low_reward_reset_context.get("svd_reset_active", False):
            force_new_matrix_exploration = False
        if reward_dip_reset_context.get("reward_dip_reset_to_best_active", False):
            force_new_matrix_exploration = False
        self._last_invalid_matrix_reason = None
        self._current_matrix_structure_penalty = 0.0
        self._current_matrix_quality_notes = []
        if force_new_matrix_exploration:
            latest_reward = self._latest_recorded_reward()
            print(
                "[Exploration Reset] "
                f"latest reward={latest_reward:.2f} <= {self.force_new_matrix_reward_threshold:.2f}. "
                "Disabling exploitation and requesting a completely new matrix proposal."
            )

        reward_baseline_reset_active = bool(
            reward_dip_reset_context.get("reward_dip_reset_to_best_active", False)
        )
        reward_baseline_reset_reason = reward_dip_reset_context.get("reward_dip_reset_reason")
        reward_baseline_best_reward = reward_dip_reset_context.get("reward_dip_best_reward")

        def parse_parameters(input_text):
            # This regex looks for integers or floating-point numbers (including optional sign)
            lines = input_text.strip().split("\n")

            # Try to find parameters in the text
            pattern = re.compile(r"params\[(\d+)\]:\s*([+-]?\d+(?:\.\d+)?)")
            results = [None] * self.rank  # Use None as placeholder for unparsed values
            parsed_indices = set()

            for line in lines:
                matches = pattern.findall(line)
                for idx_str, value_str in matches:
                    try:
                        idx = int(idx_str)
                        if 0 <= idx < self.rank:
                            results[idx] = float(value_str)
                            parsed_indices.add(idx)
                    except (ValueError, IndexError):
                        pass

            parsed_count = len(parsed_indices)
            if parsed_count == 0:
                # No parameters found at all - this is a real error
                raise ValueError(
                    f"Failed to parse any parameters from LLM output. "
                    f"Expected format: params[0]: value, params[1]: value, etc. "
                    f"Full response:\n{input_text}"
                )

            # Use current policy values as defaults for missing parameters
            current_params = np.asarray(self.policy.get_parameters(), dtype=float).reshape(-1)
            for i in range(self.rank):
                if results[i] is None:
                    results[i] = current_params[i]

            if parsed_count < self.rank:
                # Some parameters were missing
                missing_count = self.rank - parsed_count
                print(f"[WARNING] Parsed {parsed_count}/{self.rank} parameters. "
                      f"Using current policy values for {missing_count} missing parameters.")

            return np.array(results, dtype=float).reshape(-1)
        
        def parse_factor_matrices(input_text):
            """Parse decomposition factors from LLM output."""
            self._current_matrix_structure_penalty = 0.0
            self._current_matrix_quality_notes = []
            self._last_invalid_matrix_reason = None

            factor_names = self._factor_names()
            factor_shapes = self._factor_shapes()
            current_components = self.policy.get_parameters(return_factors=True)

            fallback_components = {
                factor_name: np.array(current_components[factor_name], copy=True)
                for factor_name in factor_names
            }
            fallback_components["bias"] = np.array(self.policy.bias, copy=True)

            lines = input_text.strip().split('\n')

            def mark_invalid(reason_text):
                self._last_invalid_matrix_reason = str(reason_text)

            def strip_leading_index(values, expected_len):
                """Drop common row-index prefixes like `0, ...` when one token too many exists."""
                if len(values) != expected_len + 1:
                    return values
                lead_value = values[0]
                rounded = int(round(lead_value))
                if abs(lead_value - rounded) > 1e-9:
                    return values
                if 0 <= rounded <= max(99, expected_len * 8):
                    return values[1:]
                return values

            def detect_section(raw_line):
                """Detect factor/bias section headings with flexible markdown support."""
                if not raw_line:
                    return None

                normalized = raw_line.strip().lower()
                normalized = re.sub(r'^[#>*\-\s]+', '', normalized)
                normalized = normalized.strip('`*_ ')

                heading_prefix = r'(?:optimized|updated|new|candidate|final|proposed|fixed|frozen)?\s*'
                heading_suffix = r'(?:\s*\([^\)]*\))?\s*[:=-]?\s*$'

                if re.match(r'^' + heading_prefix + r'bias(?:\s+vector)?' + heading_suffix, normalized):
                    return 'bias'

                # Try to extract a factor token from the heading and canonicalize it.
                heading_match = re.match(
                    r'^' + heading_prefix + r'([a-zA-Z^\s]+?)' + heading_suffix,
                    normalized,
                )
                if heading_match:
                    candidate_name = self._canonicalize_factor_name(heading_match.group(1))
                    if candidate_name in factor_names:
                        return candidate_name

                # Fallback: direct canonicalization of the whole line.
                candidate_name = self._canonicalize_factor_name(normalized)
                if candidate_name in factor_names:
                    return candidate_name

                return None

            parsed_rows = {factor_name: [] for factor_name in factor_names}
            parsed_vectors = {factor_name: [] for factor_name in factor_names}
            parsed_number_streams = {
                factor_name: []
                for factor_name in factor_names
                if len(factor_shapes[factor_name]) == 2
            }
            bias_vector = []
            current_section = None
            frozen_tampered = set()

            for line in lines:
                line = line.strip()
                detected_section = detect_section(line)
                if detected_section is not None:
                    current_section = detected_section
                    continue
                elif 'Explanation:' in line or 'explanation:' in line or line.startswith('Note:'):
                    break

                # Parse numerical values
                if current_section and line and not line.startswith('Explanation') and not line.startswith('Note'):
                    # Extract numbers from the line (including negative numbers and decimals)
                    numbers = re.findall(r'[+-]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][+-]?\d+)?', line)
                    if numbers:
                        row = [float(x) for x in numbers]

                        if current_section == 'bias':
                            bias_vector.extend(row)
                            continue

                        if current_section in effective_frozen_set:
                            frozen_tampered.add(current_section)
                            continue

                        expected_shape = factor_shapes[current_section]
                        if len(expected_shape) == 1:
                            parsed_vectors[current_section].extend(row)
                        else:
                            expected_rows = expected_shape[0]
                            expected_cols = expected_shape[1]
                            normalized_row = strip_leading_index(row, expected_cols)
                            if len(normalized_row) == expected_cols:
                                if len(parsed_rows[current_section]) < expected_rows:
                                    parsed_rows[current_section].append(normalized_row)
                                else:
                                    print(
                                        f"Warning: Ignoring extra {current_section} row beyond expected "
                                        f"{expected_rows}: {normalized_row}"
                                    )
                            else:
                                parsed_number_streams[current_section].extend(normalized_row)
                                print(
                                    f"Warning: Buffering {current_section} row with {len(normalized_row)} values "
                                    f"(expected {expected_cols}): {normalized_row}"
                                )

            # Check if LLM tampered with any frozen factors
            if frozen_tampered:
                display_names = {"U": "A matrix (U)", "Vt": "B matrix (Vt)", "S": "singular values (S)"}
                tampered_display = " and ".join(display_names.get(n, n) for n in sorted(frozen_tampered))
                mark_invalid(
                    f"You modified frozen factor(s): {tampered_display}. "
                    "In Phase 2, only the s vector (singular values) may be changed. "
                    "Do NOT output rows for the A matrix (U) or B matrix (Vt)."
                )
                return fallback_components

            parsed_components = {}
            for factor_name in factor_names:
                if factor_name in effective_frozen_set:
                    parsed_components[factor_name] = np.array(current_components[factor_name], copy=True)
                    continue

                expected_shape = factor_shapes[factor_name]

                if len(expected_shape) == 1:
                    expected_len = expected_shape[0]
                    vector_values = strip_leading_index(list(parsed_vectors[factor_name]), expected_len)

                    if len(vector_values) > expected_len:
                        print(
                            f"Warning: {factor_name} vector has {len(vector_values)} values; "
                            f"truncating to {expected_len}."
                        )
                        vector_values = vector_values[:expected_len]
                    elif len(vector_values) < expected_len:
                        missing_values = expected_len - len(vector_values)
                        current_vector = np.asarray(current_components[factor_name], dtype=float).reshape(-1)
                        print(
                            f"Warning: {factor_name} vector has {len(vector_values)} values; "
                            f"backfilling {missing_values} from current factor."
                        )
                        vector_values.extend(current_vector[len(vector_values):expected_len].tolist())

                    factor_value = np.array(vector_values, dtype=float)
                    if factor_value.shape != expected_shape:
                        print(
                            f"ERROR: {factor_name} vector has shape {factor_value.shape}, "
                            f"expected {expected_shape}"
                        )
                        mark_invalid(
                            f"Bad shape for {factor_name}: got {factor_value.shape}, expected {expected_shape}."
                        )
                        return fallback_components
                    parsed_components[factor_name] = factor_value
                else:
                    expected_rows, expected_cols = expected_shape
                    current_matrix = np.asarray(current_components[factor_name], dtype=float)
                    matrix_rows = [list(row) for row in parsed_rows[factor_name]]
                    buffered_values = list(parsed_number_streams[factor_name])

                    if buffered_values and len(matrix_rows) < expected_rows:
                        remaining_values = (expected_rows - len(matrix_rows)) * expected_cols
                        recoverable_values = buffered_values[:remaining_values]
                        recovered_rows = 0
                        for idx in range(0, len(recoverable_values), expected_cols):
                            chunk = recoverable_values[idx:idx + expected_cols]
                            if len(chunk) != expected_cols:
                                break
                            matrix_rows.append(chunk)
                            recovered_rows += 1
                            if len(matrix_rows) >= expected_rows:
                                break
                        if recovered_rows > 0:
                            print(
                                f"Warning: Recovered {recovered_rows} {factor_name} rows "
                                "from buffered numeric fragments."
                            )

                    if len(matrix_rows) > expected_rows:
                        print(
                            f"Warning: {factor_name} matrix has {len(matrix_rows)} rows; "
                            f"truncating to {expected_rows}."
                        )
                        matrix_rows = matrix_rows[:expected_rows]

                    if len(matrix_rows) < expected_rows:
                        missing_rows = expected_rows - len(matrix_rows)
                        print(
                            f"Warning: {factor_name} matrix has {len(matrix_rows)} rows; "
                            f"backfilling {missing_rows} from current factor."
                        )
                        for row_idx in range(len(matrix_rows), expected_rows):
                            matrix_rows.append(current_matrix[row_idx, :].tolist())

                    repaired_rows = []
                    for row_idx, row_values in enumerate(matrix_rows):
                        normalized_row = strip_leading_index(list(row_values), expected_cols)
                        if len(normalized_row) > expected_cols:
                            print(
                                f"Warning: {factor_name} row {row_idx} has {len(normalized_row)} values; "
                                f"truncating to {expected_cols}."
                            )
                            normalized_row = normalized_row[:expected_cols]
                        elif len(normalized_row) < expected_cols:
                            missing_cols = expected_cols - len(normalized_row)
                            print(
                                f"Warning: {factor_name} row {row_idx} has {len(normalized_row)} values; "
                                f"backfilling {missing_cols} values from current factor."
                            )
                            row_len = len(normalized_row)
                            normalized_row.extend(current_matrix[row_idx, row_len:expected_cols].tolist())

                        repaired_rows.append(normalized_row)

                    try:
                        factor_value = np.array(repaired_rows, dtype=float)
                    except ValueError as exc:
                        print(f"ERROR creating factor {factor_name}: {exc}")
                        mark_invalid(f"Bad shape for {factor_name}: could not build rectangular matrix.")
                        return fallback_components

                    if factor_value.shape != expected_shape:
                        if factor_name == "Vt" and factor_value.ndim == 2 and factor_value.T.shape == expected_shape:
                            factor_value = factor_value.T
                        else:
                            print(
                                f"ERROR: {factor_name} matrix has shape {factor_value.shape}, "
                                f"expected {expected_shape}"
                            )
                            mark_invalid(
                                f"Bad shape for {factor_name}: got {factor_value.shape}, expected {expected_shape}."
                            )
                            return fallback_components
                    parsed_components[factor_name] = factor_value

            if bias_vector:
                expected_bias_size = int(np.prod(self.policy.bias.shape))
                repaired_bias = strip_leading_index(list(bias_vector), expected_bias_size)
                if len(repaired_bias) > expected_bias_size:
                    print(
                        f"Warning: bias vector has {len(repaired_bias)} values; "
                        f"truncating to {expected_bias_size}."
                    )
                    repaired_bias = repaired_bias[:expected_bias_size]
                elif len(repaired_bias) < expected_bias_size:
                    missing_bias = expected_bias_size - len(repaired_bias)
                    current_bias_flat = np.asarray(self.policy.bias, dtype=float).reshape(-1)
                    print(
                        f"Warning: bias vector has {len(repaired_bias)} values; "
                        f"backfilling {missing_bias} values from current bias."
                    )
                    repaired_bias.extend(current_bias_flat[len(repaired_bias):expected_bias_size].tolist())
                bias = np.array(repaired_bias, dtype=float).reshape(self.policy.bias.shape)
            else:
                bias = np.array(self.policy.bias, copy=True)

            try:
                normalized_factors = self.policy.normalize_factor_components(parsed_components)
            except ValueError as exc:
                print(f"ERROR: invalid factor proposal: {exc}")
                mark_invalid(f"Bad shape/factor format: {exc}")
                return fallback_components

            total_penalty_score = 0.0
            quality_notes = []
            structural_issues = []

            for factor_name in factor_names:
                if factor_name in effective_frozen_set:
                    continue

                factor_value = np.asarray(normalized_factors[factor_name], dtype=float)
                if factor_value.ndim == 2:
                    assessment = self._assess_matrix_structure(factor_value, factor_name)
                    total_penalty_score += assessment["penalty_score"]
                    quality_notes.extend(assessment["soft_notes"])
                    structural_issues.extend(assessment["hard_issues"])
                else:
                    # Light regularity penalty for vectors (e.g., S in SVD).
                    scale = max(1.0, float(np.max(np.abs(factor_value))))
                    relative_std = float(np.std(factor_value) / scale) if factor_value.size > 1 else 0.0
                    if (
                        self.enable_matrix_quality_soft_penalty_signal
                        and factor_value.size > 1
                        and relative_std < 0.05
                    ):
                        total_penalty_score += float((0.05 - relative_std) * 2.0)
                        quality_notes.append(
                            f"{factor_name} vector has low spread (relative std {relative_std:.3f})."
                        )

            if structural_issues:
                quality_notes.extend(structural_issues)

            if self._proposal_exact_match_current(
                normalized_factors,
                current_components,
                effective_frozen_factor=effective_frozen_set,
                candidate_bias=bias,
                current_bias=self.policy.bias,
            ):
                print(
                    "ERROR: Rejecting factor proposal because all editable factors and bias "
                    "are exactly unchanged from the current policy."
                )
                mark_invalid("Proposal is an exact duplicate of the current full editable matrix and bias.")
                return fallback_components

            self._current_matrix_structure_penalty = float(total_penalty_score)
            self._current_matrix_quality_notes = list(dict.fromkeys(quality_notes))

            if self._current_matrix_quality_notes:
                print("[Matrix Signal] Potential matrix issues detected:")
                for note in self._current_matrix_quality_notes:
                    print(f" - {note}")

            if self._current_matrix_structure_penalty > 0:
                print(
                    "[Matrix Quality] Soft penalty score: "
                    f"{self._current_matrix_structure_penalty:.3f}"
                )

            print("Shapes validated correctly")
            for factor_name in factor_names:
                if factor_name not in effective_frozen_set:
                    print(f"{factor_name} shape: {normalized_factors[factor_name].shape}")

            parsed_payload = {
                factor_name: normalized_factors[factor_name]
                for factor_name in factor_names
            }
            parsed_payload["bias"] = bias
            return parsed_payload

        def str_nd_examples(replay_buffer: EpisodeRewardBufferNoBias, n):
            if force_new_matrix_exploration:
                threshold_text = f"{self.force_new_matrix_reward_threshold:.2f}"
                return (
                    f"Exploration reset mode is active because the latest reward dropped below {threshold_text}.\n"
                    "Do NOT exploit or reuse prior parameter structures.\n"
                    "Propose a completely new parameter matrix with a distinctly different value layout.\n"
                )

            selected_entries = self._select_prompt_replay_entries(replay_buffer)
            all_parameters = []
            for weights, reward in selected_entries:
                parameters = weights
                all_parameters.append((parameters.reshape(-1), reward))

            text = ""
            if reward_baseline_reset_active:
                try:
                    best_reward_text = f"{float(reward_baseline_best_reward):.2f}"
                except (TypeError, ValueError):
                    best_reward_text = "N/A"

                reason_text = str(reward_baseline_reset_reason).strip() if reward_baseline_reset_reason else ""
                baseline_parameters = self._best_payload
                if isinstance(baseline_parameters, dict) or baseline_parameters is None:
                    baseline_parameters = self.policy.get_parameters()

                baseline_parameters = np.asarray(baseline_parameters, dtype=float).reshape(-1)
                baseline_count = min(int(n), int(baseline_parameters.size))

                text += (
                    "[BEST-REWARD BASELINE]\n"
                    "Previous matrices were much below the best reward.\n"
                    f"Best reward so far: {best_reward_text}.\n"
                )
                if reason_text:
                    text += f"Reset trigger: {reason_text}.\n"
                text += (
                    "Here are the best parameters so far (current baseline).\n"
                    "Maintain this baseline and improve upon this reward with measured edits.\n"
                )
                text += " ".join(
                    [f"best_params[{i}]: {baseline_parameters[i]:.5g};" for i in range(baseline_count)]
                )
                text += "\n\n"

            if self._is_groq_mode() and len(selected_entries) > 0:
                text += "(Groq mode) Showing latest 4 attempts + top 3 historical rewards.\n"
            for parameters, reward in all_parameters:
                l = ""
                for i in range(n):
                    l += f"params[{i}]: {parameters[i]:.5g}; "
                fxy = self._clip_reward(reward)
                l += f"f(params): {fxy:.2f}\n"
                text += l
            return text
        
        def str_factor_examples(replay_buffer: EpisodeRewardBufferNoBias):
            """Format examples showing decomposition factors and rewards."""
            factor_names = self._factor_names()

            def _display_factor_label(name):
                if self._is_svd_factorized_policy():
                    if name == "U":
                        return "A matrix"
                    if name == "S":
                        return "s vector"
                    if name == "Vt":
                        return "B matrix"
                return f"{name} factor"

            def _format_factor_block(name, value):
                value = np.asarray(value)
                block = f"{_display_factor_label(name)}:\n"
                if value.ndim == 1:
                    block += ", ".join([f"{x:.2f}" for x in value]) + "\n"
                else:
                    for row in value:
                        block += ", ".join([f"{x:.2f}" for x in row]) + "\n"
                return block

            # ---- Frozen-factor preamble ----
            preamble = ""
            if effective_frozen_set:
                current = self.policy.get_parameters(return_factors=True)
                for frozen_name in sorted(effective_frozen_set):
                    if frozen_name in current:
                        preamble += (
                            f"FIXED {frozen_name} factor "
                            "(stays constant - do NOT change this):\n"
                        )
                        preamble += _format_factor_block(frozen_name, current[frozen_name])
                        preamble += "\n"

            if svd_low_reward_reset_context.get("svd_reset_active", False):
                current = self.policy.get_parameters(return_factors=True)
                latest_reward = svd_low_reward_reset_context.get("svd_reset_latest_reward")
                try:
                    latest_reward_text = f"{float(latest_reward):.2f}"
                except (TypeError, ValueError):
                    latest_reward_text = "N/A"

                reset_notes = []
                if svd_low_reward_reset_context.get("svd_reset_sigma", False):
                    reset_notes.append("S was reset to near-zero")
                if svd_low_reward_reset_context.get("svd_reset_uv", False):
                    reset_notes.append("U and Vt were reset to near-zero")

                preamble += (
                    f"SVD low-reward reset applied before this step (latest reward={latest_reward_text}).\n"
                    + " ".join(reset_notes)
                    + "\n"
                    + "Current baseline factors after reset:\n"
                )
                for factor_name in factor_names:
                    if factor_name in effective_frozen_set:
                        continue
                    preamble += _format_factor_block(factor_name, current[factor_name])
                preamble += "\n"

            if reward_baseline_reset_active:
                current = self.policy.get_parameters(return_factors=True)
                best_payload = self._best_payload if isinstance(self._best_payload, dict) else None
                reason_text = str(reward_baseline_reset_reason).strip() if reward_baseline_reset_reason else ""

                try:
                    best_reward_text = f"{float(reward_baseline_best_reward):.2f}"
                except (TypeError, ValueError):
                    best_reward_text = "N/A"

                preamble += (
                    "[BEST-REWARD BASELINE MATRICES]\n"
                    "Previous matrices were much below the best reward.\n"
                    f"Best reward so far: {best_reward_text}.\n"
                )
                if reason_text:
                    preamble += f"Reset trigger: {reason_text}.\n"
                preamble += (
                    "Here are the best matrices so far (current baseline).\n"
                    "Maintain and improve upon this reward: preserve useful structure and make controlled edits.\n"
                )

                for factor_name in factor_names:
                    if factor_name in effective_frozen_set:
                        continue

                    if best_payload is not None and factor_name in best_payload:
                        baseline_factor = best_payload[factor_name]
                    else:
                        baseline_factor = current[factor_name]
                    preamble += _format_factor_block(factor_name, baseline_factor)

                if hasattr(self.policy, "bias") and self.policy.bias is not None:
                    if best_payload is not None and "bias" in best_payload:
                        baseline_bias = np.asarray(best_payload["bias"], dtype=float).reshape(-1)
                    else:
                        baseline_bias = np.asarray(self.policy.bias, dtype=float).reshape(-1)
                    preamble += "bias vector:\n"
                    preamble += ", ".join([f"{x:.2f}" for x in baseline_bias]) + "\n"
                preamble += "\n"

            if force_new_matrix_exploration:
                threshold_text = f"{self.force_new_matrix_reward_threshold:.2f}"
                return (
                    preamble
                    + f"Exploration reset mode is active because the latest reward dropped below {threshold_text}.\n"
                    + "Do NOT exploit or reuse previous factor structures.\n"
                    + "Generate completely new values for all editable factors.\n"
                )

            selected_entries = self._select_prompt_replay_entries(replay_buffer)

            if len(selected_entries) == 0:
                return preamble + "(No previous attempts yet)\n"

            text = preamble
            if self._is_groq_mode():
                text += "(Groq mode) Showing latest 4 attempts + top 3 historical rewards.\n"
            text += f"Total previous attempts shown: {len(selected_entries)}\n"
            text += "=" * 60 + "\n\n"

            for idx, (weights, reward) in enumerate(selected_entries, 1):
                clipped_reward = self._clip_reward(reward)
                if isinstance(weights, dict) and all(name in weights for name in factor_names):
                    text += f"Attempt #{idx}:\n"

                    for factor_name in factor_names:
                        if factor_name in effective_frozen_set:
                            continue
                        text += _format_factor_block(factor_name, weights[factor_name])

                    text += f"f(params): {clipped_reward:.2f}\n\n"
                else:
                    # Fallback to flat parameters
                    parameters = weights.reshape(-1)
                    text += f"Attempt #{idx}:\n"
                    text += "params: " + ", ".join([f"{x:.2g}" for x in parameters[:10]]) + "...\n"
                    text += f"f(params): {clipped_reward:.2f}\n\n"

            text += "=" * 60 + "\n"

            # Append elite buffer if enabled
            elite_text = self._format_elite_buffer_for_prompt()
            if elite_text:
                text += elite_text

            return text

        # Update the policy using llm_brain, q_table and replay_buffer
        self._prune_replay_buffer_for_groq()
        print("Updating the policy...")

        current_frozen_factor = self.frozen_factor
        schedule_context = None
        schedule_phase = None
        if (
            self.use_factorized_policy
            and self.decomposition_type == "lu"
            and self.enable_alternating_lu_schedule
            and not force_new_matrix_exploration
        ):
            schedule_period = self.lu_schedule_l_episodes + self.lu_schedule_u_iterations
            schedule_step = self.training_episodes % schedule_period
            if schedule_step < self.lu_schedule_l_episodes:
                # L update phase: freeze U, optimize L.
                current_frozen_factor = 'U'
                schedule_phase = "update_L_freeze_U"
            else:
                # U update phase: freeze L, optimize U.
                current_frozen_factor = 'L'
                schedule_phase = "update_U_freeze_L"

            schedule_context = {
                "enabled": True,
                "phase": schedule_phase,
                "l_episodes": self.lu_schedule_l_episodes,
                "u_iterations": self.lu_schedule_u_iterations,
                "cycle_step": schedule_step + 1,
                "cycle_length": schedule_period,
            }
            print(
                "[LU Schedule] "
                f"cycle_step={schedule_step + 1}/{schedule_period}, "
                f"phase={schedule_phase}, frozen_factor={current_frozen_factor}"
            )

            # On phase boundaries, freeze the best matrix from the previous phase.
            self._apply_phase_best_on_switch(schedule_phase)
        elif (
            self.use_factorized_policy
            and self.decomposition_type == "lu"
            and self.enable_alternating_lu_schedule
            and force_new_matrix_exploration
        ):
            print(
                "[LU Schedule] Paused while exploration reset is active "
                f"(latest reward <= {self.force_new_matrix_reward_threshold:.2f}). "
                "Schedule resumes once reward is above threshold."
            )

        # Compute rolling stats and update SVD phase before building frozen set
        self._update_svd_phase()
        rolling_phase_context = self._build_rolling_phase_context()
        self._save_rolling_stats()

        # Build the effective frozen set (supports multi-factor freezing for SVD phases)
        if self.enable_svd_phase_freezing and self._is_svd_factorized_policy():
            effective_frozen_set = self._get_frozen_set_for_phase()
        else:
            effective_frozen_set = (
                frozenset([current_frozen_factor]) if current_frozen_factor else frozenset()
            )
        # Backward-compat alias used by non-SVD methods and the LLM call
        effective_frozen_factor = effective_frozen_set

        print(
            f"[Frozen factors] effective_frozen_set={sorted(effective_frozen_set) or 'none'}, "
            f"svd_phase={self._svd_phase}"
        )

        reward_delta_context = self._build_reward_delta_context(self.replay_buffer)
        reward_delta_context["force_new_matrix_exploration"] = force_new_matrix_exploration
        reward_delta_context["force_new_matrix_threshold"] = self.force_new_matrix_reward_threshold
        reward_delta_context["force_new_matrix_index_delta"] = self.force_exploration_min_index_delta
        reward_delta_context["force_new_matrix_reference_count"] = self.force_exploration_reference_count
        reward_delta_context.update(reward_dip_reset_context)
        reward_delta_context.update(svd_low_reward_reset_context)
        reward_delta_context.update(rolling_phase_context)
        reward_delta_context["matrix_invalid_reset_active"] = False
        reward_delta_context["matrix_invalid_reset_reason"] = None
        reward_delta_context["matrix_warning_signal_active"] = bool(self._last_matrix_quality_notes)
        reward_delta_context["matrix_warning_signal_notes"] = list(self._last_matrix_quality_notes)
        if self._last_matrix_delta_signal is not None:
            reward_delta_context["matrix_delta_soft_signal_enabled"] = bool(
                self._last_matrix_delta_signal.get("enabled", False)
            )
            reward_delta_context["matrix_delta_soft_signal_active"] = bool(
                self._last_matrix_delta_signal.get("has_large_changes", False)
            )
            reward_delta_context["matrix_delta_soft_limit"] = self._last_matrix_delta_signal.get("limit")
            reward_delta_context["matrix_delta_soft_exceed_count"] = self._last_matrix_delta_signal.get(
                "entries_exceeding_limit"
            )
            reward_delta_context["matrix_delta_soft_max_abs_delta"] = self._last_matrix_delta_signal.get(
                "max_abs_delta"
            )
        
        if self.use_factorized_policy:
            # Factorized policy: LLM generates decomposition factors, then weight is reconstructed.
            llm_attempt_budget = max(1, int(self.force_exploration_max_llm_attempts))
            new_factor_components = None
            reasoning = None
            last_validation_reason = None

            for llm_attempt_idx in range(llm_attempt_budget):
                candidate_components, candidate_reasoning, api_time = self.llm_brain.llm_update_parameters_num_optim(
                    str_factor_examples(self.replay_buffer),
                    parse_factor_matrices,
                    self.training_episodes,
                    self.rank,
                    self.optimum,
                    self.search_step_size,
                    dim_state=self.policy.dim_states,
                    dim_action=self.policy.dim_actions,
                    factor_rank=self.factor_rank,
                    use_factorized=True,
                    decomposition_type=self.decomposition_type,
                    factor_names=self._factor_names(),
                    frozen_factor=current_frozen_factor,
                    frozen_factors=sorted(effective_frozen_set),
                    schedule_context=schedule_context,
                    reward_context=reward_delta_context,
                )
                self.api_call_time += api_time

                invalid_reason = self._last_invalid_matrix_reason
                if invalid_reason:
                    last_validation_reason = invalid_reason
                    reward_delta_context["matrix_invalid_reset_active"] = True
                    reward_delta_context["matrix_invalid_reset_reason"] = invalid_reason
                    print(
                        "[Matrix Invalid] "
                        f"Rejected factor proposal attempt {llm_attempt_idx + 1}/{llm_attempt_budget}: {invalid_reason}"
                    )
                    if "duplicate" not in invalid_reason.lower():
                        self._reset_policy_to_near_zero_baseline(
                            effective_frozen_factor=effective_frozen_factor,
                        )
                        print(
                            "[Matrix Reset] Reset editable factors to near-zero baseline "
                            "before requesting another proposal."
                        )
                    continue

                candidate_components, delta_signal = self._apply_matrix_delta_limit(
                    candidate_components,
                    effective_frozen_factor=effective_frozen_factor,
                )
                self._last_matrix_delta_signal = delta_signal
                if self.enable_matrix_delta_signal and delta_signal is not None and delta_signal.get("has_large_changes", False):
                    print(
                        "[Delta Limit Soft Signal] "
                        f"{delta_signal.get('entries_exceeding_limit', 0)} factor entries exceeded "
                        f"+/-{self.matrix_delta_limit:.4f}; no clipping applied. "
                        f"max_abs_delta={delta_signal.get('max_abs_delta', 0.0):.4f}"
                    )

                new_factor_components = candidate_components
                reasoning = candidate_reasoning
                break

            if new_factor_components is None:
                raise ValueError(
                    "Failed to produce a valid factor proposal after retries. "
                    f"Last rejection: {last_validation_reason}"
                )

            factor_shape_log = {
                factor_name: np.asarray(new_factor_components[factor_name]).shape
                for factor_name in self._factor_names()
                if factor_name in new_factor_components
            }
            print(f"Factor shapes: {factor_shape_log}")
            self.policy.update_policy(factor_components=new_factor_components)
            print(f"Weight shape after update: {self.policy.weight.shape}")
            
            # Store factor components for replay buffer
            new_parameter_list = new_factor_components
        else:
            # Use regular parameter optimization
            llm_attempt_budget = max(1, int(self.force_exploration_max_llm_attempts))
            new_parameter_list = None
            reasoning = None
            last_validation_reason = None

            for llm_attempt_idx in range(llm_attempt_budget):
                candidate_parameters, candidate_reasoning, api_time = self.llm_brain.llm_update_parameters_num_optim(
                    str_nd_examples(self.replay_buffer, self.rank),
                    parse_parameters,
                    self.training_episodes,
                    self.rank,
                    self.optimum,
                    self.search_step_size,
                    reward_context=reward_delta_context,
                )
                self.api_call_time += api_time

                invalid_reason = None
                candidate_vector = np.asarray(candidate_parameters, dtype=float).reshape(-1)
                current_vector = np.asarray(self.policy.get_parameters(), dtype=float).reshape(-1)
                if candidate_vector.size != current_vector.size:
                    invalid_reason = (
                        f"Bad shape for full parameter matrix: got {candidate_vector.size} values, "
                        f"expected {current_vector.size}."
                    )
                elif np.array_equal(candidate_vector, current_vector):
                    invalid_reason = "Proposal is an exact duplicate of the current full parameter matrix and bias."

                if invalid_reason is not None:
                    last_validation_reason = invalid_reason
                    reward_delta_context["matrix_invalid_reset_active"] = True
                    reward_delta_context["matrix_invalid_reset_reason"] = invalid_reason
                    print(
                        "[Matrix Invalid] "
                        f"Rejected parameter proposal attempt {llm_attempt_idx + 1}/{llm_attempt_budget}: {invalid_reason}"
                    )
                    is_duplicate = np.array_equal(candidate_vector, current_vector)
                    if not is_duplicate:
                        self._reset_policy_to_near_zero_baseline(effective_frozen_factor=None)
                        print(
                            "[Matrix Reset] Reset parameters to near-zero baseline "
                            "before requesting another proposal."
                        )
                    continue

                candidate_parameters, delta_signal = self._apply_matrix_delta_limit(
                    candidate_parameters,
                    effective_frozen_factor=None,
                )
                self._last_matrix_delta_signal = delta_signal
                if self.enable_matrix_delta_signal and delta_signal is not None and delta_signal.get("has_large_changes", False):
                    print(
                        "[Delta Limit Soft Signal] "
                        f"{delta_signal.get('entries_exceeding_limit', 0)} matrix entries exceeded "
                        f"+/-{self.matrix_delta_limit:.4f}; no clipping applied. "
                        f"max_abs_delta={delta_signal.get('max_abs_delta', 0.0):.4f}"
                    )

                new_parameter_list = candidate_parameters
                reasoning = candidate_reasoning
                break

            if new_parameter_list is None:
                raise ValueError(
                    "Failed to produce a valid parameter proposal after retries. "
                    f"Last rejection: {last_validation_reason}"
                )

            print(self.policy.get_parameters().shape)
            print(new_parameter_list.shape)
            self.policy.update_policy(new_parameter_list)
            print(self.policy.get_parameters().shape)
        
        logging_q_filename = f"{logdir}/parameters.txt"
        logging_q_file = open(logging_q_filename, "w", encoding="utf-8")
        logging_q_file.write(str(self.policy))
        logging_q_file.close()
        q_reasoning_filename = f"{logdir}/parameters_reasoning.txt"
        q_reasoning_file = open(q_reasoning_filename, "w", encoding="utf-8")
        q_reasoning_file.write(reasoning)
        q_reasoning_file.close()
        print("Policy updated!")

        # Run the episode and collect the trajectory
        print(f"Rolling out episode {self.training_episodes}...")
        logging_filename = f"{logdir}/training_rollout.txt"
        results = []
        with open(logging_filename, "w", encoding="utf-8") as logging_file:
            for idx in range(self.num_evaluation_episodes):
                result = self.rollout_episode(world, logging_file, record=False)
                results.append(result)
        print(f"Results: {results}")
        result = self._clip_reward(np.mean(results))
        variance = np.var(results)
        std = np.std(results)
        print(f"Mean: {result:.2f}, Variance: {variance:.2f}, Std: {std:.2f}")

        self._last_matrix_quality_notes = list(dict.fromkeys(self._current_matrix_quality_notes))

        if self.use_factorized_policy and self.enable_matrix_quality_soft_penalty_signal:
            raw_penalty_score = float(getattr(self, "_current_matrix_structure_penalty", 0.0))
            if raw_penalty_score > 0:
                print(
                    "[Matrix Quality] Soft-penalty signal (informational only): "
                    f"raw_score={raw_penalty_score:.3f}; reward buffer keeps raw reward={result:.2f}"
                )
                for note in getattr(self, "_current_matrix_quality_notes", []):
                    print(f" - {note}")

        if (
            self.use_factorized_policy
            and self.decomposition_type == "lu"
            and self.enable_alternating_lu_schedule
            and schedule_phase is not None
        ):
            self._update_phase_best_components(schedule_phase, result, new_parameter_list)

        self.replay_buffer.add(new_parameter_list, result)
        self._record_best_payload(new_parameter_list, result)
        self._prune_replay_buffer_for_groq()

        # Track training rewards only
        self.training_rewards.append(result)

        # Update best SVD phase components if phase freezing is enabled
        if self.enable_svd_phase_freezing and self._is_svd_factorized_policy():
            if self._svd_phase == 1:
                if result > self._svd_phase1_best_reward:
                    self._svd_phase1_best_reward = result
                    self._svd_phase1_best_components = self._clone_factor_components(self.policy.factors)
                    print(
                        "[SVD Phase 1] New phase best: "
                        f"reward={result:.2f}"
                    )
            elif self._svd_phase == 2:
                if result > self._svd_phase2_best_reward:
                    self._svd_phase2_best_reward = result
                    self._svd_phase2_best_components = self._clone_factor_components(self.policy.factors)
                    print(
                        "[SVD Phase 2] New phase best: "
                        f"reward={result:.2f}"
                    )

        # Update elite buffer if enabled
        if self.use_factorized_policy:
            self._update_elite_buffer(result, new_factor_components)
        
        # Record video if this is a new best reward
        if result > self.best_reward:
            print(f"\nNew best reward! {result:.2f} > {self.best_reward:.2f}")
            print(f"Recording video of best performance...")
            self.best_reward = result
            self.record_best_episode(world, logdir)
        
        # Create visualizations iteratively after each LLM call
        print(f"\n[Visualization] Generating plots for episode {self.training_episodes}...")
        self.plot_reward_progress(logdir)
        self.plot_policy_heatmap(logdir)
        print(f"[Visualization] Plots saved to {logdir}")

        self.training_episodes += 1

        _cpu_time = time.process_time() - self.start_time
        _api_time = self.api_call_time
        _total_episodes = self.total_episodes
        _total_steps = self.total_steps
        _total_reward = result
        _variance = variance
        _std = std
        _svd_phase = self._svd_phase if self.enable_svd_phase_freezing else None
        return _cpu_time, _api_time, _total_episodes, _total_steps, _total_reward, _variance, _std, _svd_phase
    
    def plot_reward_progress(self, logdir):
        """Plot training episode rewards (excluding warmup)."""
        if len(self.training_rewards) == 0:
            return  # No training rewards to plot yet
            
        plt.figure(figsize=(10, 6))
        episodes = list(range(len(self.training_rewards)))
        
        plt.plot(episodes, self.training_rewards, 'b-', marker='o', markersize=4, linewidth=2)
        # Draw best reward indicator (horizontal line + marker)
        try:
            # Determine best reward from tracked value and current rewards
            candidate_best = [r for r in self.training_rewards if r is not None]
            if self.best_reward is not None and self.best_reward != -float('inf'):
                candidate_best.append(self.best_reward)
            best_value = max(candidate_best) if candidate_best else None
        except Exception:
            best_value = None

        if best_value is not None:
            plt.axhline(best_value, color='red', linestyle='--', linewidth=1.5, alpha=0.8, label=f'Best: {best_value:.2f}')
            # Mark the episode where the best reward occurred (from history)
            try:
                best_idx = int(np.argmax(self.training_rewards))
                plt.scatter([best_idx], [self.training_rewards[best_idx]], color='red', s=80, zorder=5)
            except Exception:
                pass

        plt.xlabel('Training Episode', fontsize=12)
        plt.ylabel('Reward', fontsize=12)
        plt.title('Training Reward Progress', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend(loc='best')
        
        plot_filename = f"{logdir}/reward_progress.png"
        plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved reward progress plot to {plot_filename}")
    
    def plot_policy_heatmap(self, logdir):
        """Plot heatmap of the current policy weight matrix. Generated iteratively after each LLM call."""
        plt.figure(figsize=(10, 8))
        
        # Get the weight matrix
        weight_matrix = self.policy.weight
        
        # Create heatmap
        task_schedule = (
            self.matrix_row_labels is not None
            or self.matrix_column_labels is not None
        )
        sns.heatmap(
            weight_matrix,
            annot=True,
            fmt='.2f',
            cmap='viridis',
            xticklabels=(self.matrix_column_labels
                         if self.matrix_column_labels is not None else 'auto'),
            yticklabels=(self.matrix_row_labels
                         if self.matrix_row_labels is not None else 'auto'),
            cbar_kws={'label': ('Relative Rotation (rad)'
                                if task_schedule else 'Weight Value')},
            linewidths=0.5,
            linecolor='gray'
        )
        
        plt.xlabel(('Movable Joint' if task_schedule else 'Action Dimension'), fontsize=12)
        plt.ylabel(('Episode Time Interval' if task_schedule else 'State Dimension'), fontsize=12)
        plt.title(
            ('Joint Rotation Schedule' if task_schedule else 'Policy Weight Matrix')
            + f' - Episode {self.training_episodes}',
            fontsize=14,
        )
        
        plot_filename = f"{logdir}/policy_heatmap_ep{self.training_episodes}.png"
        plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved policy heatmap to {plot_filename}")
        
        # If using factorized policy, also save decomposition factor heatmaps.
        if self.use_factorized_policy and self.policy.get_factor_names():
            factor_components = self.policy.get_parameters(return_factors=True)
            factor_names = self.policy.get_factor_names()
            subplot_count = len(factor_names) + 1

            fig, axes = plt.subplots(1, subplot_count, figsize=(6 * subplot_count, 5))
            if subplot_count == 2:
                axes = [axes[0], axes[1]]

            for idx, factor_name in enumerate(factor_names):
                factor_value = np.asarray(factor_components[factor_name], dtype=float)
                if factor_value.ndim == 1:
                    factor_plot = factor_value.reshape(1, -1)
                    y_label = 'Component'
                else:
                    factor_plot = factor_value
                    y_label = 'Row'

                sns.heatmap(
                    factor_plot,
                    annot=True,
                    fmt='.2f',
                    cmap='viridis',
                    ax=axes[idx],
                    cbar_kws={'label': 'Value'}
                )
                axes[idx].set_title(f'{factor_name} Factor')
                axes[idx].set_xlabel('Column')
                axes[idx].set_ylabel(y_label)

            sns.heatmap(
                weight_matrix,
                annot=True,
                fmt='.2f',
                cmap='viridis',
                ax=axes[-1],
                cbar_kws={'label': 'Value'}
            )
            axes[-1].set_title(f"Policy Weight ({self.policy.get_factor_equation()})")
            axes[-1].set_xlabel('Action Dimension')
            axes[-1].set_ylabel('State Dimension')

            plt.suptitle(
                f"{self.decomposition_type.upper()} Factorized Policy - Episode {self.training_episodes}",
                fontsize=16,
            )
            plt.tight_layout()

            factor_plot_filename = f"{logdir}/policy_factor_heatmap_ep{self.training_episodes}.png"
            plt.savefig(factor_plot_filename, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved factorized policy heatmap to {factor_plot_filename}")
    
    def create_heatmap_gifs(self, logdir, duration=500, loop=0):
        """
        Create animated GIFs from the heatmap images generated during training.
        
        Args:
            logdir (str): Directory containing the heatmap images
            duration (int): Duration of each frame in milliseconds (default 500ms)
            loop (int): Number of times to loop (0 = infinite loop)
        
        Returns:
            tuple: Paths to (policy_gif, lu_gif) or None for failed ones
        """
        try:
            from PIL import Image
        except ImportError:
            print("Warning: PIL (Pillow) not installed. Cannot create GIFs.")
            print("Install with: pip install Pillow")
            return None, None
        
        from pathlib import Path
        
        def create_gif(heatmap_type, output_filename):
            """Helper function to create a single GIF."""
            logdir_path = Path(logdir)
            pattern = f"{heatmap_type}_ep(\\d+)\\.png"
            heatmap_files = []
            
            # Search in main directory
            for file in logdir_path.glob(f"{heatmap_type}_ep*.png"):
                match = re.search(pattern, file.name)
                if match:
                    episode_num = int(match.group(1))
                    heatmap_files.append((episode_num, file))
            
            # Search in episode subdirectories
            for episode_dir in logdir_path.glob("episode_*"):
                if episode_dir.is_dir():
                    for file in episode_dir.glob(f"{heatmap_type}_ep*.png"):
                        match = re.search(pattern, file.name)
                        if match:
                            episode_num = int(match.group(1))
                            heatmap_files.append((episode_num, file))
            
            if not heatmap_files:
                print(f"Warning: No {heatmap_type} images found in {logdir} or its episode subdirectories")
                return None
            
            # Sort by episode number
            heatmap_files.sort(key=lambda x: x[0])
            
            print(f"Found {len(heatmap_files)} {heatmap_type} images")
            print(f"Episode range: {heatmap_files[0][0]} to {heatmap_files[-1][0]}")
            
            # Load images
            images = []
            for episode_num, filepath in heatmap_files:
                try:
                    img = Image.open(filepath)
                    images.append(img)
                except Exception as e:
                    print(f"Warning: Could not load {filepath}: {e}")
            
            if not images:
                print(f"Error: No {heatmap_type} images could be loaded")
                return None
            
            # Save as GIF
            output_path = logdir_path / output_filename
            
            try:
                images[0].save(
                    output_path,
                    save_all=True,
                    append_images=images[1:],
                    duration=duration,
                    loop=loop,
                    optimize=False
                )
                print(f"Successfully created GIF: {output_path}")
                print(f"Total frames: {len(images)}, Frame duration: {duration}ms")
                return str(output_path)
            except Exception as e:
                print(f"Error creating {heatmap_type} GIF: {e}")
                return None
        
        print("\n" + "=" * 60)
        print("Creating Animated GIFs from Heatmaps...")
        print("=" * 60)
        
        # Create policy heatmap GIF
        print("\nCreating Policy Weight Heatmap GIF...")
        policy_gif = create_gif("policy_heatmap", "policy_heatmaps.gif")
        
        # Create factorized policy heatmap GIF if using factorized policy
        factor_gif = None
        if self.use_factorized_policy:
            print("\nCreating Factorized Policy (L, U) Heatmap GIF...")
            factor_gif = create_gif("policy_factor_heatmap", "policy_factor_heatmaps.gif")
        
        print("=" * 60)
        return policy_gif, factor_gif

    def evaluate_policy(self, world: BaseWorld, logdir):
        results = []
        for idx in range(self.num_evaluation_episodes):
            logging_filename = f"{logdir}/evaluation_rollout_{idx}.txt"
            logging_file = open(logging_filename, "w", encoding="utf-8")
            result = self.rollout_episode(world, logging_file, record=False)
            results.append(result)
        return results
