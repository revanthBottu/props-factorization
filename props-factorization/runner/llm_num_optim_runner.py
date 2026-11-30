from world.continuous_space_general_world import ContinualSpaceGeneralWorld
from world.discrete_state_general_world import DiscreteStateGeneralWorld
from agent.llm_num_optim_linear_policy_rndm_proj import LLMNumOptimRndmPrjAgent
from agent.llm_num_optim_linear_policy import LLMNumOptimAgent
from agent.llm_num_optim_q_table import LLMNumOptimQTableAgent
from jinja2 import Environment, FileSystemLoader
import os
import traceback
import numpy as np


def run_training_loop(
    task,
    num_episodes,
    gym_env_name,
    render_mode,
    logdir,
    dim_actions,
    dim_states,
    max_traj_count,
    max_traj_length,
    template_dir,
    llm_si_template_name,
    llm_output_conversion_template_name,
    llm_model_name,
    num_evaluation_episodes,
    warmup_episodes,
    warmup_dir,
    bias=None,
    rank=None,
    optimum=1000,
    search_step_size=0.1,
    env_kwargs=None,
    use_factorized_policy=False,
    factor_rank=None,
    decomposition_type="lu",
    frozen_factor=None,
    enable_alternating_lu_schedule=False,
    lu_schedule_l_episodes=5,
    lu_schedule_u_iterations=3,
    matrix_init_mode="near_zero",
    near_zero_init_scale=0.15,
    near_zero_init_min_abs=0.02,
    near_zero_init_decimals=2,
    enable_force_new_matrix_exploration=False,
    force_new_matrix_reward_threshold=None,
    force_exploration_min_index_delta=0.35,
    force_exploration_reference_count=5,
    force_exploration_max_llm_attempts=3,
    enable_limit_matrix_delta=False,
    matrix_delta_limit=0.2,
    enable_matrix_delta_signal=False,
    enable_reward_dip_reset_to_best=False,
    reward_dip_reset_threshold=None,
    enable_reward_delta_reset_to_best=False,
    reward_delta_prev_reset_threshold=None,
    reward_delta_best_reset_threshold=None,
    enable_matrix_quality_soft_penalty_signal=False,
    enable_matrix_structural_validation=False,
    enable_svd_phase_freezing=False,
    svd_phase_window=15,
    svd_phase1_variance_threshold=50.0,
    svd_phase2_variance_threshold=200.0,
    svd_phase2_mean_drop_threshold=100.0,
    enable_elite_buffer=False,
    elite_buffer_size=5,
    reward_clip_floor=None,
    seed=None,
    initial_matrix=None,
    parameter_min=-6.0,
    parameter_max=6.0,
    parameter_decimals=1,
    task_context="",
    matrix_row_labels=None,
    matrix_column_labels=None,
    optimizer_prompt=None,
):
    assert task in ["cont_space_llm_num_optim", "cont_space_llm_num_optim_rndm_proj", "dist_state_llm_num_optim"]

    jinja2_env = Environment(loader=FileSystemLoader(template_dir))
    if parameter_min >= parameter_max:
        raise ValueError("parameter_min must be less than parameter_max")
    if parameter_decimals < 0:
        raise ValueError("parameter_decimals must be nonnegative")
    jinja2_env.globals.update(
        max_steps=num_episodes,
        parameter_min=parameter_min,
        parameter_max=parameter_max,
        parameter_decimals=parameter_decimals,
        task_context=task_context,
        optimizer_prompt=optimizer_prompt,
    )
    llm_si_template = jinja2_env.get_template(llm_si_template_name)
    llm_output_conversion_template = jinja2_env.get_template(
        llm_output_conversion_template_name
    )

    if task in ["cont_space_llm_num_optim", "cont_space_llm_num_optim_rndm_proj"]:
        world = ContinualSpaceGeneralWorld(
            gym_env_name,
            render_mode,
            max_traj_length,
        )


        if task == "cont_space_llm_num_optim":
            print(
                "[DEBUG runner] "
                f"use_factorized_policy={use_factorized_policy}, "
                f"factor_rank={factor_rank}, decomposition_type={decomposition_type}"
            )
            agent = LLMNumOptimAgent(
                logdir,
                dim_actions,
                dim_states,
                max_traj_count,
                max_traj_length,
                llm_si_template,
                llm_output_conversion_template,
                llm_model_name,
                num_evaluation_episodes,
                bias,
                optimum,
                search_step_size,
                use_factorized_policy=use_factorized_policy,
                factor_rank=factor_rank,
                decomposition_type=decomposition_type,
                frozen_factor=frozen_factor,
                enable_alternating_lu_schedule=enable_alternating_lu_schedule,
                lu_schedule_l_episodes=lu_schedule_l_episodes,
                lu_schedule_u_iterations=lu_schedule_u_iterations,
                matrix_init_mode=matrix_init_mode,
                near_zero_init_scale=near_zero_init_scale,
                near_zero_init_min_abs=near_zero_init_min_abs,
                near_zero_init_decimals=near_zero_init_decimals,
                enable_force_new_matrix_exploration=enable_force_new_matrix_exploration,
                force_new_matrix_reward_threshold=force_new_matrix_reward_threshold,
                force_exploration_min_index_delta=force_exploration_min_index_delta,
                force_exploration_reference_count=force_exploration_reference_count,
                force_exploration_max_llm_attempts=force_exploration_max_llm_attempts,
                enable_limit_matrix_delta=enable_limit_matrix_delta,
                matrix_delta_limit=matrix_delta_limit,
                enable_matrix_delta_signal=enable_matrix_delta_signal,
                enable_reward_dip_reset_to_best=enable_reward_dip_reset_to_best,
                reward_dip_reset_threshold=reward_dip_reset_threshold,
                enable_reward_delta_reset_to_best=enable_reward_delta_reset_to_best,
                reward_delta_prev_reset_threshold=reward_delta_prev_reset_threshold,
                reward_delta_best_reset_threshold=reward_delta_best_reset_threshold,
                enable_matrix_quality_soft_penalty_signal=enable_matrix_quality_soft_penalty_signal,
                enable_matrix_structural_validation=enable_matrix_structural_validation,
                enable_svd_phase_freezing=enable_svd_phase_freezing,
                svd_phase_window=svd_phase_window,
                svd_phase1_variance_threshold=svd_phase1_variance_threshold,
                svd_phase2_variance_threshold=svd_phase2_variance_threshold,
                svd_phase2_mean_drop_threshold=svd_phase2_mean_drop_threshold,
                enable_elite_buffer=enable_elite_buffer,
                elite_buffer_size=elite_buffer_size,
                reward_clip_floor=reward_clip_floor,
                seed=seed,
                matrix_row_labels=matrix_row_labels,
                matrix_column_labels=matrix_column_labels,
            )
        elif task == "cont_space_llm_num_optim_rndm_proj":
            agent = LLMNumOptimRndmPrjAgent(
                logdir,
                dim_actions,
                dim_states,
                max_traj_count,
                max_traj_length,
                llm_si_template,
                llm_output_conversion_template,
                llm_model_name,
                num_evaluation_episodes,
                rank,
                bias,
                optimum,
                matrix_init_mode=matrix_init_mode,
                near_zero_init_scale=near_zero_init_scale,
                near_zero_init_min_abs=near_zero_init_min_abs,
                near_zero_init_decimals=near_zero_init_decimals,
                seed=seed,
            )


    elif task == "dist_state_llm_num_optim":
        world = DiscreteStateGeneralWorld(
            gym_env_name,
            render_mode,
            max_traj_length,
            env_kwargs=env_kwargs,
        )

        agent = LLMNumOptimQTableAgent(
            logdir,
            dim_actions,
            dim_states,
            max_traj_count,
            max_traj_length,
            llm_si_template,
            llm_output_conversion_template,
            llm_model_name,
            num_evaluation_episodes,
            optimum,
            env_kwargs=env_kwargs,
            seed=seed,
        )

        print('init done')

    if not warmup_dir:
        warmup_dir = f"{logdir}/warmup"
        os.makedirs(warmup_dir, exist_ok=True)
        if initial_matrix is not None and task != "cont_space_llm_num_optim":
            raise ValueError("initial_matrix requires a continuous linear policy")
        if initial_matrix is not None and warmup_episodes < 1:
            raise ValueError("initial_matrix requires at least one warmup episode")
        if task == "cont_space_llm_num_optim":
            agent.random_warmup(
                world, warmup_dir, warmup_episodes,
                initial_matrix=initial_matrix,
            )
        else:
            agent.random_warmup(world, warmup_dir, warmup_episodes)
    else:
        agent.replay_buffer.load(warmup_dir)
    
    overall_log_file = open(f"{logdir}/overall_log.txt", "w")
    overall_log_file.write("Iteration, CPU Time, API Time, Total Episodes, Total Steps, Total Reward, Variance, Std, Phase\n")
    overall_log_file.flush()
    for episode in range(num_episodes):
        print(f"Episode: {episode}")
        # create log dir
        curr_episode_dir = f"{logdir}/episode_{episode}"
        print(f"Creating log directory: {curr_episode_dir}")
        os.makedirs(curr_episode_dir, exist_ok=True)

        for trial_idx in range(5):
            try:
                cpu_time, api_time, total_episodes, total_steps, total_reward, variance, std, phase = agent.train_policy(world, curr_episode_dir)
                overall_log_file.write(f"{episode + 1}, {cpu_time}, {api_time}, {total_episodes}, {total_steps}, {total_reward}, {variance}, {std}, {phase}\n")
                overall_log_file.flush()

                # Log phase to per-episode directory
                if phase is not None:
                    phase_log_path = f"{curr_episode_dir}/phase_info.txt"
                    with open(phase_log_path, "w") as f:
                        f.write(f"SVD Phase: {phase}\n")

                print(f"{trial_idx + 1}th trial attempt succeeded in training")
                break
            except Exception as e:
                print(
                    f"{trial_idx + 1}th trial attempt failed with error in training: {e}"
                )
                traceback.print_exc()

                if trial_idx == 4:
                    print(f"All {trial_idx + 1} trials failed. Train terminated")
                    overall_log_file.close()
                    raise RuntimeError(
                        "ProPS training failed after five trial attempts"
                    ) from e
                continue
    overall_log_file.close()
    
    # Generate animated GIFs from heatmaps after training completes
    if task in ["cont_space_llm_num_optim", "cont_space_llm_num_optim_rndm_proj"]:
        print("\n" + "=" * 70)
        print("Training Complete! Generating animated GIFs from heatmaps...")
        print("=" * 70)
        try:
            agent.create_heatmap_gifs(logdir, duration=500, loop=0)
        except Exception as e:
            print(f"Warning: Could not create GIFs: {e}")
            traceback.print_exc()
