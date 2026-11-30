import yaml
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to the config file",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config["task"] == "golf_autoresearch":
        from runner.autoresearch_runner import run_from_config

        try:
            run_from_config(config)
        except ValueError as exc:
            parser.error(str(exc))
        return

    from runner import llm_num_optim_runner, llm_num_optim_semantics_runner
    from envs import nim, pong  # Register the built-in games for the training runners.

    print(
        "[DEBUG main] config loaded: "
        f"factor_rank={config.get('factor_rank')}, "
        f"use_factorized_policy={config.get('use_factorized_policy')}, "
        f"decomposition_type={config.get('decomposition_type', 'lu')}"
    )
    print(f"[DEBUG main] full config: {config}")

    if config["task"] in ["cont_space_llm_num_optim", "cont_space_llm_num_optim_rndm_proj", "dist_state_llm_num_optim"]:
        llm_num_optim_runner.run_training_loop(**config)
    elif config["task"] in ["dist_state_llm_num_optim_semantics", "cont_state_llm_num_optim_semantics"]:
        llm_num_optim_semantics_runner.run_training_loop(**config)
    else:
        raise ValueError(f"Task {config['task']} not recognized.")


if __name__ == "__main__":
    main()
