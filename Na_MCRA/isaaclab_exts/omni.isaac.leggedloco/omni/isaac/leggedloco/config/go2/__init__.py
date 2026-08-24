import gymnasium as gym

from .go2_low_base_cfg import Go2BaseRoughEnvCfg, Go2BaseRoughEnvCfg_PLAY, Go2RoughPPORunnerCfg
from .go2_low_vision_cfg import Go2VisionRoughEnvCfg, Go2VisionRoughEnvCfg_PLAY, Go2VisionRoughPPORunnerCfg
from .mcra_cfg import (
    Go2VisionMCRAEnvCfg,
    Go2VisionMCRAEnvCfg_PLAY,
    Go2VisionMCRAPPORunnerCfg,
    Go2VisionMCRADeterministicEnvCfg,
    Go2VisionMCRADeterministicEnvCfg_PLAY,
    Go2VisionMCRADeterministicPPORunnerCfg,
)

##
# Register Gym environments.
##

gym.register(
    id="go2_base",
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2BaseRoughEnvCfg,
        "rsl_rl_cfg_entry_point": Go2RoughPPORunnerCfg,
    },
)


gym.register(
    id="go2_base_play",
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2BaseRoughEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": Go2RoughPPORunnerCfg,
    },
)

gym.register(
    id="go2_vision",
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2VisionRoughEnvCfg,
        "rsl_rl_cfg_entry_point": Go2VisionRoughPPORunnerCfg,
    },
)

gym.register(
    id="go2_vision_play",
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2VisionRoughEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": Go2VisionRoughPPORunnerCfg,
    },
)

gym.register(
    id="go2_vision_mcra",
    entry_point="omni.isaac.leggedloco.leggedloco.envs:MCRAManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2VisionMCRAEnvCfg,
        "rsl_rl_cfg_entry_point": Go2VisionMCRAPPORunnerCfg,
    },
)

gym.register(
    id="go2_vision_mcra_play",
    entry_point="omni.isaac.leggedloco.leggedloco.envs:MCRAManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2VisionMCRAEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": Go2VisionMCRAPPORunnerCfg,
    },
)

gym.register(
    id="go2_vision_mcra_deterministic",
    entry_point="omni.isaac.leggedloco.leggedloco.envs:MCRAManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2VisionMCRADeterministicEnvCfg,
        "rsl_rl_cfg_entry_point": Go2VisionMCRADeterministicPPORunnerCfg,
    },
)

gym.register(
    id="go2_vision_mcra_deterministic_play",
    entry_point="omni.isaac.leggedloco.leggedloco.envs:MCRAManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": Go2VisionMCRADeterministicEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": Go2VisionMCRADeterministicPPORunnerCfg,
    },
)
