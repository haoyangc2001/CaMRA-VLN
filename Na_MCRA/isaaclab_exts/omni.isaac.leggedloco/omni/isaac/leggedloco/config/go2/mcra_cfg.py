"""Go2 vision configuration for the Phase 1 MCRA environment."""

from omni.isaac.lab.managers import ObservationGroupCfg as ObsGroup
from omni.isaac.lab.managers import ObservationTermCfg as ObsTerm
from omni.isaac.lab.managers import EventTermCfg as EventTerm
from omni.isaac.lab.utils import configclass
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from omni.isaac.leggedloco.leggedloco import mdp

from .go2_low_vision_cfg import (
    Go2VisionRoughEnvCfg,
    Go2VisionRoughEnvCfg_PLAY,
    Go2VisionRoughPPORunnerCfg,
    ObservationsCfg,
)


@configclass
class MCRAStateCfg:
    budget_init: float = 1.0
    budget_min: float = 0.0
    budget_max: float = 1.0
    reach_vel_threshold: float = 0.25
    reach_yaw_threshold: float = 0.25
    reach_window: int = 5
    cost_weights: tuple[float, float, float, float] = (0.35, 0.25, 0.20, 0.20)
    cost_scale: float = 0.02
    # Phase 1 uses the environment budget directly. Phase 2 is opt-in at
    # inference and searches this budget coordinate at a low frequency.
    budget_mode: str = "fixed"
    budget_search_lower: float = 0.0
    budget_search_upper: float = 1.0
    budget_search_iterations: int = 8
    budget_search_period: int = 10
    budget_reach_threshold: float = 0.0


@configclass
class MCRAObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        budget = ObsTerm(func=mdp.budget_observation)
        avoid = ObsTerm(func=mdp.avoid_observation)

    @configclass
    class CriticObsCfg(ObservationsCfg.CriticObsCfg):
        budget = ObsTerm(func=mdp.budget_observation)
        avoid = ObsTerm(func=mdp.avoid_observation)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticObsCfg = CriticObsCfg()


@configclass
class Go2VisionMCRAEnvCfg(Go2VisionRoughEnvCfg):
    observations: MCRAObservationsCfg = MCRAObservationsCfg()
    mcra: MCRAStateCfg = MCRAStateCfg()


@configclass
class Go2VisionMCRAEnvCfg_PLAY(Go2VisionMCRAEnvCfg):
    pass


@configclass
class Go2VisionMCRADeterministicEnvCfg(Go2VisionMCRAEnvCfg):
    """Deterministic IsaacLab control comparison for diagnosing randomization sensitivity.

    The robot, LiDAR, MCRA state semantics, action scaling, delayed PD actuator,
    simulation rate, and command interface are inherited unchanged.  Only
    sources of dynamics, terrain, reset, and observation randomness are removed.
    """

    def __post_init__(self):
        super().__post_init__()

        # Use a fixed plane so every environment sees the same collision geometry.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.max_init_terrain_level = None
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            self.curriculum.terrain_levels = None

        # Disable all dynamics randomization and external perturbations.
        self.events.physics_material = None
        self.events.add_base_mass = None
        self.events.actuator_gains = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None

        # Reset to the same base pose, zero velocity, and nominal joint pose.
        self.events.reset_base = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
                "velocity_range": {
                    "x": (0.0, 0.0),
                    "y": (0.0, 0.0),
                    "z": (0.0, 0.0),
                    "roll": (0.0, 0.0),
                    "pitch": (0.0, 0.0),
                    "yaw": (0.0, 0.0),
                },
            },
        )
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

        # Disable additive observation noise and manager corruption while keeping
        # exactly the same observation terms and dimensions.
        self.observations.policy.enable_corruption = False
        self.observations.proprio.enable_corruption = False


@configclass
class Go2VisionMCRADeterministicEnvCfg_PLAY(Go2VisionMCRADeterministicEnvCfg):
    pass


@configclass
class Go2VisionMCRAPPORunnerCfg(Go2VisionRoughPPORunnerCfg):
    experiment_name = "go2_vision_mcra"
    policy = RslRlPpoActorCriticCfg(
        class_name="MCRAActorCritic",
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="MCRAPPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go2VisionMCRADeterministicPPORunnerCfg(Go2VisionMCRAPPORunnerCfg):
    experiment_name = "go2_vision_mcra_deterministic"
