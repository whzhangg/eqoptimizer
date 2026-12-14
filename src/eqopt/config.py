import dataclasses
import torch

@dataclasses.dataclass
class OptimizationConfig:
    batch_size: int | None = None
    epochs: int = 1000
    lr: float = 0.1
    latent_mu_lr: float | None = 100.0
    optimizer_cls: type[torch.optim.Optimizer] = torch.optim.Adam
    loss_threshold: float | None = 1.0
    scheduler: str = "cosine"
    min_lr_factor: float = 0.2
    plateau_factor: float = 0.5
    plateau_patience: int = 10
    plateau_cooldown: int = 0

    stable_weight: float = 1.0
    unstable_weight: float = 1.0
    regularization_weight: float = 1.0e-5

    loss_type: str = "huber"
    relu_margin: float = 0.0
    huber_beta: float = 1.0
    composition_projection_tol: float = 1.0e-3

    mu_init_max_iter: int = 1000
    mu_init_sampling_density: int = 500


    def __post_init__(self):
        if self.scheduler not in ("cosine", "reduceonplateau", "constant"):
            raise ValueError("scheduler must be 'cosine', 'reduceonplateau', or 'constant'.")
        if self.loss_type not in ("huber", "squared"):
            raise ValueError("loss_type must be 'huber' or 'squared'.")


    @classmethod
    def from_state_dict(cls, state_dict: dict[str, object]) -> "OptimizationConfig":
        config_data = dict(state_dict.get("config", {}))
        optimizer_name = config_data.pop("optimizer_cls", "Adam")
        optimizer_cls = getattr(torch.optim, optimizer_name, torch.optim.Adam)
        field_names = {field.name for field in dataclasses.fields(cls)}
        filtered = {
            key: value
            for key, value in config_data.items()
            if key in field_names
        }
        return cls(optimizer_cls=optimizer_cls, **filtered)
