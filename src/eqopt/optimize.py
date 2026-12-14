import dataclasses
from io import StringIO
from typing import Sequence
import math
import time
from pathlib import Path

import torch
from rich.console import Console

from .config import OptimizationConfig
from .dtype import DEFAULT_DEVICE, DEFAULT_TYPE
from .loss_function import (
    EquilibriumLossRecord,
    PhaseEquilibriumOptState,
    compute_eqloss_record,
    _loss_parts_from_phi,
)
from .phase import PhaseEquilibrium
from .models import ThermodynamicSystem


def get_console():
    return Console()


def _format_scalar_for_print(value: torch.Tensor | float) -> str:
    if isinstance(value, torch.Tensor):
        value = float(value.detach().cpu().reshape(()))
    return f"{value:11.3e}"


def loss_error_metrics(stable_loss, unstable_loss, n_equilibria=1, *,
                       loss_type, stable_weight=1.0, unstable_weight=1.0):
    """Report summed phase penalties averaged over equilibria, excluding regularization.

    Stable and unstable components remain unweighted. Only squared-loss reporting
    takes square roots, after averaging and applying the weights to the total.
    """
    stable = float(stable_loss.detach().cpu())
    unstable = float(unstable_loss.detach().cpu())
    means = {
        "stable_error": stable / n_equilibria,
        "unstable_error": unstable / n_equilibria,
        "data_error": (stable_weight * stable + unstable_weight * unstable) / n_equilibria,
    }
    if loss_type == "squared":
        return {key: math.sqrt(value) for key, value in means.items()}
    return means


def reported_errors(loss_parts, config):
    """Convert already averaged objective components into physical reporting units."""
    return loss_error_metrics(
        loss_parts["stable"], loss_parts["unstable"], loss_type=config.loss_type,
        stable_weight=config.stable_weight, unstable_weight=config.unstable_weight,
    )


def _deduplicate_trainable_parameters(
    parameters_iterable,
    seen_ids: set[int] | None = None,
) -> list[torch.nn.Parameter]:
    """collect all unique training parameters from a list"""
    parameters = []
    if seen_ids is None:
        seen_ids = set()
    for parameter in parameters_iterable:
        if not parameter.requires_grad:
            continue
        parameter_id = id(parameter)
        if parameter_id in seen_ids:
            continue
        seen_ids.add(parameter_id)
        parameters.append(parameter)
    return parameters


def _save_equilibrium_states_without_runtime_data(
    equilibrium_states: Sequence[PhaseEquilibriumOptState],
    path: str | Path,
) -> None:
    """
    runtime data are caches managed by the thermodynamic models.

    when saving the equilibrium state, they are not saved by setting
    them to None
    """
    runtime_data_by_index = [
        (
            eq_state.gibbs_runtime_data,
            eq_state.grand_potential_runtime_data,
        )
        for eq_state in equilibrium_states
    ]
    try:
        for eq_state in equilibrium_states:
            eq_state.clear_runtime_data()
        torch.save(equilibrium_states, path)
    finally:
        for eq_state, runtime_data in zip(
            equilibrium_states,
            runtime_data_by_index,
            strict=True,
        ):
            (
                eq_state.gibbs_runtime_data,
                eq_state.grand_potential_runtime_data,
            ) = runtime_data


def _compute_eqloss_records(
    equilibrium_losses: Sequence[PhaseEquilibriumOptState],
    batch_indices: Sequence[int],
    system: ThermodynamicSystem,
    *,
    config: OptimizationConfig,
) -> list[tuple[int, EquilibriumLossRecord]]:
    """Evaluate the selected equilibria, retaining their original dataset indices."""
    return [
        (index, compute_eqloss_record(
            equilibrium_losses[index], system, relu_margin=config.relu_margin,
            loss_type=config.loss_type, huber_beta=config.huber_beta,
        ))
        for index in batch_indices
    ]


def _regularization_loss(system: ThermodynamicSystem, weight: float) -> torch.Tensor:
    """Compute weighted model-parameter regularization independently of equilibrium loss."""
    total = torch.zeros((), device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
    if weight:
        for parameter in system.parameters():
            if parameter.requires_grad:
                total = total + parameter.square().sum()
    return weight * total


def _aggregate_loss_parts(
    phi_at_equilibria: list[tuple[int, EquilibriumLossRecord]],
    *,
    stable_weight: float,
    unstable_weight: float,
    regularization: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Average existing loss records over equilibria, apply weights, and add regularization."""
    stable = regularization.new_zeros(())
    unstable = regularization.new_zeros(())
    for _, record in phi_at_equilibria:
        stable = stable + record.stable_loss
        unstable = unstable + record.unstable_loss

    normalizer = max(len(phi_at_equilibria), 1)
    stable = stable / normalizer
    unstable = unstable / normalizer
    total = (
        stable_weight * stable
        + unstable_weight * unstable
        + regularization
    )
    return {
        "stable": stable,
        "unstable": unstable,
        "regularization": regularization,
        "total": total,
    }


def _equilibrium_report(loss_parts, phi_at_equilibria, loss, config):
    output = StringIO()
    report_console = Console(file=output, width=120, color_system=None)
    report_console.print("Equilibrium results: best model")
    report_console.print(f"Weighted total objective at selection: {loss:.6e}")
    errors = reported_errors(loss_parts, config)
    metric = "RMSE" if config.loss_type == "squared" else "Mean Huber error"
    report_console.print(f"{metric}: {errors['data_error']:.6e} J/mol")
    report_console.print("Chemical potentials and grand potentials: J/mol real atoms")
    for equilibrium_index, record in phi_at_equilibria:
        report_console.print(f"{equilibrium_index:3d}) ", end="")
        report_console.print(f"{record.mu_strategy} mu: {str(record.equilibrium)}")
        mu_text = ", ".join(
            f"mu_{element}={_format_scalar_for_print(value)}"
            for element, value in record.mu.items()
        )
        report_console.print(f"     chemical potential: {mu_text}")
        for phase_id, phi in record.phi.items():
            marker = " <- stable" if phase_id in record.stable_phase_ids else ""
            report_console.print(
                f"     phi({str(phase_id):>10s}) = "
                f"{_format_scalar_for_print(phi)}{marker}"
            )

    return output.getvalue()


def _empty_history() -> dict[str, list]:
    return {
        "iepoch": [],
        "stable_loss": [],
        "unstable_loss": [],
        "regularization_loss": [],
        "weighted_total_loss": [],
        "data_error": [],
        "stable_error": [],
        "unstable_error": [],
        "equilibrium_records": [],
        "learning_rates": [],
    }


def _normalize_history(history: object) -> dict[str, list]:
    normalized = _empty_history()
    if isinstance(history, dict):
        for key in normalized:
            normalized[key] = list(history.get(key, []))
        for key, empty in (("equilibrium_records", list), ("learning_rates", dict)):
            if key not in history:
                normalized[key] = [empty() for _ in normalized["iepoch"]]
        return normalized

    # Backward compatibility for older checkpoints with a flat total-loss list.
    if isinstance(history, list):
        normalized["iepoch"] = list(range(1, len(history) + 1))
        normalized["weighted_total_loss"] = list(history)
    return normalized


@torch.enable_grad()
def initial_mu_by_minimization(
    eq_state: PhaseEquilibriumOptState,
    system: ThermodynamicSystem,
    *,
    max_iter: int = 1000,
    sampling_density: int = 500,
    stable_weight: float = 1.0,
    unstable_weight: float = 1.0,
    relu_margin: float = 0.0,
    loss_type: str = "huber",
    huber_beta: float = 1.0,
    console = None,
):
    """Initialize latent mu with L-BFGS on detached, fixed sampled surfaces."""
    if eq_state.mu is None or eq_state.mu.numel() == 0:
        return

    with torch.no_grad():
        g_vector = eq_state._stable_gibbs_vector(system).detach()
        mu_guess = torch.linalg.pinv(eq_state.x_matrix) @ g_vector
        eq_state.mu.copy_(eq_state.gauge_x_matrix @ mu_guess)
        surfaces = {
            phase: system.sample_surface(
                phase, eq_state.equilibrium.temperature, eq_state.elements,
                sampling_density=sampling_density,
            ).detached()
            for phase in system.get_competing_phases(eq_state.elements)
        }

    if console is not None:
        console.rule("INITIAL CHEMICAL POTENTIAL")
        console.print(str(eq_state.equilibrium))

    tolerance_grad = 1.0e-5
    optimizer = torch.optim.LBFGS(
        [eq_state.mu], lr=1.0, max_iter=max_iter, history_size=10,
        tolerance_grad=tolerance_grad, tolerance_change=1.0e-9,
        line_search_fn="strong_wolfe",
    )
    evaluations = 0
    last_record = None

    def closure():
        nonlocal evaluations, last_record
        optimizer.zero_grad(set_to_none=True)
        mu_dict = eq_state.mu_dict_from_gibbs(g_vector)
        phi_by_id = {
            phase: surface.evaluate_grand_potential(mu_dict)
            for phase, surface in surfaces.items()
        }
        record = _loss_parts_from_phi(
            eq_state, mu_dict, phi_by_id, relu_margin=relu_margin,
            loss_type=loss_type, huber_beta=huber_beta,
        )
        last_record = record
        loss = stable_weight * record.stable_loss + unstable_weight * record.unstable_loss
        loss.backward()
        evaluations += 1
        return loss

    optimizer.step(closure)
    closure()
    gradient_norm = float(eq_state.mu.grad.detach().abs().max())
    if console is not None:
        errors = loss_error_metrics(
            last_record.stable_loss, last_record.unstable_loss,
            loss_type=loss_type, stable_weight=stable_weight, unstable_weight=unstable_weight,
        )
        iterations = optimizer.state[eq_state.mu].get("n_iter", 0)
        console.print(
            f"{eq_state.strategy} mu: L-BFGS iterations={iterations}, evaluations={evaluations}, "
            f"sampled error={errors['data_error']:.3e} J/mol, "
            f"max gradient={gradient_norm:.3e}, "
            f"gradient converged={gradient_norm <= tolerance_grad}"
        )
        current_mu = eq_state.solve_mu_augmented_from_gibbs(g_vector)
        mu_text = ", ".join(
            f"mu_{element}={_format_scalar_for_print(current_mu[index])}"
            for index, element in enumerate(eq_state.elements)
        )
        console.print(f"     chemical potential: {mu_text}")


@dataclasses.dataclass
class OptimizationState:
    config: OptimizationConfig | None = None
    model_optimizer_state: dict[str, object] | None = None
    mu_optimizer_state: dict[str, object] | None = None
    model_scheduler_state: dict[str, object] | None = None
    mu_scheduler_state: dict[str, object] | None = None
    history: dict[str, list] = dataclasses.field(
        default_factory=_empty_history
    )
    equilibrium_metadata: list[dict[str, object]] = dataclasses.field(default_factory=list)
    epoch: int = 0
    best_loss: float = math.inf
    initial_loss_parts: dict[str, torch.Tensor] | None = None
    final_loss_parts: dict[str, torch.Tensor] | None = None


    def state_dict(self) -> dict[str, object]:
        return {
            "config": self.config,
            "model_optimizer_state": self.model_optimizer_state,
            "mu_optimizer_state": self.mu_optimizer_state,
            "model_scheduler_state": self.model_scheduler_state,
            "mu_scheduler_state": self.mu_scheduler_state,
            "history": {
                key: list(value)
                for key, value in self.history.items()
            },
            "equilibrium_metadata": list(self.equilibrium_metadata),
            "epoch": self.epoch,
            "best_loss": self.best_loss,
            "initial_loss_parts": self.initial_loss_parts,
            "final_loss_parts": self.final_loss_parts,
        }


    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        config = state_dict.get("config", self.config)
        if isinstance(config, dict):
            config = OptimizationConfig.from_state_dict({"config": config})
        self.config = config
        self.model_optimizer_state = state_dict.get("model_optimizer_state")
        self.mu_optimizer_state = state_dict.get("mu_optimizer_state")
        self.model_scheduler_state = state_dict.get("model_scheduler_state")
        self.mu_scheduler_state = state_dict.get("mu_scheduler_state")
        self.history = _normalize_history(state_dict.get("history", {}))
        self.equilibrium_metadata = list(state_dict.get("equilibrium_metadata", []))
        self.epoch = int(state_dict.get("epoch", 0))
        self.best_loss = float(state_dict.get("best_loss", math.inf))
        self.initial_loss_parts = state_dict.get(
            "initial_loss_parts",
            self.initial_loss_parts,
        )
        self.final_loss_parts = state_dict.get(
            "final_loss_parts",
            self.final_loss_parts,
        )


    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)


    def load(self, path: str | Path) -> None:
        state_dict = torch.load(
            path,
            map_location=DEFAULT_DEVICE,
            weights_only=False,
        )
        self.load_state_dict(state_dict)


    def update_from_runtime(
        self,
        model_optimizer: torch.optim.Optimizer | None,
        mu_optimizer: torch.optim.Optimizer | None,
        model_scheduler,
        mu_scheduler,
    ) -> None:
        self.model_optimizer_state = (
            None if model_optimizer is None else model_optimizer.state_dict()
        )
        self.mu_optimizer_state = (
            None if mu_optimizer is None else mu_optimizer.state_dict()
        )
        self.model_scheduler_state = (
            None if model_scheduler is None else model_scheduler.state_dict()
        )
        self.mu_scheduler_state = (
            None if mu_scheduler is None else mu_scheduler.state_dict()
        )


    def record_history(
        self,
        iepoch: int,
        loss_parts: dict[str, torch.Tensor],
        phi_at_equilibria: list[tuple[int, EquilibriumLossRecord]],
        learning_rates: dict[str, float] | None = None,
    ) -> None:
        metadata = []
        records = []
        for index, record in phi_at_equilibria:
            eq = record.equilibrium
            metadata.append({
                "index": index, "description": str(eq), "temperature": float(eq.temperature),
                "phases": [str(phase) for phase in eq.phases],
                "compositions": [
                    None if comp is None else {key: float(value) for key, value in comp.items()}
                    for comp in eq.phase_compositions
                ],
                "stable_phase_ids": sorted(str(phase) for phase in record.stable_phase_ids),
            })
            records.append({
                "index": index, "mu_strategy": record.mu_strategy,
                "mu": {key: float(value.detach().cpu()) for key, value in record.mu.items()},
                "phi": {str(phase): float(value.detach().cpu())
                        for phase, value in record.phi.items()},
                "stable_loss": float(record.stable_loss.detach().cpu()),
                "unstable_loss": float(record.unstable_loss.detach().cpu()),
            })
        if self.equilibrium_metadata and metadata != self.equilibrium_metadata:
            raise ValueError("Recorded equilibria do not match this optimization state.")
        self.equilibrium_metadata = metadata
        self.history["iepoch"].append(int(iepoch))
        self.history["stable_loss"].append(
            float(loss_parts["stable"].detach().cpu())
        )
        self.history["unstable_loss"].append(
            float(loss_parts["unstable"].detach().cpu())
        )
        self.history["regularization_loss"].append(
            float(loss_parts["regularization"].detach().cpu())
        )
        self.history["weighted_total_loss"].append(
            float(loss_parts["total"].detach().cpu())
        )
        for key, value in reported_errors(loss_parts, self.config).items():
            self.history[key].append(value)
        self.history["equilibrium_records"].append(records)
        self.history["learning_rates"].append(dict(learning_rates or {}))


    @classmethod
    def from_file(cls, path: str | Path) -> "OptimizationState":
        loaded = torch.load(
            path,
            map_location=DEFAULT_DEVICE,
            weights_only=False,
        )
        if isinstance(loaded, cls):
            return loaded
        state = cls()
        state.load_state_dict(loaded)
        return state


def _build_model_optimizer(
    system: ThermodynamicSystem,
    config: OptimizationConfig,
) -> torch.optim.Optimizer | None:
    parameters = _deduplicate_trainable_parameters(system.parameters())
    if not parameters:
        return None
    return config.optimizer_cls(parameters, lr=config.lr)


def _build_mu_optimizer(
    equilibrium_states: torch.nn.ModuleList,
    config: OptimizationConfig,
) -> torch.optim.Optimizer | None:
    parameters = _deduplicate_trainable_parameters(equilibrium_states.parameters())
    if not parameters:
        return None
    lr = config.lr if config.latent_mu_lr is None else config.latent_mu_lr
    return config.optimizer_cls(parameters, lr=lr)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: OptimizationConfig,
    total_epochs: int,
):
    if config.scheduler == "constant":
        return None

    min_lr_factor = float(config.min_lr_factor)

    if config.scheduler == "reduceonplateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=config.plateau_factor,
            patience=config.plateau_patience, cooldown=config.plateau_cooldown,
            threshold=1e-4, threshold_mode="rel",
            min_lr=[group.get("initial_lr", group["lr"]) * min_lr_factor
                    for group in optimizer.param_groups],
        )

    def cosine_lr_factor(epoch: int) -> float:
        progress = min(max(epoch, 0), total_epochs) / total_epochs
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_factor + (1.0 - min_lr_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=cosine_lr_factor,
    )


def optimize_thermodynamic_parameters(
    system: ThermodynamicSystem | str | Path,
    config: OptimizationConfig | None,
    equilibria: Sequence[PhaseEquilibrium] | None = None,
    equilibrium_states: Sequence[PhaseEquilibriumOptState] | str | Path | None = None,
    optimization_state: OptimizationState | str | Path | None = None,
    *,
    checkpoint_dir: str | Path | None = 'checkpoint',
    record_every: int = 10,
    console=None,
) -> tuple[ThermodynamicSystem, Sequence[PhaseEquilibriumOptState], OptimizationState]:
    """Optimize thermodynamic models using OptimizationConfig/OptimizationState.

    Aggregate and per-equilibrium history is saved inside OptimizationState.
    Visualization is a separate postprocessing step reading that checkpoint.
    The best-result report is always written to equilibrium_result.txt beside the
    checkpoint directory, or in the working directory when checkpointing is disabled.
    """
    if console is None:
        console = get_console()

    if checkpoint_dir is None:
        checkpoint_path = None
        last_model_path = None
        last_eqstate_path = None
        best_model_path = None
        best_eqstate_path = None
        opt_state_path = None
    else:
        checkpoint_path = Path(checkpoint_dir)
        last_model_path = checkpoint_path / 'model_last.pt'
        last_eqstate_path = checkpoint_path / 'equilibria_last.pt'
        best_model_path = checkpoint_path / 'model_best.pt'
        best_eqstate_path = checkpoint_path / 'equilibria_best.pt'
        opt_state_path = checkpoint_path / 'opt_state.pt'

    if isinstance(system, (str, Path)):
        system = torch.load(
            system,
            map_location=DEFAULT_DEVICE,
            weights_only=False,
        )

    using_existing_state = optimization_state is not None
    if isinstance(optimization_state, (str, Path)):
        state = OptimizationState.from_file(optimization_state)
    elif optimization_state is None:
        if config is None:
            raise ValueError(
                "Either config or optimization_state must be supplied."
            )
        state = OptimizationState(config=config)
    else:
        state = optimization_state

    if state.config is None:
        if config is None:
            raise ValueError(
                "OptimizationState does not contain an OptimizationConfig."
            )
        state.config = config
    elif using_existing_state and config is not None:
        console.print(
            "using config stored in optimization state; "
            "input config is ignored"
        )
    config = state.config

    if isinstance(equilibrium_states, (str, Path)):
        equilibrium_states = torch.load(
            equilibrium_states,
            map_location=DEFAULT_DEVICE,
            weights_only=False,
        )
    elif equilibrium_states is None and equilibria is not None:
        console.print(
            'Creating optimization state of phase equilibrium, projecting compositions...',
            end=''
        )
        # we build phase equilibria again with projected composition
        equilibria = tuple(
            PhaseEquilibrium(
                phases=equilibrium.phases,
                phase_compositions=tuple(
                    (
                        None
                        if composition is None
                        else system.project_composition(
                            phase, composition, tol=config.composition_projection_tol)
                    )
                    for phase, composition in zip(
                        equilibrium.phases,
                        equilibrium.phase_compositions,
                        strict=True,
                    )
                ),
                temperature=equilibrium.temperature,
            )
            for equilibrium in equilibria
        )

        console.print('DONE!')
        equilibrium_states = tuple(
            PhaseEquilibriumOptState(eq)
            for eq in equilibria
        )
        console.rule('we initialize states of equilibria with auxiliary chemical potential')
        system.prepare_for_loss()
        for eq_state in equilibrium_states:
            initial_mu_by_minimization(
                eq_state, system,
                max_iter=config.mu_init_max_iter,
                sampling_density=config.mu_init_sampling_density,
                stable_weight=config.stable_weight,
                unstable_weight=config.unstable_weight,
                relu_margin=config.relu_margin,
                loss_type=config.loss_type, huber_beta=config.huber_beta,
                console=console
            )
    elif equilibrium_states is None:
        raise ValueError(
            "Either equilibria or equilibrium_states must be supplied."
        )

    if not isinstance(equilibrium_states, torch.nn.ModuleList):
        equilibrium_states = torch.nn.ModuleList(list(equilibrium_states))

    if checkpoint_path is not None:
        checkpoint_path.mkdir(parents=True, exist_ok=True)

    # proceed optimization
    n_equilibria = len(equilibrium_states)
    if n_equilibria == 0:
        raise ValueError("At least one equilibrium state is required.")

    effective_batch_size = (
        n_equilibria if config.batch_size is None else int(config.batch_size)
    )
    effective_batch_size = max(1, min(effective_batch_size, n_equilibria))
    total_epochs = max(1, int(config.epochs))
    if record_every is None or record_every <= 0:
        raise ValueError("record_every must be a positive integer.")

    console.rule("OPTIMIZATION PARAMETERS")
    console.print(f"epochs = {config.epochs}")
    if config.loss_threshold is not None:
        console.print(f"data error threshold = {config.loss_threshold} J/mol")
    console.print(f"model lr = {config.lr}")
    console.print(
        "latent mu lr = "
        f"{config.lr if config.latent_mu_lr is None else config.latent_mu_lr}"
    )
    console.print("optimization mode = joint update")
    if config.scheduler == "cosine":
        console.print(
            f"lr schedule = cosine decay to {config.min_lr_factor:g} * lr"
        )
    elif config.scheduler == "reduceonplateau":
        console.print(
            f"lr schedule = reduce on plateau, factor={config.plateau_factor:g}, "
            f"patience={config.plateau_patience}, cooldown={config.plateau_cooldown} epochs, "
            f"minimum={config.min_lr_factor:g} * initial lr"
        )
    else:
        console.print("lr schedule = constant")
    console.print(f"batch size = {effective_batch_size}")
    console.print(f"loss type = {config.loss_type}; huber beta = {config.huber_beta} J/mol")
    console.print(f"stable weight = {config.stable_weight}")
    console.print(f"unstable weight = {config.unstable_weight}")
    console.print(f"regularization weight = {config.regularization_weight}")
    console.print(f"optimizer = {config.optimizer_cls}")
    console.print(f"record every = {record_every} epoch(s)")
    average_T = (
        sum(eq_state.equilibrium.temperature for eq_state in equilibrium_states)
        / n_equilibria
    )
    console.print(f"average temp of equilibria = {average_T}")

    console.rule("MODEL PARAMETERS")
    trainable_model_parameters = sum(
        parameter.numel()
        for parameter in system.parameters()
        if parameter.requires_grad
    )
    console.print(f"{'thermodynamic system':<24s} ({trainable_model_parameters:d} parameters)")
    latent_mu_parameters = sum(
        parameter.numel()
        for parameter in equilibrium_states.parameters()
        if parameter.requires_grad
    )
    console.print(f"{'latent mu':<24s} ({latent_mu_parameters:d} parameters)")

    model_optimizer = _build_model_optimizer(system, config)
    mu_optimizer = _build_mu_optimizer(equilibrium_states, config)
    if model_optimizer is None and mu_optimizer is None:
        raise ValueError(
            "No trainable parameters found in the supplied system/equilibria."
        )

    if model_optimizer is not None and state.model_optimizer_state is not None:
        model_optimizer.load_state_dict(state.model_optimizer_state)
        console.print(
            f"loaded model optimizer state at epoch {state.epoch}"
        )
    if mu_optimizer is not None and state.mu_optimizer_state is not None:
        mu_optimizer.load_state_dict(state.mu_optimizer_state)
        console.print(
            f"loaded latent mu optimizer state at epoch {state.epoch}"
        )

    model_scheduler = (
        None
        if model_optimizer is None
        else _build_scheduler(model_optimizer, config, total_epochs)
    )
    mu_scheduler = (
        None
        if mu_optimizer is None
        else _build_scheduler(mu_optimizer, config, total_epochs)
    )
    if model_scheduler is not None and state.model_scheduler_state is not None:
        model_scheduler.load_state_dict(state.model_scheduler_state)
    if mu_scheduler is not None and state.mu_scheduler_state is not None:
        mu_scheduler.load_state_dict(state.mu_scheduler_state)

    all_indices = list(range(n_equilibria))

    # Compute the loss at function entry. Preserve an existing initial loss when
    # continuing a run, so restart reports the original starting point.
    system.prepare_for_loss()
    with torch.no_grad():
        entry_records = _compute_eqloss_records(equilibrium_states, all_indices, system, config=config)
        entry_loss_parts = _aggregate_loss_parts(
            entry_records,
            stable_weight=config.stable_weight,
            unstable_weight=config.unstable_weight,
            regularization=_regularization_loss(system, config.regularization_weight),
        )
    if state.initial_loss_parts is None:
        state.initial_loss_parts = entry_loss_parts
    if not state.history["iepoch"]:
        state.record_history(state.epoch, entry_loss_parts, entry_records, {
            name: optimizer.param_groups[0]["lr"]
            for name, optimizer in (("model", model_optimizer), ("latent_mu", mu_optimizer))
            if optimizer is not None
        })

    report_best_loss = float(entry_loss_parts["total"].detach().cpu())
    best_report = (
        _equilibrium_report(entry_loss_parts, entry_records, report_best_loss, config)
    )

    if not math.isfinite(state.best_loss):
        state.best_loss = float(entry_loss_parts["total"].detach().cpu())
    state.update_from_runtime(model_optimizer, mu_optimizer, model_scheduler, mu_scheduler)
    if checkpoint_path is not None and state.epoch == 0:
        torch.save(system, best_model_path)
        torch.save(system, last_model_path)
        _save_equilibrium_states_without_runtime_data(
            equilibrium_states,
            best_eqstate_path,
        )
        _save_equilibrium_states_without_runtime_data(
            equilibrium_states,
            last_eqstate_path,
        )
        state.save(opt_state_path)
        console.print(
            f"saved initial checkpoint to {checkpoint_path} "
            f"(loss={state.best_loss:.2e})"
        )

    # start optimization
    console.rule("OPTIMIZE")
    should_stop = False
    last_record_time = time.monotonic()
    for epoch in range(state.epoch + 1, config.epochs + 1):
        state.epoch = epoch
        epoch_data_loss = 0.0

        # prepare batches
        if effective_batch_size == n_equilibria:
            batches = [all_indices]
        else:
            shuffled_indices = torch.randperm(n_equilibria).tolist()
            batches = [
                shuffled_indices[start:start + effective_batch_size]
                for start in range(0, len(shuffled_indices), effective_batch_size)
            ]

        for batch_indices in batches:
            if model_optimizer is not None:
                model_optimizer.zero_grad(set_to_none=True)
            if mu_optimizer is not None:
                mu_optimizer.zero_grad(set_to_none=True)

            system.prepare_for_loss()
            batch_records = _compute_eqloss_records(
                equilibrium_states, batch_indices, system, config=config,
            )
            loss_parts = _aggregate_loss_parts(
                batch_records,
                stable_weight=config.stable_weight,
                unstable_weight=config.unstable_weight,
                regularization=_regularization_loss(system, config.regularization_weight),
            )
            if config.scheduler == "reduceonplateau":
                data_loss = (config.stable_weight * loss_parts["stable"]
                             + config.unstable_weight * loss_parts["unstable"])
                epoch_data_loss += float(data_loss.detach().cpu()) * len(batch_indices)
            loss_parts["total"].backward()
            if model_optimizer is not None:
                model_optimizer.step()
            if mu_optimizer is not None:
                mu_optimizer.step()

        if config.scheduler == "cosine":
            for scheduler in (model_scheduler, mu_scheduler):
                if scheduler is not None:
                    scheduler.step()
        if config.scheduler == "reduceonplateau":
            metric = epoch_data_loss / n_equilibria
            if config.loss_type == "squared":
                metric = math.sqrt(metric)
            for scheduler in (model_scheduler, mu_scheduler):
                if scheduler is not None:
                    scheduler.step(metric)

        should_record = (
            epoch == 1
            or epoch == config.epochs
            or epoch % record_every == 0
        )

        if should_record:
            system.prepare_for_loss()
            with torch.no_grad():
                epoch_records = _compute_eqloss_records(
                    equilibrium_states, all_indices, system, config=config,
                )
                epoch_loss_parts = _aggregate_loss_parts(
                    epoch_records,
                    stable_weight=config.stable_weight,
                    unstable_weight=config.unstable_weight,
                    regularization=_regularization_loss(system, config.regularization_weight),
                )
            epoch_loss = float(epoch_loss_parts["total"].detach().cpu())
            if epoch_loss < report_best_loss:
                report_best_loss = epoch_loss
                best_report = _equilibrium_report(epoch_loss_parts, epoch_records, epoch_loss, config)

            errors = reported_errors(epoch_loss_parts, config)
            data_loss = errors["data_error"]
            current_lrs = {}
            if model_optimizer is not None:
                current_lrs["model"] = model_optimizer.param_groups[0]["lr"]
            if mu_optimizer is not None:
                current_lrs["latent_mu"] = mu_optimizer.param_groups[0]["lr"]
            state.record_history(epoch, epoch_loss_parts, epoch_records, current_lrs)
            now = time.monotonic()
            metric = "RMSE" if config.loss_type == "squared" else "Huber"
            lr_text = ", ".join(f"{name}={lr:.2e}" for name, lr in current_lrs.items())
            console.print(
                f"epoch {epoch:>4d}/{config.epochs}, lr=({lr_text}), "
                f"{metric}={errors['data_error']:.3e} J/mol, "
                f"stable={errors['stable_error']:.3e}, "
                f"unstable={errors['unstable_error']:.3e}, "
                f"regularization={float(epoch_loss_parts['regularization'].detach().cpu()):.3e}, "
                f"time={now - last_record_time:.2f} sec",
            )
            last_record_time = now

            if (
                config.loss_threshold is not None
                and data_loss <= config.loss_threshold
            ):
                console.print(
                    "\n"
                    f"stopping early at epoch {epoch}/{config.epochs}, "
                    f"data loss={data_loss:.2e} J/mol <= "
                    f"threshold={config.loss_threshold:.2e}"
                )
                should_stop = True

            improved = epoch_loss < state.best_loss
            if improved:
                state.best_loss = epoch_loss
            state.update_from_runtime(model_optimizer, mu_optimizer, model_scheduler, mu_scheduler)

            if checkpoint_path is not None:
                if improved:
                    torch.save(system, best_model_path)
                    _save_equilibrium_states_without_runtime_data(
                        equilibrium_states, best_eqstate_path,
                    )
                torch.save(system, last_model_path)
                _save_equilibrium_states_without_runtime_data(
                    equilibrium_states,
                    last_eqstate_path,
                )
                state.save(opt_state_path)

        if should_stop:
            break

    system.prepare_for_loss()
    with torch.no_grad():
        final_records = _compute_eqloss_records(equilibrium_states, all_indices, system, config=config)
        state.final_loss_parts = _aggregate_loss_parts(
            final_records,
            stable_weight=config.stable_weight,
            unstable_weight=config.unstable_weight,
            regularization=_regularization_loss(system, config.regularization_weight),
        )
    final_loss = float(state.final_loss_parts["total"].detach().cpu())
    if final_loss < report_best_loss:
        best_report = _equilibrium_report(state.final_loss_parts, final_records, final_loss, config)

    improved = final_loss < state.best_loss
    if improved:
        state.best_loss = final_loss
    state.update_from_runtime(model_optimizer, mu_optimizer, model_scheduler, mu_scheduler)
    if checkpoint_path is not None:
        if improved:
            torch.save(system, best_model_path)
            _save_equilibrium_states_without_runtime_data(equilibrium_states, best_eqstate_path)
        torch.save(system, last_model_path)
        _save_equilibrium_states_without_runtime_data(
            equilibrium_states,
            last_eqstate_path,
        )
        state.save(opt_state_path)
        console.print(f"saved latest model to {last_model_path}")
        console.print(f"saved latest equilibrium states to {last_eqstate_path}")
        console.print(f"saved latest optimization state to {opt_state_path}")
    
    if checkpoint_path is not None and improved:
        console.print(
            f"saved best model to {best_model_path} "
            f"(loss={state.best_loss:.2e})"
        )

    if state.history["weighted_total_loss"]:
        initial_error = reported_errors(state.initial_loss_parts, config)["data_error"]
        final_error = reported_errors(state.final_loss_parts, config)["data_error"]
        console.print(f"initial error: {initial_error:.2e} J/mol")
        console.print(f"final   error: {final_error:.2e} J/mol")
        
    if checkpoint_path is not None:
        best_system = torch.load(best_model_path, map_location=DEFAULT_DEVICE, weights_only=False)
        best_equilibria = torch.load(
            best_eqstate_path, map_location=DEFAULT_DEVICE, weights_only=False,
        )
        best_system.prepare_for_loss()
        with torch.no_grad():
            best_records = _compute_eqloss_records(
                best_equilibria, all_indices, best_system, config=config,
            )
            best_parts = _aggregate_loss_parts(
                best_records,
                stable_weight=config.stable_weight, unstable_weight=config.unstable_weight,
                regularization=_regularization_loss(best_system, config.regularization_weight),
            )
        best_report = _equilibrium_report(best_parts, best_records, state.best_loss, config)
    result_path = (
        checkpoint_path.parent if checkpoint_path is not None else Path.cwd()
    ) / "equilibrium_result.txt"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(best_report, encoding="utf-8")
    console.print(f"wrote equilibrium results to {result_path}")
    console.rule("FINISHED")
    return system, equilibrium_states, state
