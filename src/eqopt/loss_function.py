import itertools
import math
import torch
import torch.nn.functional as F
from collections.abc import Mapping, Sequence, Set
import dataclasses
from typing import Any

from .models.system_abc import ThermodynamicSystem
from .dtype import DEFAULT_DEVICE, DEFAULT_TYPE
from .phase import PhaseID, PhaseEquilibrium


@dataclasses.dataclass
class EquilibriumLossRecord:
    """Chemical potentials, signed phase potentials, and unweighted summed penalties."""
    equilibrium: PhaseEquilibrium
    mu_strategy: str
    mu: Mapping[str, torch.Tensor]
    phi: Mapping[PhaseID, torch.Tensor]
    stable_phase_ids: Set[PhaseID]
    stable_loss: torch.Tensor
    unstable_loss: torch.Tensor


class PhaseEquilibriumOptState(torch.nn.Module):
    """Mu-solving state and runtime caches for one phase equilibrium.

    x_matrix contains normalized compositions of the known-composition phases.
    For the latent strategy, mu stores only the free chemical-potential components
    selected by gauge_component_indices; the augmented system determines the rest.
    """

    analytic_condition_threshold: float = 1.0e10


    def __init__(self, equilibrium: PhaseEquilibrium):
        super().__init__()
        if len(equilibrium.phases) != len(equilibrium.phase_compositions):
            raise ValueError(
                "PhaseEquilibrium.phases and phase_compositions must have "
                "the same length."
            )
        if not equilibrium.phases:
            raise ValueError("PhaseEquilibrium must contain at least one phase.")

        self.equilibrium = equilibrium
        self.elements = tuple(sorted(equilibrium.chemical_system))
        self.stable_phase_ids = set(self.equilibrium.phases)

        # we separate phases with known composition, which can be used
        # to partly define the chemical potential
        self.known_composition_phase_indices = tuple(
            index
            for index, composition in enumerate(self.equilibrium.phase_compositions)
            if composition is not None
        )

        known_compositions = [
            self.equilibrium.phase_compositions[index]
            for index in self.known_composition_phase_indices
        ]
        if known_compositions:
            self.x_matrix = torch.stack(
                [
                    _composition_tensor(composition, self.elements)
                    for composition in known_compositions
                    if composition is not None
                ],
                dim=0,
            )
        else:
            self.x_matrix = torch.empty(
                (0, len(self.elements)),
                device=DEFAULT_DEVICE,
                dtype=DEFAULT_TYPE,
            )
        self.x_rank = _matrix_rank(self.x_matrix)
        self.strategy = self._select_mu_strategy()
        if self.strategy == "latent":
            self._prepare_augmented_mu_system()
            self.mu = torch.nn.Parameter(
                torch.empty(
                    len(self.gauge_component_indices),
                    device=DEFAULT_DEVICE,
                    dtype=DEFAULT_TYPE,
                )
            )
            torch.nn.init.zeros_(self.mu)
        else:
            self.register_parameter("mu", None)
        # Gibbs caches are associated with observed phase occurrences because
        # their internal coordinates depend on the imposed composition. Grand-
        # potential caches are associated with unique competing phases because
        # grand potential depends only on the phase, temperature, and mu.
        self.gibbs_runtime_data: tuple[Any, ...] | None = None
        self.grand_potential_runtime_data: tuple[Any, ...] | None = None


    def get_gibbs_runtime_data(
        self,
        system: ThermodynamicSystem,
    ) -> tuple[Any, ...]:
        if self.gibbs_runtime_data is None:
            self.gibbs_runtime_data = tuple(
                system.create_runtime_data_for_phase(self.equilibrium.phases[index])
                for index in self.known_composition_phase_indices
            )
        return self.gibbs_runtime_data


    def get_grand_potential_runtime_data(
        self,
        system: ThermodynamicSystem,
        phases: Sequence[PhaseID],
    ) -> tuple[Any, ...]:
        if self.grand_potential_runtime_data is None:
            self.grand_potential_runtime_data = tuple(
                system.create_runtime_data_for_phase(phase)
                for phase in phases
            )
        return self.grand_potential_runtime_data


    def clear_runtime_data(self) -> None:
        self.gibbs_runtime_data = None
        self.grand_potential_runtime_data = None


    def _select_mu_strategy(self) -> str:
        """Choose the solve automatically from the known-composition constraints."""
        if self.x_rank < len(self.elements):
            return "latent"
        condition = _condition_number(self.x_matrix)
        if math.isfinite(condition) and condition <= self.analytic_condition_threshold:
            return "analytic"
        return "latent"


    def _prepare_augmented_mu_system(self) -> None:
        n_elements = len(self.elements)
        stable_rank = self.x_rank
        n_gauge_rows = n_elements - stable_rank
        eye = torch.eye(n_elements, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)

        best_condition = float("inf")
        best_stable_indices: tuple[int, ...] | None = None
        best_gauge_indices: tuple[int, ...] | None = None
        best_augmented_matrix: torch.Tensor | None = None

        stable_index_candidates = itertools.combinations(
            range(self.x_matrix.shape[0]),
            stable_rank,
        )
        gauge_index_candidates = tuple(
            itertools.combinations(range(n_elements), n_gauge_rows)
        )
        for stable_indices in stable_index_candidates:
            stable_rows = self.x_matrix[list(stable_indices)]
            if _matrix_rank(stable_rows) != stable_rank:
                continue
            for gauge_indices in gauge_index_candidates:
                gauge_rows = eye[list(gauge_indices)]
                augmented_matrix = torch.cat([stable_rows, gauge_rows], dim=0)
                if _matrix_rank(augmented_matrix) != n_elements:
                    continue
                condition = _condition_number(augmented_matrix)
                if condition < best_condition:
                    best_condition = condition
                    best_stable_indices = tuple(stable_indices)
                    best_gauge_indices = tuple(gauge_indices)
                    best_augmented_matrix = augmented_matrix

        if (
            best_stable_indices is None
            or best_gauge_indices is None
            or best_augmented_matrix is None
        ):
            raise RuntimeError(
                "Could not construct a full-rank augmented chemical-potential "
                "system."
            )

        self.independent_stable_row_indices = best_stable_indices
        self.gauge_component_indices = best_gauge_indices
        self.augmented_x_matrix = best_augmented_matrix
        self.gauge_x_matrix = eye[list(self.gauge_component_indices)]
        self.augmented_condition = best_condition


    def _stable_gibbs_vector(self, system: ThermodynamicSystem) -> torch.Tensor:
        values = []
        runtime_data = self.get_gibbs_runtime_data(system)
        for index, cache in zip(self.known_composition_phase_indices, runtime_data, strict=True):
            phase = self.equilibrium.phases[index]
            composition = self.equilibrium.phase_compositions[index]
            values.append(
                system.get_gibbs_energy(
                    phase,
                    composition,
                    self.equilibrium.temperature,
                    cache,
                ).reshape(())
            )
        if not values:
            return torch.empty(0, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
        return torch.stack(values)


    def solve_mu_augmented_from_gibbs(
        self,
        g_vector: torch.Tensor,
    ) -> torch.Tensor:
        if self.mu is None:
            raise RuntimeError("Latent chemical-potential RHS parameter is missing.")
        known_rhs = g_vector[list(self.independent_stable_row_indices)]
        rhs = torch.cat([known_rhs, self.mu], dim=0)
        return torch.linalg.solve(self.augmented_x_matrix, rhs)


    def current_mu_dict(
        self,
        system: ThermodynamicSystem,
    ) -> Mapping[str, torch.Tensor]:
        g_vector = self._stable_gibbs_vector(system)
        return self.mu_dict_from_gibbs(g_vector)


    def solve_mu_from_gibbs(self, g_vector: torch.Tensor) -> torch.Tensor:
        if self.strategy == "analytic":
            if self.x_matrix.shape[0] == self.x_matrix.shape[1]:
                return torch.linalg.solve(self.x_matrix, g_vector)
            return torch.linalg.lstsq(self.x_matrix, g_vector).solution

        return self.solve_mu_augmented_from_gibbs(g_vector)


    def mu_dict_from_gibbs(
        self,
        g_vector: torch.Tensor,
    ) -> Mapping[str, torch.Tensor]:
        mu = self.solve_mu_from_gibbs(g_vector)
        return {
            element: mu[index]
            for index, element in enumerate(self.elements)
        }


    def forward(self) -> torch.Tensor:
        raise RuntimeError(
            "PhaseEquilibriumOptState requires a ThermodynamicSystem. "
            "Use compute_eqloss_record(state, system, ...) instead."
        )


def compute_eqloss_record(
    state: PhaseEquilibriumOptState,
    system: ThermodynamicSystem,
    *,
    relu_margin: float = 0.0,
    loss_type: str = "huber",
    huber_beta: float = 1.0,
) -> EquilibriumLossRecord:
    mu_dict = state.current_mu_dict(system)

    phases_to_evaluate = tuple(system.get_competing_phases(state.elements))
    runtime_data = state.get_grand_potential_runtime_data(system, phases_to_evaluate)
    phi_by_id = {
        phase: system.get_grand_potential(
            phase,
            mu_dict,
            state.equilibrium.temperature,
            cache,
        )
        for phase, cache in zip(phases_to_evaluate, runtime_data, strict=True)
    }
    return _loss_parts_from_phi(
        state, mu_dict, phi_by_id, relu_margin=relu_margin,
        loss_type=loss_type, huber_beta=huber_beta,
    )


def _loss_parts_from_phi(
    state: PhaseEquilibriumOptState,
    mu_dict: Mapping[str, torch.Tensor],
    phi_by_id: Mapping[PhaseID, torch.Tensor],
    *,
    relu_margin: float = 0.0,
    loss_type: str = "huber",
    huber_beta: float = 1.0,
) -> EquilibriumLossRecord:
    """Apply the same phase-equilibrium penalties to model or sampled-surface values."""
    stable_total = torch.zeros((), device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
    unstable_total = torch.zeros_like(stable_total)

    if state.equilibrium.phases:
        residuals = torch.stack([phi_by_id[phase] for phase in state.equilibrium.phases])
        penalties = _residual_penalty(residuals, loss_type, huber_beta)
        stable_total = penalties.sum()

    competing = [phase for phase in phi_by_id if phase not in state.stable_phase_ids]
    if competing:
        violations = F.relu(relu_margin - torch.stack([phi_by_id[phase] for phase in competing]))
        penalties = _residual_penalty(violations, loss_type, huber_beta)
        unstable_total = penalties.sum()

    return EquilibriumLossRecord(
        equilibrium=state.equilibrium,
        mu_strategy=state.strategy,
        mu=mu_dict,
        phi=phi_by_id,
        stable_phase_ids=state.stable_phase_ids,
        stable_loss=stable_total,
        unstable_loss=unstable_total,
    )


def _residual_penalty(residuals, loss_type="huber", huber_beta=1.0):
    """Apply one penalty to both stable and unstable residuals, without RT scaling."""
    if loss_type == "squared":
        return residuals.square()
    if loss_type == "huber":
        return F.smooth_l1_loss(
            residuals, torch.zeros_like(residuals), beta=huber_beta, reduction="none",
        )
    raise ValueError("loss_type must be 'huber' or 'squared'.")


def _composition_tensor(
    composition: Mapping[str, float | torch.Tensor],
    elements: Sequence[str],
) -> torch.Tensor:
    values = torch.as_tensor(
        [composition.get(element, 0.0) for element in elements],
        device=DEFAULT_DEVICE,
        dtype=DEFAULT_TYPE,
    )
    return values / values.sum().clamp_min(1.0e-12)


def _matrix_rank(matrix: torch.Tensor) -> int:
    return int(torch.linalg.matrix_rank(matrix.detach()).item())


def _condition_number(matrix: torch.Tensor) -> float:
    singular_values = torch.linalg.svdvals(matrix.detach())
    if singular_values.numel() == 0:
        return float("inf")
    min_singular = float(singular_values[-1].cpu())
    if min_singular <= 0.0:
        return float("inf")
    return float((singular_values[0] / singular_values[-1]).cpu())
