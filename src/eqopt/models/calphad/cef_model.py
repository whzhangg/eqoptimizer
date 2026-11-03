import math
import itertools
import torch
from pathlib import Path
from typing import Collection, Sequence, Mapping
import numpy as np
import dataclasses

from ...utilities import (
    R,
    hit_and_run_sampling,
    multi_simplex_samples_dirichlet,
    multi_simplex_samples_grid,
)
from ...dtype import DEFAULT_DEVICE, DEFAULT_TYPE
from ..shared import (
    get_tensor_mu,
    normalize_and_order_composition,
    scalar_temperature,
)
from ..singlephase_abc import ThermodynamicModel
from ..sampled_surface import GrandPotentialResult, SampledPhaseSurface
from .cef_parser import get_cef_context_and_contributions_from_tdb_string
from .cef_surface import CEFContribution
from .cef_terms import CEFContext


@dataclasses.dataclass
class CEFCache:
    """Transient CEF solver state.

    Gibbs and grand-potential evaluations use separate instances because Gibbs
    caches are composition-specific, while one grand-potential cache is shared
    by each unique phase within an equilibrium calculation.
    Live step sizes follow the same row order as live y and retain reductions
    made for feasibility or energy acceptance. Gibbs uses one step size per
    sample; grand potential uses one per sample and sublattice.
    Cached coordinates use the full model ordering, with excluded species zero.
    The active layout is fixed by the chemical system of this evaluation context.
    """

    gibbs_base_y: torch.Tensor | None = None
    gibbs_live_y: torch.Tensor | None = None
    gibbs_live_eta: torch.Tensor | None = None
    grand_potential_base_y: torch.Tensor | None = None
    grand_potential_live_y: torch.Tensor | None = None
    grand_potential_live_eta: torch.Tensor | None = None
    grand_potential_active_y_mask: torch.Tensor | None = None   # mask for active components
    grand_potential_active_ncomp: tuple[int, ...] | None = None


@dataclasses.dataclass(frozen=True)
class CEFConfig:
    """Default external-facing numerical options for CEF evaluations."""

    # shared minimum-pooling options
    use_softmin: bool = True                    # pool sampled minima with softmin
    softmin_tau: float | None = None            # softmin temperature; auto if None
    eps: float = 1.0e-8                         # numerical floor for divisions/logs

    # grand-potential options
    grand_potential_grid_q: int | None = 2       # interior simplex-grid resolution
    grand_potential_n_dirichlet_samples_per_dof: int = 16  # random samples per DOF
    grand_potential_n_cached_samples: int = 16   # retained live minima
    grand_potential_steps: int = 6              # EGD steps for grand potential
    grand_potential_initial_steps_factor: int = 4  # multiply steps for a fresh cache
    grand_potential_delta: float = 0.3          # target simplex step size
    max_step_factor: float = 1.5                # shrink step if update exceeds this

    # fixed-composition Gibbs-energy options
    gibbs_energy_n_samples_per_dof: int = 16     # feasible samples per DOF
    gibbs_energy_n_cached_samples: int = 16      # retained feasible minima
    gibbs_energy_steps: int = 6                 # constrained EGD steps for Gibbs energy
    gibbs_energy_initial_steps_factor: int = 4  # multiply steps for a fresh cache
    gibbs_energy_delta: float = 0.3             # target constrained primal step size
    gibbs_energy_max_logit_step: float | None = 3.0  # cap primal logit change
    active_composition_tol: float = 1.0e-8      # below this, components are inactive

    # constrained-EGD dual solve options
    newton_steps: int = 20                      # Newton iterations for dual constraints
    newton_damping: float = 1.0e-10             # diagonal damping in dual Newton solve
    max_dual_step: float = 2.0                  # clamp for each dual Newton step
    constraint_tol: float = 1.0e-6              # composition constraint tolerance
    dual_backtracking_steps: int = 10           # backtracking trials in dual Newton solve
    primal_backtracking_steps: int = 6          # backtracking trials for primal EGD step
    composition_penalty_weight: float | None = None  # optional penalty for composition drift


    def update(self, **kwargs) -> "CEFConfig":
        """Return a copy with selected config fields overwritten."""
        field_names = {field.name for field in dataclasses.fields(self)}
        unknown = set(kwargs) - field_names
        if unknown:
            raise TypeError(
                "Unknown CEFConfig option(s): "
                + ", ".join(sorted(unknown))
            )
        return dataclasses.replace(self, **kwargs)


class CEF(ThermodynamicModel):
    """compound energy formalism model"""
    def __init__(self,
        components_on_sublattices: Sequence[Sequence[str]],
        sublattice_multiplicities: Sequence[float],
        contributions: Sequence[CEFContribution],
        config: CEFConfig | None = None,
        *,
        name: str | None = None,
        **kwargs,
    ):
        config = (CEFConfig() if config is None else config).update(**kwargs)

        if len(components_on_sublattices) != len(sublattice_multiplicities):
            raise ValueError(
                "components_on_sublattices and sublattice_multiplicities "
                "must have the same length."
            )
        if len(components_on_sublattices) == 0:
            raise ValueError("CEF requires at least one sublattice.")

        y_names = []
        ncomp_for_each_sublattice = []
        components = []
        for i, comps in enumerate(components_on_sublattices):
            if len(comps) == 0:
                raise ValueError(f"Sublattice {i} must contain at least one component.")
            ncomp_for_each_sublattice.append(len(comps))
            for comp in comps:
                y_names.append((comp,i))
                if comp not in components:
                    components.append(comp)

        components = tuple(components)
        elements = [c for c in components if c.upper() != "VA"]
        if len(elements) == 0:
            raise ValueError("CEF requires at least one non-vacancy element.")

        super().__init__(name or "cef", elements)
        self.config = config

        self.y_names = y_names
        y_names_to_index = {
            y_name: index
            for index, y_name in enumerate(y_names)
        }
        self.y_names_to_index = y_names_to_index
        self.ncomp_for_each_sublattice = ncomp_for_each_sublattice
        self.components = components
        self.components_on_sublattices = tuple(
            tuple(comps)
            for comps in components_on_sublattices
        )
        self.sublattice_multiplicities = tuple(float(n) for n in sublattice_multiplicities)
        self.context = CEFContext(
            y_names_to_index=y_names_to_index,
            sublattice_multiplicities=self.sublattice_multiplicities,
            phase_name=self.phase_name,
        )
        contributions = tuple(contributions)
        for contribution in contributions:
            if not isinstance(contribution, CEFContribution):
                raise TypeError(
                    f"Unsupported CEF contribution {type(contribution).__name__}."
                )
            contribution.validate(self.context)
        self.contributions = torch.nn.ModuleList(contributions)

        multi_for_each_y = []
        for i, nc in enumerate(self.ncomp_for_each_sublattice):
            multi_for_each_y.append(torch.ones(nc, dtype=DEFAULT_TYPE, device=DEFAULT_DEVICE)*self.sublattice_multiplicities[i])
        self.register_buffer(
            "multi_for_each_y",
            torch.cat(multi_for_each_y),
            persistent=False,
        )


    @classmethod
    def from_tdb_and_phasename(
        cls,
        tdb_path: str | Path,
        phase_name: str,
        config: CEFConfig | None = None,
        *,
        temperature_ref: float = 1000,
        correction_order: int | None = None,
        zero_initialize_corrections: bool = False,
        **kwargs,
    ) -> "CEF":
        phase_name = phase_name.upper()
        path = Path(tdb_path)
        if not path.exists():
            raise FileNotFoundError(f"TDB file does not exist: {path}")
        text = path.read_text()
        context, contributions = get_cef_context_and_contributions_from_tdb_string(
            text,
            phase_name,
            temperature_ref=temperature_ref,
            correction_order=correction_order,
            zero_initialize_corrections=zero_initialize_corrections,
        )
        components_by_sublattice: list[list[tuple[int, str]]] = [
            [] for _ in range(context.nsublattice)
        ]
        for (component, sublattice), index in context.y_names_to_index.items():
            components_by_sublattice[sublattice].append((index, component))
        components = tuple(
            tuple(component for _, component in sorted(sublattice_components))
            for sublattice_components in components_by_sublattice
        )

        return cls(
            components,
            context.sublattice_multiplicities,
            contributions=contributions,
            config=config,
            name=phase_name,
            **kwargs,
        )


    def get_tdb_str(self) -> str:
        """print a TDB competible string"""
        lines = []
        nsublattice = len(self.ncomp_for_each_sublattice)
        _ncomp_str = ' '.join([str(_nc) for _nc in self.sublattice_multiplicities])
        lines.append(f'phase {self.phase_name} % {nsublattice} {_ncomp_str} !')
        comps = ' : '.join(
            [','.join([str(_c) for _c in comps]) for comps in self.components_on_sublattices])
        lines.append(f'constituent {self.phase_name} : {comps} : !')
        for contribution in self.contributions:
            lines.extend(contribution.to_tdb_strings(self.context))
        return '\n'.join(lines).upper()


    def create_runtime_data(self) -> CEFCache:
        return CEFCache()


    def supports_elements(self, elements: Collection[str]) -> bool:
        allowed = set(elements)
        return bool(allowed.intersection(self.elements)) and all(
            any(comp.upper() == "VA" or comp in allowed for comp in sublattice)
            for sublattice in self.components_on_sublattices
            # each sublattice is within allowed or VA
        )


    def gibbs_energy_per_molar_atom(self, comp, temperature, runtime_data: CEFCache = None):
        temperature = scalar_temperature(temperature)
        target_x = normalize_and_order_composition(comp, self.elements)

        if self._is_fixed_stoichiometry():
            y = self._fixed_internal_dof(target_x.shape[:-1])
            fixed_x = self._composition_from_internal_dof(y)
            if not torch.allclose(
                fixed_x,
                target_x,
                atol=1.0e-6,
                rtol=0.0,
            ):
                raise ValueError(
                    f"{self.phase_name} has fixed composition "
                    f"{fixed_x.detach().cpu().tolist()}; got "
                    f"{target_x.detach().cpu().tolist()}."
                )
            return self._energy_from_internal_dof(
                y,
                temperature,
                normalize_by_amount=True
            )

        if self._is_single_sublattice_without_vacancy():
            y = normalize_and_order_composition(comp, self.components_on_sublattices[0])
            return self._energy_from_internal_dof(
                y,
                temperature,
                normalize_by_amount=True
            )
        return self._gibbs_energy_by_constrained_EGD(comp, temperature, cache=runtime_data)


    def evaluate_grand_potential(self,
        mu: Mapping[str, float | torch.Tensor],
        temperature: float,
        runtime_data: CEFCache = None,
    ) -> GrandPotentialResult:
        n_steps = self.config.grand_potential_steps
        if runtime_data is None or runtime_data.grand_potential_base_y is None:
            n_steps *= self.config.grand_potential_initial_steps_factor
        _, active_ncomp = self._grand_potential_active_layout(mu.keys(), runtime_data)
        n_dirichlet_samples = max(
            sum(n - 1 for n in active_ncomp)
            * self.config.grand_potential_n_dirichlet_samples_per_dof,
            1,
        )
        return self._grand_potential_by_EGD(
            mu=mu,
            temperature=temperature,
            cache=runtime_data,
            n_dirichlet_samples=n_dirichlet_samples,
            grid_q=self.config.grand_potential_grid_q,
            n_steps=n_steps,
            use_softmin=self.config.use_softmin,
            delta=self.config.grand_potential_delta,
            tau=self.config.softmin_tau,
            max_step_factor=self.config.max_step_factor,
            n_cached_samples=self.config.grand_potential_n_cached_samples,
            eps=self.config.eps
        )


    def sample_grand_potential_internal_dof(
        self,
        elements: Collection[str],
        *,
        n_dirichlet_samples: int,
        grid_q: int | None,
    ) -> torch.Tensor:
        """Sample full coordinates for either fixed surfaces or grand-potential EGD.

        Half the random budget uses uniform Dirichlet samples, the remainder
        concentration 0.3. The interior q-grid, equal-occupancy point, and exact
        end-members are additional samples. Zero-real-atom states are excluded.
        """
        active_mask, active_ncomp = self._grand_potential_active_layout(elements)
        device = self.multi_for_each_y.device
        dtype = self.multi_for_each_y.dtype

        if all(n == 1 for n in active_ncomp):
            active_y = torch.ones((1, len(active_ncomp)), device=device, dtype=dtype)
        else:
            parts = []
            # uniform sample
            if grid_q is not None:
                parts.append(multi_simplex_samples_grid(active_ncomp, grid_q).to(device, dtype))

            # add dirichlet samples
            n_uniform = int(n_dirichlet_samples) // 2
            for count, concentration in [(n_uniform, 1.0),
                                         (int(n_dirichlet_samples) - n_uniform, 0.3)]:
                if count > 0:
                    parts.append(multi_simplex_samples_dirichlet(
                        active_ncomp, count, eps=self.config.eps, concentration=concentration,
                    ).to(device, dtype))

            # add fully disordered case
            parts.append(torch.cat([
                torch.full((1, n), 1.0 / n, device=device, dtype=dtype) for n in active_ncomp
            ], dim=-1))

            # add end-members
            selections = torch.tensor(list(itertools.product(
                *(range(n) for n in active_ncomp),
            )), device=device, dtype=torch.long)
            parts.append(torch.cat([
                torch.nn.functional.one_hot(selections[:, index], num_classes=n).to(dtype)
                for index, n in enumerate(active_ncomp)
            ], dim=-1))

            active_y = torch.unique(torch.cat(parts, dim=0), dim=0)
            
        full_y = self._expand_active_internal_dof(active_y, active_mask)
        real_atom_amount = self._get_amount_of_elements_from_y(full_y).sum(dim=-1)
        return full_y[real_atom_amount > 1.0e-12].detach()


    def sample_surface(
        self,
        temperature: float,
        elements: Collection[str],
        *,
        sampling_density: int,
    ) -> SampledPhaseSurface:
        """Evaluate a fixed pool with random sample count equal to density * active DOF."""
        _, active_ncomp = self._grand_potential_active_layout(elements)
        n_samples = int(sampling_density) * sum(n - 1 for n in active_ncomp)
        y = self.sample_grand_potential_internal_dof(
            elements, n_dirichlet_samples=n_samples, grid_q=self.config.grand_potential_grid_q,
        )
        return self._surface_from_internal_dof(y, temperature)


    def sample_internal_dof_at_composition(
        self,
        composition: Mapping[str, float],
        n_samples_per_dof: int,
        active_composition_tol: float,
    ) -> torch.Tensor:
        """Sample site fractions satisfying sublattice and composition constraints."""
        device = self.multi_for_each_y.device
        dtype = self.multi_for_each_y.dtype
        target_x = torch.as_tensor(
            [composition.get(element, 0.0) for element in self.elements],
            device=device,
            dtype=dtype,
        )
        target_x = target_x.clamp_min(1.0e-12)
        target_x = target_x / target_x.sum().clamp_min(1.0e-12)

        c_matrix, d_matrix = self._linear_constraints_for_target_x(target_x)
        active_y_mask, _ = self._active_internal_dof_mask(
            target_x,
            active_tol=active_composition_tol,
        )
        active_constraint_matrix = c_matrix[:, active_y_mask]
        constraint_rank = int(torch.linalg.matrix_rank(active_constraint_matrix).item())
        n_dof = int(active_y_mask.sum().item()) - constraint_rank
        n_samples = max(n_samples_per_dof * n_dof, 1)

        return hit_and_run_sampling(
            c_matrix,
            d_matrix,
            n_samples_final=n_samples,
            reduce_by_fps=True,
            n_samples_to_sample=n_samples * 10,
        )


    def _linear_constraints_for_target_x(
        self,
        target_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return linear constraints used by the fixed-composition sampler."""
        n_sublattice = len(self.sublattice_multiplicities)
        n_total_multiplicity = sum(self.sublattice_multiplicities)
        ncols = len(self.y_names)
        nrows = len(self.sublattice_multiplicities) + len(self.elements) - 1
        c_matrix = torch.zeros(
            (nrows, ncols),
            device=target_x.device,
            dtype=target_x.dtype,
        )
        d_matrix = torch.zeros(nrows, device=target_x.device, dtype=target_x.dtype)

        d_matrix[:n_sublattice] = 1.0
        element_to_constraint = {}
        for element_index, element in enumerate(self.elements[:-1]):
            d_matrix[n_sublattice + element_index] = (
                target_x[element_index] * n_total_multiplicity
            )
            element_to_constraint[element] = element_index

        for y_index, (component, sublattice_index) in enumerate(self.y_names):
            c_matrix[sublattice_index, y_index] = 1.0
            multiplicity = self.sublattice_multiplicities[sublattice_index]
            if component in element_to_constraint:
                c_matrix[
                    n_sublattice + element_to_constraint[component],
                    y_index,
                ] = multiplicity
            elif component.upper() == "VA":
                for element in self.elements[:-1]:
                    c_matrix[
                        n_sublattice + element_to_constraint[element],
                        y_index,
                    ] = multiplicity * target_x[element_to_constraint[element]]

        return c_matrix, d_matrix


    def _project_target_x_to_feasible_composition(
        self,
        target_x: torch.Tensor,
        *,
        tol: float,
    ) -> torch.Tensor:
        """Snap rounded input composition to the nearest feasible CEF composition."""
        target_x = torch.as_tensor(
            target_x,
            device=self.multi_for_each_y.device,
            dtype=self.multi_for_each_y.dtype,
        )
        target_x = target_x / target_x.sum().clamp_min(1.0e-12)
        from scipy.optimize import minimize

        target_numpy = target_x.detach().cpu().numpy()
        element_to_index = {
            element: index
            for index, element in enumerate(self.elements)
        }
        def composition_from_y_numpy(y: np.ndarray) -> np.ndarray:
            amounts = np.zeros(len(self.elements), dtype=float)
            for y_index, (component, sublattice_index) in enumerate(self.y_names):
                if component.upper() == "VA":
                    continue
                amounts[element_to_index[component]] += (
                    self.sublattice_multiplicities[sublattice_index] * y[y_index]
                )
            total = np.sum(amounts)
            if total <= 1.0e-14:
                return np.full(len(self.elements), np.nan, dtype=float)
            return amounts / total

        y0 = self._internal_dof_from_reduced_logits(
            self._initial_logits_from_composition(target_x)
        ).detach().cpu().numpy()

        sublattice_constraints = []
        column_start = 0
        for n_components in self.ncomp_for_each_sublattice:
            column_stop = column_start + n_components
            sublattice_slice = slice(column_start, column_stop)
            sublattice_constraints.append({
                "type": "eq",
                "fun": lambda y, s=sublattice_slice: np.sum(y[s]) - 1.0,
            })
            column_start = column_stop

        def objective(y: np.ndarray) -> float:
            composition = composition_from_y_numpy(y)
            if not np.all(np.isfinite(composition)):
                return 1.0e12
            residual = composition - target_numpy
            return float(residual @ residual)

        result = minimize(
            objective,
            y0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(self.y_names),
            constraints=sublattice_constraints,
            options={
                "ftol": 1.0e-14,
                "maxiter": 200,
                "disp": False,
            },
        )
        projected_x_numpy = composition_from_y_numpy(result.x)
        if np.all(np.isfinite(projected_x_numpy)):
            return torch.as_tensor(
                projected_x_numpy,
                device=target_x.device,
                dtype=target_x.dtype,
            )

        raise ValueError(
            f"Could not project composition {dict(zip(self.elements, target_numpy))} "
            f"for phase {self.phase_name}. SLSQP success={result.success}."
        )


    def project_composition(
        self,
        comp: Mapping[str, float],
        *,
        tol: float = 1.0e-3,
    ) -> Mapping[str, float]:
        target_x = torch.as_tensor(
            [comp.get(element, 0.0) for element in self.elements],
            device=self.multi_for_each_y.device,
            dtype=self.multi_for_each_y.dtype,
        )
        projected_x = self._project_target_x_to_feasible_composition(
            target_x.clamp_min(1.0e-12),
            tol=tol,
        )
        return {
            element: float(projected_x[index].detach().cpu())
            for index, element in enumerate(self.elements)
        }


    # common functions

    def _energy_from_internal_dof(self,
        y: torch.Tensor,
        temperature: float,
        normalize_by_amount: bool
    ) -> torch.Tensor:
        """return energy given input y"""
        temperature = scalar_temperature(temperature)
        y = torch.as_tensor(y, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
        total = torch.zeros(y.shape[:-1], dtype=y.dtype, device=y.device)
        for contribution in self.contributions:
            total = total + contribution(y, temperature, self.context)

        # entropy
        ylogy = R * temperature * (y * y.clamp_min(1.0e-12).log())
        total += (ylogy * self.multi_for_each_y).sum(dim=-1)

        if normalize_by_amount:
            amounts = self._get_amount_of_elements_from_y(y)
            real_atom_amount = amounts.sum(dim=-1).clamp_min(1.0e-12)
            return total / real_atom_amount
        else:
            return total


    def _composition_from_internal_dof(self, y: torch.Tensor) -> torch.Tensor:
        amounts = self._get_amount_of_elements_from_y(y)
        return amounts / amounts.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)


    def _surface_from_internal_dof(
        self, y: torch.Tensor, temperature: float,
    ) -> SampledPhaseSurface:
        return SampledPhaseSurface(
            self._energy_from_internal_dof(y, temperature, normalize_by_amount=True),
            self._composition_from_internal_dof(y), self.elements,
        )


    def _get_amount_of_elements_from_y(self, sampled_y):
        """Return unnormalized real-element amounts from CEF site fractions.

        For each real element i, M_i = sum_s N_s y_i^(s). Vacancy contributes
        zero real atoms and is therefore not included in `self.elements`.
        """
        y = torch.as_tensor(sampled_y, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
        if y.shape[-1] != len(self.y_names):
            raise ValueError(
                f"Expected site fractions with {len(self.y_names)} internal "
                f"coordinates, got trailing dimension {y.shape[-1]}."
            )

        amounts = torch.zeros(
            (*y.shape[:-1], len(self.elements)),
            device=y.device,
            dtype=y.dtype,
        )
        element_to_index = {
            element: index
            for index, element in enumerate(self.elements)
        }
        for y_index, (component, sublattice_index) in enumerate(self.y_names):
            if component.upper() == "VA":
                continue
            amounts[..., element_to_index[component]] += (
                self.sublattice_multiplicities[sublattice_index] * y[..., y_index]
            )
        return amounts


    def _is_fixed_stoichiometry(self) -> bool:
        return all(n_components == 1 for n_components in self.ncomp_for_each_sublattice)


    def _grand_potential_from_internal_dof(
        self,
        y: torch.Tensor,
        mu: torch.Tensor,
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        amount_of_atoms = self._get_amount_of_elements_from_y(y)
        values = self._energy_from_internal_dof(
            y,
            temperature,
            normalize_by_amount=False
        ) - amount_of_atoms @ mu
        real_atom_amount = amount_of_atoms.sum(dim=-1)
        values = values / real_atom_amount.clamp_min(1.0e-12)
        return values.masked_fill(real_atom_amount <= 1.0e-12, torch.inf)


    def _fixed_internal_dof(self, batch_shape: torch.Size) -> torch.Tensor:
        return torch.ones(
            (*batch_shape, len(self.y_names)),
            device=DEFAULT_DEVICE,
            dtype=DEFAULT_TYPE,
        )


    def _is_single_sublattice_without_vacancy(self) -> bool:
        return (
            len(self.components_on_sublattices) == 1
            and all(
                component.upper() != "VA"
                for component in self.components_on_sublattices[0]
            )
        )


    # EGD solver ############################

    def _grand_potential_active_layout(
        self,
        elements: Collection[str],
        cache: CEFCache | None = None,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """return mask and counts either by computing it or getting it from cached"""
        if cache is not None and cache.grand_potential_active_y_mask is not None:
            return cache.grand_potential_active_y_mask, cache.grand_potential_active_ncomp
        if not self.supports_elements(elements):
            raise ValueError(
                f"Phase {self.phase_name} cannot exist in chemical system {sorted(elements)}."
            )
        present = self.multi_for_each_y.new_tensor([float(e in elements) for e in self.elements])
        mask, counts = self._active_internal_dof_mask(present, active_tol=0.0)
        if cache is not None:
            cache.grand_potential_active_y_mask = mask
            cache.grand_potential_active_ncomp = counts
        return mask, counts


    def _grand_potential_by_EGD(self,
        mu: Mapping[str, float],
        temperature: float,
        cache: CEFCache | None,
        n_dirichlet_samples: int,
        grid_q: int | None,
        n_steps: int,
        use_softmin: bool,
        delta: float,
        tau: float | None,
        max_step_factor: int,
        n_cached_samples: int,
        eps: float
    ) -> GrandPotentialResult:
        """solve grand potential

        1) combine an interior grid with joint Dirichlet samples
        2) for all points, perform exponential gradient descent for k steps
        3) pool the best accepted state of each trajectory

        The descent trajectory is detached from the outer graph. The final
        softmin recomputes grand-potential values on the refined site fractions
        so gradients still flow to thermodynamic parameters and mu.
        Uphill proposals are rejected jointly across sublattices, using the
        next iteration's evaluation, and retried with halved step sizes.
        """
        temperature = scalar_temperature(temperature)
        active_mask, active_ncomp = self._grand_potential_active_layout(mu.keys(), cache)
        mu_dict = mu
        # Missing chemical potentials are padded only after their species have
        # been excluded from the search. They are not additional free variables.
        mu = get_tensor_mu({element: mu.get(element, 0.0) for element in self.elements},
                           self.elements)

        if cache is not None and cache.grand_potential_base_y is not None:
            base_y = cache.grand_potential_base_y
        else:
            base_y = self.sample_grand_potential_internal_dof(
                mu_dict.keys(), n_dirichlet_samples=n_dirichlet_samples, grid_q=grid_q,
            )
            if cache is not None:
                cache.grand_potential_base_y = base_y.detach()

        sampled_parts = [base_y[..., active_mask]]
        gibbs_y = None
        if cache is not None:
            if cache.grand_potential_live_y is not None:
                sampled_parts.append(cache.grand_potential_live_y[..., active_mask])
            if cache.gibbs_live_y is not None:
                gibbs_y = self._normalize_sublattices_from_counts(
                    cache.gibbs_live_y.detach()[..., active_mask], active_ncomp,
                )
                sampled_parts.append(gibbs_y)
        sampled_y = torch.cat(sampled_parts, dim=0)
        # One step size per sample and sublattice, aligned with cached live y.
        eta = sampled_y.new_full(
            (sampled_y.shape[0], len(self.ncomp_for_each_sublattice)), float('nan'),
        )
        if cache is not None and cache.grand_potential_live_eta is not None:
            start = base_y.shape[0]
            stop = start + cache.grand_potential_live_y.shape[0]
            eta[start:stop] = cache.grand_potential_live_eta

        if int(n_steps) <= 0:
            surface = self._surface_from_internal_dof(
                self._expand_active_internal_dof(sampled_y, active_mask), temperature,
            )
            values = surface.grand_potentials(mu_dict)
            if cache is not None and int(n_cached_samples) > 0:
                k = min(int(n_cached_samples), sampled_y.shape[0])
                indices = torch.topk(values.detach(), k=k, largest=False).indices
                cache.grand_potential_live_y = self._expand_active_internal_dof(
                    sampled_y.detach()[indices], active_mask,
                )
                cache.grand_potential_live_eta = None
            return surface.evaluate_grand_potential(mu_dict, use_softmin=use_softmin, tau=tau)

        y = sampled_y.detach()
        sampling_mu = mu.detach()
        accepted_y = None
        accepted_values = None
        accepted_grad = None

        with torch.enable_grad():
            for _ in range(int(n_steps)):
                y = y.detach().requires_grad_(True)
                values = self._grand_potential_from_internal_dof(
                    self._expand_active_internal_dof(y, active_mask),
                    sampling_mu,
                    temperature,
                )
                grad_y = torch.autograd.grad(values.sum(), y)[0]
                grad_y = torch.nan_to_num(
                    grad_y,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                if accepted_y is not None:
                    accept = torch.isfinite(values.detach()) & (values.detach() <= accepted_values)
                    y = torch.where(accept[:, None], y.detach(), accepted_y)
                    grad_y = torch.where(accept[:, None], grad_y.detach(), accepted_grad)
                    values = torch.where(accept, values.detach(), accepted_values)
                    eta = torch.where(accept[:, None], eta, 0.5 * eta)
                accepted_y = y.detach()
                accepted_values = values.detach()
                accepted_grad = grad_y.detach()

                updated_parts = []
                column_start = 0
                for sublattice, n_components in enumerate(active_ncomp):
                    column_stop = column_start + n_components
                    w = y[..., column_start:column_stop].detach()
                    g = grad_y[..., column_start:column_stop].detach()

                    if n_components == 1:
                        updated_parts.append(w)
                        column_start = column_stop
                        continue

                    g_bar = (w * g).sum(dim=-1, keepdim=True)
                    centered_g = g - g_bar
                    step_eta = eta[:, sublattice:sublattice + 1]
                    scale = (w * centered_g.abs()).amax(dim=-1, keepdim=True)
                    calculated_eta = delta / scale.clamp_min(eps)
                    step_eta = torch.where(
                        torch.isnan(step_eta), calculated_eta,
                        torch.minimum(step_eta, calculated_eta),
                    )
                    proposed = self._exp_gradient_update(w, centered_g, step_eta)
                    actual_step = (proposed - w).abs().amax(
                        dim=-1,
                        keepdim=True,
                    )
                    too_large = actual_step > max_step_factor * delta
                    if torch.any(too_large):
                        shrink = delta / actual_step.clamp_min(eps)
                        step_eta = torch.where(too_large, step_eta * shrink, step_eta)
                        proposed = self._exp_gradient_update(w, centered_g, step_eta)
                    eta[:, sublattice:sublattice + 1] = step_eta

                    updated_parts.append(proposed.detach())
                    column_start = column_stop

                y = torch.cat(updated_parts, dim=-1)

        pooled_y = y.detach()
        if gibbs_y is not None:
            # Retain the constrained Gibbs states themselves in case an EGD
            # update moves their descendants away from the known tangent point.
            pooled_y = torch.cat([pooled_y, gibbs_y], dim=0)
        pooled_y = self._expand_active_internal_dof(pooled_y, active_mask)
        surface = self._surface_from_internal_dof(pooled_y, temperature)
        values = surface.grand_potentials(mu_dict)
        # Check the last proposal too; recompute rejected states with the outer
        # graph rather than returning their detached inner-solver energies.
        n_trajectories = y.shape[0]
        final_values = values[:n_trajectories].detach()
        rejected = ~torch.isfinite(final_values) | (final_values > accepted_values)
        if bool(torch.any(rejected)):
            indices = torch.nonzero(rejected, as_tuple=True)[0]
            restored_y = self._expand_active_internal_dof(accepted_y[indices], active_mask)
            restored_surface = self._surface_from_internal_dof(restored_y, temperature)
            pooled_y = pooled_y.index_copy(0, indices, restored_y)
            surface = SampledPhaseSurface(
                surface.energies.index_copy(0, indices, restored_surface.energies),
                surface.compositions.index_copy(0, indices, restored_surface.compositions),
                self.elements,
            )
            values = surface.grand_potentials(mu_dict)
            eta = torch.where(rejected[:, None], 0.5 * eta, eta)
        if cache is not None and int(n_cached_samples) > 0:
            k = min(int(n_cached_samples), pooled_y.shape[0])
            indices = torch.topk(values.detach(), k=k, largest=False).indices
            cache.grand_potential_live_y = pooled_y.detach()[indices]
            if gibbs_y is not None:
                gibbs_eta = eta.new_full((gibbs_y.shape[0], eta.shape[1]), float('nan'))
                eta = torch.cat([eta, gibbs_eta], dim=0)
            cache.grand_potential_live_eta = eta.detach()[indices]

        return surface.evaluate_grand_potential(mu_dict, use_softmin=use_softmin, tau=tau)


    def _gibbs_energy_by_constrained_EGD(self,
        composition: Mapping[str, float],
        temperature: float,
        *,
        cache: CEFCache | None = None,
        sampled_y: torch.Tensor | None = None,
        return_internal_dof: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Estimate fixed-composition Gibbs energy with constrained EGD.

        The inner EGD trajectory is detached from the outer graph. The final
        energy is recomputed on the optimized site fractions so gradients still
        flow to thermodynamic parameters, but not through the internal solver.
        """
        temperature = scalar_temperature(temperature)
        tau = self.config.softmin_tau
        use_softmin = self.config.use_softmin
        n_steps = self.config.gibbs_energy_steps
        if cache is None or cache.gibbs_base_y is None:
            n_steps *= self.config.gibbs_energy_initial_steps_factor
        if sampled_y is None:
            if cache is not None and cache.gibbs_base_y is not None:
                base_y = cache.gibbs_base_y
            else:
                base_y = self.sample_internal_dof_at_composition(
                    composition,
                    self.config.gibbs_energy_n_samples_per_dof,
                    self.config.active_composition_tol,
                )
                if cache is not None:
                    cache.gibbs_base_y = base_y.detach()
            if cache is not None and cache.gibbs_live_y is not None:
                sampled_initial = torch.cat([base_y, cache.gibbs_live_y], dim=0)
            else:
                sampled_initial = base_y
        else:
            sampled_initial = torch.as_tensor(
                sampled_y,
                device=self.multi_for_each_y.device,
                dtype=self.multi_for_each_y.dtype,
            )

        n_samples = 1 if sampled_initial.ndim == 1 else sampled_initial.shape[0]
        initial_eta = sampled_initial.new_full((n_samples, 1), float('nan'))
        if sampled_y is None and cache is not None and cache.gibbs_live_eta is not None:
            initial_eta[base_y.shape[0]:] = cache.gibbs_live_eta
        optimized_y, optimized_eta, values = self._optimize_y_constrained_gibbs_EGD(
            sampled_initial,
            composition,
            temperature,
            initial_eta=initial_eta,
            n_steps=n_steps,
            delta=self.config.gibbs_energy_delta,
            max_logit_step=self.config.gibbs_energy_max_logit_step,
            n_newton_steps=self.config.newton_steps,
            newton_damping=self.config.newton_damping,
            max_dual_step=self.config.max_dual_step,
            constraint_tol=self.config.constraint_tol,
            max_backtracking_steps=self.config.dual_backtracking_steps,
            max_primal_backtracking_steps=self.config.primal_backtracking_steps,
            composition_penalty_weight=self.config.composition_penalty_weight,
            active_composition_tol=self.config.active_composition_tol,
            eps=self.config.eps
        )
        if (
            sampled_y is None
            and cache is not None
            and int(self.config.gibbs_energy_n_cached_samples) > 0
        ):
            k = min(
                int(self.config.gibbs_energy_n_cached_samples),
                optimized_y.shape[0],
            )
            indices = torch.topk(values.detach(), k=k, largest=False).indices
            cache.gibbs_live_y = optimized_y.detach()[indices]
            cache.gibbs_live_eta = optimized_eta.detach()[indices]

        if use_softmin:
            if tau is None:
                if values.numel() == 1:
                    tau = 1.0
                else:
                    tau = 1.0 / math.log(values.numel())
            energy = -tau * torch.logsumexp(-values / tau, dim=0)
        else:
            energy = torch.min(values)

        if return_internal_dof:
            return energy, optimized_y.detach()
        return energy


    def _optimize_y_constrained_gibbs_EGD(
        self,
        sampled_y: torch.Tensor,
        composition: Mapping[str, float],
        temperature: float,
        *,
        initial_eta: torch.Tensor | None = None,
        n_steps: int = 6,
        delta: float = 0.3,
        max_logit_step: float | None = 3.0,
        n_newton_steps: int = 20,
        newton_damping: float = 1.0e-10,
        max_dual_step: float = 2.0,
        constraint_tol: float = 1.0e-8,
        max_backtracking_steps: int = 8,
        max_primal_backtracking_steps: int = 6,
        composition_penalty_weight: float | None = None,
        active_composition_tol: float = 1.0e-8,
        eps: float = 1.0e-8
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Optimize feasible site fractions at fixed composition using EGD.

        Sublattice normalization is enforced by softmax-like normalization on
        each sublattice, while the supplied composition constraints are enforced
        by solving the dual variables with batched Newton iterations. A mild
        composition penalty can also be included in the search gradient to pull
        numerically drifting iterates back toward the target composition. Feasible
        uphill proposals are rejected using physical Gibbs energy. Return accepted
        full coordinates, per-sample step sizes, and final physical energies.
        """
        temperature = scalar_temperature(temperature)
        y = torch.as_tensor(
            sampled_y,
            device=self.multi_for_each_y.device,
            dtype=self.multi_for_each_y.dtype,
        )
        squeeze_output = False
        if y.ndim == 1:
            y = y.unsqueeze(0) # add a first dimension in the case when only one sample is given
            squeeze_output = True
        if y.ndim != 2 or y.shape[-1] != len(self.y_names):
            raise ValueError(
                f"Expected sampled_y with trailing dimension {len(self.y_names)}, "
                f"got shape {tuple(y.shape)}."
            )
        target_x = torch.as_tensor(
            [composition.get(element, 0.0) for element in self.elements],
            device=y.device,
            dtype=y.dtype,
        )
        target_x = target_x.clamp_min(1.0e-12)
        target_x = target_x / target_x.sum().clamp_min(1.0e-12)
        eta = y.new_full((y.shape[0], 1), float('nan'))
        if initial_eta is not None:
            eta = torch.as_tensor(initial_eta, device=y.device, dtype=y.dtype)
            eta = eta.detach().reshape(y.shape[0], 1).clone()
        active_y_mask, active_ncomp = self._active_internal_dof_mask(
            target_x,
            active_tol=active_composition_tol,
        )
        active_y = y[..., active_y_mask]
        active_y = self._normalize_sublattices_from_counts(active_y, active_ncomp).detach()

        active_elements = tuple(
            element
            for element, x_value in zip(self.elements, target_x, strict=True)
            if bool(x_value > active_composition_tol)
        )
        n_constraints = max(len(active_elements) - 1, 0)
        if int(n_steps) <= 0:
            full_y = self._expand_active_internal_dof(active_y, active_y_mask)
            values = self._energy_from_internal_dof(full_y, temperature, normalize_by_amount=True)
            if squeeze_output:
                return full_y.squeeze(0), eta.squeeze(0), values.squeeze(0)
            return full_y, eta, values
        if composition_penalty_weight is None:
            composition_penalty = 100.0 * torch.abs(R * temperature).clamp_min(1.0)
        else:
            composition_penalty = torch.as_tensor(
                composition_penalty_weight,
                device=y.device,
                dtype=y.dtype,
            )

        if n_constraints:
            total_multiplicity = sum(self.sublattice_multiplicities)
            constraint_matrix = torch.zeros(
                (n_constraints, int(active_y_mask.sum().item())),
                device=y.device,
                dtype=y.dtype,
            )
            constrained_elements = active_elements[:-1]
            constraint_rhs = torch.stack(
                [
                    target_x[self.elements.index(element)] * total_multiplicity
                    for element in constrained_elements
                ],
                dim=0,
            )
            element_to_constraint = {
                element: index
                for index, element in enumerate(constrained_elements)
            }
            active_y_names = [
                y_name
                for y_name, is_active in zip(self.y_names, active_y_mask, strict=True)
                if bool(is_active)
            ]
            for y_index, (component, sublattice_index) in enumerate(active_y_names):
                multiplicity = self.sublattice_multiplicities[sublattice_index]
                if component in element_to_constraint:
                    constraint_matrix[
                        element_to_constraint[component],
                        y_index,
                    ] = multiplicity
                elif component.upper() == "VA":
                    for element, constraint_index in element_to_constraint.items():
                        constraint_matrix[constraint_index, y_index] = (
                            multiplicity * target_x[self.elements.index(element)]
                        )
        else:
            constraint_matrix = torch.empty(
                (0, int(active_y_mask.sum().item())),
                device=y.device,
                dtype=y.dtype,
            )
            constraint_rhs = torch.empty(0, device=y.device, dtype=y.dtype)
        sublattice_slices = []
        constraint_blocks = []
        column_start = 0
        for n_components in active_ncomp:
            column_stop = column_start + n_components
            sublattice_slice = slice(column_start, column_stop)
            sublattice_slices.append(sublattice_slice)
            constraint_blocks.append(constraint_matrix[:, sublattice_slice])
            column_start = column_stop

        optimized_y = active_y.detach()
        dual_mu = None
        accepted_y = None
        accepted_values = None
        accepted_grad = None
        accepted_mu = None
        with torch.enable_grad():
            for _ in range(int(n_steps)):
                # compute y, gradient
                optimized_y = optimized_y.detach().requires_grad_(True)
                full_optimized_y = self._expand_active_internal_dof(
                    optimized_y,
                    active_y_mask,
                )
                physical_values = self._energy_from_internal_dof(
                    full_optimized_y,
                    temperature,
                    normalize_by_amount=True
                )
                values = physical_values
                if n_constraints:
                    composition_residual = (
                        self._composition_from_internal_dof(full_optimized_y)
                        - target_x
                    )
                    values = values + composition_penalty * (
                        composition_residual.square().sum(dim=-1)
                    )
                grad_y = torch.autograd.grad(values.sum(), optimized_y)[0]
                grad_y = torch.nan_to_num(
                    grad_y,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

                # accept y, gradient, half eta
                if accepted_y is not None:
                    accept = (torch.isfinite(physical_values.detach())
                              & (physical_values.detach() <= accepted_values))
                    optimized_y = torch.where(accept[:, None], optimized_y.detach(), accepted_y)
                    grad_y = torch.where(accept[:, None], grad_y.detach(), accepted_grad)
                    physical_values = torch.where(accept, physical_values.detach(), accepted_values)
                    if dual_mu is not None:
                        previous_mu = (torch.zeros_like(dual_mu) if accepted_mu is None
                                       else accepted_mu)
                        dual_mu = torch.where(accept[:, None], dual_mu, previous_mu)
                    eta = torch.where(accept[:, None], eta, 0.5 * eta)

                accepted_y = optimized_y.detach()
                accepted_values = physical_values.detach()
                accepted_grad = grad_y.detach()
                accepted_mu = None if dual_mu is None else dual_mu.detach()

                scale = torch.zeros(
                    (optimized_y.shape[0], 1),
                    device=optimized_y.device,
                    dtype=optimized_y.dtype,
                )
                column_start = 0
                for n_components in active_ncomp:
                    column_stop = column_start + n_components
                    w = optimized_y[..., column_start:column_stop].detach()
                    g = grad_y[..., column_start:column_stop].detach()
                    g_bar = (w * g).sum(dim=-1, keepdim=True)
                    scale = torch.maximum(
                        scale,
                        (w * (g - g_bar).abs()).amax(dim=-1, keepdim=True),
                    )
                    column_start = column_stop

                calculated_eta = delta / scale.clamp_min(eps)
                eta = torch.where(
                    torch.isnan(eta), calculated_eta, torch.minimum(eta, calculated_eta),
                )
                if max_logit_step is not None:
                    max_abs_logit_step = (eta * grad_y.detach()).abs().amax(
                        dim=-1,
                        keepdim=True,
                    )
                    eta = eta * torch.clamp(
                        torch.as_tensor(
                            max_logit_step,
                            device=eta.device,
                            dtype=eta.dtype,
                        ) / max_abs_logit_step.clamp_min(eps),
                        max=1.0,
                    )
                previous_y = optimized_y.detach()
                previous_mu = None if dual_mu is None else dual_mu.detach()
                updated_y = previous_y
                updated_mu = previous_mu
                updated_eta = eta
                accepted = torch.zeros(
                    (previous_y.shape[0], 1),
                    device=previous_y.device,
                    dtype=torch.bool,
                )
                for backtrack_index in range(int(max_primal_backtracking_steps) + 1):
                    eta_try = eta * (0.5 ** backtrack_index)
                    candidate_y, candidate_mu, residual_norm = self._constrained_egd_update(
                        previous_y,
                        grad_y.detach(),
                        eta_try,
                        previous_mu,
                        sublattice_slices,
                        constraint_blocks,
                        constraint_matrix,
                        constraint_rhs,
                        n_newton_steps=n_newton_steps,
                        newton_damping=newton_damping,
                        max_dual_step=max_dual_step,
                        constraint_tol=constraint_tol,
                        max_backtracking_steps=max_backtracking_steps,
                        eps=eps,
                    )
                    newly_accepted = (~accepted) & (residual_norm <= constraint_tol)
                    updated_y = torch.where(newly_accepted, candidate_y, updated_y)
                    updated_eta = torch.where(newly_accepted, eta_try, updated_eta)
                    if candidate_mu is not None:
                        if updated_mu is None:
                            updated_mu = torch.zeros_like(candidate_mu)
                        updated_mu = torch.where(
                            newly_accepted,
                            candidate_mu,
                            updated_mu,
                        )
                    accepted = accepted | newly_accepted
                    if bool(torch.all(accepted)):
                        break

                if not bool(torch.all(accepted)):
                    print(f'[warning] Outer backtracking is happening upto maximal step: {self.phase_name}, {composition}')

                optimized_y = updated_y.detach()
                dual_mu = updated_mu
                # Retain each sample's actual feasible step, or halve its last
                # failed trial so the next iteration does not repeat that step.
                eta = torch.where(accepted, updated_eta, 0.5 * eta_try)

        # final rejection before giving out results
        optimized_y = self._expand_active_internal_dof(optimized_y, active_y_mask)
        values = self._energy_from_internal_dof(optimized_y, temperature, normalize_by_amount=True)
        final_values = values.detach()
        rejected = ~torch.isfinite(final_values) | (final_values > accepted_values)
        if bool(torch.any(rejected)):
            indices = torch.nonzero(rejected, as_tuple=True)[0]
            restored_y = self._expand_active_internal_dof(accepted_y[indices], active_y_mask)
            restored_values = self._energy_from_internal_dof(
                restored_y, temperature, normalize_by_amount=True,
            )
            optimized_y = optimized_y.index_copy(0, indices, restored_y)
            values = values.index_copy(0, indices, restored_values)
            eta = torch.where(rejected[:, None], 0.5 * eta, eta)
        if squeeze_output:
            return optimized_y.squeeze(0), eta.squeeze(0), values.squeeze(0)
        return optimized_y, eta, values


    def _active_internal_dof_mask(
        self,
        target_x: torch.Tensor,
        *,
        active_tol: float,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        element_to_index = {
            element: index
            for index, element in enumerate(self.elements)
        }
        mask_values = []
        active_ncomp = []
        for sublattice_components in self.components_on_sublattices:
            sublattice_mask = []
            for component in sublattice_components:
                is_active = (
                    component.upper() == "VA"
                    or (
                        component in element_to_index
                        and bool(target_x[element_to_index[component]] > active_tol)
                    )
                )
                sublattice_mask.append(is_active)
                mask_values.append(is_active)
            n_active = sum(sublattice_mask)
            if n_active == 0:
                raise ValueError(
                    f"Composition {dict(zip(self.elements, target_x.detach().cpu().tolist()))} "
                    f"leaves no active species on one sublattice of {self.phase_name}."
                )
            active_ncomp.append(n_active)
        return (
            torch.as_tensor(
                mask_values,
                device=target_x.device,
                dtype=torch.bool,
            ),
            tuple(active_ncomp),
        )


    @staticmethod
    def _normalize_sublattices_from_counts(
        y: torch.Tensor,
        ncomp_for_each_sublattice: Sequence[int],
    ) -> torch.Tensor:
        parts = []
        column_start = 0
        for n_components in ncomp_for_each_sublattice:
            column_stop = column_start + n_components
            sublattice_y = y[..., column_start:column_stop].clamp_min(0.0)
            total = sublattice_y.sum(dim=-1, keepdim=True)
            uniform = torch.full_like(sublattice_y, 1.0 / n_components)
            parts.append(
                torch.where(
                    total > 1.0e-12,
                    sublattice_y / total.clamp_min(1.0e-12),
                    uniform,
                )
            )
            column_start = column_stop
        return torch.cat(parts, dim=-1)


    def _expand_active_internal_dof(
        self,
        active_y: torch.Tensor,
        active_y_mask: torch.Tensor,
    ) -> torch.Tensor:
        if active_y.shape[-1] == len(self.y_names):
            return active_y
        full_y = torch.zeros(
            (*active_y.shape[:-1], len(self.y_names)),
            device=active_y.device,
            dtype=active_y.dtype,
        )
        full_y[..., active_y_mask] = active_y
        return full_y


    @staticmethod
    def _exp_gradient_update(
        w: torch.Tensor,
        centered_gradient: torch.Tensor,
        eta: torch.Tensor,
    ) -> torch.Tensor:
        exponent = -eta * centered_gradient
        exponent = exponent - exponent.amax(dim=-1, keepdim=True)
        updated = w * torch.exp(exponent)
        updated = torch.where(w > 0, updated.clamp_min(1.0e-12), 0.0)
        return updated / updated.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)


    @staticmethod
    def _normalize_sublattice_logits_from_slices(
        logits: torch.Tensor,
        sublattice_slices: Sequence[slice],
    ) -> torch.Tensor:
        return torch.cat(
            [torch.softmax(logits[..., sublattice_slice], dim=-1)
             for sublattice_slice in sublattice_slices],
            dim=-1,
        )

    @staticmethod
    def _constrained_egd_update(
        current_y: torch.Tensor,
        grad_y: torch.Tensor,
        eta: torch.Tensor,
        initial_mu: torch.Tensor | None,
        sublattice_slices: Sequence[slice],
        constraint_blocks: Sequence[torch.Tensor],
        constraint_matrix: torch.Tensor,
        constraint_rhs: torch.Tensor,
        *,
        n_newton_steps: int,
        newton_damping: float,
        max_dual_step: float,
        constraint_tol: float,
        max_backtracking_steps: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        n_constraints = constraint_matrix.shape[0]
        base_logits = current_y.clamp_min(eps).log() - eta * grad_y
        if n_constraints == 0:
            residual_norm = torch.zeros(
                (current_y.shape[0], 1),
                device=current_y.device,
                dtype=current_y.dtype,
            )
            return (
                CEF._normalize_sublattice_logits_from_slices(
                    base_logits,
                    sublattice_slices,
                ),
                None,
                residual_norm,
            )

        batch = current_y.shape[0]
        if initial_mu is None:
            mu = torch.zeros(
                (batch, n_constraints),
                device=current_y.device,
                dtype=current_y.dtype,
            )
        else:
            mu = initial_mu.detach().clone()
        eye = torch.eye(
            n_constraints,
            device=current_y.device,
            dtype=current_y.dtype,
        )

        y_mu = current_y
        for _ in range(int(n_newton_steps)):
            y_mu, residual = CEF._y_and_constraint_residual_from_dual_mu(
                base_logits,
                mu,
                sublattice_slices,
                constraint_matrix,
                constraint_rhs,
            )
            residual_norm = torch.linalg.vector_norm(
                residual,
                dim=-1,
                keepdim=True,
            ) # compute residual
            if bool(torch.all(residual_norm <= constraint_tol)):
                break

            jacobian = CEF._constraint_residual_jacobian(
                y_mu,
                sublattice_slices,
                constraint_blocks,
            )
            linear_system = jacobian - newton_damping * eye
            rhs = -residual.unsqueeze(-1)
            try:
                delta_mu = torch.linalg.solve(linear_system, rhs).squeeze(-1)
            except RuntimeError:
                delta_mu = torch.linalg.lstsq(linear_system, rhs).solution.squeeze(-1)
            delta_mu = delta_mu.clamp(-max_dual_step, max_dual_step)

            accepted = torch.zeros(
                (batch, 1),
                device=current_y.device,
                dtype=torch.bool,
            )
            step_scale = torch.ones(
                (batch, 1),
                device=current_y.device,
                dtype=current_y.dtype,
            )
            best_mu = mu
            best_y = y_mu
            best_norm = residual_norm
            for _ in range(int(max_backtracking_steps)):
                trial_mu = mu + step_scale * delta_mu
                trial_y, trial_residual = CEF._y_and_constraint_residual_from_dual_mu(
                    base_logits,
                    trial_mu,
                    sublattice_slices,
                    constraint_matrix,
                    constraint_rhs,
                )
                trial_norm = torch.linalg.vector_norm(
                    trial_residual,
                    dim=-1,
                    keepdim=True,
                )
                accept = (~accepted) & (
                    (trial_norm < best_norm)
                    | (trial_norm <= constraint_tol)
                )
                best_mu = torch.where(accept, trial_mu, best_mu)
                best_y = torch.where(accept, trial_y, best_y)
                best_norm = torch.where(accept, trial_norm, best_norm)
                accepted = accepted | accept
                if bool(torch.all(accepted)):
                    break
                step_scale = torch.where(
                    accepted,
                    step_scale,
                    0.5 * step_scale,
                )

            mu = best_mu
            y_mu = best_y

        final_residual = y_mu @ constraint_matrix.mT - constraint_rhs
        final_residual_norm = torch.linalg.vector_norm(
            final_residual,
            dim=-1,
            keepdim=True,
        )
        return y_mu, mu, final_residual_norm


    @staticmethod
    def _y_and_constraint_residual_from_dual_mu(
        base_logits: torch.Tensor,
        dual_mu: torch.Tensor,
        sublattice_slices: Sequence[slice],
        constraint_matrix: torch.Tensor,
        constraint_rhs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = base_logits - dual_mu @ constraint_matrix
        candidate_y = CEF._normalize_sublattice_logits_from_slices(
            logits,
            sublattice_slices,
        )
        candidate_residual = candidate_y @ constraint_matrix.mT - constraint_rhs
        return candidate_y, candidate_residual


    @staticmethod
    def _constraint_residual_jacobian(
        y: torch.Tensor,
        sublattice_slices: Sequence[slice],
        constraint_blocks: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        batch = y.shape[0]
        n_constraints = constraint_blocks[0].shape[0]
        jacobian = torch.zeros(
            (batch, n_constraints, n_constraints),
            device=y.device,
            dtype=y.dtype,
        )
        for sublattice_slice, local_a in zip(
            sublattice_slices,
            constraint_blocks,
            strict=True,
        ):
            w = y[..., sublattice_slice]
            mean_a = w @ local_a.mT
            second_moment = torch.einsum(
                "bi,ai,ci->bac",
                w,
                local_a,
                local_a,
            )
            jacobian = jacobian + (
                mean_a[:, :, None] * mean_a[:, None, :]
                - second_moment
            )
        return jacobian


    # Scipy solver #########################

    def grand_potential_per_molar_atom_by_scipy(self,
        mu: Mapping[str, float],
        temperature: float,
        *,
        n_samples_to_optimize: int = 8,
        max_iter: int = 300,
        tol: float = 1.0e-5
    ) -> torch.Tensor:
        """solve the grand potential using scipy."""
        from scipy.optimize import minimize

        temperature = scalar_temperature(temperature)
        active_mask, active_ncomp = self._grand_potential_active_layout(mu.keys())
        mu = get_tensor_mu({element: mu.get(element, 0.0) for element in self.elements},
                           self.elements)
        reduced_dim = sum(n - 1 for n in active_ncomp)

        if reduced_dim == 0:
            y = self._expand_active_internal_dof(
                self.multi_for_each_y.new_ones(sum(active_ncomp)), active_mask,
            )
            return self._grand_potential_from_internal_dof(y, mu, temperature)

        def tensor_from_numpy(
            logits_np: np.ndarray,
            *,
            requires_grad: bool,
        ) -> torch.Tensor:
            logits = torch.as_tensor(
                logits_np,
                device=DEFAULT_DEVICE,
                dtype=DEFAULT_TYPE,
            )
            logits = logits.detach()
            if requires_grad:
                logits = logits.requires_grad_(True)
            return logits

        def objective(logits_np: np.ndarray) -> tuple[float, np.ndarray]:
            with torch.enable_grad():
                logits = tensor_from_numpy(logits_np, requires_grad=True)
                y = self._expand_active_internal_dof(
                    self._internal_dof_from_reduced_logits(logits, active_ncomp), active_mask,
                )
                value = self._grand_potential_from_internal_dof(
                    y,
                    mu.detach(),
                    temperature,
                ).reshape(())
                grad = torch.autograd.grad(value, logits)[0]
            return (
                float(value.detach().cpu()),
                grad.detach().cpu().numpy(),
            )

        sampled_y = multi_simplex_samples_dirichlet(
            active_ncomp,
            max(
                reduced_dim
                * self.config.grand_potential_n_dirichlet_samples_per_dof,
                1,
            ),
        )
        with torch.no_grad():
            sampled_values = self._grand_potential_from_internal_dof(
                self._expand_active_internal_dof(sampled_y, active_mask),
                mu.detach(),
                temperature,
            )
            n_starts = min(n_samples_to_optimize, sampled_y.shape[0])
            start_indices = torch.topk(
                sampled_values,
                k=n_starts,
                largest=False,
            ).indices
            starts = self._reduced_logits_from_internal_dof(
                sampled_y[start_indices], active_ncomp,
            )
            starts = torch.cat([
                torch.zeros(
                    (1, reduced_dim),
                    device=DEFAULT_DEVICE,
                    dtype=DEFAULT_TYPE,
                ),
                starts,
            ], dim=0)

        best_result = None
        best_value = float("inf")
        for start in starts:
            result = minimize(
                objective,
                start.detach().cpu().numpy(),
                method="BFGS",
                jac=True,
                options={
                    "gtol": tol,
                    "maxiter": max_iter,
                    "disp": False,
                },
            )
            value = float(result.fun)
            if value < best_value:
                best_value = value
                best_result = result

        if best_result is None:
            raise RuntimeError(
                f"SciPy grand-potential minimization failed for {self.phase_name}: "
                "no starts were generated."
            )

        logits = tensor_from_numpy(best_result.x, requires_grad=False)
        y = self._expand_active_internal_dof(
            self._internal_dof_from_reduced_logits(logits, active_ncomp), active_mask,
        )
        return self._grand_potential_from_internal_dof(y, mu, temperature)


    def gibbs_energy_per_molar_atom_by_scipy(self,
        comp: Mapping[str, float],
        temperature: float,
        *,
        max_iter: int = 300,
        tol: float = 1.0e-5
    ):
        """constrained minimization"""
        from scipy.optimize import minimize
        temperature = scalar_temperature(temperature)
        target_x = normalize_and_order_composition(comp, self.elements)

        if target_x.ndim < 1 or target_x.shape[-1] != len(self.elements):
            raise ValueError(
                "SciPy constrained CEF minimization expects compositions with "
                f"trailing dimension {len(self.elements)}; got shape "
                f"{tuple(target_x.shape)}."
            )

        batch_shape = target_x.shape[:-1]
        flat_target_x = target_x.reshape(-1, len(self.elements))
        n_constraints = max(len(self.elements) - 1, 0)

        def tensor_from_numpy(
            logits_np: np.ndarray,
            *,
            requires_grad: bool,
        ) -> torch.Tensor:
            logits = torch.as_tensor(
                logits_np,
                device=DEFAULT_DEVICE,
                dtype=DEFAULT_TYPE,
            )
            logits = logits.detach()
            if requires_grad:
                logits = logits.requires_grad_(True)
            return logits

        def solve_one(single_target_x: torch.Tensor) -> torch.Tensor:
            single_target_x = single_target_x.detach()
            initial_logits = self._reduced_initial_logits_from_composition(
                single_target_x
            )
            x0 = initial_logits.detach().cpu().numpy()
            objective_scale = torch.clamp(
                torch.abs(R * temperature),
                min=1.0,
            )

            def objective(logits_np: np.ndarray) -> tuple[float, np.ndarray]:
                with torch.enable_grad():
                    logits = tensor_from_numpy(logits_np, requires_grad=True)
                    y = self._internal_dof_from_reduced_logits(logits)
                    value = self._energy_from_internal_dof(
                        y,
                        temperature,
                        normalize_by_amount=True
                    ).reshape(()) / objective_scale
                    grad = torch.autograd.grad(value, logits)[0]
                return (
                    float(value.detach().cpu()),
                    grad.detach().cpu().numpy(),
                )

            def constraint_value(logits_np: np.ndarray) -> np.ndarray:
                if n_constraints == 0:
                    return np.empty(0, dtype=float)
                logits = tensor_from_numpy(logits_np, requires_grad=False)
                y = self._internal_dof_from_reduced_logits(logits)
                x = self._composition_from_internal_dof(y)
                residual = (
                    x[:n_constraints]
                    - single_target_x[:n_constraints]
                )
                return residual.detach().cpu().numpy()

            def constraint_jacobian(logits_np: np.ndarray) -> np.ndarray:
                if n_constraints == 0:
                    return np.empty((0, len(logits_np)), dtype=float)
                with torch.enable_grad():
                    logits = tensor_from_numpy(logits_np, requires_grad=True)
                    y = self._internal_dof_from_reduced_logits(logits)
                    x = self._composition_from_internal_dof(y)
                    residual = (
                        x[:n_constraints]
                        - single_target_x[:n_constraints]
                    )
                    rows = []
                    for index in range(n_constraints):
                        grad = torch.autograd.grad(
                            residual[index],
                            logits,
                            retain_graph=index < n_constraints - 1,
                        )[0]
                        rows.append(grad.detach().cpu().numpy())
                return np.stack(rows, axis=0)

            constraints = []
            if n_constraints:
                constraints.append({
                    "type": "eq",
                    "fun": constraint_value,
                    "jac": constraint_jacobian,
                })

            result = minimize(
                objective,
                x0,
                method="SLSQP",
                jac=True,
                constraints=constraints,
                options={
                    "ftol": tol,
                    "maxiter": max_iter,
                    "disp": False,
                },
            )
            logits = tensor_from_numpy(result.x, requires_grad=False)
            y = self._internal_dof_from_reduced_logits(logits)
            x = self._composition_from_internal_dof(y)
            residual = torch.max(torch.abs(x - single_target_x)).item()
            if not result.success and residual > 10.0 * tol:
                raise RuntimeError(
                    f"SciPy constrained CEF minimization failed for "
                    f"{self.phase_name}: {result.message}; max composition "
                    f"residual={residual:.3e}."
                )
            return self._energy_from_internal_dof(
                y,
                temperature,
                normalize_by_amount=True
            )

        values = [solve_one(single_target_x) for single_target_x in flat_target_x]
        return torch.stack(values, dim=0).reshape(batch_shape)


    def _internal_dof_from_reduced_logits(
        self,
        reduced_logits: torch.Tensor,
        ncomp_for_each_sublattice: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Return site fractions from logits with one reference per sublattice."""
        reduced_logits = torch.as_tensor(
            reduced_logits,
            device=DEFAULT_DEVICE,
            dtype=DEFAULT_TYPE,
        )
        parts = []
        column_start = 0
        counts = (self.ncomp_for_each_sublattice if ncomp_for_each_sublattice is None
                  else ncomp_for_each_sublattice)
        for n_components in counts:
            if n_components == 1:
                parts.append(
                    torch.ones(
                        (*reduced_logits.shape[:-1], 1),
                        device=reduced_logits.device,
                        dtype=reduced_logits.dtype,
                    )
                )
                continue
            column_stop = column_start + n_components - 1
            sublattice_logits = reduced_logits[..., column_start:column_stop]
            reference = torch.zeros(
                (*reduced_logits.shape[:-1], 1),
                device=reduced_logits.device,
                dtype=reduced_logits.dtype,
            )
            parts.append(
                torch.softmax(
                    torch.cat([sublattice_logits, reference], dim=-1),
                    dim=-1,
                )
            )
            column_start = column_stop
        return torch.cat(parts, dim=-1)


    def _reduced_logits_from_internal_dof(
        self,
        y: torch.Tensor,
        ncomp_for_each_sublattice: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Return reduced logits whose reference component is last per sublattice."""
        y = torch.as_tensor(y, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
        parts = []
        column_start = 0
        counts = (self.ncomp_for_each_sublattice if ncomp_for_each_sublattice is None
                  else ncomp_for_each_sublattice)
        for n_components in counts:
            column_stop = column_start + n_components
            if n_components > 1:
                sublattice_y = y[..., column_start:column_stop].clamp_min(1.0e-12)
                parts.append(
                    sublattice_y[..., :-1].log()
                    - sublattice_y[..., -1:].log()
                )
            column_start = column_stop
        if not parts:
            return torch.empty(
                (*y.shape[:-1], 0),
                device=y.device,
                dtype=y.dtype,
            )
        return torch.cat(parts, dim=-1)


    def _initial_logits_from_composition(self, target_x: torch.Tensor) -> torch.Tensor:
        target_x = torch.as_tensor(target_x, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
        element_to_index = {
            element: index
            for index, element in enumerate(self.elements)
        }
        initial_parts = []
        for sublattice_components in self.components_on_sublattices:
            weights = []
            for component in sublattice_components:
                if component.upper() == "VA":
                    weights.append(
                        torch.full(
                            target_x.shape[:-1],
                            1.0e-6,
                            device=target_x.device,
                            dtype=target_x.dtype,
                        )
                    )
                elif component in element_to_index:
                    weights.append(target_x[..., element_to_index[component]])
                else:
                    weights.append(
                        torch.zeros(
                            target_x.shape[:-1],
                            device=target_x.device,
                            dtype=target_x.dtype,
                        )
                    )

            sublattice_y = torch.stack(weights, dim=-1)
            total = sublattice_y.sum(dim=-1, keepdim=True)
            uniform = torch.full_like(
                sublattice_y,
                1.0 / len(sublattice_components),
            )
            sublattice_y = torch.where(
                total > 1.0e-12,
                sublattice_y / total.clamp_min(1.0e-12),
                uniform,
            )
            initial_parts.append(sublattice_y)
        return torch.cat(initial_parts, dim=-1).clamp_min(1.0e-12).log()


    def _reduced_initial_logits_from_composition(
        self,
        target_x: torch.Tensor,
    ) -> torch.Tensor:
        full_logits = self._initial_logits_from_composition(target_x)
        return self._reduced_logits_from_internal_dof(
            self._internal_dof_from_logits(full_logits)
        )


    def _internal_dof_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits = torch.as_tensor(logits, device=DEFAULT_DEVICE, dtype=DEFAULT_TYPE)
        parts = []
        column_start = 0
        for n_components in self.ncomp_for_each_sublattice:
            column_stop = column_start + n_components
            parts.append(torch.softmax(logits[..., column_start:column_stop], dim=-1))
            column_start = column_stop
        return torch.cat(parts, dim=-1)
