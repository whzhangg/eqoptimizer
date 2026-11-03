from collections.abc import Mapping
from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass
class GrandPotentialResult:
    """Molar grand potential and composition pooled with the same weights."""
    phi: Tensor
    composition: Mapping[str, Tensor]


@dataclass
class SampledPhaseSurface:
    """Molar energies and atomic compositions at fixed internal coordinates.

    Rows of ``compositions`` correspond to ``energies``; columns follow
    ``elements``. Energies may retain their model graph for training. A frozen
    surface for initialization can be obtained with ``detached()``.
    """
    energies: Tensor
    compositions: Tensor
    elements: tuple[str, ...]


    def detached(self) -> "SampledPhaseSurface":
        return SampledPhaseSurface(self.energies.detach(), self.compositions.detach(), self.elements)


    def grand_potentials(self, mu: Mapping[str, float | Tensor]) -> Tensor:
        chemical_potentials = torch.stack([
            torch.as_tensor(mu.get(element, 0.0), device=self.energies.device,
                            dtype=self.energies.dtype)
            for element in self.elements
        ])
        return self.energies - self.compositions @ chemical_potentials


    def evaluate_grand_potential(
        self,
        mu: Mapping[str, float | Tensor],
        *,
        use_softmin: bool = True,
        tau: float | None = None,
    ) -> GrandPotentialResult:
        values = self.grand_potentials(mu)
        if use_softmin:
            if tau is None:
                tau = 1.0 if values.numel() == 1 else 1.0 / math.log(values.numel())
            logits = -values / tau
            phi = -tau * torch.logsumexp(logits, dim=0)
            composition = torch.softmax(logits, dim=0) @ self.compositions
        else:
            index = values.argmin()
            phi = values[index]
            composition = self.compositions[index]
        return GrandPotentialResult(
            phi, {element: composition[index] for index, element in enumerate(self.elements)},
        )
