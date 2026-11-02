import dataclasses
from collections.abc import Set, Sequence, Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models.system_abc import ThermodynamicSystem


@dataclasses.dataclass(frozen=True)
class PhaseID:
    """maybe captialize everything here?"""
    name: str
    elements: tuple[str, ...]
    prototype_name: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "elements", tuple(sorted(self.elements)))


    def __repr__(self):
        system = '-'.join(self.elements)
        postfix = f'({self.prototype_name})' if self.prototype_name else ''
        return f'{system}:{self.name}{postfix}'


def get_chemical_system(phases: Sequence[PhaseID]) -> Set[str]:
    ele = set()
    for phase in phases:
        ele.update(phase.elements)
    return ele
    

@dataclasses.dataclass
class PhaseEquilibrium:
    phases: Sequence[PhaseID]
    phase_compositions: Sequence[Mapping[str, float] | None] # ordered as phases
    temperature: float
    active_composition_tol = 1.0e-8


    @property
    def active_elements(self) -> Set[str]:
        """Infer the allowed elements, retaining the full system if any composition is unknown."""
        if any(comp is None for comp in self.phase_compositions):
            return get_chemical_system(self.phases)
        return {
            element
            for comp in self.phase_compositions
            for element, value in comp.items()
            if element.upper() != "VA" and value > self.active_composition_tol
        }


    @property
    def chemical_system(self) -> Set[str]:
        return self.active_elements
    

    def __repr__(self) -> str:
        s = '-'.join(sorted(self.active_elements))
        s+= f': T = {self.temperature:g}, '
        parts = []
        for phase, composition in zip(self.phases, self.phase_compositions):
            if composition is None:
                p = f'{phase.name}(unknown)'
            else:
                sorted_ele = sorted(list(composition.keys()))
                p = f'{phase.name}('
                p+= ','.join([f'x_{ele}={composition[ele]:.3f}' for ele in sorted_ele])
                p+= ')'
            parts.append(p)
        
        s += ' = '.join(parts)
        return s
    

    def get_competing_phases(self, system: "ThermodynamicSystem") -> Sequence[PhaseID]:
        return system.get_competing_phases(self.active_elements)
