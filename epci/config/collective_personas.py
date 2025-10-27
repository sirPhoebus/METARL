from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class PersonaSpec:
    identifier: str
    profession: str
    traits: List[str]
    values: List[str]
    strategy_hint: str

    def symbol_sequence(self, include_tom: bool = False) -> List[str]:
        tokens: List[str] = []
        tokens.append(self.identifier.upper())
        tokens.extend(self.profession.upper().split())
        for item in self.traits:
            tokens.extend(item.upper().split())
        for item in self.values:
            tokens.extend(item.upper().split())
        tokens.extend(self.strategy_hint.upper().replace('-', ' ').split())
        if include_tom:
            tokens.extend(TOM_TOKENS)
        return tokens


PERSONA_LIBRARY: List[PersonaSpec] = [
    PersonaSpec(
        identifier="Navigator",
        profession="Systems Cartographer",
        traits=["methodical", "risk-aware", "pattern-seeking"],
        values=["clarity", "cooperation"],
        strategy_hint="probe-mid adjust-by-feedback",
    ),
    PersonaSpec(
        identifier="Sentinel",
        profession="Adaptive Forecaster",
        traits=["vigilant", "skeptical", "deliberate"],
        values=["stability", "shared-goals"],
        strategy_hint="stabilize-edge cases-and-balance swarm",
    ),
    PersonaSpec(
        identifier="Catalyst",
        profession="Collective Strategist",
        traits=["inventive", "imaginative", "opportunistic"],
        values=["exploration", "synergy"],
        strategy_hint="diversify-actions amplify-team-signal",
    ),
]

TOM_TOKENS: List[str] = [
    "CONSIDER",
    "OTHER",
    "AGENTS",
    "ADAPT",
    "COMPLEMENT",
    "ALIGN",
]


def get_persona(index: int) -> PersonaSpec:
    if not PERSONA_LIBRARY:
        raise IndexError("persona library is empty")
    wrapped = index % len(PERSONA_LIBRARY)
    return PERSONA_LIBRARY[wrapped]


def persona_sequence(index: int, include_tom: bool = False) -> List[str]:
    spec = get_persona(index)
    return spec.symbol_sequence(include_tom=include_tom)
