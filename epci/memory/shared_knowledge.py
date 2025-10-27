from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from memory.belief_map import BeliefMap


Pos = Tuple[int, int]


@dataclass
class SharedKnowledge:
    """Lightweight shared memory bus for multi-agent knowledge sharing.

    - Stores globally shareable, persistent facts: door location, key locations, key pickup flags,
      and a set of seen hazards (hazards move; we track only 'ever seen' for knowledge sharing).
    - Each Agent can publish discoveries from its `BeliefMap` and merge the shared facts into its
      own belief before planning.
    """
    width: int
    height: int
    num_keys: int
    door: Optional[Pos] = None
    keys: List[Optional[Pos]] = field(default_factory=list)
    collected: List[bool] = field(default_factory=list)
    seen_hazards: Set[Pos] = field(default_factory=set)

    def __post_init__(self):
        if not self.keys:
            self.keys = [None] * int(self.num_keys)
        if not self.collected:
            self.collected = [False] * int(self.num_keys)

    # ---- Publish from a single agent's local belief ----
    def publish_from_belief(self, belief: BeliefMap):
        # Door discovery
        if belief.door is not None:
            self.door = belief.door
        # Keys: record any known locations for uncollected keys
        for i in range(self.num_keys):
            if i < len(belief.collected) and belief.collected[i]:
                self.collected[i] = True
                self.keys[i] = None
            else:
                kpos = belief.keys[i] if i < len(belief.keys) else None
                if kpos is not None:
                    self.keys[i] = kpos
        # Hazards: accumulate seen hazards (not necessarily current)
        self.seen_hazards |= set(belief.seen_hazards)

    def publish_key_pickup(self, key_index: int):
        if 0 <= key_index < self.num_keys:
            self.collected[key_index] = True
            self.keys[key_index] = None

    # ---- Merge into an agent's local belief ----
    def merge_into(self, belief: BeliefMap):
        # Door
        if self.door is not None:
            belief.door = self.door
        # Keys and collected flags
        K = min(self.num_keys, len(belief.collected))
        for i in range(K):
            if self.collected[i]:
                belief.collected[i] = True
                belief.keys[i] = None
            else:
                if self.keys[i] is not None:
                    belief.keys[i] = self.keys[i]
        # Hazards (ever seen). Do not overwrite current_hazards, only enrich seen_hazards.
        belief.seen_hazards |= set(self.seen_hazards)

