"""Finite shuffled question queue. Only overflow questions may be replayed."""
from collections import deque
import random


def generation_batch_size(target_groups, collected_groups, generated_groups,
                          initial_batch_size=200, alignment=8):
    """Size the next submission using this update's cumulative mixed rate.

    Reserve ten percentage points of headroom. At rates <= 10%, submit
    another initial-sized batch instead. Integer arithmetic avoids rounding
    an exact aligned boundary up by an extra batch unit.
    """
    if initial_batch_size <= 0 or alignment <= 0:
        raise ValueError('Initial batch size and alignment must be positive')
    if not 0 <= collected_groups <= generated_groups:
        raise ValueError('Mixed groups must be between zero and generated groups')
    missing = target_groups - collected_groups
    if missing <= 0:
        return 0
    rate_numerator = 10 * collected_groups - generated_groups
    if generated_groups == 0 or rate_numerator <= 0:
        return ((initial_batch_size + alignment - 1) // alignment) * alignment
    numerator = missing * 10 * generated_groups
    denominator = rate_numerator * alignment
    return ((numerator + denominator - 1) // denominator) * alignment


class SinglePassQueue:
    def __init__(self, size, seed):
        indices = list(range(size))
        random.Random(seed).shuffle(indices)
        self.pending = deque(indices)
        self.size = size
        self.generated = self.returned = self.dropped_tail = self.dropped_mixed = 0
        self.mixed = self.generation_calls = 0

    def take(self, count):
        if len(self.pending) < count:
            self.dropped_tail += len(self.pending)
            self.pending.clear()
            return None
        indices = [self.pending.popleft() for _ in range(count)]
        self.generated += len(indices)
        self.generation_calls += 1
        return indices

    def put_back(self, indices):
        self.pending.extendleft(reversed(indices))
        self.returned += len(indices)

    def state_dict(self):
        return {**self.__dict__, 'pending': list(self.pending)}

    def load_state_dict(self, state):
        if state['size'] != self.size:
            raise ValueError('Single-pass pool size changed across recovery')
        self.__dict__.update(state)
        self.pending = deque(state['pending'])
