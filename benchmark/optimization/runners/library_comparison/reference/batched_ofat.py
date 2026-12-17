"""BatchedOFAT from the 100-seed B-H/Suzuki reference worker."""
import random

class BatchedOFAT:
    """Finite-table, delayed-feedback adapter of OFATSimulator's traversal/rank escape.

    Sweeps that span a batch retain their fixed anchor. When a sweep ends inside
    a batch, the next sweep begins at the last committed state; decisions for
    all completed sweeps are applied in order only after the full batch returns.
    No unknown response is read, including for previously traversed conditions.
    """
    def __init__(self, conditions, seed, observed, values):
        self.conditions = [tuple(x) for x in conditions]
        self.lookup = {x: i for i, x in enumerate(self.conditions)}
        self.levels = [list(dict.fromkeys(row[j] for row in self.conditions)) for j in range(len(self.conditions[0]))]
        self.order = list(range(len(self.levels)))
        random.Random(seed).shuffle(self.order)
        self.state = list(self.conditions[observed[int(values.argmax())]])
        self.best = self.state[:]
        self.best_value = float(values.max())
        self.rank = [0] * len(self.levels)
        self.cursor = 0
        self.queue = []
        self.active = None
        self.completed = []
        self.pass_best = self.best_value
        self.pass_changed = False
        self.pass_proposed = 0

    def ask(self, count, observed):
        unavailable = set(observed)
        proposals = []
        guard = 0
        stalled_sweeps = 0
        while len(proposals) < count:
            guard += 1
            if guard > 100000:
                raise RuntimeError('OFAT traversal stalled before budget; no fabricated completion')
            if self.active is None:
                factor = self.order[self.cursor % len(self.order)]
                self.cursor += 1
                anchor = self.state[:]
                sweep = []
                for level in self.levels[factor]:
                    condition = anchor[:]
                    condition[factor] = level
                    idx = self.lookup.get(tuple(condition))
                    if idx is not None:
                        sweep.append(idx)
                self.active = (factor, sweep)
                self.queue = [i for i in sweep if i not in unavailable]
                stalled_sweeps = stalled_sweeps + 1 if not self.queue else 0
            while self.queue and len(proposals) < count:
                idx = self.queue.pop(0)
                if idx not in unavailable:
                    proposals.append(idx)
                    unavailable.add(idx)
                    self.pass_proposed += 1
            if not self.queue:
                if self.active not in self.completed:
                    self.completed.append(self.active)
                self.active = None
                # Fully known sweeps can be ranked immediately using old observations.
                if all(i in observed for i in self.completed[-1][1]):
                    self._apply(observed)
                elif len(proposals) == count:
                    break
                if stalled_sweeps >= len(self.order):
                    self._rank_escape(observed, unavailable)
                    stalled_sweeps = 0
        return proposals

    def _rank_escape(self, observed, unavailable):
        # A batch may have pending results in every local sweep. Advance the
        # existing ranked escape using completed results only, without waiting
        # for (or inventing) within-batch feedback. Mixed-radix rank order is
        # deterministic; all moves remain OFAT traversals from an actual anchor.
        ranked_levels = []
        for factor, levels in enumerate(self.levels):
            scores = []
            for j, level in enumerate(levels):
                candidate = self.best[:]
                candidate[factor] = level
                idx = self.lookup.get(tuple(candidate))
                scores.append((observed.get(idx, float('-inf')), j, level))
            ranked_levels.append([x[2] for x in sorted(scores, key=lambda x: (-x[0], x[1]))])
        total = 1
        for levels in ranked_levels:
            total *= len(levels)
        for _ in range(total):
            self.escape_counter = (getattr(self, 'escape_counter', 0) + 1) % total
            number = self.escape_counter
            anchor = self.best[:]
            for factor in self.order:
                digit = number % len(ranked_levels[factor])
                number //= len(ranked_levels[factor])
                anchor[factor] = ranked_levels[factor][digit]
            if tuple(anchor) not in self.lookup:
                continue
            for factor in self.order:
                for level in self.levels[factor]:
                    candidate = anchor[:]
                    candidate[factor] = level
                    idx = self.lookup.get(tuple(candidate))
                    if idx is not None and idx not in unavailable:
                        self.state = anchor
                        self.rank = [0] * len(self.levels)
                        return
        raise RuntimeError('OFAT has no unused real condition remaining')

    def _apply(self, observed):
        remaining = []
        for factor, sweep in self.completed:
            if any(i not in observed for i in sweep):
                remaining.append((factor, sweep))
                continue
            ranking = sorted(sweep, key=lambda i: -observed[i])
            if ranking:
                idx = ranking[self.rank[factor] % len(ranking)]
                value = self.conditions[idx][factor]
                self.pass_changed |= self.state[factor] != value
                self.state[factor] = value
                best = max(sweep, key=lambda i: observed[i])
                if observed[best] > self.best_value:
                    self.best_value = observed[best]
                    self.best = list(self.conditions[best])
                    self.escape_counter = 0
        self.completed = remaining
        if self.active is None and not self.completed and self.cursor % len(self.order) == 0:
            if self.best_value > self.pass_best:
                self.rank = [0] * len(self.levels)
            elif not self.pass_changed or self.pass_proposed == 0:
                self.state = self.best[:]
                escaped = False
                for j, factor in enumerate(self.order):
                    if self.rank[factor] + 1 < len(self.levels[factor]):
                        self.rank[factor] += 1
                        for f in self.order[j + 1:]:
                            self.rank[f] = 0
                        escaped = True
                        break
                if not escaped:
                    raise RuntimeError('Native OFAT rank traversal exhausted before experiment budget')
            self.pass_best = self.best_value
            self.pass_changed = False
            self.pass_proposed = 0

    def tell(self, observed):
        self._apply(observed)
