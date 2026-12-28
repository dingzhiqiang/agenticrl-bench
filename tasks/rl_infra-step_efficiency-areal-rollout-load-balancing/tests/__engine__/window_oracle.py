"""Enumerate legal lane schedules and replay their execution from observed events."""

from collections import defaultdict
from itertools import combinations_with_replacement, permutations


def orders(ready, m):
    # A flattened partial permutation and m-1 dividers recover each
    # collection of ordered queues exactly once, including empty lanes.
    for length in range(len(ready) + 1):
        for cuts in combinations_with_replacement(range(length + 1), m - 1):
            boundaries = (0, *cuts, length)
            for flat in permutations(ready, length):
                yield tuple(flat[boundaries[k] : boundaries[k + 1]] for k in range(m))


def outcomes(w, root_only=None, clairvoyant=False):
    """Map each feasible root action to its best weighted continuation."""
    agents = w["agents"]
    members = defaultdict(set)
    initial_versions = defaultdict(set)
    for s, (name, *_) in agents.items():
        members[name].add(s)
    for s, _, ok, versions in w["history"]:
        if ok:
            initial_versions[agents[s][0]].update(versions)

    def replay(stages, log):
        owners = {s: a[1] for s, a in agents.items()}
        history = {s: list(stamps) for s, stamps in initial_versions.items()}
        done = {}
        consumed = set()
        pending = defaultdict(list)
        for pos, item in enumerate(stages):
            for s, turn in item["arrivals"].items():
                pending[s].append((pos, turn))
        observed = []
        served = fee = moved = 0
        issued = w["issued"]
        clock = 0
        previous = w["version"]
        cache = [dict.fromkeys(lane) for lane in w["cache"]]
        for j, lanes in enumerate(log):
            e = stages[j]
            version = e["v"]
            if previous != version:
                cache = [{} for _ in cache]
            previous = version

            starts = 0
            for k, lane in enumerate(lanes):
                for s in lane:
                    prev = owners[s]
                    if prev is None:
                        starts += 1
                    elif prev != k:
                        moved += 1
                        cache[prev].pop(s, None)
                    owners[s] = k
            if moved > w["budget"] or starts > max(
                0, (version + w["lag"] + 1) * w["batch"] - issued - e["pending"]
            ):
                return None
            issued += starts
            for k, lane in enumerate(lanes):
                time = e["busy"][k]
                resident = cache[k]
                for s in lane:
                    group, _, size, fees = agents[s]
                    release, (work, terminal) = pending[s].pop(0)
                    assert release <= j
                    observed.append((s, work, terminal))
                    pending[s] = [
                        (when + j - release, task) for when, task in pending[s]
                    ]
                    served += 1
                    if s not in resident:
                        work += fees[k]
                        fee += fees[k]
                    rate = w["rate"][k]
                    time += -(-work // rate)
                    if time > e["width"]:
                        return None
                    resident.pop(s, None)
                    if size <= w["memory"][k]:
                        resident[s] = None
                        while sum(agents[key][2] for key in resident) > w["memory"][k]:
                            resident.pop(next(iter(resident)))
                    history.setdefault(group, []).append(version)
                    if terminal:
                        done[s] = clock + time
            clock += e["width"]
            if e["consume"]:
                for g, sessions in members.items():
                    if (
                        sessions <= done.keys()
                        and version - min(history[g]) <= w["lag"]
                    ):
                        consumed.add(g)
        if len(log) == len(stages):
            delay = sum(
                max(done[s] for s in sessions) if g in consumed else clock + 1
                for g, sessions in members.items()
            )
            return len(consumed), -delay, served, -fee, -moved
        event = stages[len(log)]
        available = tuple(
            sorted(
                s for s, queue in pending.items() if queue and queue[0][0] <= len(log)
            )
        )
        return (
            tuple(observed),
            event["v"],
            event["width"],
            event["consume"],
            event["pending"],
            tuple(event["busy"]),
            available,
        )

    def evaluate(rows, log):
        options = {}
        ready = replay(rows[0][1], log)[-1]
        for lanes in orders(ready, len(w["rate"])):
            if not log and root_only is not None and lanes != root_only:
                continue
            prefix = log + [lanes]
            parts = defaultdict(list)
            total = [0] * 5
            for number, (weight, path) in enumerate(rows):
                result = replay(path, prefix)
                if result is None:
                    break
                if len(prefix) == len(path):
                    for i, value in enumerate(result):
                        total[i] += weight * value
                else:
                    parts[number if clairvoyant else result].append((weight, path))
            else:
                for part in parts.values():
                    future = max(evaluate(part, prefix).values())
                    for i, value in enumerate(future):
                        total[i] += value
                options[lanes] = tuple(total)
        return options

    return evaluate(w["paths"], [])
