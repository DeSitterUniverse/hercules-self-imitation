"""Population of exact emulator branches and a cross-encounter experience model."""

from __future__ import annotations

import json
import random
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

import cv2

from ..sim import Game, Paths
from ..verify import check_files
from .ending import card
from .moves import DOWN, JUMP, L1, LEFT, PUNCH, R1, RIGHT, SWORD, UP, Move, movements, sample
from .world import measure, new_game


class FrameLimitReached(Exception):
    """A whole search action would exceed the remaining frame budget."""


class FrameBudget:
    """Count pad frames across all workers, independent of snapshot restores."""

    def __init__(self, limit=None):
        self.limit = limit
        self.used = 0
        self.lock = Lock()
        self.exhausted = False

    def reserve(self, frames):
        with self.lock:
            if self.exhausted or self.limit is not None and self.used + frames > self.limit:
                self.exhausted = True
                raise FrameLimitReached
            self.used += frames


class SearchGame(Game):
    def __init__(self, paths, budget):
        super().__init__(paths, boot=True)
        self.budget = budget

    def step(self, action, render=True):
        # Game checks the returned frame against the entire action duration.
        # Unattempted moves after a failed trial never reach this boundary.
        self.budget.reserve(sum(n for _, n in action))
        return super().step(action, render)


def context(w):
    o = w.nearby
    if o and abs(o.x - w.x) < 320:
        return (o.kind, (o.x - w.x) // 40, (o.y - w.y) // 40, (o.z - w.z) // 48)
    return (0, 0, 0, 0)


class Experience:
    def __init__(self):
        self.returns = Counter()
        self.n = Counter()

    def add(self, key, move, reward):
        if move.key == "pulse" or move.frames > 300:
            # Score-screen inputs do not transfer to movement or combat.
            return
        self.returns[key, move] += reward
        self.n[key, move] += 1

    def recall(self, key):
        values = Counter()
        for (k, move), score in self.returns.items():
            if k[0] != key[0]:
                continue
            delta = sum(abs(x - y) for x, y in zip(k, key, strict=True))
            if delta <= 5:
                values[move] += score / (0.5 + self.n[k, move]) / (1 + delta)
        return [m for m, value in values.most_common(3) if value > 0]


def candidates(w, rng, brain, n, stuck):
    o = w.nearby
    near = o and abs(o.x - w.x) < 260
    d = LEFT if near and o.x < w.x else RIGHT
    skills = brain.recall(context(w))
    basis = movements(rng, d)
    if near:
        rng.shuffle(basis)
        basis = [
            Move("move", SWORD, rng.choice([38, 72])),
            Move("jump", RIGHT, rng.choice([44, 72])),
            Move("button", SWORD, 36),
            Move("fly", 0, 32, rng.choice([6, 12, 18])),
            Move("attack", d, 24),
            Move("rise", d, 32, rng.choice([8, 14, 22, 30])),
        ] + basis
    if stuck:
        basis += [
            Move("charge", 0, 192),
            Move("button", PUNCH, 32),
            Move("jump", 0, 44),
            Move("button", L1, 24),
            Move("button", R1, 24),
            Move("move", UP, 96),
            Move("move", DOWN, 96),
            Move("slam", d, 52, rng.choice([20, 36])),
            Move("move", PUNCH, 58),
        ]
        rng.shuffle(basis)
    choices = list(dict.fromkeys(skills[:2] + basis))
    if len(choices) >= n:
        choices = choices[: n - 1]
    while len(choices) < n:
        m = sample(rng)
        if m not in choices:
            choices.append(m)
    return [(m,) for m in choices]


def changes(w, r):
    # An object that simply left the camera can be removed from the target list.
    # Only reward transitions of still-identifiable objects.
    before = {(o.addr, o.kind) for o in w.targets}
    left = {o.addr for o in r.entities if (o.addr, o.kind) in before}
    left -= {o.addr for o in r.targets + r.remote}
    old = {o.addr: o for o in w.entities}
    switched = {
        o.addr
        for o in r.entities
        if o.addr in old
        and (o.addr, o.kind) not in before
        and o.kind == old[o.addr].kind
        and o.flag == 1
        and old[o.addr].flag == 0
    }
    present = {(o.addr, o.kind) for o in r.entities}
    # Distinguish contact pickups from distant objects unloading behind the camera.
    switched.update(
        o.addr
        for o in w.entities
        if o.flag == 0
        and (o.addr, o.kind) not in present
        and abs(o.x - r.x) < 84
        and abs(o.y - r.y) < 152
        and abs(o.z - r.z) < 64
    )
    return len(left), len(switched - left)


def interaction_offsets(w):
    """Distinct distances to nearby inactive objects, closest first."""
    return sorted(
        {
            o.x - w.x
            for o in w.entities
            if o.flag == 0 and abs(o.z - w.z) < 160 and 12 < abs(o.x - w.x) < 840
        },
        key=abs,
    )


def interactions(dx, rng):
    """Vary the approach distance to account for uncertain movement speed."""
    d = LEFT if dx < 0 else RIGHT
    for offset in (0, 10, -10, 20, -20):
        frames = max(6, round(abs(dx) / 4) + offset)
        act = rng.choice(
            [
                Move("jump", 0, 54),
                Move("fly", 0, 36, 10),
                Move("attack", 0, 40),
                Move("charge", 0, 168),
                Move("move", UP, 96),
            ]
        )
        if offset in (0, 10):
            act = Move("jump", 0, 54)
        yield Move("move", d, frames), Move("move", 0, 32), act


def investigate(w, rng, attempt, n):
    """Propose interactions at nearby inactive objects, including ones behind us."""
    if attempt == 0:
        probes = [
            Move("charge", 0, 190),
            Move("slam", 0, 72, 26),
            Move("move", UP, 104),
            Move("move", DOWN, 104),
            Move("move", PUNCH, 72),
            Move("move", SWORD, 72),
            Move("move", RIGHT | JUMP, 124),
            Move("move", RIGHT, 112),
        ]
        return [(p, Move("move", RIGHT, 72)) for p in probes[:n]]
    offsets = interaction_offsets(w)
    trials = []
    if offsets and attempt % 3 != 2:
        trials.extend(interactions(offsets[(attempt // 3) % len(offsets)], rng))
    if len(trials) < n:
        trials.append(tuple(rng.choice(movements(rng)[:3]) for _ in range(3)))
    if len(trials) < n:
        trials.append((Move("charge", 0, rng.choice([152, 200])), rng.choice(movements(rng)[:2])))
    while len(trials) < n:
        trials.append(tuple(sample(rng) for _ in range(rng.randint(1, 3))))
    return trials[:n]


def damage(w, r):
    before = {(o.addr, o.kind): o.durability for o in w.targets}
    total = 0
    for actor in r.entities:
        old = before.get((actor.addr, actor.kind), 0)
        if 0 < old <= 4096:
            total += max(0, old - max(0, actor.durability))
    return total


def value(w, r, m, stuck):
    if not r.health or r.lives < w.lives:
        return -1000000
    if r.finished:
        return 100000
    if not r.hero:
        return -100000
    hits, flips = changes(w, r)
    score = (
        hits * 1000
        + flips * 480
        + min(1200, damage(w, r) * 100)
        + 45 * min(0, r.health - w.health)
        + 8 * max(0, r.health - w.health)
    )
    dx = r.x - w.x
    o = w.nearby
    if o and abs(o.x - w.x) < 300 and stuck < 5:
        score += 1.25 * (abs(o.x - w.x - 32) - abs(r.x - o.x + 32)) + 0.06 * dx
        if hits and r.targets:
            score += 0.2 * dx
    else:
        score += dx
    score -= 0.10 * sum(a.frames for a in m)
    if stuck:
        score += 0.3 * abs(r.z - w.z) + 0.1 * (w.y - r.y)
    return score


@dataclass(eq=False)
class Node:
    world: object
    state: bytes
    history: list
    image: object


def snapshot(g, w, history):
    g.save(1)
    return Node(w, g.export(1), history, g.last_image)


class Search:
    def __init__(self, folder, pool, games, seed):
        self.folder = folder
        self.games = games
        self.pool = pool
        self.rng = random.Random(seed)
        self.brain = Experience()
        self.budget = games[0].budget
        self.frame_offset = -self.budget.used
        self.frame_accounting = "controller-frames-v1"
        self.round = 0
        self.archive = []
        self.best = None

    def checkpoint(self, node):
        folder = self.folder
        meta = dict(
            round=self.round,
            frames=self.frame_offset + self.budget.used,
            frame_accounting=self.frame_accounting,
            world=node.world.summary(),
            engine=node.world.engine(),
            complete=card(node.world, node.image) == "the_end",
            path=node.history,
            version=1,
        )
        file = folder / f"save-{self.round:06}"
        file.with_suffix(".z").write_bytes(zlib.compress(node.state, 1))
        cv2.imwrite(str(file.with_suffix(".png")), node.image[:, :, ::-1])
        file.with_suffix(".json").write_text(json.dumps(meta))
        tmp = folder / "latest.tmp"
        tmp.write_text(file.name)
        tmp.replace(folder / "latest")

    def start(self):
        g = self.games[0]
        if (self.folder / "latest").exists():
            path = self.folder / (self.folder / "latest").read_text()
            info = json.loads(path.with_suffix(".json").read_text())
            self.frame_offset += info["frames"]
            self.frame_accounting = info.get("frame_accounting", "includes-legacy-estimates")
            self.round = info["round"]
            data = zlib.decompress(path.with_suffix(".z").read_bytes())
            g.resume(data)
            w = measure(g)
            if w.summary() != info["world"]:
                raise ValueError("Snapshot drift")
            node = Node(
                w, data, info["path"], cv2.imread(str(path.with_suffix(".png")))[:, :, ::-1]
            )
            for row in node.history:
                self.brain.add(tuple(row["context"]), Move(*row["move"]), row["reward"])
            return node
        w = new_game(g)
        n = snapshot(g, w, [])
        self.checkpoint(n)
        return n

    def trial(self, args):
        i, node, moves = args
        g = self.games[i]
        g.resume(node.state)
        w = node.world
        stages = []
        for move in moves:
            s, _ = g.step(move.inputs())
            after = measure(g)
            if not s.health or not after.health or after.lives < w.lives:
                return None
            if not after.hero and not after.finished:
                return None
            stages.append((w, move, after))
            w = after
            if after.finished:
                break
        return stages

    def expand(self, node, plans, stuck):
        self.round += 1
        results = list(self.pool.map(self.trial, [(i, node, m) for i, m in enumerate(plans)]))
        best = None
        for i, stages in enumerate(results):
            if not stages:
                continue
            w = node.world
            r = stages[-1][-1]
            score = value(w, r, plans[i], stuck)
            for s, m, t in stages:
                self.brain.add(context(s), m, value(s, t, [m], 0))
            if best is None or score > best[0]:
                best = score, i, stages
        if best is None or best[0] < -90000:
            return None
        score, i, stages = best
        history = node.history.copy()
        for s, m, t in stages:
            history.append(
                dict(
                    **t.summary(),
                    context=list(context(s)),
                    move=list(asdict(m).values()),
                    reward=round(value(s, t, [m], 0), 2),
                )
            )
        return snapshot(self.games[i], stages[-1][-1], history)

    def run(self, limit, revisit=False, rewind=0):
        from .recover import recover

        node = self.start()
        from .campaign import advance, settle

        if card(node.world, node.image) == "the_end":
            return
        if rewind and not node.world.finished and node.history:
            from .elevation import ancestor

            leave = len(node.history)
            for j in range(len(node.history) - 1, -1, -1):
                row = node.history[j]
                leave = j + 1
                if row["move"][0] == "pulse" or node.world.frame - row["t"] >= rewind:
                    break
            if leave < len(node.history):
                prev = ancestor(self, node, leave)
                if prev and prev.world.level == node.world.level:
                    node = prev
        if not node.world.finished:
            node = settle(self, node) or node
        if node.world.finished:
            node = advance(self, node)
            if card(node.world, node.image) == "the_end":
                return
        from .endurance import continuous_motion, endurance

        if node.world.mode == 3 or continuous_motion(self, node):
            return endurance(self, node, limit, revisit)
        if revisit:
            alternative = recover(self, node)
            if alternative:
                node = alternative
                self.checkpoint(node)
        stuck = 0
        high = node.world.x
        self.archive = [node]
        cells = {}
        visits = Counter()
        plateaus = Counter()
        walls = Counter()
        print("start", node.world.summary(), flush=True)
        for _ in range(limit):
            if (self.folder / "stop").exists():
                print("stop requested", flush=True)
                break
            if node.world.gauge:
                from .arena import arena

                branch = arena(self, node, limit=320)
                if not branch:
                    print("no new damage in this batch", flush=True)
                    from .repair import repair

                    branch = repair(self, node) if node.world.health < 60 else None
                    if not branch:
                        break
                node = branch
                self.checkpoint(node)
                if not node.world.finished and not node.world.gauge:
                    result = settle(self, node)
                    if result:
                        self.round += 1
                        self.checkpoint(result)
                        return
                if not node.world.gauge and not node.world.finished and node.world.nearby:
                    from .interaction import interact

                    extra = interact(self, node)
                    if extra:
                        node = extra
                        self.checkpoint(node)
                if node.world.finished:
                    return
                high = node.world.x
                stuck = 0
                cells.clear()
                visits.clear()
                self.archive = [node]
                continue
            source = node
            if stuck == 3:
                from .climb import climb, learned_ascent
                from .combat import resolve
                from .navigation import collision, explore

                wall = (node.world.x // 80, node.world.z // 64)
                walls[wall] += 1
                nearby = resolve(self, node)
                option = collision(self, nearby)
                if not option and nearby is not node:
                    option = nearby
                multi_lane = any(
                    abs(v["z"] - node.world.z) >= 80 and v["scene"] == node.world.scene
                    for v in node.history[-50:]
                )
                if not option and multi_lane and walls[wall] == 1:
                    from .lanes import side_paths

                    option = side_paths(self, node, span=920, only_new=True)
                if not option and walls[wall] == 1 and learned_ascent(node.history):
                    option = climb(self, node)
                if not option and multi_lane and walls[wall] > 1:
                    from .map import map_exits

                    option = map_exits(self, node)
                if not option and multi_lane:
                    option = explore(self, node)
                if option:
                    self.checkpoint(option)
                    self.archive = [option]
                    cells.clear()
                    visits.clear()
                    stuck = 0
                    node = option
                    high = node.world.x
                    if node.world.finished:
                        return
                    continue
            if cells and stuck >= 6 and self.rng.random() < 0.65:
                key = self.rng.choices(list(cells), [1 / (1 + visits[k]) ** 2 for k in cells])[0]
                visits[key] += 1
                source = cells[key]
            w = source.world
            plans = candidates(w, self.rng, self.brain, len(self.games), stuck)
            if stuck >= 4:
                plans = investigate(w, self.rng, stuck - 4, len(self.games))
            new = self.expand(source, plans, stuck)
            if new:
                r = new.world
                hits, flips = changes(w, r)
                print(
                    self.round,
                    "step",
                    len(new.history),
                    r.x,
                    r.y,
                    r.z,
                    "hp",
                    r.health,
                    "n",
                    len(r.targets),
                    "remote",
                    len(r.remote),
                    "effects",
                    hits,
                    flips,
                    "move",
                    new.history[-1]["move"],
                    "stall",
                    stuck,
                    flush=True,
                )
                if r.finished:
                    self.checkpoint(new)
                    print("transition", r.summary(), flush=True)
                    return
                region = (r.x // 100, r.z // 80)
                plateaus[region] += 1
                improved = (
                    r.gauge
                    or hits
                    or damage(w, r) > 0
                    or (flips and plateaus[region] < 5)
                    or r.x > high + 20
                )
                if improved:
                    stuck = 0
                    high = r.x
                    cells.clear()
                    visits.clear()
                else:
                    stuck += 1
                if stuck < 4:
                    node = new
                    self.archive.append(node)
                    self.archive = self.archive[-60:]
                elif r.x > high - 920:
                    key = (
                        r.x // 80,
                        r.y // 60,
                        r.z // 64,
                        r.hero.anim,
                        r.hero.flag,
                        len(r.targets),
                    )
                    if key not in cells or r.health > cells[key].world.health:
                        cells[key] = new
                if stuck == 4:
                    for j, prev in enumerate(self.archive[-5:]):
                        cells["prior", j] = prev
            else:
                stuck += 1
            if self.round % 12 == 0 and stuck < 8:
                self.checkpoint(node)
            if stuck >= 23:
                print("stall", node.world.summary(), flush=True)
                from .repair import repair

                alternative = repair(self, node) if node.world.health < 45 else None
                if not alternative:
                    alternative = recover(self, node)
                if not alternative:
                    break
                node = alternative
                high = node.world.x
                self.checkpoint(node)
                cells.clear()
                visits.clear()
                self.archive = [node]
                stuck = 0
        self.checkpoint(node)


def train(
    folder, workers=7, rounds=500, seed=17, revisit=False, campaign=True, *, rewind=0, budget=None
):
    paths = Paths.local()
    check_files(paths)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    budget = budget or FrameBudget()
    # Join in-flight trials before closing their emulators, even at a hard limit.
    with ExitStack() as stack, ThreadPoolExecutor(workers) as pool:
        games = list(
            pool.map(lambda _: stack.enter_context(SearchGame(paths, budget)), range(workers))
        )
        count = 0
        while rounds > 0 and not (folder / "stop").exists():
            search = Search(folder, pool, games, seed + count)
            before = 0
            if (folder / "latest").exists():
                path = folder / (folder / "latest").read_text().strip()
                before = json.loads(path.with_suffix(".json").read_text())["round"]
            search.run(rounds, revisit and count == 0, rewind if count == 0 else 0)
            path = folder / (folder / "latest").read_text().strip()
            latest = json.loads(path.with_suffix(".json").read_text())
            engine = latest.get("engine", {})
            transition = engine.get("mode") == 4 or (
                engine.get("outcome", 0) >= 4 and engine["outcome"] == engine.get("phase")
            )
            if not campaign or latest.get("complete") or search.round <= before or not transition:
                return
            rounds -= search.round - before
            count += 1
