"""Plans: free play that decides once per fruit, judging each exact path to the fruit by the body it leaves.

The search of :mod:`snake_agent.search` decides one move at a time and sees a
few moves ahead, so on a large board it cannot see the fruit, and its values
are too coarse to tell a move toward the fruit from one away from it. Inside
the cycle-order envelope that did not matter: every move kept the win certain,
and the cycle set the pace. Free play has no such pace, and this agent decides
at another grain:

* **Plans.** When a fruit appears, the agent lists paths to it
  (:func:`candidates`): shortest paths with their ties broken at random,
  shortest paths that run beside the body and the board's edge
  (``config.hugs``), shortest paths lengthened into the strips one cell wide
  beside them (``config.gaps``), sweeping paths (shortest paths lengthened
  through the free cells beside them, which lay the body down compactly), and
  paths that first follow the survival certificate's loop for a few moves (a
  way to wait for the body to clear). Paths go through free cells and through
  body cells already vacated when the head arrives, so every plan is safe move
  by move, and its length is exact.
* **Afterstates.** A plan ends by eating the fruit, at its *afterstate*: the
  longer body, before the next fruit appears. Nothing random happens on the
  way, so a plan's whole future is the afterstate's, and the network values
  afterstates only: the probability of filling the board from there, and the
  expected moves until it is full if it is filled.
* **Waiting** (:func:`waits`). The agent may also put off eating: each move
  that neither collides, eats nor times out is an option too, valued by the
  network as the state it leads to, the fruit still in place. After a waiting
  move the agent decides again.
* **Choice** (:func:`choose`). A plan is played unless waiting is safer by more
  than ``tolerance``: among the plans whose risk (one minus the win value) is
  within the tolerance of the least risky plan's, the agent takes the fewest
  moves in all: the plan's own, the trip to the next fruit as far as it is
  known exactly (:func:`next_trip`), the waits that the fruits after it would
  spend on cells the afterstate leaves closed (``config.persistence``), and the
  rest of the afterstate's value, weighted by how far the network's precision
  can be trusted (:func:`trust`).
  The tolerance is the price of speed: for this agent the owner accepts a
  slightly lower clear rate for far fewer moves (``snake_agent/README.md``, free
  play). It also keeps the noise of the win head from deciding between equally
  safe plans.
* **The guard.** Exact code decides survival where it can (review §2.3): while
  the fruit timeout leaves room to wait, only the options that keep a survival
  certificate are compared, if there are any. After a certified plan the snake
  can circle its own body, whatever comes next.

* **The certified finish** (``config.certify``). Free play leaves holes
  between the blocks it lays down, and late fruits in holes cost about a hundred
  moves each on 20x20. So from a share of the board filled on, by the owner's
  later choice, the agent heads for a body that some Hamiltonian cycle holds in
  order, the walk around a spanning tree of 2x2 blocks
  (:mod:`snake_agent.certify`), and then keeps such a body to the end. It
  follows no fixed cycle: at each fruit it takes the fastest path whose
  afterstate some such cycle holds, so the win stays certain and the network is
  not asked. From a dense free-play body, the transition can wait for the
  certificate (``config.stall``): it follows a path of the cycles' moves that
  replaces the rest of the body without eating, found by a search.

The network does not see the canonical cycle's input planes
(:attr:`~snake_agent.network.NetworkConfig.cycle`), and no move is restricted to
the canonical cycle's envelope. It sees the arrival planes instead
(:attr:`~snake_agent.network.NetworkConfig.arrival`). Self-play (:func:`play`)
trains the values by temporal differences over fruits, as the search's moves
head is trained.

The searches over the board (paths, waits, certificates, next trips) run in the
compiled kernels of :mod:`snake_agent.fast`, on the body as flat arrays.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Generator, Sequence
from dataclasses import dataclass

import numpy as np

from snake_game import Direction, GameState, RelativeAction, Status

from . import fast
from .certify import certified_paths, certify, extends, recent_run, stall, transition_paths
from .contract import TRAINING_RULES, Outcome, Rules, to_relative
from .encoding import encode, horizon_ceiling, horizon_scale
from .search import Evaluator, Prediction, Query
from .selfplay import Examples, GameSummary, Label, Start, _frame_width, _to_examples, moves_returns
from .survival import Board


@dataclass(frozen=True)
class PlanConfig:
    """How the plan agent lists and chooses its plans."""

    paths: int = 16
    """Shortest paths drawn at random per decision (fewer if the fruit has fewer)."""
    hugs: int = 2
    """Shortest paths that run beside the body and the board's edge as much as they can
    (:func:`~snake_agent.fast.hugging_path`), per decision."""
    gaps: int = 16
    """Shortest paths lengthened into the strips one cell wide beside them
    (:func:`~snake_agent.fast.fill_gaps`), per decision."""
    waits: tuple[int, ...] = (2, 4, 8, 16, 32)
    """Moves along the certificate's loop before a shortest path, for the waiting plans."""
    sweeps: tuple[float, ...] = (0.25, 1.0)
    """Sweeping plans: shortest paths lengthened through free cells (:func:`extend`), each by up to this
    share of the free cells."""
    tolerance: float = 0.02
    """Plans whose risk exceeds the least risky plan's by at most this are acceptable."""
    moves_trust: float = 1000.0
    """How far the network's moves values are trusted when options are compared: their differences
    count ``1 / (1 + (moves_scale(F) / moves_trust)^2)`` of their face value, ``F`` the free cells
    (:func:`trust`). The moves head errs by a share of that scale, so early on a large board its
    differences are noise next to the exact lengths of the plans."""
    explore: float = 0.0
    """Self-play: the chance of playing a random acceptable plan instead of the fastest."""
    next_trip: bool = True
    """Count the trip to the next fruit exactly (:func:`next_trip`), whatever the trust in the network."""
    persistence: float = 3.0
    """The weight of the waits that the fruits after the next would spend on cells the afterstate leaves
    closed (:func:`~snake_agent.fast.persistence`), counted with the next trip: a hole beside young
    segments stays closed for many fruits, and the next trip counts it once."""
    guard: bool = True
    """Only plans whose afterstate has a survival certificate are compared, if there are any; if there
    are none, the agent waits along the certificate's loop while the fruit timeout leaves room, and plans
    again at the next move."""
    certify: float | None = 0.4
    """From this share of the board filled, on a board with even sides, the agent finishes on a
    Hamiltonian-cycle certificate (:mod:`snake_agent.certify`): it heads for a body that the walk around a
    spanning tree of 2x2 blocks holds in order, then keeps such a body to the end, taking the fastest
    path to each fruit that keeps it. None plays free to the end. 0.4 is fastest on 20x20 and ties with
    0.3 on 100x100 (``snake_agent/README.md``, where to switch); the plan agent first used 0.3. Free
    play to 0.8, the owner's later target, needs the transition's waiting path (``stall``) and costs
    about 40% more moves on 20x20 (``snake_agent/README.md``, free play to 80%)."""
    trees: int = 64
    """Random spanning trees tried per decision once the certificate is sought."""
    shortcuts: int = 8
    """Certified shortcuts kept per decision (:func:`~snake_agent.certify.shortcuts`)."""
    shortcut_budget: int = 20_000
    """Steps of search for the certified shortcuts per decision."""
    stall: bool = True
    """In the transition, wait for the body to be certified when the fruit timeout leaves more than a
    board's worth of moves: follow a path of the layout's moves that replaces the rest of the body without
    eating, if the search finds one (:func:`~snake_agent.certify.stall`); otherwise, when no path to the
    fruit lengthens the certifiable run and keeps a survival certificate, wait with a move that lengthens it
    and keeps one (the first move of the longest such path found, if it is one of them)."""
    stall_budget: int = 10_000
    """Steps of each search for the transition's waiting path."""
    stall_tries: int = 32
    """Searches for the transition's waiting path per decision, each breaking its ties at random; the
    longest path found is kept (:func:`~snake_agent.certify.stall`)."""
    rescue: int = 0
    """When no plan keeps a survival certificate, search for a path to the fruit that does
    (:func:`~snake_agent.fast.safe_path`), with this many steps per search (0: no search). Such a path
    reaches the fruit when the body beside it has moved away on both sides, often after hundreds of
    moves through cells vacated on the way."""
    rescue_tries: int = 8
    """Restarts of the rescue search, each breaking its ties at random."""
    exposure: float = 0.0
    """From this share of the board free down, the guard keeps, among the plans with a survival
    certificate, those with the fewest free cells where the next fruit would leave no sure way on
    (:func:`~snake_agent.fast.exposed`), and a waiting move only if its certificate avoids the fruit;
    0 never does."""
    tidy: float = 0.0
    """From this share of the board free down, the plans include walks along the survival certificate's
    loop that take in the cells beside it and move single cells off it toward partners
    (:func:`~snake_agent.fast.tidy_walk`); 0 never does."""
    tidy_tries: int = 1
    """Walks per combination of their options, per decision."""
    tidy_skips: int = 1
    """Corners where a walk could eat a fruit off the loop that it may pass up, for more walks."""


SELF_PLAY = PlanConfig(explore=0.1)
EVALUATION = PlanConfig()


# ---------------------------------------------------------------- paths
class _View:
    """A state's body as the flat arrays of the compiled kernels (:mod:`snake_agent.fast`)."""

    __slots__ = ("width", "nbr", "body", "release", "head", "heading", "length")

    def __init__(self, state: GameState) -> None:
        self.width = state.width
        self.nbr = fast.grid(state.width, state.height)
        self.body = fast.flat(state)
        self.release = fast.release_of(self.body, state.num_cells)
        self.head, self.heading = int(self.body[0]), int(state.direction)
        self.length = len(self.body)

    def key(self, cells: np.ndarray) -> bytes:
        """The body after following ``cells`` and eating at the last, as bytes: one key per afterstate."""
        return fast.after_body(self.body, cells).tobytes()

    def after(self, cells: Sequence[int]) -> tuple[np.ndarray, int, int]:
        """``release``, the head and the heading after following ``cells`` and eating at the last."""
        path = np.asarray(cells, dtype=np.int64)
        head = int(path[-1])
        before = int(path[-2]) if len(path) > 1 else self.head
        return fast.after_release(self.release, path, self.length), head, _direction(self.width, before, head)

    def certified(self, cells: Sequence[int]) -> bool:
        """Whether the afterstate of ``cells`` has a survival certificate."""
        release, head, heading = self.after(cells)
        return bool(fast.certificate(release, self.nbr, head, heading))

    def trip(self, cells: Sequence[int]) -> float:
        """:func:`next_trip` of the afterstate of ``cells``."""
        release, head, heading = self.after(cells)
        return _trip(release, self.nbr, head, heading)

    def moved(self, cell: int) -> np.ndarray:
        """``release`` after one move into ``cell`` without eating."""
        return fast.moved_release(self.release, np.array([cell], dtype=np.int64), self.length)


def extend(board: Board, path: list[int], fruit: int, extra: int, rng: random.Random) -> list[int]:
    """``path`` lengthened by up to ``extra`` cells of detours through free cells, two at a time.

    A step ``u -> v`` becomes ``u -> u' -> v' -> v``, ``u'`` and ``v'`` being the free cells beside ``u``
    and ``v`` on the same side, off the path and not the fruit (the classic way to lengthen a path on a
    grid). The detours sweep the free cells next to the path, so a fully lengthened path lays the body
    down compactly. Free cells stay free until the head enters them, so the path stays safe, and its body
    cells are entered no sooner than before.
    """
    release = np.maximum(np.array(board.entered, dtype=np.int64) - (board.t - board.length), 0)
    longer = fast.extend(
        np.array(path, dtype=np.int64),
        release,
        fast.grid(board.width, board.height),
        board.width,
        board.head,
        board.heading,
        fruit,
        extra,
        fast.generator(rng.getrandbits(32)),
    )
    return longer.tolist()


def _direction(width: int, cell: int, nxt: int) -> int:
    """The absolute direction from ``cell`` to the neighbouring ``nxt``."""
    if nxt == cell - width:
        return 0
    if nxt == cell + 1:
        return 1
    if nxt == cell + width:
        return 2
    return 3


def afterstate(state: GameState, path: Sequence[int]) -> GameState:
    """The state after entering the cells of ``path`` (flat), the last of which holds the fruit.

    The body is the ``L + 1`` cells entered last; the fruit is not placed yet,
    unless the board is full.
    """
    width = state.width
    d = len(path)
    entered = [(c % width, c // width) for c in reversed(path)]
    length = state.length + 1
    body = tuple(entered[:length]) if d >= length else tuple(entered) + state.snake[: length - d]
    before = path[-2] if d > 1 else state.head[1] * width + state.head[0]
    full = length == state.num_cells
    return GameState(
        width,
        state.height,
        body,
        Direction(_direction(width, before, path[-1])),
        None,
        state.score + 1,
        state.steps + d,
        0,
        Status.WON if full else Status.RUNNING,
    )


def waited(state: GameState, path: Sequence[int]) -> GameState:
    """The state after entering the cells of ``path`` (flat) without eating: the fruit stays in place."""
    width = state.width
    d = len(path)
    entered = tuple((c % width, c // width) for c in reversed(path))
    body = entered[: state.length] if d >= state.length else entered + state.snake[: state.length - d]
    before = path[-2] if d > 1 else state.head[1] * width + state.head[0]
    return GameState(
        width,
        state.height,
        body,
        Direction(_direction(width, before, path[-1])),
        state.fruit,
        state.score,
        state.steps + d,
        state.steps_since_fruit + d,
    )


@dataclass(frozen=True)
class Plan:
    """A path to the fruit and where it leads (or, for the transition, a path that waits)."""

    cells: tuple[int, ...]
    """Flat cells entered, in order; the last holds the fruit, unless the plan does not eat."""
    after: GameState
    """The afterstate: the board after eating, before the next fruit appears (or after the moves, the fruit
    still in place, for a plan that does not eat)."""
    wait: int = 0
    """Moves along the certificate's loop before the shortest path."""
    eats: bool = True
    """False for a path that only waits: the transition's way to certify the body without eating
    (:func:`~snake_agent.certify.stall`)."""

    @property
    def moves(self) -> int:
        return len(self.cells)


def candidates(
    state: GameState, rules: Rules = TRAINING_RULES, config: PlanConfig = EVALUATION, rng=None
) -> list[Plan]:
    """The plans to choose from in ``state``, one per distinct afterstate (empty if none reaches the fruit).

    Shortest paths (``config.paths`` draws), sweeping plans (shortest paths
    lengthened by :func:`extend`, one per ``config.sweeps``), then for each
    ``config.waits`` the certificate's loop for that many moves followed by a
    shortest path. A plan must eat before the fruit timeout and must not pass
    over the fruit before its end.
    """
    if state.done or state.fruit is None:
        raise ValueError("plans need a running game with a visible fruit")
    rng = random.Random(0) if rng is None else rng
    view = _View(state)
    return _candidates(state, view, rules, config, fast.generator(rng.getrandbits(32)))


def _candidates(
    state: GameState, view: _View, rules: Rules, config: PlanConfig, generator: np.ndarray
) -> list[Plan]:
    width = state.width
    fruit = state.fruit[1] * width + state.fruit[0]
    budget = rules.moves_left(state)
    nbr, release, head = view.nbr, view.release, view.head
    plans: dict[bytes, Plan] = {}

    def add(cells: np.ndarray, wait: int) -> None:
        if budget is not None and len(cells) > budget:
            return
        key = view.key(cells)
        if key not in plans:
            path = cells.tolist()
            plans[key] = Plan(tuple(path), afterstate(state, path), wait)

    arrival = fast.arrival(release, nbr, head, view.heading, -1)
    if arrival[fruit] > 0:
        shortest = fast.shortest_paths(arrival, nbr, fruit, config.paths, generator)
        for path in shortest:
            add(path, 0)
        for _ in range(config.hugs):
            add(fast.hugging_path(arrival, release, nbr, fruit, generator), 0)
        for path in shortest[: config.gaps]:
            add(fast.fill_gaps(path, release, nbr, width, head, view.heading, fruit, generator), 0)
        free = state.free_cells
        for k, share in enumerate(config.sweeps):
            extra = int(share * free)
            if budget is not None:
                extra = min(extra, budget - int(arrival[fruit]))
            if extra >= 2:
                path = shortest[k % len(shortest)]
                add(fast.extend(path, release, nbr, width, head, view.heading, fruit, extra, generator), 0)
    loop = fast.certificate_loop(release, view.body, nbr, head, view.heading) if config.waits else []
    if len(loop):
        hits = np.flatnonzero(loop == fruit)
        if len(hits):  # following the loop eats the fruit on the way
            loop = loop[: hits[0] + 1]
            add(loop, len(loop))
            loop = loop[:-1]
        for wait in config.waits:
            if wait > len(loop) or (budget is not None and wait >= budget):
                break
            moved = fast.moved_release(release, loop[:wait], view.length)
            before = int(loop[wait - 2]) if wait > 1 else head
            cell = int(loop[wait - 1])
            later = fast.arrival(moved, nbr, cell, _direction(width, before, cell), -1)
            if later[fruit] > 0:
                rest = fast.shortest_paths(later, nbr, fruit, 1, generator)[0]
                add(np.concatenate([loop[:wait], rest]), wait)
    if config.tidy and state.free_cells <= config.tidy * state.num_cells:
        walk_budget = 2 * state.num_cells if budget is None else min(budget, 2 * state.num_cells)
        for _ in range(config.tidy_tries):
            for absorb in (True, False):
                for flip in (1, 2, 0):
                    for skip in range(config.tidy_skips + 1):
                        walk = fast.tidy_walk(
                            release,
                            view.body,
                            nbr,
                            width,
                            head,
                            view.heading,
                            fruit,
                            walk_budget,
                            absorb,
                            flip,
                            skip,
                            generator,
                        )
                        if len(walk):
                            add(walk, 0)
    return list(plans.values())


@dataclass(frozen=True)
class Wait:
    """A move that neither collides, eats nor times out: a way to put off eating."""

    action: RelativeAction
    state: GameState
    """The state it leads to, the fruit still in place."""
    certified: bool
    """Whether that state has a survival certificate."""


def waits(state: GameState, rules: Rules = TRAINING_RULES) -> list[Wait]:
    """The waiting moves of ``state``, in ``LEFT``, ``STRAIGHT``, ``RIGHT`` order."""
    return [wait for wait, _ in _waits(state, _View(state), rules)]


def _waits(state: GameState, view: _View, rules: Rules) -> list[tuple[Wait, np.ndarray]]:
    """The waiting moves, each with ``release`` after it."""
    width = state.width
    fruit = -1 if state.fruit is None else state.fruit[1] * width + state.fruit[0]
    heading = view.heading
    options = []
    for action in RelativeAction:
        d = (heading + action - 1) % 4
        cell = int(view.nbr[view.head, d])
        if cell < 0 or view.release[cell] > 1 or cell == fruit:
            continue
        after = GameState(
            width,
            state.height,
            ((cell % width, cell // width),) + state.snake[:-1],
            Direction(d),
            state.fruit,
            state.score,
            state.steps + 1,
            state.steps_since_fruit + 1,
        )
        if rules.timed_out(after):
            continue
        moved = view.moved(cell)
        options.append((Wait(action, after, bool(fast.certificate(moved, view.nbr, cell, d))), moved))
    return options


def certified(plan: Plan) -> bool:
    """Whether the plan's afterstate fills the board or has a survival certificate."""
    if plan.after.won:
        return True
    view = _View(plan.after)
    return bool(fast.certificate(view.release, view.nbr, view.head, view.heading))


def _comfortable(state: GameState, rules: Rules, plans: Sequence[Plan]) -> bool:
    """Whether the fruit timeout leaves room to wait: after another move, room for a plan twice as long
    as the shortest one now."""
    left = rules.moves_left(state)
    return left is None or not plans or left - 1 >= 2 * min(p.moves for p in plans)


# --------------------------------------------------------------- choice
def _values(states: Sequence[GameState], prediction: Prediction | None, offset: int) -> tuple[list, list]:
    """Win values and expected moves (in moves) of ``states``, read from ``prediction`` from row
    ``offset`` on, skipping filled boards (exact wins, no moves left). The moves count to the end of the
    game, or to the network's horizon (:attr:`~snake_agent.search.Prediction.horizon`)."""
    wins, moves = [], []
    row = offset
    horizon = 0 if prediction is None else prediction.horizon
    for state in states:
        if state.won:
            wins.append(1.0)
            moves.append(0.0)
            continue
        free = state.free_cells
        wins.append(min(max(float(prediction.win[row]), 0.0), 1.0))
        units = min(max(float(prediction.moves[row]), 0.0), horizon_ceiling(state.num_cells, free, horizon))
        moves.append(units * horizon_scale(free, horizon))
        row += 1
    return wins, moves


def trust(free: int, config: PlanConfig = EVALUATION, horizon: int = 0) -> float:
    """The weight of the network's moves values in a comparison of options, with ``free`` cells free.

    The moves head's errors grow with its unit, :func:`~snake_agent.encoding.moves_scale` (about a
    hundredth of it: ``snake_agent/README.md``, M1), while two plans' futures differ by tens of moves.
    Shrinking the head's differences by the share of their spread that such differences explain keeps its
    noise from choosing between plans early on a large board (39,700 moves to go on 20x20, a weight of
    0.0006), and leaves its judgement nearly whole late in the game (15 cells free, a weight of 0.997).
    A head that looks ``horizon`` fruits ahead has the smaller unit of
    :func:`~snake_agent.encoding.horizon_scale`, and more weight (with 8 fruits on 20x20: 0.33 at the
    start, 0.62 at half the board).
    """
    return 1.0 / (1.0 + (horizon_scale(free, horizon) / config.moves_trust) ** 2)


def next_trip(state: GameState) -> float:
    """The moves to the next fruit, as far as they are known exactly: when the head can first reach the
    visible fruit, or for an afterstate the mean over the free cells where the next fruit may appear. A
    cell the body walls in counts from when the body beside it moves away
    (:func:`~snake_agent.survival.opening_times`)."""
    view = _View(state)
    fruit = -1 if state.fruit is None else state.fruit[1] * state.width + state.fruit[0]
    return _trip(view.release, view.nbr, view.head, view.heading, fruit)


def _trip(release: np.ndarray, nbr: np.ndarray, head: int, heading: int, fruit: int = -1) -> float:
    """:func:`next_trip` from the kernels' arrays: to ``fruit``, or with none to the mean free cell."""
    times = fast.opening(release, nbr, head, heading)
    return float(times[fruit]) if fruit >= 0 else float(fast.free_mean(times, release))


def _fastest(wins: np.ndarray, moves: np.ndarray, config: PlanConfig, rng: random.Random | None) -> int:
    """The fewest moves among the options whose risk is within the tolerance of the least (or, with
    ``config.explore``, a random one of them with that probability)."""
    risk = 1.0 - wins
    accepted = np.flatnonzero(risk <= risk.min() + config.tolerance)
    if config.explore and rng is not None and len(accepted) > 1 and rng.random() < config.explore:
        return int(accepted[rng.randrange(len(accepted))])
    return int(accepted[np.argmin(moves[accepted])])


def choose(
    plan_wins: Sequence[float],
    plan_moves: Sequence[float],
    wait_wins: Sequence[float] = (),
    wait_moves: Sequence[float] = (),
    config: PlanConfig = EVALUATION,
    rng: random.Random | None = None,
) -> tuple[bool, int]:
    """Whether to play a plan, and which plan or waiting move.

    A plan is played unless waiting is safer by more than the tolerance: the fastest of the plans whose
    risk is within the tolerance of the least risky plan's. Otherwise the same rule picks the waiting
    move. With ``config.explore`` and an ``rng``, a random acceptable option instead, with that
    probability. Moves are the expected moves until the board is full, the option's own included.
    """
    best_wait = max(wait_wins, default=-1.0)
    if len(plan_wins) and max(plan_wins) >= best_wait - config.tolerance:
        return True, _fastest(np.asarray(plan_wins), np.asarray(plan_moves), config, rng)
    return False, _fastest(np.asarray(wait_wins), np.asarray(wait_moves), config, rng)


@dataclass(frozen=True)
class Decision:
    """What the agent decided in a state: a plan to follow, or a move to wait with."""

    plan: Plan | None
    wait: RelativeAction | None = None
    win: float | None = None
    """The chosen option's win value (exact 1 for a filled board); None if the move was forced."""
    moves: float | None = None
    """The chosen option's expected moves until the board is full, its own moves included."""
    options: int = 0
    """Options compared: plans and waiting moves."""
    certain: bool = False
    """Whether the plan's afterstate is certified by a Hamiltonian cycle (:mod:`snake_agent.certify`), a
    certain win; ``moves`` then counts the plan and the next trip only."""


def seeks_certificate(state: GameState, config: PlanConfig = EVALUATION) -> bool:
    """Whether the agent seeks or keeps the certificate in ``state`` (``config.certify``)."""
    return (
        config.certify is not None
        and state.width % 2 == 0
        and state.height % 2 == 0
        and state.length >= config.certify * state.num_cells
    )


def _plans(state: GameState, view: _View, paths: Sequence[Sequence[int]], rules: Rules) -> list[Plan]:
    """``paths`` as plans, one per afterstate, without those the fruit timeout cuts short."""
    budget = rules.moves_left(state)
    plans: dict[bytes, Plan] = {}
    for path in paths:
        if budget is None or len(path) <= budget:
            key = view.key(np.asarray(path, dtype=np.int64))
            if key not in plans:
                plans[key] = Plan(tuple(path), afterstate(state, path))
    return list(plans.values())


def _rescue(
    state: GameState, view: _View, rules: Rules, config: PlanConfig, rng: random.Random
) -> Plan | None:
    """A plan to the fruit whose afterstate keeps a survival certificate, found by search
    (:func:`~snake_agent.fast.safe_path`) within the fruit timeout; None if none is found."""
    width = state.width
    fruit = state.fruit[1] * width + state.fruit[0]
    left = rules.moves_left(state)
    most = 2 * state.num_cells if left is None else min(left, 2 * state.num_cells)
    path = fast.safe_path(
        view.release,
        view.nbr,
        view.head,
        view.heading,
        view.length,
        fruit,
        most,
        config.rescue,
        config.rescue_tries,
        fast.generator(rng.getrandbits(32)),
    )
    if not len(path):
        return None
    cells = path.tolist()
    return Plan(tuple(cells), afterstate(state, cells))


def _certified_prefix(view: _View, path: Sequence[int], most: int) -> list[int]:
    """The longest of the first half, quarter, eighth... of ``path`` (a waiting path, which eats nothing),
    at most ``most`` moves, after which the snake has a survival certificate; empty if none has."""
    cells = np.asarray(path, dtype=np.int64)
    n = min(len(cells) // 2, most)
    while n > 1:
        moved = fast.moved_release(view.release, cells[:n], view.length)
        before = int(cells[n - 2])
        if fast.certificate(
            moved, view.nbr, int(cells[n - 1]), _direction(view.width, before, int(cells[n - 1]))
        ):
            return cells[:n].tolist()
        n //= 2
    return []


def _certain(view: _View, plans: Sequence[Plan]) -> Decision:
    """The fastest of ``plans``, whose afterstates are certified: the fewest moves with the next trip."""
    totals = [p.moves + (0.0 if p.after.won else view.trip(p.cells)) for p in plans]
    i = min(range(len(plans)), key=totals.__getitem__)
    return Decision(plans[i], None, 1.0, totals[i], len(plans), True)


def decide(
    state: GameState,
    rules: Rules = TRAINING_RULES,
    config: PlanConfig = EVALUATION,
    rng: random.Random | None = None,
) -> Generator[list[Query], Prediction, Decision]:
    """The agent's decision in ``state``, as a generator: it yields the queries of its options (the plans'
    afterstates and the states after the waiting moves) and expects their
    :class:`~snake_agent.search.Prediction` back.

    With ``config.guard``, while the fruit timeout leaves room to wait, only the options that keep a
    survival certificate are compared, if there are any.

    From ``config.certify`` on (:func:`seeks_certificate`), a certified body keeps its certificate: the
    fastest certified path is played, with no evaluation (:func:`~snake_agent.certify.certified_paths`).
    Before that, a path whose afterstate is certified is played if there is one; otherwise the paths that
    lengthen the body's certifiable run replace the free plans, if any of them keeps a survival
    certificate (:func:`~snake_agent.certify.transition_paths`). With ``config.stall``, a path that
    certifies the body without eating comes next (:func:`~snake_agent.certify.stall`), and the waiting moves
    compared with the paths are those that lengthen the run.
    """
    rng = random.Random(0) if rng is None else rng
    view = _View(state)
    nbr = view.nbr
    plans = holds = None
    if seeks_certificate(state, config):
        lay = certify(state)
        if lay is not None:
            paths = certified_paths(state, lay, rng, config.trees, config.shortcuts, config.shortcut_budget)
            kept = _plans(state, view, paths, rules)
            if kept:
                return _certain(view, kept)
        else:
            exact, partial = transition_paths(
                state, rng, config.trees, config.paths, config.shortcuts, config.shortcut_budget
            )
            exact_plans = _plans(state, view, exact, rules)
            if exact_plans:
                return _certain(view, exact_plans)
            plans = _plans(state, view, partial, rules)
            plans = [p for p in plans if p.after.won or view.certified(p.cells)]
            if config.stall:  # the waiting moves that lengthen the run too, and no others
                left = rules.moves_left(state)
                holds = []
                if left is None or left > state.num_cells:
                    path, goal = stall(state, rng, config.stall_budget, config.stall_tries)
                    if path and len(path) == goal and (left is None or left - goal > state.free_cells):
                        # a way to certify the body without eating: the fruit is then within the free cells
                        return Decision(
                            Plan(tuple(path), waited(state, path), eats=False),
                            None,
                            1.0,
                            float(goal),
                            1,
                            True,
                        )
                    walk = _certified_prefix(
                        view, path, len(path) // 2 if left is None else left - state.num_cells
                    )
                    if not plans and len(walk) > 1:
                        # the start of the longest waiting path found, which the rest continues
                        return Decision(
                            Plan(tuple(walk), waited(state, walk), eats=False),
                            None,
                            None,
                            float(len(walk)),
                            1,
                        )
                    lay, run = recent_run(state)
                    holds = [
                        w
                        for w in _waits(state, view, rules)
                        if w[0].certified and extends(lay, run, w[0].state)
                    ]
                    width = state.width
                    ahead = [
                        w for w in holds if path and w[0].state.head == (path[0] % width, path[0] // width)
                    ]
                    holds = ahead or holds  # the first move of the longest stall found, if it is among them
                if not plans and not holds:
                    holds = None
            if holds is None:  # no way to lengthen the run: free plans
                plans = plans or None
    if plans is None:
        plans = _candidates(state, view, rules, config, fast.generator(rng.getrandbits(32)))
    arrays = [view.after(p.cells) for p in plans]  # each afterstate's release, head and heading
    if holds is None:
        holds = _waits(state, view, rules)
    if config.guard:
        safe = [
            p.after.won or fast.certificate(r, nbr, h, d) for p, (r, h, d) in zip(plans, arrays, strict=True)
        ]
        if config.rescue and not any(safe) and not seeks_certificate(state, config):
            found = _rescue(state, view, rules, config, rng)
            if found is not None:
                plans, arrays, safe = plans + [found], arrays + [view.after(found.cells)], safe + [True]
        late = config.exposure and state.free_cells <= config.exposure * state.num_cells
        if _comfortable(state, rules, plans):
            safe_holds = [w for w in holds if w[0].certified]
            if late:  # a waiting move's certificate must not run through the fruit, which would eat it
                width = state.width
                fruit = state.fruit[1] * width + state.fruit[0]
                safe_holds = [
                    w
                    for w in safe_holds
                    if fast.certificate_step(
                        w[1],
                        nbr,
                        w[0].state.head[1] * width + w[0].state.head[0],
                        int(w[0].state.direction),
                        fruit,
                    )
                    >= 0
                ]
            if any(safe) or safe_holds:
                plans = [p for p, ok in zip(plans, safe, strict=True) if ok]
                arrays = [a for a, ok in zip(arrays, safe, strict=True) if ok]
                holds = safe_holds
        elif config.rescue and any(safe):  # the timeout near: a certified plan still beats the others
            plans = [p for p, ok in zip(plans, safe, strict=True) if ok]
            arrays = [a for a, ok in zip(arrays, safe, strict=True) if ok]
            holds = []
        if late and len(plans) > 1 and any(safe):  # the fewest cells where the next fruit would trap it
            seed = rng.getrandbits(32)
            counts = [
                0
                if p.after.won
                else int(fast.exposed(r, nbr, h, d, view.length + 1, 2, fast.generator(seed)))
                for p, (r, h, d) in zip(plans, arrays, strict=True)
            ]
            least = min(counts)
            plans = [p for p, c in zip(plans, counts, strict=True) if c == least]
            arrays = [a for a, c in zip(arrays, counts, strict=True) if c == least]
    if not plans and len(holds) <= 1:  # forced, or every move collides or times out
        return Decision(None, holds[0][0].action if holds else RelativeAction.STRAIGHT)
    afters = [p.after for p in plans]
    queries = [Query(a, rules, afterstate=True) for a in afters if not a.won]
    queries += [Query(w.state, rules) for w, _ in holds]
    prediction = (yield queries) if queries else None
    plan_wins, after_moves = _values(afters, prediction, 0)
    plan_moves = [p.moves + m for p, m in zip(plans, after_moves, strict=True)]
    wait_wins, state_moves = _values([w.state for w, _ in holds], prediction, len(queries) - len(holds))
    wait_moves = [1.0 + m for m in state_moves]
    weight = trust(state.free_cells, config, 0 if prediction is None else prediction.horizon)
    width = state.width
    fruit = state.fruit[1] * width + state.fruit[0]
    plan_times = [  # when the head could first enter each cell, after each plan
        None if a.won or not config.next_trip else fast.opening(r, nbr, h, d)
        for a, (r, h, d) in zip(afters, arrays, strict=True)
    ]
    wait_times = [
        fast.opening(moved, nbr, w.state.head[1] * width + w.state.head[0], int(w.state.direction))
        if config.next_trip
        else None
        for w, moved in holds
    ]
    plan_near = [
        0.0 if t is None else float(fast.free_mean(t, r))
        for t, (r, _, _) in zip(plan_times, arrays, strict=True)
    ]
    wait_near = [0.0 if t is None else float(t[fruit]) for t in wait_times]
    if config.persistence and config.next_trip:
        # the fruits after the next come about every ``unit`` moves: the typical next trip
        trips = [n for n, t in zip(plan_near, plan_times, strict=True) if t is not None]
        trips = trips or [
            float(fast.free_mean(t, moved)) for t, (_, moved) in zip(wait_times, holds, strict=True)
        ]
        unit = max(1.0, float(np.median(trips))) if trips else 1.0
        plan_near = [
            n if t is None else n + config.persistence * fast.persistence(t, r, unit)
            for n, t, (r, _, _) in zip(plan_near, plan_times, arrays, strict=True)
        ]
        wait_near = [
            n + config.persistence * fast.persistence(t, moved, unit)
            for n, t, (_, moved) in zip(wait_near, wait_times, holds, strict=True)
        ]
    is_plan, i = choose(
        plan_wins,
        [p.moves + n + weight * (m - n) for p, n, m in zip(plans, plan_near, after_moves, strict=True)],
        wait_wins,
        [1.0 + n + weight * (m - n) for n, m in zip(wait_near, state_moves, strict=True)],
        config,
        rng,
    )
    options = len(plans) + len(holds)
    if is_plan:
        return Decision(plans[i], None, plan_wins[i], plan_moves[i], options)
    return Decision(None, holds[i][0].action, wait_wins[i], wait_moves[i], options)


def run_decision(
    evaluator: Evaluator,
    state: GameState,
    rules: Rules = TRAINING_RULES,
    config: PlanConfig = EVALUATION,
    rng: random.Random | None = None,
) -> Decision:
    """Run :func:`decide` with one evaluator call."""
    generator = decide(state, rules, config, rng)
    try:
        queries = next(generator)
        generator.send(evaluator(queries))
    except StopIteration as stop:
        return stop.value
    raise AssertionError("decide asks for one evaluation at most")


class Planner:
    """Follows a decision's plan move by move: the moves left, and the next move as a relative action."""

    def __init__(self) -> None:
        self.cells: Sequence[int] = ()
        self.next = 0

    def follow(self, plan: Plan) -> None:
        self.cells, self.next = plan.cells, 0

    def next_action(self, state: GameState) -> RelativeAction | None:
        """The plan's next move from ``state``, or None if there is no plan left."""
        if self.next >= len(self.cells):
            return None
        width = state.width
        head = state.head[1] * width + state.head[0]
        cell = self.cells[self.next]
        self.next += 1
        return to_relative(state.direction, Direction(_direction(width, head, cell)))


class PlanAgent:
    """The plan agent for the harness (an :data:`~snake_agent.contract.Agent`): it decides when a fruit
    appears or its plan runs out, then follows its plan."""

    def __init__(
        self,
        evaluator: Evaluator,
        rules: Rules = TRAINING_RULES,
        config: PlanConfig = EVALUATION,
        seed: int = 0,
    ) -> None:
        self.evaluator, self.rules, self.config = evaluator, rules, config
        self.rng = random.Random(seed)
        self.planner = Planner()
        self.last: Decision | None = None

    def __call__(self, state: GameState) -> RelativeAction:
        action = self.planner.next_action(state)
        if action is not None:
            return action
        self.last = run_decision(self.evaluator, state, self.rules, self.config, self.rng)
        if self.last.plan is None:
            return self.last.wait
        self.planner.follow(self.last.plan)
        return self.planner.next_action(state)


# ------------------------------------------------------------- self-play
class _Reservoir:
    """A uniform sample of a stream: at most ``capacity`` of its items (all of them if it is None)."""

    def __init__(self, capacity: int | None, rng: random.Random) -> None:
        self.capacity, self.rng = capacity, rng
        self.items: list = []
        self.seen = 0

    def offer(self, item):
        """Add ``item`` to the sample; returns the item left out to make room (``item`` itself or the one
        it replaces), or None."""
        self.seen += 1
        if self.capacity is None or len(self.items) < self.capacity:
            self.items.append(item)
            return None
        if not self.capacity:
            return item
        j = self.rng.randrange(self.seen)
        if j >= self.capacity:
            return item
        left, self.items[j] = self.items[j], item
        return left


class _Game:
    """One self-play game of the plan agent: the live game, the pending decision and the record.

    A long game keeps a uniform sample of its states: ``samples`` of all its states for mid-game starts,
    and with ``cap`` at most that many decision states and afterstates as examples (all if 0); the others
    keep their targets' bookkeeping only."""

    def __init__(
        self,
        start: Start,
        rules: Rules,
        config: PlanConfig,
        rng: random.Random,
        sampler: random.Random | None = None,
        samples: int = 0,
        cap: int = 0,
    ) -> None:
        self.start, self.rules, self.config, self.rng = start, rules, config, rng
        self.game = start.game()
        self.start_length = self.game.length
        self.planner = Planner()
        self.deciding: Generator[list[Query], Prediction, Decision] | None = None
        self.prediction: Prediction | None = None
        self.decided: list[list] = []
        """Decisions that compared options: the move they were made before, the state (None if it is not
        sampled) and the chosen option's win value."""
        self.eats: list[int] = []
        """Moves (from the agent's first) that ate a fruit without filling the board."""
        self.afters: list[GameState | None] = []
        """The afterstates of those fruits (None if not sampled, or certified)."""
        self.after_moves: list[float] = []
        """The moves value (in moves) the network gave each afterstate when its plan was chosen."""
        self.after_certain: list[bool] = []
        """Whether each afterstate was certified by a Hamiltonian cycle (:attr:`Decision.certain`)."""
        self.moves = 0
        self.leaves = 0
        sampler = random.Random(0) if sampler is None else sampler
        self.samples = _Reservoir(samples, sampler)
        self.kept = _Reservoir(cap or None, sampler)
        self.outcome: Outcome | None = None
        self.pending: Decision | None = None

    def _keep(self, kind: str, index: int) -> None:
        """Offer an example to the sample; forget the state of the one left out."""
        left = self.kept.offer((kind, index))
        if left is not None:
            kind, index = left
            if kind == "decided":
                self.decided[index][1] = None
            else:
                self.afters[index] = None

    def advance(self) -> list[Query] | None:
        """Play until a decision needs the network (its queries are returned) or the game ends (None)."""
        while self.outcome is None:
            state = self.game.state()
            if self.deciding is None:
                action = self.planner.next_action(state)
                if action is not None:
                    self._play(state, action)
                    continue
                self.deciding = decide(state, self.rules, self.config, self.rng)
                self.prediction = None
            try:
                queries = self.deciding.send(self.prediction)
                self.leaves += len(queries)
                return queries
            except StopIteration as stop:
                self.deciding = None
                decision: Decision = stop.value
                if decision.win is not None and not decision.certain:
                    self.decided.append([self.moves, state, decision.win])
                    self._keep("decided", len(self.decided) - 1)
                if decision.plan is None:
                    self._play(state, decision.wait)
                    continue
                self.pending = decision
                self.planner.follow(decision.plan)
        return None

    def _play(self, state: GameState, action: RelativeAction) -> None:
        self.samples.offer(state)
        game = self.game
        step = game.step_relative(action)
        self.moves += 1
        if step.ate_fruit and not step.won:
            after = dataclasses.replace(game.state(), fruit=None)
            self.eats.append(self.moves - 1)
            decision = self.pending
            known = (
                decision is not None and decision.plan.after.snake == after.snake and decision.win is not None
            )
            certain = known and decision.certain
            self.afters.append(None if certain else after)
            self.after_moves.append(decision.moves - decision.plan.moves if known else 0.0)
            self.after_certain.append(certain)
            if not certain:
                self._keep("afters", len(self.afters) - 1)
            self.pending = None
        limit = self.rules.limit(game.width * game.height, game.length)
        if game.won:
            self.outcome = Outcome.WON
        elif game.done:
            self.outcome = Outcome.LOST
        elif limit is not None and game.steps_since_fruit >= limit:
            self.outcome = Outcome.TIMED_OUT

    def summary(self) -> GameSummary:
        return GameSummary(
            self.start.kind,
            self.start.seed,
            self.outcome,
            self.moves,
            self.game.length - self.start_length,
            self.game.length,
            self.start_length,
            len(self.decided),
            0,
            (self.game.width, self.game.height),
            self.leaves,
            tuple(sorted(self.samples.items, key=lambda state: state.steps)),
        )

    def examples(
        self,
        beta: float,
        moves_lambda: float,
        size: int,
        cycle: bool,
        arrival: bool,
        horizon: int = 0,
        structure: bool = False,
    ) -> list[tuple]:
        """The game's decision states and afterstates as example rows (see
        :func:`snake_agent.selfplay._to_examples`).

        Win targets blend the outcome ``z`` with a value, ``(1 - beta) z + beta w``: for a decision state
        the chosen option's, for an afterstate the one chosen at the next decision (the outcome alone if
        there was none). Moves targets, won games only: TD(lambda) returns over the fruits
        (:func:`~snake_agent.selfplay.moves_returns`) with the network's values of the afterstates.
        Certified decisions and afterstates (:attr:`Decision.certain`) are no examples, since the agent
        never asks the network about them; the moves the game played from such an afterstate stand for
        its value in the returns of the ones before. States left out of the sample give no examples.

        With a ``horizon``, the moves targets are the moves the game took to eat that many more fruits
        (:func:`horizon_returns`), in units of :func:`~snake_agent.encoding.horizon_scale`, wherever the
        game got that far or filled the board, lost games included."""
        won = self.outcome is Outcome.WON
        z = float(won)
        if horizon:
            moves, afters = horizon_returns(self.moves, self.eats, won, horizon)
        else:
            moves = [0.0 if won else None] * self.moves
            afters = [0.0 if won else None] * len(self.afters)
            if won:
                values = [
                    self.moves - 1 - eat if certain else value
                    for eat, value, certain in zip(
                        self.eats, self.after_moves, self.after_certain, strict=True
                    )
                ]
                moves, afters = moves_returns(self.moves, self.eats, values, moves_lambda)
        rows = []
        for t, state, win in self.decided:
            if state is None:
                continue
            rows.append(
                (
                    encode(state, self.rules, size, cycle=cycle, arrival=arrival, structure=structure),
                    _frame_width(state),
                    (False, False, False),
                    np.zeros(3),
                    False,
                    (1.0 - beta) * z + beta * win,
                    0.0 if moves[t] is None else moves[t] / horizon_scale(state.free_cells, horizon),
                    moves[t] is not None,
                    Label.BLEND,
                    state.free_cells,
                )
            )
        following = {t: win for t, _, win in self.decided}
        for k, after in enumerate(self.afters):
            if after is None:
                continue
            win = following.get(self.eats[k] + 1)
            rows.append(
                (
                    encode(
                        after,
                        self.rules,
                        size,
                        afterstate=True,
                        cycle=cycle,
                        arrival=arrival,
                        structure=structure,
                    ),
                    _frame_width(after),
                    (False, False, False),
                    np.zeros(3),
                    False,
                    z if win is None else (1.0 - beta) * z + beta * win,
                    0.0 if afters[k] is None else afters[k] / horizon_scale(after.free_cells, horizon),
                    afters[k] is not None,
                    Label.AFTERSTATE,
                    after.free_cells,
                )
            )
        return rows


def horizon_returns(
    total: int, eats: Sequence[int], won: bool, horizon: int
) -> tuple[list[float | None], list[float | None]]:
    """The moves a game of ``total`` moves took to eat ``horizon`` more fruits, ``(from each move, from each
    fruit's afterstate)``, or until the board was full; None where it ended first without filling it.

    ``eats`` are the moves that ate a fruit without filling the board. From the state before move ``t``
    the count runs to the move that ate the ``horizon``-th fruit after it, that move included; from the
    afterstate of the ``i``-th fruit, to the move that ate the ``(i + horizon)``-th.
    """
    ends = list(eats) + ([total - 1] if won else [])
    from_moves: list[float | None] = []
    before = 0  # fruits eaten before move t
    for t in range(total):
        while before < len(eats) and eats[before] < t:
            before += 1
        k = before + horizon - 1
        from_moves.append(float(ends[k] - t + 1) if k < len(ends) else float(total - t) if won else None)
    from_afters: list[float | None] = []
    for i, eat in enumerate(eats):
        k = i + horizon
        from_afters.append(float(ends[k] - eat) if k < len(ends) else float(total - 1 - eat) if won else None)
    return from_moves, from_afters


def play(
    evaluator: Evaluator,
    starts: Sequence[Start],
    rules: Rules = TRAINING_RULES,
    config: PlanConfig = SELF_PLAY,
    *,
    seed: int | Sequence[int] = 0,
    beta: float = 0.5,
    moves_lambda: float = 0.5,
    size: int | None = None,
    samples: int = 0,
    cycle: bool = False,
    arrival: bool = False,
    max_examples: int = 0,
    horizon: int = 0,
    structure: bool = False,
    teacher: Evaluator | None = None,
    teacher_options: int = 0,
) -> tuple[list[GameSummary], Examples | None]:
    """Play a game of the plan agent from each start, all at once, and return their summaries and examples.

    Each round, every game plays until its next decision, and the options of all their decisions are
    evaluated in one batch. ``seed`` drives the agents' random choices, never the fruits. The examples are
    the states where the games decided and the afterstates they reached (:meth:`_Game.examples`), at most
    ``max_examples`` per game (a uniform sample; 0: all), encoded on a canvas of side ``size`` with or
    without the canonical cycle's inputs and the arrival planes (``cycle``, ``arrival``, as the network
    expects), their moves targets over ``horizon`` fruits if the network looks that far
    (:meth:`_Game.examples`). Each summary keeps a uniform sample of ``samples`` of its game's states for
    mid-game starts.

    With a ``teacher``, up to ``teacher_options`` of the plans of each decision, drawn at random, give
    examples too: what the teacher says of their afterstates is their target, played or not (its moves
    values only if it looks as far as ``horizon``). So the network learns the values of the plans the game
    did not take. Waiting options get none: a game that waits decides again at every move, and would
    flood the examples with them. A game keeps a uniform sample of ``max_examples`` such examples too.
    """
    if not rules.fruit_timeout:
        raise ValueError("self-play needs the fruit timeout, which turns loops into losses")
    if not starts:
        raise ValueError("no starts")
    rng = np.random.default_rng(seed)
    agents = [random.Random(int(rng.integers(1 << 62))) for _ in starts]
    games = [
        _Game(s, rules, config, agent, random.Random(int(rng.integers(1 << 62))), samples, max_examples)
        for s, agent in zip(starts, agents, strict=True)
    ]
    size = size or max(max(s.state.width, s.state.height) for s in starts)
    picker = random.Random(int(rng.integers(1 << 62)))
    labels = {id(game): _Reservoir(max_examples or None, picker) for game in games}
    waiting = games
    while waiting:
        asking, queries, counts = [], [], []
        for game in waiting:
            batch = game.advance()
            if batch is not None:
                asking.append(game)
                queries += batch
                counts.append(len(batch))
        if queries:
            prediction = evaluator(queries)
            offset = 0
            for game, count in zip(asking, counts, strict=True):
                game.prediction = prediction.part(offset, offset + count)
                offset += count
            if teacher is not None and teacher_options:
                picks: list[int] = []
                owners: list[int] = []
                offset = 0
                for game, count in zip(asking, counts, strict=True):
                    plans = [i for i in range(offset, offset + count) if queries[i].afterstate]
                    chosen = picker.sample(plans, min(teacher_options, len(plans)))
                    picks += chosen
                    owners += [id(game)] * len(chosen)
                    offset += count
                if picks:
                    said = (
                        prediction.take(picks)
                        if teacher is evaluator
                        else teacher([queries[i] for i in picks])
                    )
                    for r, (i, owner) in enumerate(zip(picks, owners, strict=True)):
                        labels[owner].offer(
                            (queries[i], float(said.win[r]), float(said.moves[r]), said.horizon == horizon)
                        )
        waiting = asking
    rows = [
        row
        for game in games
        for row in game.examples(beta, moves_lambda, size, cycle, arrival, horizon, structure)
    ]
    rows += [
        (
            encode(
                query.state,
                query.rules,
                size,
                afterstate=True,
                cycle=cycle,
                arrival=arrival,
                structure=structure,
            ),
            _frame_width(query.state),
            (False, False, False),
            np.zeros(3),
            False,
            win,
            moves,
            has_moves,
            Label.AFTERSTATE,
            query.state.free_cells,
        )
        for game in games
        for query, win, moves, has_moves in labels[id(game)].items
    ]
    summaries = [game.summary() for game in games]
    return summaries, _to_examples(rows) if rows else None
