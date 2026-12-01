"""Network inputs for milestone M1: one state per evaluation, in the head's frame.

The board is rotated so that the snake heads up: relative actions then always
point to the same three cells (left, up, right of the head), and the network
needs to learn only one orientation. Mirroring left and right (which swaps the
``LEFT`` and ``RIGHT`` actions) is the remaining symmetry; :func:`mirror` applies
it for augmentation.

Everything is exact preprocessing of the public state, measured in cells rather
than in fractions of the board where it matters for transfer across sizes:

* cell planes (:data:`PLANES`): the body with its release times, the fruit, the
  free cells the head can reach and how far, the slack of the body cells at the
  edge of that region (the survival certificate's ingredients), and the
  canonical Hamiltonian cycle: each cell's distance ahead of the head along it,
  its next cell, the free arc inside the envelope and the holes behind the tail;
* per-action features (:data:`ACTION_FEATURES`): the move classes of
  :func:`~snake_agent.survival.classify_moves`, whether the move eats, and
  whether it is inside the envelope and by how much it jumps;
* global features (:data:`GLOBALS`): occupancy, the fruit-timeout budget of
  decision 3, whether this is an *afterstate* (just after eating, fruit not yet
  placed), whether the body is in cycle order, and a few distances.

Geometry is size-independent: no plane holds absolute or normalized coordinates,
and the walls enter as distances in cells. Boards are placed in the top-left
corner of a ``size`` x ``size`` canvas, so 4x4 and 6x6 states can share a batch;
the ``valid`` plane marks real cells.

The moves head predicts the expected moves until the board is full, given that
it is filled, in units of :func:`moves_scale`: the plain cycle's expected moves
to fill the remaining free cells.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from snake_game import Direction, GameState, RelativeAction

from . import fast
from .contract import Rules
from .cycles import CycleEnvelope
from .exact import standard_starts
from .survival import MoveClass, neighbour_table

PLANES = (
    "valid",
    "head",
    "body",
    "tail",
    "fruit",
    "release",  # moves until the segment moves away (no eating), / N
    "release_cells",  # the same in cells, saturating at 16
    "reach",  # free cells the head can reach through free cells
    "distance",  # their shortest distance from the head, / N
    "slack",  # body cells next to that region: arrival minus release, / N, clipped to [-1, 1]
    "toward_up",  # each segment's direction to the one in front of it, in the head's frame
    "toward_right",
    "toward_down",
    "toward_left",
    "cycle_ahead",  # steps along the canonical cycle from the head, / N
    "cycle_up",  # each cell's next cell along the cycle, in the head's frame
    "cycle_right",
    "cycle_down",
    "cycle_left",
    "envelope_free",  # free cells the envelope lets the head jump to (in cycle order only)
    "hole",  # free cells behind the tail along the cycle (in cycle order only)
    "wall_up",  # distance in cells to the wall ahead of the head (in its frame), saturating at 16, / 16
    "wall_right",
    "wall_down",
    "wall_left",
    "arrival",  # the earliest move the head can enter each cell, through cells vacated in time, / N
    "arrival_cells",  # the same in cells, saturating at 16
    "unreached",  # free cells it cannot reach that way (they wait for the body to move away)
    "same_colour",  # cells of the head's colour on the chessboard
    "off_loop",  # cells off the survival certificate's loop
    "partner",  # their distance to the nearest such cell of the other colour, saturating at 16, / 16
)
STRUCTURE_PLANES = 3
"""The last planes, the loop's structure: networks without
:attr:`~snake_agent.network.NetworkConfig.structure` do not read them."""
ARRIVAL_PLANES = 3
"""The arrival times, the planes before those: networks without
:attr:`~snake_agent.network.NetworkConfig.arrival` do not read them."""
GLOBALS = (
    "occupancy",
    "free",
    "side",  # board side / 20
    "timeout_enabled",
    "timeout_configured",
    "timeout_left",
    "afterstate",
    "in_cycle_order",
    "fruit_ahead",  # steps along the cycle to the fruit, / N (in cycle order only)
    "tail_ahead",
    "certified",  # the state itself has a survival certificate
    "loop_slack",  # free cells on the certificate's loop, saturating at 16, / 16
    "off_loop_cells",  # cells off it, / N
    "single_holes",  # cells off it without a partner beside them, saturating at 16, / 16
    "hole_cost",  # the distances that those are from their partners, added up, saturating at 64, / 64
)
STRUCTURE_GLOBALS = 4
"""The last global features, the loop's structure: networks without
:attr:`~snake_agent.network.NetworkConfig.structure` do not read them."""
ACTION_FEATURES = ("fatal", "won", "certified", "lost", "unknown", "eats", "envelope", "jump")
MOVE_CLASSES = (MoveClass.FATAL, MoveClass.WON, MoveClass.CERTIFIED, MoveClass.LOST, MoveClass.UNKNOWN)
_KERNEL_CLASSES = (MoveClass.FATAL, MoveClass.WON, MoveClass.CERTIFIED, MoveClass.UNKNOWN)
"""The move classes by the codes of :func:`~snake_agent.fast.move_classes`."""
SATURATION = 16
"""Cell counts saturate here in the ``release_cells`` and ``wall_*`` planes."""
_P = {name: i for i, name in enumerate(PLANES)}
_G = {name: i for i, name in enumerate(GLOBALS)}
_A = {name: i for i, name in enumerate(ACTION_FEATURES)}


def moves_scale(free: int) -> float:
    """``F(F + 3) / 4``: the plain cycle's expected moves to fill ``free`` cells, the moves head's unit.

    Following the cycle, the next fruit is on average ``(F + 1) / 2`` cells
    ahead when ``F`` cells are free; summing over ``F, F - 1, ..., 1`` gives
    ``F(F + 3) / 4``, which keeps the head's targets of order 1 through most of a
    game. A won game can take many times as long, for example when a late fruit
    appears in a hole behind the tail: see :func:`moves_ceiling`.
    """
    return free * (free + 3) / 4


def horizon_scale(free: int, horizon: int = 0) -> float:
    """The moves head's unit when it predicts the moves until ``horizon`` more fruits are eaten (0: until
    the board is full): the plain cycle's expected moves for those ``k = min(horizon, F)`` fruits,
    ``k(2F - k + 3) / 4``, which is :func:`moves_scale` when ``k = F``."""
    k = free if horizon <= 0 else min(horizon, free)
    return k * (2 * free - k + 3) / 4


def horizon_ceiling(cells: int, free: int, horizon: int = 0) -> float:
    """The most moves the next ``k = min(horizon, F)`` fruits can take under the fruit timeout, each within
    ``N + L`` moves, in units of :func:`horizon_scale` (:func:`moves_ceiling` for the whole game)."""
    if free <= 0:
        return 0.0
    k = free if horizon <= 0 else min(horizon, free)
    return (k * (2 * cells - free) + k * (k - 1) / 2) / horizon_scale(free, horizon)


def moves_ceiling(cells: int, free: int) -> float:
    """The most moves a won game can still take under the fruit timeout, in units of :func:`moves_scale`.

    Each of the ``F = free`` remaining fruits is eaten within ``N + L`` moves,
    ``L`` being the length at the time, so the board fills within
    ``2NF - F(F + 1) / 2`` moves: from about 6 units at the start of a game to
    ``2N - 1`` for the last fruit.
    """
    if free <= 0:
        return 0.0
    return (2 * cells * free - free * (free + 1) / 2) / moves_scale(free)


@dataclass(frozen=True)
class Encoded:
    """One encoded state: ``planes (C, size, size)``, ``actions (3, A)``, ``globals (G,)``.

    ``head`` is the head's flat index ``y * size + x`` in the canvas; the cells
    of the three relative actions are left of it, above it and right of it.
    """

    planes: np.ndarray
    actions: np.ndarray
    globals: np.ndarray
    head: int


@functools.cache
def canonical_envelope(width: int, height: int) -> CycleEnvelope | None:
    """The envelope of the board's canonical cycle; None if the board has none.

    The canonical cycle is the one the standard start is aligned with, which
    defines the T1 envelope (:meth:`CycleEnvelope.for_state`).
    """
    try:
        start = standard_starts(width, height)[0]
    except ValueError:  # too small for the standard start
        return None
    return CycleEnvelope.for_state(start)


@functools.cache
def canonical_cycle(width: int, height: int) -> np.ndarray | None:
    """Position along the board's canonical cycle of each flat cell; None if the board has none."""
    envelope = canonical_envelope(width, height)
    if envelope is None:
        return None
    position = np.zeros(width * height, dtype=np.int64)
    for (x, y), i in envelope.position.items():
        position[y * width + x] = i
    position.flags.writeable = False
    return position


@functools.cache
def _successor_directions(width: int, height: int) -> np.ndarray | None:
    """Direction from each cell to its next cell along the canonical cycle."""
    position = canonical_cycle(width, height)
    if position is None:
        return None
    cells = width * height
    at = np.empty(cells, dtype=np.int64)
    at[position] = np.arange(cells)
    neighbours = neighbour_table(width, height)
    directions = np.array([neighbours[c].index(int(at[(position[c] + 1) % cells])) for c in range(cells)])
    directions.flags.writeable = False
    return directions


def _rotated(cell_x: np.ndarray, cell_y: np.ndarray, k: int, width: int, height: int) -> tuple:
    """Coordinates after ``np.rot90(plane, k)`` of a ``height`` x ``width`` plane."""
    if k == 0:
        return cell_x, cell_y
    if k == 1:
        return cell_y, width - 1 - cell_x
    if k == 2:
        return width - 1 - cell_x, height - 1 - cell_y
    return height - 1 - cell_y, cell_x


def encode(
    state: GameState,
    rules: Rules,
    size: int | None = None,
    *,
    afterstate: bool = False,
    classes: tuple[MoveClass, MoveClass, MoveClass] | None = None,
    cycle: bool = True,
    arrival: bool = False,
    structure: bool = False,
) -> Encoded:
    """Encode a running ``state``; with ``afterstate`` its fruit is ignored (not yet placed).

    ``classes`` overrides the move classes, for instance with ``LOST`` moves
    found by a proof search at the root; by default they come from
    :func:`classify_moves` without one. Without ``cycle`` the canonical cycle's
    inputs stay zero, as on a board that has no cycle: for an agent that must
    not lean on it (:mod:`snake_agent.plans`). With ``arrival`` the arrival
    planes hold :func:`~snake_agent.survival.arrival_times`; otherwise they stay
    zero. With ``structure`` the last planes and global features describe the
    survival certificate's loop (:func:`~snake_agent.fast.loop_structure`), and
    the colours of the chessboard: what decides a free endgame
    (``snake_agent/README.md``, free play to 100%).
    """
    width, height = state.width, state.height
    cells = width * height
    size = max(width, height) if size is None else size
    if size < max(width, height):
        raise ValueError(f"a {width}x{height} board does not fit a {size}x{size} canvas")
    length = state.length
    flat = fast.flat(state)
    head, tail = int(flat[0]), int(flat[-1])
    fruit = -1 if afterstate or state.fruit is None else state.fruit[1] * width + state.fruit[0]

    planes = np.zeros((len(PLANES), cells), dtype=np.float32)
    planes[_P["valid"]] = 1.0
    planes[_P["head"], head] = 1.0
    planes[_P["body"], flat[1:]] = 1.0
    planes[_P["tail"], tail] = 1.0
    if fruit >= 0:
        planes[_P["fruit"], fruit] = 1.0
    release = np.arange(length, 0, -1)
    planes[_P["release"], flat] = release / cells
    planes[_P["release_cells"], flat] = np.minimum(release, SATURATION) / SATURATION

    # Free cells reachable from the head, their distance, and the slack of the body cells around them.
    neighbours = fast.grid(width, height)
    heading = int(state.direction)
    release_of = fast.release_of(flat, cells)
    distance_, slack_ = fast.reach(release_of, neighbours, head, heading)
    occupied = release_of > 0
    if arrival:
        times = fast.arrival(release_of, neighbours, head, heading, -1)
        reached = times > 0
        planes[_P["arrival"]] = np.where(reached, times, 0) / cells
        planes[_P["arrival_cells"]] = np.where(reached, np.minimum(times, SATURATION), 0) / SATURATION
        planes[_P["unreached"]] = ~reached & ~occupied
    reach = (distance_ > 0) & ~occupied
    planes[_P["reach"]] = reach
    planes[_P["distance"]] = np.where(reach, distance_, 0) / cells
    edge = slack_ > fast.UNSEEN
    planes[_P["slack"]] = np.where(edge, np.clip(slack_ / cells, -1.0, 1.0), 0.0)

    k = heading  # quarter turns that bring the heading up
    toward = np.full(cells, -1, dtype=np.int64)
    if length > 1:  # each segment's direction to the one in front of it
        dx = flat[:-1] % width - flat[1:] % width
        dy = flat[:-1] // width - flat[1:] // width
        toward[flat[1:]] = np.where(dy == -1, 0, np.where(dx == 1, 1, np.where(dy == 1, 2, 3)))
    for d in range(4):  # absolute direction d points (d - k) % 4 in the head's frame
        planes[_P["toward_up"] + (d - k) % 4] = toward == d

    globals_ = np.zeros(len(GLOBALS), dtype=np.float32)
    position = canonical_cycle(width, height) if cycle else None
    in_order = False
    jumps: dict[Direction, int] = {}
    if position is not None:
        ahead = (position - position[head]) % cells
        planes[_P["cycle_ahead"]] = ahead / cells
        successor = _successor_directions(width, height)
        for d in range(4):
            planes[_P["cycle_up"] + (d - k) % 4] = successor == d
        order = position[flat[::-1]]
        in_order = int(np.sum(np.diff(order) % cells)) < cells
        if in_order:
            tail_ahead = int(ahead[tail]) if length > 1 else cells
            limit = tail_ahead if fruit < 0 else min(tail_ahead, int(ahead[fruit]))
            free = ~occupied
            planes[_P["envelope_free"]] = free & (ahead > 0) & (ahead <= limit)
            planes[_P["hole"]] = free & (ahead > tail_ahead)
            globals_[_G["fruit_ahead"]] = 0.0 if fruit < 0 else ahead[fruit] / cells
            globals_[_G["tail_ahead"]] = tail_ahead / cells
            if not afterstate:
                jumps = canonical_envelope(width, height).moves(state)

    globals_[_G["occupancy"]] = length / cells
    globals_[_G["free"]] = (cells - length) / cells
    globals_[_G["side"]] = max(width, height) / 20
    budget = _G["timeout_enabled"]
    globals_[budget : budget + 3] = rules.budget_features(state)
    globals_[_G["afterstate"]] = float(afterstate)
    globals_[_G["in_cycle_order"]] = float(in_order)
    globals_[_G["certified"]] = float(fast.certificate(release_of, neighbours, head, heading))
    if structure:
        colours = _colours(width, height)
        planes[_P["same_colour"]] = colours == colours[head]
        off, partner, slack, holes, cost, singles = fast.loop_structure(
            release_of, flat, neighbours, width, head, heading
        )
        planes[_P["off_loop"]] = off
        planes[_P["partner"]] = np.minimum(partner, SATURATION) / SATURATION
        globals_[_G["loop_slack"]] = min(slack, SATURATION) / SATURATION
        globals_[_G["off_loop_cells"]] = holes / cells
        globals_[_G["single_holes"]] = min(singles, SATURATION) / SATURATION
        globals_[_G["hole_cost"]] = min(cost, 64) / 64

    actions = np.zeros((3, len(ACTION_FEATURES)), dtype=np.float32)
    if not afterstate:
        if classes is None:
            codes = fast.move_classes(release_of, neighbours, head, heading, fruit, length)
            classes = tuple(_KERNEL_CLASSES[code] for code in codes)
        direction = state.direction
        for a in RelativeAction:
            actions[a, MOVE_CLASSES.index(classes[a])] = 1.0
            target = neighbours[head, direction.turn(a)]
            actions[a, _A["eats"]] = float(target >= 0 and target == fruit)
            jump = jumps.get(direction.turn(a))
            if jump is not None:
                actions[a, _A["envelope"]] = 1.0
                actions[a, _A["jump"]] = jump / cells

    # Rotate into the head's frame and place on the canvas.
    grid = planes.reshape(len(PLANES), height, width)
    grid = np.rot90(grid, k, axes=(1, 2))
    canvas = np.zeros((len(PLANES), size, size), dtype=np.float32)
    rows, columns = grid.shape[1], grid.shape[2]
    canvas[:, :rows, :columns] = grid
    canvas[_WALLS, :rows, :columns] = _walls(rows, columns)
    hx, hy = _rotated(np.array(head % width), np.array(head // width), k, width, height)
    return Encoded(canvas, actions, globals_, int(hy) * size + int(hx))


_WALLS = slice(_P["wall_up"], _P["wall_left"] + 1)


@functools.cache
def _colours(width: int, height: int) -> np.ndarray:
    """Each flat cell's colour on the chessboard."""
    y, x = np.mgrid[0:height, 0:width]
    colours = ((x + y) & 1).ravel()
    colours.flags.writeable = False
    return colours


@functools.cache
def _walls(rows: int, columns: int) -> np.ndarray:
    """The four ``wall_*`` planes (up, right, down, left) of a ``rows`` x ``columns`` board."""
    y, x = np.mgrid[0:rows, 0:columns]
    distances = np.stack([y, columns - 1 - x, rows - 1 - y, x])
    walls = (np.minimum(distances, SATURATION) / SATURATION).astype(np.float32)
    walls.flags.writeable = False
    return walls


def stack(encoded: list[Encoded]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batch arrays ``(planes, actions, globals, head)`` of encodings on the same canvas."""
    return (
        np.stack([e.planes for e in encoded]),
        np.stack([e.actions for e in encoded]),
        np.stack([e.globals for e in encoded]),
        np.array([e.head for e in encoded], dtype=np.int64),
    )


_MIRRORED_PLANES = np.arange(len(PLANES))
for _prefix in ("toward", "cycle", "wall"):
    _i, _j = _P[f"{_prefix}_right"], _P[f"{_prefix}_left"]
    _MIRRORED_PLANES[_i], _MIRRORED_PLANES[_j] = _j, _i


def mirror(
    planes: np.ndarray,
    actions: np.ndarray,
    head: np.ndarray,
    width: np.ndarray,
    policy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Left-right mirror images of a batch: planes, per-action features, head indices and policies.

    ``width`` is each board's width in the head's frame (its canvas columns in
    use). Directions right and left swap, and so do the ``LEFT`` and ``RIGHT``
    actions. Global features are unchanged.
    """
    planes = planes[:, _MIRRORED_PLANES].copy()
    size = planes.shape[-1]
    for i, w in enumerate(width):
        planes[i, :, :, :w] = planes[i, :, :, :w][:, :, ::-1].copy()
    head_y, head_x = np.divmod(head, size)
    head = head_y * size + (width - 1 - head_x)
    actions = actions[:, ::-1].copy()
    if policy is not None:
        policy = policy[:, ::-1].copy()
    return planes, actions, head, policy
