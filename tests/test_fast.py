import random

import numpy as np
import pytest

from snake_agent import fast
from snake_agent.contract import TRAINING_RULES
from snake_agent.plans import EVALUATION, _View, candidates
from snake_agent.survival import Board, MoveClass, arrival_times, classify_moves, opening_times
from snake_game import Direction, GameConfig, SnakeGame
from snake_game.policies import GreedyPolicy

CODES = {MoveClass.FATAL: 0, MoveClass.WON: 1, MoveClass.CERTIFIED: 2, MoveClass.UNKNOWN: 3}


def wandering_states(side, games, moves, rng):
    """States of games that mostly chase the fruit and sometimes turn at random."""
    for seed in range(games):
        game = SnakeGame(GameConfig(side, side + seed % 2), seed=seed)
        greedy = GreedyPolicy()
        for _ in range(moves):
            if game.done:
                break
            state = game.state()
            yield state
            safe = game.safe_directions()
            game.step(greedy(state) if rng.random() < 0.7 or not safe else rng.choice(safe))


@pytest.mark.parametrize("side", [4, 7, 12])
def test_the_kernels_agree_with_the_survival_searches(side):
    rng = random.Random(side)
    checked = 0
    for state in wandering_states(side, 4, 400, rng):
        board = Board(state)
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        assert [board.release(c) if board.release(c) > 0 else 0 for c in range(state.num_cells)] == list(
            release
        )
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        fruit = -1 if state.fruit is None else state.fruit[1] * state.width + state.fruit[0]
        assert list(fast.arrival(release, nbr, head, heading, -1)) == arrival_times(board)
        assert list(fast.arrival(release, nbr, head, heading, fruit)) == arrival_times(board, fruit)
        assert list(fast.opening(release, nbr, head, heading)) == opening_times(board)
        assert fast.certificate(release, nbr, head, heading) == board.has_survival_certificate()
        loop = board.certificate_loop()
        assert list(fast.certificate_loop(release, body, nbr, head, heading)) == (loop or [])
        if not state.done:
            classes = fast.move_classes(release, nbr, head, heading, fruit, state.length)
            assert list(classes) == [CODES[c] for c in classify_moves(state)]
        checked += 1
    assert checked > 150


def test_compiled_and_plain_kernels_agree():
    if not fast.COMPILED:
        pytest.skip("Numba is not installed: the kernels run plain already")
    rng = random.Random(0)
    for state in wandering_states(8, 2, 150, rng):
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        for kernel in (fast.opening, fast.reach):
            compiled = np.stack(np.broadcast_arrays(kernel(release, nbr, head, heading)))
            plain = np.stack(np.broadcast_arrays(kernel.py_func(release, nbr, head, heading)))
            assert np.array_equal(compiled, plain)
        state_a, state_b = fast.generator(7), fast.generator(7)
        assert [fast.below(state_a, 1000) for _ in range(50)] == [
            fast.below.py_func(state_b, 1000) for _ in range(50)
        ]


def test_the_generator_is_seeded_and_spreads():
    a, b = fast.generator(3), fast.generator(3)
    draws = [fast.uniform(a) for _ in range(2000)]
    assert draws == [fast.uniform(b) for _ in range(2000)]
    assert 0.0 < min(draws) and max(draws) < 1.0 and abs(np.mean(draws) - 0.5) < 0.03
    assert fast.generator(0)[0] != 0  # a zero state would stay zero


@pytest.mark.parametrize("side", [6, 10])
def test_kernel_afterstates_match_the_states_the_plans_reach(side):
    rng = random.Random(side)
    checked = 0
    for state in wandering_states(side, 3, 120, rng):
        if state.done or state.fruit is None:
            continue
        view = _View(state)
        for plan in candidates(state, TRAINING_RULES, EVALUATION, rng):
            release, head, heading = view.after(plan.cells)
            after = plan.after
            assert np.array_equal(release, fast.release_of(fast.flat(after), state.num_cells))
            assert head == after.head[1] * side + after.head[0] and heading == int(after.direction)
            assert view.certified(plan.cells) == (after.won or Board(after).has_survival_certificate())
            checked += 1
    assert checked > 200


def test_shortest_paths_and_extensions_are_safe():
    rng = random.Random(1)
    checked = 0
    for state in wandering_states(9, 3, 200, rng):
        if state.done or state.fruit is None:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        fruit = state.fruit[1] * state.width + state.fruit[0]
        arrival = fast.arrival(release, nbr, head, heading, -1)
        if arrival[fruit] <= 0:
            continue
        generator = fast.generator(checked)
        for path in fast.shortest_paths(arrival, nbr, fruit, 4, generator):
            longer = fast.extend(path, release, nbr, state.width, head, heading, fruit, 12, generator)
            for cells in (path, longer):
                game = SnakeGame.from_state(state, seed=0)
                for cell in cells:
                    x, y = game.head
                    step = game.step(Direction(fast.direction(state.width, y * state.width + x, int(cell))))
                    assert not step.lost
                assert game.length == state.length + 1  # ate at the end, not before
            assert len(longer) - len(path) in range(0, 13, 2) and set(path) <= set(longer.tolist())
            checked += 1
    assert checked > 50


def test_persistence_counts_the_waits_of_the_fruits_after_the_next():
    times = np.array([0, 3, 10, 25, 7, 40], dtype=np.int64)
    release = np.array([5, 0, 0, 0, 0, 2], dtype=np.int64)  # cells 1 to 4 are free
    for unit in (1.0, 4.0, 5.0, 30.0):
        waits = [sum(max(0.0, t - j * unit) for j in range(1, 100)) for t in (3, 10, 25, 7)]
        assert fast.persistence(times, release, unit) == pytest.approx(np.mean(waits))
    assert fast.persistence(times, np.ones(6, dtype=np.int64), 4.0) == 0.0  # no free cell


def test_a_hugging_path_is_a_safe_shortest_path_beside_the_most_blocked_sides():
    def blocked(path, release, nbr):
        return sum(
            sum(1 for d in range(4) if nbr[c, d] < 0 or release[nbr[c, d]] > t)
            for t, c in enumerate(path.tolist(), 1)
        )

    rng = random.Random(2)
    checked = 0
    for state in wandering_states(9, 3, 200, rng):
        if state.done or state.fruit is None:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        fruit = state.fruit[1] * state.width + state.fruit[0]
        arrival = fast.arrival(release, nbr, head, heading, -1)
        if arrival[fruit] <= 0:
            continue
        hug = fast.hugging_path(arrival, release, nbr, fruit, fast.generator(checked))
        assert len(hug) == arrival[fruit] and hug[-1] == fruit
        game = SnakeGame.from_state(state, seed=0)
        for cell in hug:
            x, y = game.head
            assert not game.step(Direction(fast.direction(state.width, y * state.width + x, int(cell)))).lost
        assert game.length == state.length + 1
        others = fast.shortest_paths(arrival, nbr, fruit, 8, fast.generator(checked + 1))
        assert all(blocked(hug, release, nbr) >= blocked(path, release, nbr) for path in others)
        checked += 1
    assert checked > 50


def test_filling_the_gaps_keeps_a_path_safe_and_takes_only_strips_one_cell_wide():
    rng = random.Random(3)
    filled = 0
    for state in wandering_states(10, 4, 250, rng):
        if state.done or state.fruit is None:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        fruit = state.fruit[1] * state.width + state.fruit[0]
        arrival = fast.arrival(release, nbr, head, heading, -1)
        if arrival[fruit] <= 0:
            continue
        path = fast.shortest_paths(arrival, nbr, fruit, 1, fast.generator(filled))[0]
        longer = fast.fill_gaps(path, release, nbr, state.width, head, heading, fruit, fast.generator(filled))
        assert (len(longer) - len(path)) % 2 == 0 and set(path.tolist()) <= set(longer.tolist())
        added = set(longer.tolist()) - set(path.tolist())
        assert all(release[c] == 0 and c != fruit for c in added)
        game = SnakeGame.from_state(state, seed=0)
        for cell in longer:
            x, y = game.head
            assert not game.step(Direction(fast.direction(state.width, y * state.width + x, int(cell)))).lost
        assert game.length == state.length + 1
        filled += len(added) > 0
    assert filled > 20


def test_the_certificate_step_is_the_loops_first_move_and_avoids_a_cell():
    rng = random.Random(4)
    checked = avoided = 0
    for state in wandering_states(8, 3, 250, rng):
        if state.done:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        loop = fast.certificate_loop(release, body, nbr, head, heading)
        step = fast.certificate_step(release, nbr, head, heading, -1)
        assert step == (loop[0] if len(loop) else -1)
        if len(loop) > 1:
            cell = int(loop[0])  # kept out, the loop must start elsewhere, or there is none
            other = fast.certificate_step(release, nbr, head, heading, cell)
            assert other != cell
            if other >= 0:
                moved = fast.moved_release(release, np.array([other], dtype=np.int64), len(body))
                assert fast.certificate(moved, nbr, other, fast.step_direction(nbr, head, other))
                avoided += 1
        checked += 1
    assert checked > 150 and avoided > 10


def test_a_rescue_path_is_safe_eats_at_its_end_and_keeps_a_certificate():
    rng = random.Random(5)
    found = 0
    for state in wandering_states(8, 6, 300, rng):
        if state.done or state.fruit is None:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        fruit = state.fruit[1] * state.width + state.fruit[0]
        path = fast.safe_path(
            release, nbr, head, heading, len(body), fruit, 120, 5_000, 2, fast.generator(found)
        )
        if not len(path):
            continue
        assert path[-1] == fruit and fruit not in path[:-1].tolist() and len(set(path.tolist())) == len(path)
        game = SnakeGame.from_state(state, seed=0)
        for cell in path:
            x, y = game.head
            assert not game.step(Direction(fast.direction(state.width, y * state.width + x, int(cell)))).lost
        assert game.length == state.length + 1
        after = fast.after_release(release, path, len(body))
        before = int(path[-2]) if len(path) > 1 else head
        assert game.won or fast.certificate(after, nbr, fruit, fast.step_direction(nbr, before, fruit))
        found += 1
    assert found > 100


def test_exposed_cells_are_free_cells_that_trap_the_next_fruit():
    rng = random.Random(6)
    checked = 0
    for state in wandering_states(8, 4, 250, rng):
        if state.done:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        count = fast.exposed(release, nbr, head, heading, len(body), 2, fast.generator(checked))
        free = int(np.sum(release == 0))
        assert 0 <= count <= free
        if count == 0:  # every free cell is either avoided while waiting or eaten safely by a shortest path
            for c in np.flatnonzero(release == 0).tolist():
                waits = fast.certificate_step(release, nbr, head, heading, c) >= 0
                arrival = fast.arrival(release, nbr, head, heading, -1)
                assert waits or arrival[c] > 0
        checked += 1
    empty = SnakeGame(GameConfig(8, 8), seed=0).state()
    body = fast.flat(empty)
    release = fast.release_of(body, empty.num_cells)
    nbr = fast.grid(8, 8)
    assert (
        fast.exposed(release, nbr, int(body[0]), int(empty.direction), len(body), 2, fast.generator(0)) == 0
    )
    assert checked > 150


def test_the_long_loop_closes_through_the_segment_nearest_the_tail():
    rng = random.Random(7)
    checked = longer = 0
    for state in wandering_states(8, 4, 250, rng):
        if state.done:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        short = fast.certificate_loop(release, body, nbr, head, heading)
        loop = fast.long_loop(release, body, nbr, head, heading)
        assert len(loop) > 0 or len(short) == 0
        if not len(short):
            continue
        assert loop[-1] == head and len(set(loop.tolist())) == len(loop)
        previous = head  # a closed loop: each cell beside the one before, the first beside the head
        for cell in loop.tolist():
            assert fast.step_direction(nbr, previous, cell) >= 0
            previous = cell
        entered = [int(np.flatnonzero(release[cells] > 0)[0]) for cells in (loop, short)]
        for cells, first in zip((loop, short), entered, strict=True):
            assert not release[cells[:first]].any()  # free cells, then the body back to the head
            k = len(body) - release[cells[first]]
            assert cells[first:].tolist() == body[k::-1].tolist()
        assert release[loop[entered[0]]] <= release[short[entered[1]]]
        longer += len(loop) > len(short)
        checked += 1
    assert checked > 150 and longer > 0


def test_the_loop_structure_counts_the_cells_off_the_loop_and_their_partners():
    rng = random.Random(8)
    checked = singles_seen = 0
    for state in wandering_states(8, 4, 250, rng):
        if state.done:
            continue
        body = fast.flat(state)
        cells, width = state.num_cells, state.width
        release = fast.release_of(body, cells)
        nbr = fast.grid(width, state.height)
        head, heading = int(body[0]), int(state.direction)
        off, partner, slack, holes, cost, singles = fast.loop_structure(
            release, body, nbr, width, head, heading
        )
        loop = fast.long_loop(release, body, nbr, head, heading)
        if not len(loop):
            assert off.all() and (slack, cost, singles) == (0, 0, 0) and holes == cells - len(body)
            continue
        assert not off[head] and not off[loop].any() and holes == int(off.sum())
        assert slack >= 0 and slack + len(body) + holes == cells
        x, y = np.arange(cells) % width, np.arange(cells) // width
        expected_singles = expected_cost = 0
        for c in np.flatnonzero(off).tolist():
            if any(nbr[c, d] >= 0 and off[nbr[c, d]] for d in range(4)):
                assert partner[c] == 1
                continue
            others = [o for o in np.flatnonzero(off).tolist() if (x[o] + y[o]) % 2 != (x[c] + y[c]) % 2]
            distance = min((abs(x[o] - x[c]) + abs(y[o] - y[c]) for o in others), default=0)
            assert partner[c] == distance
            expected_singles += 1
            expected_cost += max(distance - 1, 0)
        assert (singles, cost) == (expected_singles, expected_cost) and not partner[~off].any()
        singles_seen += singles > 0
        checked += 1
    assert checked > 150 and singles_seen > 10


def test_a_tidy_walk_is_safe_and_eats_the_fruit_at_its_end():
    rng = random.Random(9)
    found = 0
    for state in wandering_states(8, 6, 300, rng):
        if state.done or state.fruit is None:
            continue
        body = fast.flat(state)
        release = fast.release_of(body, state.num_cells)
        nbr = fast.grid(state.width, state.height)
        head, heading = int(body[0]), int(state.direction)
        fruit = state.fruit[1] * state.width + state.fruit[0]
        for absorb in (True, False):
            for flip in (0, 1, 2):
                for skip in (0, 1):
                    walk = fast.tidy_walk(
                        release,
                        body,
                        nbr,
                        state.width,
                        head,
                        heading,
                        fruit,
                        2 * state.num_cells,
                        absorb,
                        flip,
                        skip,
                        fast.generator(found),
                    )
                    if not len(walk):
                        continue
                    assert walk[-1] == fruit and fruit not in walk[:-1].tolist()
                    game = SnakeGame.from_state(state, seed=0)
                    for cell in walk.tolist():
                        x, y = game.head
                        at = y * state.width + x
                        assert fast.step_direction(nbr, at, cell) >= 0
                        assert not game.step(Direction(fast.direction(state.width, at, cell))).lost
                    assert game.length == state.length + 1  # ate at the end, not before
                    found += 1
    assert found > 100
