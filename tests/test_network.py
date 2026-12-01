import dataclasses
import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from snake_agent.contract import TRAINING_RULES  # noqa: E402
from snake_agent.encoding import ARRIVAL_PLANES, PLANES, encode, stack  # noqa: E402
from snake_agent.network import (  # noqa: E402
    NetworkConfig,
    NetworkEvaluator,
    SnakeNet,
    SnakeTransformer,
    build,
    from_bytes,
    load,
    save,
    tensors,
    to_bytes,
    widen,
)
from snake_agent.search import Query, run_search  # noqa: E402
from snake_agent.selfplay import free_starts, play, standard_starts  # noqa: E402
from snake_game import GameConfig, SnakeGame  # noqa: E402

SMALL = NetworkConfig(channels=16, blocks=2, hidden=32)


def network(seed=0, config=SMALL):
    torch.manual_seed(seed)
    model = SnakeNet(config)
    # Break the identity start of the residual blocks so that every layer matters in the tests.
    with torch.no_grad():
        for block in model.blocks:
            block.conv2.weight.normal_(0.0, 0.1)
    return model.eval()


def states(width, height, count=12, seed=0):
    game = SnakeGame(GameConfig(width, height), seed=seed)
    rng = np.random.default_rng(seed)
    collected = []
    while not game.done and len(collected) < count:
        collected.append(game.state())
        safe = game.safe_directions()
        game.step(safe[int(rng.integers(len(safe)))] if safe else game.direction)
    return collected


def test_outputs_have_one_row_per_state():
    model = network()
    batch = stack([encode(s, TRAINING_RULES) for s in states(6, 6)])
    logits, win, moves = model(*tensors(batch))
    assert logits.shape == (12, 3) and win.shape == (12,) and moves.shape == (12,)
    assert (moves >= 0).all()


def test_the_network_does_not_see_the_canvas_around_a_board():
    """A 4x4 board gives the same outputs on its own canvas and padded into a 6x6 one."""
    model = network(1)
    board = states(4, 4, seed=3)
    alone = model(*tensors(stack([encode(s, TRAINING_RULES) for s in board])))
    padded = model(*tensors(stack([encode(s, TRAINING_RULES, size=6) for s in board])))
    for a, b in zip(alone, padded, strict=True):
        assert torch.allclose(a, b, atol=1e-5)


def test_the_evaluator_answers_the_search():
    evaluator = NetworkEvaluator(network(2))
    queries = [Query(s, TRAINING_RULES) for s in states(4, 4) + states(6, 6)]
    prediction = evaluator(queries)
    assert prediction.logits.shape == (24, 3) and prediction.logits.dtype == np.float64
    assert ((prediction.win > 0) & (prediction.win < 1)).all()
    result = run_search(evaluator, states(6, 6, seed=4)[-1])
    assert result.action in range(3)


def test_checkpoints_keep_the_weights_and_settings():
    model = network(3, NetworkConfig(channels=8, blocks=1, hidden=16))
    buffer = io.BytesIO()
    save(model, buffer, generation=7)
    buffer.seek(0)
    loaded, meta = load(buffer)
    assert meta == {"generation": 7} and loaded.config == model.config
    batch = tensors(stack([encode(s, TRAINING_RULES) for s in states(6, 6)]))
    for a, b in zip(model(*batch), loaded.eval()(*batch), strict=True):
        assert torch.equal(a, b)
    assert from_bytes(to_bytes(model)).config == model.config


def test_a_few_steps_fit_a_batch_of_self_play():
    from snake_agent.train import losses

    model = network(4)
    starts = standard_starts(4, 4, range(2)) + free_starts(4, 4, range(10, 14))
    _, examples = play(NetworkEvaluator(model), starts, seed=0)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    before = {name: value.item() for name, value in losses(model, examples, "cpu").items()}
    for _ in range(60):
        terms = losses(model, examples, "cpu")
        optimizer.zero_grad()
        sum(terms.values()).backward()
        optimizer.step()
    after = {name: value.item() for name, value in losses(model, examples, "cpu").items()}
    assert after["win"] < before["win"] and after["moves"] < before["moves"]
    assert after["policy"] < before["policy"]


def test_the_evaluator_answers_large_batches_in_chunks():
    model = SnakeNet(NetworkConfig(channels=8, blocks=1, hidden=16))
    states = [s.state for s in standard_starts(6, 6, range(4)) + free_starts(6, 6, range(10, 20))]
    queries = [Query(s, TRAINING_RULES) for s in states]
    whole = NetworkEvaluator(model, max_batch=1000)(queries)
    chunked = NetworkEvaluator(model, max_batch=3)(queries)
    assert len(chunked) == len(queries)
    for name in ("logits", "win", "moves"):
        assert np.allclose(getattr(chunked, name), getattr(whole, name), atol=1e-5)
    NetworkEvaluator(model).release()  # a no-op on the CPU


def test_networks_without_the_arrival_planes_do_not_read_them():
    model = network(1)
    encoded = [encode(s, TRAINING_RULES) for s in states(6, 6, 6)]
    planes, actions, globals_, head = stack(encoded)
    noisy = planes.copy()
    first = PLANES.index("arrival")
    noisy[:, first:] = np.random.default_rng(0).random(noisy[:, first:].shape)
    with torch.no_grad():
        clean = model(*tensors((planes, actions, globals_, head)))
        other = model(*tensors((noisy, actions, globals_, head)))
    for a, b in zip(clean, other, strict=True):
        assert torch.equal(a, b)


def test_widening_a_network_for_the_arrival_planes_keeps_its_outputs():
    model = network(2)
    wide = SnakeNet(dataclasses.replace(SMALL, arrival=True)).eval()
    widen(wide, model.state_dict())
    assert wide.stem.weight.shape[1] == model.stem.weight.shape[1] + ARRIVAL_PLANES
    encoded = [encode(s, TRAINING_RULES, arrival=True) for s in states(6, 6, 6, seed=3)]
    batch = tensors(stack(encoded))
    first = PLANES.index("arrival")
    assert batch[0][:, first : first + ARRIVAL_PLANES].any()
    with torch.no_grad():
        for a, b in zip(model(*batch), wide(*batch), strict=True):
            assert torch.allclose(a, b, atol=1e-6)


def test_the_structure_inputs_add_their_planes_and_global_features_and_change_nothing_else():
    from snake_agent.encoding import GLOBALS, STRUCTURE_GLOBALS, STRUCTURE_PLANES

    off_seen = 0
    for state in states(8, 8, 60, seed=5):
        plain = encode(state, TRAINING_RULES, cycle=False, arrival=True)
        rich = encode(state, TRAINING_RULES, cycle=False, arrival=True, structure=True)
        assert np.array_equal(plain.planes[:-STRUCTURE_PLANES], rich.planes[:-STRUCTURE_PLANES])
        assert np.array_equal(plain.globals[:-STRUCTURE_GLOBALS], rich.globals[:-STRUCTURE_GLOBALS])
        assert not plain.planes[-STRUCTURE_PLANES:].any() and not plain.globals[-STRUCTURE_GLOBALS:].any()
        same = rich.planes[PLANES.index("same_colour")].reshape(-1)
        assert same[rich.head] == 1 and same.sum() == 32  # half the cells of an 8x8 board
        off = rich.planes[PLANES.index("off_loop")]
        partner = rich.planes[PLANES.index("partner")]
        assert not partner[off == 0].any()
        holes = rich.globals[GLOBALS.index("off_loop_cells")] * 64
        assert int(round(holes)) == int(off.sum())
        off_seen += off.any()
    assert off_seen > 10


def test_networks_without_the_structure_inputs_do_not_read_them_and_widen_to_them():
    from snake_agent.encoding import STRUCTURE_GLOBALS, STRUCTURE_PLANES

    config = dataclasses.replace(TRANSFORMER, layers=1)
    model = transformer(config=config)
    encoded = [encode(s, TRAINING_RULES, cycle=False, arrival=True, structure=True) for s in states(8, 8, 8)]
    planes, actions, globals_, head = stack(encoded)
    assert planes[:, -STRUCTURE_PLANES:].any() and globals_[:, -STRUCTURE_GLOBALS:].any()
    blank_planes, blank_globals = planes.copy(), globals_.copy()
    blank_planes[:, -STRUCTURE_PLANES:] = 0.0
    blank_globals[:, -STRUCTURE_GLOBALS:] = 0.0
    wide = build(dataclasses.replace(config, structure=True)).eval()
    widen(wide, model.state_dict())
    assert wide.stem.weight.shape[1] == model.stem.weight.shape[1] + STRUCTURE_PLANES
    with torch.no_grad():
        full = model(*tensors((planes, actions, globals_, head)))
        blank = model(*tensors((blank_planes, actions, blank_globals, head)))
        widened = wide(*tensors((planes, actions, globals_, head)))
    for a, b, c in zip(full, blank, widened, strict=True):
        assert torch.equal(a, b) and torch.allclose(a, c, atol=1e-5)


TRANSFORMER = NetworkConfig(
    channels=16,
    blocks=1,
    hidden=32,
    kind="transformer",
    width=32,
    layers=2,
    heads=2,
    cycle=False,
    arrival=True,
)


def transformer(seed=0, config=TRANSFORMER):
    torch.manual_seed(seed)
    model = build(config)
    # Break the identity start of the attention layers and blocks so that every layer matters.
    with torch.no_grad():
        for layer in model.layers:
            layer.out.weight.normal_(0.0, 0.1)
            layer.mlp[-1].weight.normal_(0.0, 0.1)
        for block in model.blocks:
            block.conv2.weight.normal_(0.0, 0.1)
    return model.eval()


def test_the_transformer_does_not_see_the_canvas_around_a_board():
    model = transformer()
    assert isinstance(model, SnakeTransformer)
    boards = states(6, 6, 8)
    outputs = []
    for size in (6, 7, 8, 11):  # odd canvases are padded to whole patches
        encoded = [encode(s, TRAINING_RULES, size, cycle=False, arrival=True) for s in boards]
        with torch.no_grad():
            outputs.append(model(*tensors(stack(encoded))))
    for other in outputs[1:]:
        for a, b in zip(outputs[0], other, strict=True):
            assert torch.allclose(a, b, atol=1e-5)


def test_the_transformer_sees_far_cells_at_once():
    # Changing one cell far from the head changes the head's summary after a single attention layer.
    model = transformer(config=dataclasses.replace(TRANSFORMER, layers=1))
    state = states(12, 12, 1)[0]
    encoded = encode(state, TRAINING_RULES, cycle=False, arrival=True)
    batch = list(tensors(stack([encoded, encoded])))
    batch[0][1, :, 11, 11] += 1.0  # the far corner of the second copy
    with torch.no_grad():
        _, win, moves = model(*batch)
    assert win[0] != win[1] and moves[0] != moves[1]


def test_the_evaluator_groups_boards_and_keeps_the_order():
    model = transformer(1)
    mixed = [s.state for s in standard_starts(6, 6, range(3)) + standard_starts(10, 10, range(3))]
    mixed = [mixed[i] for i in (0, 3, 1, 4, 2, 5)]
    queries = [Query(s, TRAINING_RULES) for s in mixed]
    together = NetworkEvaluator(model, max_batch=2)(queries)
    for i, query in enumerate(queries):
        alone = NetworkEvaluator(model)([query])
        assert np.allclose(alone.win, together.win[i], atol=1e-6)
        assert np.allclose(alone.moves, together.moves[i], atol=1e-6)


def test_transformer_checkpoints_keep_their_kind():
    model = transformer(2)
    buffer = io.BytesIO()
    save(model, buffer, note="t")
    buffer.seek(0)
    loaded, meta = load(buffer)
    assert isinstance(loaded, SnakeTransformer) and loaded.config == model.config and meta == {"note": "t"}
    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[name])
    assert NetworkConfig().kind == "cnn"  # checkpoints from before the Transformer load as CNNs
    with pytest.raises(ValueError, match="heads"):
        NetworkConfig(kind="transformer", width=30, heads=4)


def test_a_few_steps_fit_the_transformer_to_the_plan_agents_examples():
    from snake_agent.plans import PlanConfig
    from snake_agent.plans import play as play_plans
    from snake_agent.train import losses

    model = transformer(3)
    starts = standard_starts(6, 6, range(6))
    config = PlanConfig(paths=2, certify=None)
    _, examples = play_plans(NetworkEvaluator(model), starts, seed=0, config=config, arrival=True)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    before = {name: value.item() for name, value in losses(model, examples, "cpu").items()}
    for _ in range(40):
        terms = losses(model, examples, "cpu")
        optimizer.zero_grad()
        (terms["win"] + terms["moves"]).backward()
        optimizer.step()
    after = {name: value.item() for name, value in losses(model, examples, "cpu").items()}
    assert after["win"] < before["win"] and after["moves"] < before["moves"]
