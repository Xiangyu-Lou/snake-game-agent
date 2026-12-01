"""Training: self-play with the search, then supervised updates, generation after generation.

Each generation:

1. **Self-play.** On each board of the mixture (:attr:`TrainConfig.boards`), that
   board's games with the current network, split across worker processes that
   each play their games at once (:func:`~snake_agent.selfplay.play`). A
   ``free_share`` of each board's games start from free starts, a
   ``prefix_share`` from the standard start after a random prefix, a
   ``recovery_share`` from recovery starts on training seeds (track T2's kind of
   start), a ``midgame_share`` from states of the agent's own earlier games, the
   rest from the standard start. The workers build the starts. Seeds are
   training seeds, a block per generation (:meth:`TrainConfig.seeds`).
2. **Replay.** The examples join a buffer that keeps the most recent ``replay``,
   encoded on the canvas of the largest board (the search's) or each on its own
   board's (the plan agent's, :class:`Replays`). Each game also leaves a few of
   its states for later mid-game starts.
3. **Updates.** ``steps`` optimizer steps on minibatches drawn uniformly from the
   buffer (one canvas size per minibatch), each example mirrored left to right
   with probability 1/2, once it holds ``min_replay`` examples. The policy head learns the search's improved
   policy (cross-entropy over the moves the search considered), the win head
   the win target (binary cross-entropy), and the moves head the moves target of
   won games (Huber loss). The learning rate warms up linearly over ``warmup``
   generations and then follows a cosine down to ``lr * lr_floor``.
4. **Assessment.** Every ``eval_every`` generations, and after the last, the
   network is assessed on validation seeds on the largest board
   (:func:`~snake_agent.assess.assess`).

Everything is written to the output directory: ``log.jsonl`` (one line per
generation, with the throughput), ``model.pt`` (the latest network) and
``model-<generation>.pt`` at each assessment.

**Habits** (after M2, :mod:`snake_agent.habits`): :func:`improve_habits` starts
from a checkpoint and runs rounds of :func:`compare_habits` (paired windows for
each band of fill, across worker processes) and :func:`distill` (the network
trained to play the improved habit with its raw policy).

**Free play** (after M3, :mod:`snake_agent.plans`): with ``agent="plans"`` the
games are the plan agent's (:func:`snake_agent.plans.play`), its examples the
states where it decided and the afterstates it reached, except the certified
ones that it never asks the network about, and the assessments free T1 and T2
(:func:`~snake_agent.assess.assess_free`). A checkpoint whose
network lacks the arrival planes is widened to read them (``init``).
"""

from __future__ import annotations

import dataclasses
import json
import math
import multiprocessing
import random
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from snake_game import GameState

from . import plans as plan_agent
from .assess import assess, assess_free, shortcut_t1, t1, versus
from .contract import TRAINING_RULES, Outcome
from .encoding import GLOBALS, mirror
from .habits import BANDS, CANDIDATES, Comparison, Habit, compare, distillation_examples, improve
from .network import (
    Network,
    NetworkConfig,
    NetworkEvaluator,
    build,
    from_bytes,
    load,
    save,
    tensors,
    to_bytes,
    widen,
)
from .plans import PlanConfig
from .search import SELF_PLAY, SearchConfig
from .selfplay import KINDS, Examples, GameSummary, Label, make_start, play

GAMES_PER_GENERATION_LIMIT = 1000
GENERATION_LIMIT = 1000


@dataclass(frozen=True)
class TrainConfig:
    """Settings of a training run."""

    boards: tuple[tuple[int, int, int], ...] = ((6, 6, 256),)
    """The mixture of boards: ``(width, height, games per generation)`` for each."""
    agent: str = "search"
    """``"search"``: self-play with the Gumbel search (M1 to M3); ``"plans"``: the plan agent's free play
    (:mod:`snake_agent.plans`), whose examples are the states where it decided and the afterstates it
    reached."""
    plans: PlanConfig = field(default_factory=lambda: plan_agent.SELF_PLAY)
    """The plan agent's self-play settings; its assessments use the same without exploration."""
    generations: int = 50
    free_share: float = 0.5
    """Share of each board's games from free starts."""
    prefix_share: float = 0.0
    """Share of each board's games from the standard start after a random envelope prefix."""
    prefix_fill: float = 0.75
    """The longest prefix, as a share of the board the snake fills (see :func:`prefix_start`)."""
    recovery_share: float = 0.0
    """Share of each board's games from recovery starts on training seeds (see :func:`recovery_start`)."""
    midgame_share: float = 0.0
    """Share of each board's games from states of the agent's earlier games (see :func:`midgame_start`)."""
    midgame_samples: int = 2
    """States each game leaves for mid-game starts."""
    midgame_pool: int = 20_000
    """Mid-game starts are drawn from the most recent this many states left on each board."""
    simulations: int = 16
    moves_unit: float | None = 1.0
    """The self-play search's moves unit (:attr:`~snake_agent.search.SearchConfig.moves_unit`). Its
    improved policy is the policy target, so it should be no worse than the raw policy: a unit far
    below the moves head's errors makes the targets chase those errors."""
    relative_unit: float | None = None
    """If set, the self-play search's unit is this share of the moves scale instead
    (:attr:`~snake_agent.search.SearchConfig.relative_unit`)."""
    win_unit: float | None = None
    """The self-play search's free-mode win unit (:attr:`~snake_agent.search.SearchConfig.win_unit`)."""
    full_share: float = 1.0
    """Playout-cap randomization: the share of moves that get the full search and give policy targets;
    the others get ``fast_simulations`` (see :func:`~snake_agent.selfplay.play`)."""
    fast_simulations: int = 0
    confident: float | None = None
    """The self-play search skips roots whose prior is this confident when nothing is at stake
    (:attr:`~snake_agent.search.SearchConfig.confident`)."""
    max_examples: int = 0
    """The most examples one game gives (0: all); longer games give a uniform sample of their states."""
    beta: float = 0.5
    """Weight of the search's values in the win targets."""
    moves_lambda: float = 0.5
    """Lambda of the moves targets' TD returns over fruits (1: the moves the game still took)."""
    sibling_visits: int = 0
    """Envelope moves the search visited this often but did not play give examples (0: none)."""
    replay: int = 300_000
    replay_cells: int = 0
    """The plan agent's examples are kept per canvas side, each side up to ``replay`` of them, or fewer if
    they would hold more than this many cells of canvas (0: no cap): a 100x100 example takes 25 times the
    memory of a 20x20 one."""
    steps: int = 200
    """Optimizer steps per generation."""
    batch: int = 512
    lr: float = 1e-3
    lr_floor: float = 1.0
    """The learning rate follows a cosine over the run from ``lr`` down to ``lr * lr_floor`` (1: constant)."""
    warmup: int = 0
    """Generations over which the learning rate first rises linearly to ``lr``."""
    min_replay: int = 0
    """No updates until the buffer holds this many examples."""
    weight_decay: float = 1e-4
    network: NetworkConfig = field(default_factory=NetworkConfig)
    workers: int = 8
    seed: int = 0
    eval_every: int = 10
    eval_games: int = 100
    eval_sources: int = 60
    eval_simulations: int = 16
    eval_moves_unit: float | None = 1.0
    """The search's moves unit in the assessments (:attr:`~snake_agent.search.SearchConfig.moves_unit`)."""
    eval_relative_unit: float | None = None
    """If set, the assessed search's relative unit instead."""
    eval_confident: float | None = None
    """The assessed search's adaptive budget (:attr:`~snake_agent.search.SearchConfig.confident`)."""
    eval_win_unit: float | None = None
    """The assessed search's free-mode win unit."""
    teacher_generations: int = 0
    """The first this many generations are taught by a teacher network (``train(teacher=...)``), the plan
    agent only: it plays a ``teacher_share`` of their games, the network being trained the others, and it
    gives its values of ``teacher_options`` plans of each decision, played or not, as targets (at most
    ``max_examples`` per game). Its values are targets only as well as they are calibrated: a teacher whose
    values sit far below its own win rate teaches the network to wait (``snake_agent/README.md``)."""
    teacher_share: float = 1.0
    teacher_options: int = 0

    def __post_init__(self) -> None:
        if not self.boards or any(games <= 0 for _, _, games in self.boards):
            raise ValueError("every board needs games")
        if self.games > GAMES_PER_GENERATION_LIMIT or not 0 < self.generations <= GENERATION_LIMIT:
            raise ValueError(
                f"at most {GAMES_PER_GENERATION_LIMIT} games per generation "
                f"and {GENERATION_LIMIT} generations"
            )
        if not 0.0 < self.full_share <= 1.0:
            raise ValueError("the full-search share must be in (0, 1]")
        shares = self.free_share + self.prefix_share + self.recovery_share + self.midgame_share
        if min(self.free_share, self.prefix_share, self.recovery_share, self.midgame_share) < 0 or shares > 1:
            raise ValueError("the start shares must be non-negative and add up to at most 1")
        if not 0 <= self.seed < 500:
            raise ValueError("the run seed must be in [0, 500)")
        if self.agent not in ("search", "plans"):
            raise ValueError(f"unknown agent {self.agent!r}: use search or plans")

    @property
    def games(self) -> int:
        """Self-play games per generation, over all boards."""
        return sum(games for _, _, games in self.boards)

    @property
    def canvas(self) -> int:
        """The side of the canvas the examples are encoded on: the largest board side."""
        return max(max(width, height) for width, height, _ in self.boards)

    @property
    def eval_board(self) -> tuple[int, int]:
        """The board the assessments use: the largest of the mixture."""
        width, height, _ = max(self.boards, key=lambda b: (b[0] * b[1], b[0]))
        return width, height

    def seeds(self, generation: int) -> range:
        """The generation's training seeds: one block of 1,000 per generation, 10^6 per run seed.

        Starts taken from another game draw their fruits from these plus 5 x 10^8, still training seeds.
        """
        first = self.seed * 1_000_000 + generation * 1_000
        return range(first, first + self.games)

    def learning_rate(self, generation: int) -> float:
        """The generation's learning rate: linear warm-up, then a cosine down to ``lr * lr_floor``."""
        progress = generation / max(1, self.generations - 1)
        rate = self.lr * (self.lr_floor + (1.0 - self.lr_floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))
        if generation < self.warmup:
            rate *= (generation + 1) / self.warmup
        return rate


# --------------------------------------------------------------------- replay
class Replay:
    """The most recent ``capacity`` examples, in a ring buffer."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.size = 0
        self.cursor = 0
        self.data: dict[str, np.ndarray] | None = None

    def add(self, examples: Examples) -> None:
        n = len(examples)
        if n > self.capacity:
            examples, n = examples.take(slice(n - self.capacity, n)), self.capacity
        if self.data is None:
            self.data = {
                f.name: np.zeros(
                    (self.capacity,) + getattr(examples, f.name).shape[1:], getattr(examples, f.name).dtype
                )
                for f in dataclasses.fields(Examples)
            }
        index = (self.cursor + np.arange(n)) % self.capacity
        for name, array in self.data.items():
            array[index] = getattr(examples, name)
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, count: int, rng: np.random.Generator) -> Examples:
        index = rng.integers(self.size, size=count)
        return Examples(**{name: array[index] for name, array in self.data.items()})


class Replays:
    """A :class:`Replay` per canvas side, so that each board's examples keep a canvas of its own size.

    A side keeps its most recent ``capacity`` examples, or fewer if ``cells`` caps the canvas cells it may
    hold (0: no cap). A minibatch comes from one side, drawn with probability proportional to the examples
    it holds, so that sampling stays uniform over all the examples."""

    def __init__(self, capacity: int, cells: int = 0) -> None:
        self.capacity, self.cells = capacity, cells
        self.sides: dict[int, Replay] = {}

    @property
    def size(self) -> int:
        return sum(replay.size for replay in self.sides.values())

    def add(self, examples: Examples) -> None:
        side = examples.planes.shape[-1]
        if side not in self.sides:
            capacity = self.capacity if not self.cells else max(1, min(self.capacity, self.cells // side**2))
            self.sides[side] = Replay(capacity)
        self.sides[side].add(examples)

    def sample(self, count: int, rng: np.random.Generator) -> Examples:
        sides = sorted(self.sides)
        if len(sides) > 1:
            sizes = np.array([self.sides[side].size for side in sides], dtype=float)
            sides = [sides[int(rng.choice(len(sides), p=sizes / sizes.sum()))]]
        return self.sides[sides[0]].sample(count, rng)


# --------------------------------------------------------------------- losses
def losses(model: Network, batch: Examples, device: torch.device | str) -> dict[str, torch.Tensor]:
    """The three heads' losses on a batch of examples (the Transformer's forward pass in bfloat16 on a
    GPU)."""
    planes, actions, globals_, head = tensors(
        (batch.planes, batch.actions, batch.globals, batch.head), device
    )
    half = str(device).startswith("cuda") and model.config.kind == "transformer"
    with torch.autocast("cuda", torch.bfloat16, enabled=half):
        logits, win_logit, moves = model(planes, actions, globals_, head)
    logits, win_logit, moves = logits.float(), win_logit.float(), moves.float()
    valid = torch.as_tensor(batch.valid, device=device)
    has_policy = torch.as_tensor(batch.has_policy, dtype=torch.float32, device=device)
    has_moves = torch.as_tensor(batch.has_moves, dtype=torch.float32, device=device)
    log_policy = F.log_softmax(logits.masked_fill(~valid, -1e4), dim=1)
    target = torch.as_tensor(batch.policy, device=device)
    policy = -(target * log_policy).sum(1)
    win = F.binary_cross_entropy_with_logits(win_logit, torch.as_tensor(batch.win, device=device))
    huber = F.smooth_l1_loss(moves, torch.as_tensor(batch.moves, device=device), reduction="none")
    return {
        "policy": (policy * has_policy).sum() / has_policy.sum().clamp(min=1.0),
        "win": win,
        "moves": (huber * has_moves).sum() / has_moves.sum().clamp(min=1.0),
    }


def mirrored(batch: Examples, flip: np.ndarray) -> Examples:
    """``batch`` with the examples where ``flip`` is set mirrored left to right."""
    if not flip.any():
        return batch
    planes, actions, head, policy = (
        batch.planes.copy(),
        batch.actions.copy(),
        batch.head.copy(),
        batch.policy.copy(),
    )
    valid = batch.valid.copy()
    planes[flip], actions[flip], head[flip], policy[flip] = mirror(
        batch.planes[flip], batch.actions[flip], batch.head[flip], batch.width[flip], batch.policy[flip]
    )
    valid[flip] = batch.valid[flip][:, ::-1]
    return dataclasses.replace(batch, planes=planes, actions=actions, head=head, policy=policy, valid=valid)


def optimize(
    model: Network,
    optimizer: torch.optim.Optimizer,
    replay: Replay | Replays,
    steps: int,
    batch: int,
    rng: np.random.Generator,
    device: torch.device | str,
) -> dict[str, float]:
    """``steps`` updates on minibatches from ``replay``; returns the mean losses."""
    model.train()
    totals: Counter[str] = Counter()
    for _ in range(steps):
        sample = replay.sample(batch, rng)
        terms = losses(model, mirrored(sample, rng.random(batch) < 0.5), device)
        loss = terms["policy"] + terms["win"] + terms["moves"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        for name, value in terms.items():
            totals[name] += value.item()
    model.eval()
    return {name: round(total / steps, 5) for name, total in totals.items()}


# ------------------------------------------------------------------ workers
def _init_worker() -> None:
    torch.set_num_threads(1)


def _self_play_task(args: tuple) -> tuple[list[GameSummary], list[Examples], float]:
    """A worker's games: the search's all at once on the canvas ``size``; the plan agent's board by board,
    each board's examples on its own canvas, encoded for the network ``weights``. ``teaching``, for a taught
    generation, is the teacher's weights, the share of the games it plays and its options per decision
    (:attr:`TrainConfig.teacher_generations`)."""
    weights, specs, search, options, size, seed, device, teaching = args
    began = time.perf_counter()
    starts = [start for spec in specs if (start := make_start(*spec)) is not None]
    if not starts:
        return [], [], time.perf_counter() - began
    evaluator = NetworkEvaluator(from_bytes(weights), device)
    parts = []
    if isinstance(search, PlanConfig):
        inputs = evaluator.model.config
        tutor, share, teacher_options = None, 0.0, 0
        if teaching is not None:
            tutor, share, teacher_options = NetworkEvaluator(from_bytes(teaching[0]), device), *teaching[1:]
        boards: dict[tuple[int, int], list] = {}
        for start in starts:
            boards.setdefault((start.state.width, start.state.height), []).append(start)
        summaries = []
        for k, (board, group) in enumerate(sorted(boards.items())):
            cut = np.zeros(len(group), dtype=bool)  # at random: the starts come kind by kind
            cut[: round(share * len(group))] = True
            np.random.default_rng((*seed, k)).shuffle(cut)
            playing_games = (
                (tutor, [start for start, t in zip(group, cut, strict=True) if t]),
                (evaluator, [start for start, t in zip(group, cut, strict=True) if not t]),
            )
            for j, (playing, games) in enumerate(playing_games):
                if not games:
                    continue
                board_summaries, examples = plan_agent.play(
                    playing,
                    games,
                    TRAINING_RULES,
                    search,
                    seed=(*seed, k, j),
                    size=max(board),
                    cycle=inputs.cycle,
                    arrival=inputs.arrival,
                    structure=inputs.structure,
                    horizon=inputs.horizon,
                    teacher=tutor,
                    teacher_options=teacher_options,
                    **options,
                )
                summaries += board_summaries
                parts += [examples] if examples is not None else []
    else:
        summaries, examples = play(evaluator, starts, TRAINING_RULES, search, seed=seed, size=size, **options)
        parts += [examples] if examples is not None else []
    evaluator.release()
    return summaries, parts, time.perf_counter() - began


def balanced(costs: list[float], parts: int) -> list[list[int]]:
    """Indices of ``costs`` split into ``parts`` groups of similar total cost: each item, the costliest
    first, joins the group with the least cost so far (the longest-processing-time rule)."""
    groups: list[list[int]] = [[] for _ in range(min(parts, len(costs)))]
    loads = [0.0] * len(groups)
    for i in sorted(range(len(costs)), key=lambda i: -costs[i]):
        k = loads.index(min(loads))
        groups[k].append(i)
        loads[k] += costs[i]
    return [sorted(group) for group in groups]


def _costs(specs: list[StartSpec], summaries: list[GameSummary]) -> list[float]:
    """Each start's expected self-play cost: the mean leaves of the last generation's games of its board
    and kind (``cells^1.5`` for a board and kind not seen yet, the scale of a game's moves)."""
    leaves: dict[tuple[tuple[int, int], str], list[int]] = {}
    for s in summaries:
        leaves.setdefault((s.board, s.kind), []).append(max(s.leaves, s.moves))
    mean = {key: float(np.mean(values)) for key, values in leaves.items()}
    return [mean.get(((w, h), kind), float(w * h) ** 1.5) for kind, w, h, _, _ in specs]


StartSpec = tuple[str, int, int, int, Any]
"""What a worker turns into a start: :func:`~snake_agent.selfplay.make_start`'s arguments."""


def _starts(
    config: TrainConfig, generation: int, pools: dict[tuple[int, int], deque[GameState]]
) -> list[StartSpec]:
    """The generation's starts, board by board, each with its own training seed."""
    seeds = iter(config.seeds(generation))
    rng = random.Random(f"{config.seed}/{generation}/midgame")
    specs: list[StartSpec] = []
    for width, height, games in config.boards:
        pool = pools.get((width, height), ())
        shares = {
            "free": config.free_share,
            "prefix": config.prefix_share,
            "recovery": config.recovery_share,
            "midgame": config.midgame_share if pool else 0.0,
        }
        counts, left = {}, games
        for kind, share in shares.items():
            counts[kind] = min(round(share * games), left)  # rounding up must not overdraw the games
            left -= counts[kind]
        counts["standard"] = left
        for kind, count in counts.items():
            for _ in range(count):
                extra = config.prefix_fill if kind == "prefix" else None
                if kind == "midgame":
                    extra = pool[rng.randrange(len(pool))]
                specs.append((kind, width, height, next(seeds), extra))
    return specs


def _game_stats(summaries: list[GameSummary]) -> dict[str, Any]:
    """Outcomes, moves and search effort of the games, by board and kind of start."""
    stats: dict[str, Any] = {}
    for board in sorted({s.board for s in summaries}):
        entry: dict[str, Any] = {}
        for kind in KINDS:
            games = [s for s in summaries if s.board == board and s.kind == kind]
            if not games:
                continue
            outcomes = Counter(s.outcome.value for s in games)
            won = [s.moves for s in games if s.outcome is Outcome.WON]
            moves = sum(s.moves for s in games)
            entry[kind] = {
                "games": len(games),
                **{outcome.value: outcomes.get(outcome.value, 0) for outcome in Outcome if outcome.resolved},
                "mean_moves_won": round(float(np.mean(won)), 2) if won else None,
                "moves": moves,
                "searched_share": round(sum(s.searched for s in games) / max(1, moves), 4),
                "leaves": sum(s.leaves for s in games),
            }
        stats[f"{board[0]}x{board[1]}"] = entry
    return stats


def train(
    config: TrainConfig,
    out: str | Path,
    device: str = "cpu",
    log: Callable[[str], None] = print,
    init: str | Path | None = None,
    teacher: str | Path | None = None,
) -> Network:
    """Run ``config`` and write its log and checkpoints to ``out``; returns the trained network.

    With a CUDA ``device`` the self-play workers evaluate their leaves on it too: batched across their
    games, the network then costs little next to the search's own work. (With many workers on one GPU,
    run NVIDIA's Multi-Process Service, which lets their small batches share the GPU.) ``init`` starts
    from a checkpoint's weights (its network size must match ``config``, but not its inputs or its moves
    head's horizon); the replay buffer and the optimizer start empty, and a new run ``seed`` gives new
    games. ``teacher``, a checkpoint, teaches the first ``config.teacher_generations`` generations (the plan
    agent only), the examples encoded for the network being trained.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = asdict(config) | ({"init": str(init)} if init is not None else {})
    settings |= {"teacher": str(teacher)} if teacher is not None else {}
    (out / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    model = build(config.network).to(device)
    if init is not None:
        start, _ = load(init, device)
        network = config.network
        inputs = {
            "cycle": network.cycle,
            "arrival": network.arrival,
            "horizon": network.horizon,
            "structure": network.structure,
        }
        if dataclasses.replace(start.config, **inputs) != network or (
            start.config.arrival and not network.arrival
        ):
            raise ValueError(f"the checkpoint's network {start.config} is not {network}")
        widen(
            model, start.state_dict()
        )  # its inputs may differ (the cycle, new arrival planes), or its horizon
    teaching = None
    if config.teacher_generations:
        if teacher is None or config.agent != "plans":
            raise ValueError("teacher generations need a teacher checkpoint and the plan agent")
        teaching = (to_bytes(load(teacher, "cpu")[0]), config.teacher_share, config.teacher_options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    replay = Replays(config.replay, config.replay_cells) if config.agent == "plans" else Replay(config.replay)
    pools: dict[tuple[int, int], deque[GameState]] = {}
    inference = "cuda" if str(device).startswith("cuda") else "cpu"
    if inference == "cuda":
        torch.set_num_threads(2)  # leave the CPUs to the self-play workers
    context = multiprocessing.get_context("spawn")
    references = None
    search = SearchConfig(
        simulations=config.eval_simulations,
        gumbel_scale=0.0,
        moves_unit=config.eval_moves_unit,
        relative_unit=config.eval_relative_unit,
        confident=config.eval_confident,
        win_unit=config.eval_win_unit,
    )
    self_play = dataclasses.replace(
        SELF_PLAY,
        simulations=config.simulations,
        moves_unit=config.moves_unit,
        relative_unit=config.relative_unit,
        confident=config.confident,
        win_unit=config.win_unit,
    )
    options = {
        "beta": config.beta,
        "moves_lambda": config.moves_lambda,
        "sibling_visits": config.sibling_visits,
        "samples": config.midgame_samples,
        "full_share": config.full_share,
        "fast_simulations": config.fast_simulations,
        "max_examples": config.max_examples,
    }
    if config.agent == "plans":
        self_play = config.plans
        options = {
            "beta": config.beta,
            "moves_lambda": config.moves_lambda,
            "samples": config.midgame_samples,
            "max_examples": config.max_examples,
        }
    games_played = 0
    summaries: list[GameSummary] = []  # the last generation's games, which price the next one's starts
    with ProcessPoolExecutor(config.workers, mp_context=context, initializer=_init_worker) as pool:
        for generation in range(config.generations):
            started = time.perf_counter()
            taught = generation < config.teacher_generations
            weights = to_bytes(model)
            specs = _starts(config, generation, pools)
            tasks = [
                (
                    weights,
                    [specs[i] for i in group],
                    self_play,
                    options,
                    config.canvas,
                    (config.seed, generation, k),
                    inference,
                    teaching if taught else None,
                )
                for k, group in enumerate(balanced(_costs(specs, summaries), config.workers))
            ]
            summaries, parts, busy = [], [], []
            for task_summaries, task_parts, seconds in pool.map(_self_play_task, tasks):
                summaries += task_summaries
                busy.append(seconds)
                parts += task_parts
            sides: dict[int, list[Examples]] = {}
            for part in parts:
                sides.setdefault(part.planes.shape[-1], []).append(part)
            for side in sorted(sides):
                replay.add(Examples.concatenate(sides[side]))
            for summary in summaries:
                pools.setdefault(summary.board, deque(maxlen=config.midgame_pool)).extend(summary.samples)
            games_played += len(summaries)
            played = time.perf_counter()
            rate = config.learning_rate(generation)
            for group in optimizer.param_groups:
                group["lr"] = rate
            terms = {}
            if replay.size >= config.min_replay:
                terms = optimize(model, optimizer, replay, config.steps, config.batch, rng, device)
            trained = time.perf_counter()
            moves = sum(s.moves for s in summaries)
            leaves = sum(s.leaves for s in summaries)
            record: dict[str, Any] = {
                "generation": generation,
                "taught": taught,
                "games": _game_stats(summaries),
                "games_played": games_played,
                "examples": sum(len(part) for part in parts),
                "replay": replay.size,
                "lr": rate,
                "losses": terms,
                "seconds": {"self_play": round(played - started, 1), "train": round(trained - played, 1)},
                "throughput": {
                    "moves_per_second": round(moves / max(played - started, 1e-9), 1),
                    "leaves_per_second": round(leaves / max(played - started, 1e-9), 1),
                    "worker_busy": round(float(np.mean(busy)) / max(max(busy), 1e-9), 3),
                },
            }
            save(model, out / "model.pt", generation=generation, config=asdict(config))
            last = generation + 1 == config.generations
            if (generation + 1) % config.eval_every == 0 or last:
                width, height = config.eval_board
                if config.agent == "plans":
                    report = assess_free(
                        pool,
                        to_bytes(model),
                        width,
                        height,
                        games=config.eval_games,
                        sources=config.eval_sources,
                        workers=config.workers,
                        references=references,
                        plans=dataclasses.replace(config.plans, explore=0.0),
                        device=inference,
                    )
                else:
                    report = assess(
                        pool,
                        to_bytes(model),
                        width,
                        height,
                        games=config.eval_games,
                        sources=config.eval_sources,
                        workers=config.workers,
                        references=references,
                        search=search,
                        device=inference,
                    )
                references = {float(k): v for k, v in report.get("t2_references", {}).items()} or None
                record["assessment"] = report
                record["seconds"]["assessment"] = round(time.perf_counter() - trained, 1)
                save(
                    model,
                    out / f"model-{generation + 1:03d}.pt",
                    generation=generation,
                    config=asdict(config),
                )
            with open(out / "log.jsonl", "a") as handle:
                handle.write(json.dumps(record) + "\n")
            log(_line(record))
    return model


SHORT = {"standard": "std", "prefix": "pre", "free": "free", "recovery": "rec", "midgame": "mid"}


def _line(record: dict[str, Any]) -> str:
    """A one-line summary of a generation's record."""
    parts = [f"gen {record['generation'] + 1:3d}"]
    for board, kinds in record["games"].items():
        games = []
        for kind, g in kinds.items():
            text = f"{SHORT[kind]} {g['won']}/{g['games']}"
            if kind == "standard" and g["mean_moves_won"] is not None:
                text += f" {g['mean_moves_won']:.1f}"
            games.append(text)
        parts.append(f"{board} " + " ".join(games))
    losses_ = record["losses"]
    if losses_:
        parts.append(f"loss p {losses_['policy']:.3f} w {losses_['win']:.3f} m {losses_['moves']:.3f}")
    seconds = record["seconds"]
    parts.append(f"{seconds['self_play']:.0f}+{seconds['train']:.0f}s")
    if "assessment" in record:
        report = record["assessment"]
        for kind in ("search", "policy", "plans"):
            if f"t1_{kind}" in report:
                t1 = report[f"t1_{kind}"]["summary"]
                parts.append(f"T1 {kind} {t1['won']}/{t1['games']} {t1['mean_moves']}")
            if f"t2_{kind}" in report:
                t2 = report[f"t2_{kind}"]
                bands = " ".join(f"{t2[b]['won']}/{t2[b]['games']}" for b in t2 if b not in ("all", "gate"))
                parts.append(f"T2 {kind} {bands}")
    return " | ".join(parts)


# --------------------------------------------------------------------- habits
COMPARE_SEEDS = 400_000_000
"""Training seeds of the games whose windows compare habits: a block of 10,000 per round of a run seed."""
DISTILL_SEEDS = 450_000_000
"""Training seeds of the distillation games: a block of 10,000 per round of a run seed."""


def _compare_task(args: tuple) -> Comparison:
    weights, habit, width, height, seeds, candidates, device = args
    evaluator = NetworkEvaluator(from_bytes(weights), device)
    comparison = compare(evaluator, Habit.from_json(habit), width, height, seeds, candidates)
    evaluator.release()
    return comparison


def compare_habits(
    pool: ProcessPoolExecutor,
    weights: bytes,
    habit: Habit,
    width: int,
    height: int,
    seeds: Sequence[int],
    candidates: Sequence[float] = CANDIDATES,
    device: str = "cpu",
    chunk: int = 8,
) -> Comparison:
    """:func:`~snake_agent.habits.compare` for the network, ``chunk`` seeds per task of ``pool``."""
    tasks = [
        (weights, habit.to_json(), width, height, list(seeds[i : i + chunk]), tuple(candidates), device)
        for i in range(0, len(seeds), chunk)
    ]
    total = Comparison(habit)
    for part in pool.map(_compare_task, tasks):
        total.merge(part)
    return total


@dataclass(frozen=True)
class DistillConfig:
    """Settings of :func:`distill`: its games, by kind of start, and its optimizer steps."""

    width: int = 10
    height: int = 10
    standard: int = 300
    """Games of the habit from the standard start."""
    prefix: int = 100
    """Games of the habit from the standard start after a random envelope prefix (up to ``prefix_fill``)."""
    prefix_fill: float = 0.75
    free: int = 150
    """Games of the anchor's raw policy from free starts, which keep its outputs outside the envelope."""
    recovery: int = 150
    """The same from recovery starts (track T2's kind of start)."""
    steps: int = 1500
    batch: int = 512
    lr: float = 3e-4
    weight_decay: float = 1e-4
    smoothing: float = 0.02
    """Share of an infinite bias's target left to the other envelope moves (:meth:`Habit.target`)."""
    seed: int = 0
    """Selects the training seeds: a block of 10,000 from :data:`DISTILL_SEEDS`."""

    def specs(self) -> list[StartSpec]:
        """The starts, kind by kind, each with its own training seed."""
        counts = {
            "standard": self.standard,
            "prefix": self.prefix,
            "free": self.free,
            "recovery": self.recovery,
        }
        if min(counts.values()) < 0 or sum(counts.values()) > 10_000:
            raise ValueError("between 0 and 10,000 distillation games")
        seeds = iter(range(DISTILL_SEEDS + self.seed * 10_000, DISTILL_SEEDS + (self.seed + 1) * 10_000))
        specs: list[StartSpec] = []
        for kind, count in counts.items():
            extra = self.prefix_fill if kind == "prefix" else None
            specs += [(kind, self.width, self.height, next(seeds), extra) for _ in range(count)]
        return specs


def _distill_task(args: tuple) -> tuple[Examples | None, dict[str, Any]]:
    weights, anchor, habit, specs, smoothing, size, device = args
    starts = [start for spec in specs if (start := make_start(*spec)) is not None]
    if not starts:
        return None, {}
    evaluator = NetworkEvaluator(from_bytes(weights), device)
    anchor_ = evaluator if anchor is None else NetworkEvaluator(from_bytes(anchor), device)
    result = distillation_examples(
        evaluator, Habit.from_json(habit), starts, anchor=anchor_, size=size, smoothing=smoothing
    )
    evaluator.release()
    return result


def agreement(
    model: Network, examples: Examples, habit: Habit, device: torch.device | str, limit: int = 20_000
) -> dict[str, float | None]:
    """Share of the envelope decisions among ``examples`` (at most ``limit``) where the network's most likely
    valid move is the target's: in the bands where ``habit`` has a bias (``"habit"``) and elsewhere."""
    index = np.flatnonzero(examples.has_policy & (examples.label == Label.ENVELOPE))[:limit]
    biased = np.array([b != 0 for b in habit.biases])
    agree = {True: [0, 0], False: [0, 0]}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(index), 2048):
            batch = examples.take(index[i : i + 2048])
            logits = model(*tensors((batch.planes, batch.actions, batch.globals, batch.head), device))[0]
            logits = logits.masked_fill(~torch.as_tensor(batch.valid, device=device), -torch.inf)
            same = logits.argmax(1).cpu().numpy() == batch.policy.argmax(1)
            occupancy = batch.globals[:, GLOBALS.index("occupancy")].astype(np.float64)
            bands = np.minimum((occupancy * BANDS + 1e-6).astype(int), BANDS - 1)
            for key in (True, False):
                inside = biased[bands] == key
                agree[key][0] += int(same[inside].sum())
                agree[key][1] += int(inside.sum())
    return {
        name: round(agree[key][0] / agree[key][1], 4) if agree[key][1] else None
        for name, key in (("habit", True), ("other", False))
    }


def distill(
    pool: ProcessPoolExecutor,
    teacher: Network,
    habit: Habit,
    config: DistillConfig | None = None,
    workers: int = 8,
    device: torch.device | str = "cpu",
    inference: str = "cpu",
    anchor: Network | None = None,
) -> tuple[Network, dict[str, Any]]:
    """A copy of ``teacher`` trained to play ``habit`` with its raw policy, and a report.

    The examples come from :func:`~snake_agent.habits.distillation_examples`, played across ``pool``
    (evaluating on ``inference``) by ``teacher`` inside the envelope and by ``anchor`` (by default the
    teacher) outside it; the copy then takes ``config.steps`` optimizer steps on them on ``device``, with
    random left-right mirroring, minimizing the training losses of :func:`losses`.
    """
    config = DistillConfig() if config is None else config
    specs = config.specs()
    weights = to_bytes(teacher)
    anchor_weights = None if anchor is None else to_bytes(anchor)
    size = max(config.width, config.height)
    tasks = [
        (weights, anchor_weights, habit.to_json(), specs[k::workers], config.smoothing, size, inference)
        for k in range(min(workers, len(specs)))
    ]
    parts, stats = [], []
    for examples, part_stats in pool.map(_distill_task, tasks):
        if examples is not None:
            parts.append(examples)
            stats.append(part_stats)
    if not parts:
        raise ValueError("no distillation games")
    examples = Examples.concatenate(parts)
    replay = Replay(len(examples))
    replay.add(examples)
    student = build(teacher.config).to(device)
    student.load_state_dict(teacher.state_dict())
    before = agreement(student, examples, habit, device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    terms = optimize(
        student, optimizer, replay, config.steps, config.batch, np.random.default_rng(config.seed), device
    )
    standard = [m for s in stats for m in s["standard_moves"]]
    report = {
        "habit": habit.to_json(),
        "games": dict(sum((Counter(s["games"]) for s in stats), Counter())),
        "examples": len(examples),
        **{
            key: sum(s[key] for s in stats)
            for key in ("envelope_decisions", "free_decisions", "afterstates", "changed")
        },
        "habit_standard_mean_moves": round(float(np.mean(standard)), 2) if standard else None,
        "losses": terms,
        "agreement_before": before,
        "agreement_after": agreement(student, examples, habit, device),
    }
    return student, report


@dataclass(frozen=True)
class HabitConfig:
    """Settings of :func:`improve_habits`."""

    width: int = 10
    height: int = 10
    rounds: int = 2
    seeds: int = 400
    """Games per round whose windows compare the habits, a window per band and game."""
    candidates: tuple[float, ...] = CANDIDATES
    z: float = 2.0
    """A band takes a candidate's bias if it saves moves by more than this many standard errors."""
    distill: DistillConfig = field(default_factory=DistillConfig)
    workers: int = 8
    eval_games: int = 300
    """Validation T1 games of the distilled raw policy after each round, with the shortcut cycle on the same
    games (0: none)."""
    seed: int = 0
    """Run seed: selects the training seeds."""

    def __post_init__(self) -> None:
        if not 0 <= self.seed < 50 or not 0 < self.rounds <= 100 or not 0 < self.seeds <= 10_000:
            raise ValueError("the run seed must be in [0, 50), with 1 to 100 rounds of 1 to 10,000 games")

    def compare_seeds(self, round_: int) -> range:
        """The training seeds of a round's comparison: a block of 10,000 from :data:`COMPARE_SEEDS`."""
        first = COMPARE_SEEDS + (self.seed * 100 + round_) * 10_000
        return range(first, first + self.seeds)


def _jsonable(value: Any) -> Any:
    """``value`` with infinite floats as strings, for JSON."""
    if isinstance(value, float) and math.isinf(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    return value


def improve_habits(
    config: HabitConfig,
    init: str | Path,
    out: str | Path,
    device: str = "cpu",
    log: Callable[[str], None] = print,
    anchor: str | Path | None = None,
) -> Network:
    """Rounds of habit improvement from the checkpoint ``init``, written to ``out``; returns the network.

    Each round compares the habits of every band by paired windows (:func:`compare_habits`), keeps the
    significant improvements (:func:`~snake_agent.habits.improve`) and distills them into the network
    (:func:`distill`), whose raw policy then plays them; the next round compares habits around the
    distilled network. Every distillation keeps the play outside the envelope of the checkpoint ``anchor``
    (by default ``init``), so that it cannot drift from round to round. The run stops early when a round
    finds nothing to improve. ``log.jsonl`` gets a line per round and ``model-hNN.pt`` the network after
    round ``NN``; with ``eval_games``, its raw policy plays validation T1 games against the shortcut cycle
    on the same games.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    anchor = init if anchor is None else anchor
    settings = _jsonable(asdict(config)) | {"init": str(init), "anchor": str(anchor)}
    (out / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    model, _ = load(init, device)
    anchor_model, _ = load(anchor, device)
    inference = "cuda" if str(device).startswith("cuda") else "cpu"
    if inference == "cuda":
        torch.set_num_threads(2)
    width, height = config.width, config.height
    meta = {"config": settings | {"boards": [[width, height, 0]]}}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(config.workers, mp_context=context, initializer=_init_worker) as pool:
        shortcut = None
        if config.eval_games:
            shortcut = shortcut_t1(pool, width, height, config.eval_games, workers=config.workers)
        for round_ in range(config.rounds):
            started = time.perf_counter()
            comparison = compare_habits(
                pool,
                to_bytes(model),
                Habit(),
                width,
                height,
                config.compare_seeds(round_),
                config.candidates,
                inference,
            )
            habit, changes = improve(Habit(), comparison, config.z)
            compared = time.perf_counter()
            record: dict[str, Any] = {
                "round": round_ + 1,
                "habit": habit.to_json(),
                "habit_text": str(habit),
                "changes": changes,
                "comparison": comparison.to_dict(),
                "seconds": {"compare": round(compared - started, 1)},
            }
            if habit.neutral:
                record["converged"] = True
            else:
                settings_ = dataclasses.replace(
                    config.distill, width=width, height=height, seed=config.seed * 100 + round_
                )
                model, record["distill"] = distill(
                    pool, model, habit, settings_, config.workers, device, inference, anchor_model
                )
                record["seconds"]["distill"] = round(time.perf_counter() - compared, 1)
                save(
                    model,
                    out / f"model-h{round_ + 1:02d}.pt",
                    round=round_ + 1,
                    habit=habit.to_json(),
                    **meta,
                )
                if shortcut is not None:
                    evaluation = t1(
                        pool,
                        to_bytes(model),
                        "policy",
                        width,
                        height,
                        config.eval_games,
                        workers=config.workers,
                        device=inference,
                    )
                    record["t1_policy"] = {
                        "summary": evaluation.summary().to_dict(),
                        "versus_shortcut": versus(evaluation, shortcut),
                    }
            with open(out / "log.jsonl", "a") as handle:
                handle.write(json.dumps(_jsonable(record)) + "\n")
            log(_habit_line(record))
            if habit.neutral:
                break
    return model


def _habit_line(record: dict[str, Any]) -> str:
    """A one-line summary of a round of :func:`improve_habits`."""
    parts = [f"round {record['round']}", f"habit {record['habit_text']}"]
    seconds = record["seconds"]
    parts.append(f"{record['comparison']['windows']} windows {seconds['compare']:.0f}s")
    if "distill" in record:
        d = record["distill"]
        parts.append(
            f"distilled {d['examples']} examples, agreement in the habit's bands "
            f"{d['agreement_before']['habit']} -> {d['agreement_after']['habit']}, elsewhere "
            f"{d['agreement_before']['other']} -> {d['agreement_after']['other']}, "
            f"the habit's T1 {d['habit_standard_mean_moves']} "
            f"({seconds['distill']:.0f}s)"
        )
    if "t1_policy" in record:
        t1_ = record["t1_policy"]
        versus_ = t1_["versus_shortcut"]
        parts.append(
            f"T1 policy {t1_['summary']['won']}/{t1_['summary']['games']} {t1_['summary']['mean_moves']}, "
            f"minus shortcut {versus_['difference']} [{versus_['interval'][0]}, {versus_['interval'][1]}]"
        )
    if record.get("converged"):
        parts.append("converged: no band improves")
    return " | ".join(parts)
