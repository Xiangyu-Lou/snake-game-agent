# snake-game-agent

An AI that learns to beat Snake: to fill the entire board with the snake's body.

The project chases the highest possible score and does not care about speed: the
agent may take as long as it likes to choose each move. It does not look at the
screen either; it reads the exact positions of the snake and the fruit.

<p align="center"><img src="snake_game/docs/gameplay.gif" alt="Snake gameplay" width="320"></p>

## Demos

<p align="center"><a href="snake_agent/docs/transformer-free-play-20x20.mp4"><img src="snake_agent/docs/transformer-free-play-20x20.png" alt="The Transformer in pure free play on 20×20, 85% full" width="320"></a> <a href="snake_agent/docs/transformer-100x100.mp4"><img src="snake_agent/docs/transformer-100x100.png" alt="The Transformer plan agent on 100×100" width="320"></a></p>

- **[Pure free play on 20×20](snake_agent/docs/transformer-free-play-20x20.mp4)**
  (118 s): the Transformer fills the board with no Hamiltonian cycle to fall
  back on, deciding every fruit itself, in 20,343 moves (a validation game).
- **[Filling 100×100](snake_agent/docs/transformer-100x100.mp4)** (116 s): the
  Transformer plan agent plays free to 40% of the board, then finishes on a
  Hamiltonian-cycle certificate it rebuilds at every fruit, in 5,779,772 moves.

## Roadmap

1. **A Snake game to train on** (done): an exact, deterministic engine, Gymnasium
   environments for one game or thousands at once, and an animated UI that can be
   switched off during training.
   **Documentation: [`snake_game/README.md`](snake_game/README.md)**
2. **The agent** (in progress): a model trained on the game's exact state to play
   a perfect game, following the [Architecture B plan](analysis/architecture-b-review.md).
   **Documentation: [`snake_agent/README.md`](snake_agent/README.md)**
   - **M0**: the information contract, the exact instruments (survival
     certificate, lost-proof search, cycle-order envelope, shortcut cycle), the
     evaluation harness for standard and recovery starts, and an exact solution
     of 4×4. It reproduces the reference numbers of the plan's probe.
   - **M1**: the network, the Gumbel search, self-play and training, learned
     from scratch on 4×4 and 6×6 (`pip install -e ".[train]"` for PyTorch).
   - **M2, M3**: 10×10 and 20×20, where the search wins every test game.
   - **The plan agent**: plays free while the snake is short, then finishes on a
     Hamiltonian-cycle certificate that it rebuilds at every fruit, with a
     Transformer trained by its own self-play. Compiled search kernels (Numba,
     `pip install -e ".[fast]"`) make the large boards practical.
   - **Pure free play**: no certificate at all. Walks that close the holes in
     the body, exact searches for the endgame, and self-play with them on.

### Results at a glance

Held-out test games, every game from the standard start:

| Board | Agent | Won | Mean moves of the games won |
| --- | --- | ---: | ---: |
| 20×20 | M3: the search inside the cycle-order envelope | 299 of 299 | 20,581 |
| 20×20 | The plan agent, Transformer, certified from 40% fill | 299 of 299 | 10,978 |
| 20×20 | Pure free play, Transformer, safety strictly first | 1,991 of 2,000 | 18,505 |
| 20×20 | Shortcut cycle (reference) | 2,000 of 2,000 | 20,780 |
| 100×100 | The plan agent, Transformer, certified from 40% fill | 8 of 8 | 5,693,533 |
| 100×100 | The same, certified from 80% fill | 8 of 8 | 8,672,857 |

In pure free play the Transformer beats the CNN it started against (970 to 936
of 1,000 at the default settings, p < 0.001), and a CNN trained the same way
wins about as many games as the Transformer (1,998 of 2,000) in 57% more moves.

## Quick start

```bash
pip install -e ".[ui]"
python -m snake_game                                             # play: one move per key press
python -m snake_game --mode auto                                 # classic real-time Snake
python -m snake_game --agent hamiltonian --mode auto --speed max # watch a perfect game
python -m snake_agent evaluate t1 --agent shortcut --board 10x10 # evaluate on held-out games
```

```python
from snake_game import VectorSnakeEnv

envs = VectorSnakeEnv(num_envs=256)  # 256 games stepped together with NumPy
obs, infos = envs.reset(seed=0)      # obs: (256, 8, 20, 20) exact board encoding
```

## Model files and videos

Trained models are stored with [Git LFS](https://git-lfs.com). Install it once
(`git lfs install`) before cloning or committing models; files matching the
patterns in [`.gitattributes`](.gitattributes) (`*.pt`, `*.pth`, `*.ckpt`,
`*.safetensors`, `*.onnx`, `*.h5`, `*.keras`, `*.zip`, `*.npz`, `*.mp4`) are then
kept in LFS automatically. Small videos are the exception, listed in
`.gitattributes` and kept in the repository itself: the 20×20 free-play demo
(5 MB) is, the 100×100 demo (17 MB) is in LFS.

## Repository layout

| Path | Contents |
| --- | --- |
| [`snake_game/`](snake_game/) | the game: engine, Gymnasium environments, pygame UI ([README](snake_game/README.md)) |
| [`snake_agent/`](snake_agent/) | the agent: contract, exact instruments, evaluation harness, exact solutions, network, search, self-play and training ([README](snake_agent/README.md)) |
| [`analysis/`](analysis/) | design reports and the probes behind them ([README](analysis/README.md)) |
| [`tests/`](tests/) | test suite: `pip install -e ".[dev]"`, then `pytest` |
| [`.github/workflows/`](.github/workflows/) | continuous integration |

## License

[MIT](LICENSE)
