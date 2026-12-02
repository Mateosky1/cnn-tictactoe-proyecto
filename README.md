# Search-free self-play RL on a solved game: the (5,5,4) m,n,k-game

A residual policy–value network learns four-in-a-row on a 5×5 board **only from self-play**
(PPO + GAE), with **no search, no teacher and no hand-crafted features**, and plays with a single
forward pass. Because the game is small enough to be **solved exactly** (it is a draw), the agent
is evaluated against ground truth instead of against other programs.

> Documentación en español: [`docs/`](docs/) · Play in the browser: [`web/`](web/)

## Main results

| Agent | Exact opening accuracy¹ | Exact accuracy, 5–20 stones³ | Avoidable losses vs. perfect play² |
|---|---|---|---|
| Policy network, single pass (5 seeds) | **91.6 ± 0.3 %** | 91.1 ± 0.2 % | 9.1 ± 2.5 % |
| + averaging over the 8 board symmetries | **92.4 ± 0.3 %** | 92.7 ± 0.2 % | 8.2 % |
| Alpha-beta search, depth 4 | 79.2 % | **98.0 %** | 15.6 % |
| Tactical heuristic (win > block > center) | 76.6 % | 67.0 % | 68.1 % |

¹ On all 9,470 decisive positions with up to four stones (10,660 symmetry-distinct positions solved).
² 1,000 paired games against an exact solver; losses from openings that were drawn or won. The symmetry-averaging figure is for the first seed (11.9 % with a single pass).

³ 6,805 decisive positions sampled independently of the agents (`analisis/posiciones_profundas.py`). Deeper in the game the ranking reverses: shallow search is nearly perfect on tactical positions, while the search-free policy still misses some one-move wins and blocks.

## Repository layout

| Folder | Contents |
|---|---|
| `app/` | Game rules, network (`az_resnet_model.py`), inference (`inferencia.py`), console play |
| `training/` | Vectorized self-play engine, PPO trainer, tests, purity audit |
| `analisis/` | Exact solver in C (`solver.c`), opening table, exact evaluation |
| `evaluacion/` | Time-limited minimax opponent and 1,000-game evaluation |
| `experimentos/` | Reproducible runs: seeds, ablations, scaling study |
| `interfaz/` | Desktop GUI: watch the network play, or play against it |
| `web/` | Browser demo: play against the network with every move graded by the exact solver |
| `tests/` | `pytest` suite: rules, solver vs. brute force, symmetry equivariance, purity audit |
| `modelos/`, `resultados/` | Checkpoints, training logs and every game record |

## Quick start

```bash
pip install -r requirements.txt

python training/test_selfplay_vec.py            # engine tests
python training/AUDIT_AZ_NOSEARCH_RESNET.py     # verifies training/inference use no search
python interfaz/app_gui.py                      # GUI
```

Train the main configuration (90 minutes on one GPU):

```bash
cd training
python train_az_nosearch_v23.py --preset full --games 512 --minutes 90 --seed 1 --out largo1
```

Exact evaluation (requires a C compiler; the solver builds itself on first use):

```bash
cd analisis
python tabla_aperturas.py                                   # exact opening table (~25 min, once)
python evaluar_aperturas.py --agentes red:largo1_final red:largo1_final:sim alfabeta:4
python partidas_exactas.py --agente red:largo1_final --rival perfecto --partidas 1000
```

Seeds, ablations and the scaling study: see [`experimentos/README.md`](experimentos/README.md).

## Play against it in the browser

`web/index.html` is a self-contained demo: the network runs in plain JavaScript (one forward pass per move, no libraries) and an exact solver grades every move, yours and the network's. Open the file directly, or see the hosted version at <https://mateosky1.github.io/cnn-tictactoe-proyecto/web/> once GitHub Pages is enabled. `node web/prueba_nucleo.js` checks the JavaScript network and solver against PyTorch and the C solver.

## Tests and reproduction

```
pytest -q                      # rules, exact solver vs. brute force, network symmetries, purity audit
python reproducir.py --rapido  # rebuild the exact tables and accuracies (minutes)
python reproducir.py           # also replays every 1,000-game match against the perfect opponent (hours)
```

## Purity

The solver, minimax and MCTS code live only in `analisis/` and `evaluacion/` and are used only to
measure the agent. `training/AUDIT_AZ_NOSEARCH_RESNET.py` statically checks that the training and
inference code never import or call them, and every checkpoint stores a manifest of these conditions.

## License

MIT. See [`LICENSE`](LICENSE).
