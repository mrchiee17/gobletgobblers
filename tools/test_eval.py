# tools/test_eval.py - checks the Evaluator. Run it from the project folder.
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from helpers import new_game, random_move, execute_move, check_winner, top_view
from agents.student_agent import Evaluator, board_to_flat

rng = np.random.default_rng(1)
asym, checked, times = 0, 0, []
for seed in range(100):                       # 100 different random starting setups
    board, reserves, obstacle, removed = new_game(seed)
    ev = Evaluator()
    ev.setup(board)
    player = 1
    for ply in range(1, 60):                  # play random moves and score every position
        move = random_move(board, reserves, player, rng)
        if move is None:
            break
        execute_move(board, reserves, player, move)
        owners, sizes, below = board_to_flat(board)
        res = reserves.tolist()
        nxt = 3 - player
        v1 = ev.score(owners, sizes, below, res, 1, nxt, ply)
        v2 = ev.score(owners, sizes, below, res, 2, nxt, ply)
        if abs(v1 + v2) > 1e-9:               # P1's value must be exactly minus P2's
            asym += 1
        o2, s2 = top_view(board)              # my conversion must match the official helper
        assert o2.flatten().tolist() == owners and s2.flatten().tolist() == sizes
        t = time.perf_counter()
        ev.score(owners, sizes, below, res, 1, nxt, ply)
        times.append(time.perf_counter() - t)
        checked += 1
        if check_winner(board, player) != 0:
            break
        player = nxt

print("positions checked:", checked)
print("asymmetric positions (must be 0):", asym)
print("mean time per evaluation: %.1f microseconds" % (1e6 * sum(times) / len(times)))
print("ALL OK" if asym == 0 else "PROBLEM: see above")