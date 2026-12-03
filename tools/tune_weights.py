#tunes the evaluation weights by self-play (hill climbing)

import os, sys, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multiprocessing as mp
from helpers import new_game, execute_move, check_endgame
from agents.student_agent import StudentAgent, Evaluator, DEFAULT_WEIGHTS


def play_game(args):
    #play one game & returns the points of agent A; args = (seed, weights_A, weights_B, a_is_player1, depth)
    seed, wa, wb, a_first, depth = args
    board, reserves, _, _ = new_game(seed)
    agents = {}
    for p, w, is_a in ((1, wa if a_first else wb, a_first), (2, wb if a_first else wa, not a_first)):
        ag = StudentAgent()
        ag.evaluator = Evaluator(w) #this seat's weights
        ag.depth = depth #fixed depth
        ag.fixed_depth = depth
        agents[p] = ag
    a_player = 1 if a_first else 2
    to_move, ply = 1, 0
    while True:
        over, winner, reason = check_endgame(board, reserves, to_move, ply)
        if over:
            break
        move = agents[to_move].step(board.copy(), reserves.copy(), to_move, 3 - to_move)
        try:
            execute_move(board, reserves, to_move, move)
        except Exception: #illegal/missing move: that player loses
            winner = 3 - to_move
            break
        to_move, ply = 3 - to_move, ply + 1
    if winner == 0:
        return 0.5
    return 1.0 if winner == a_player else 0.0


def match(pool, wa, wb, seeds, depth):
    #A vs. B on the same seeds with both seat orders & returns A's score rate (0 to 1)
    jobs = [(s, wa, wb, first, depth) for s in seeds for first in (True, False)]
    pts = pool.map(play_game, jobs)
    return sum(pts) / len(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=20, help="seeds per comparison (each seed = 2 games)")
    ap.add_argument("--rounds", type=int, default=2, help="passes over all weights")
    ap.add_argument("--depth", type=int, default=2, help="fixed search depth used while tuning")
    ap.add_argument("--accept", type=float, default=0.60, help="score rate needed to accept a change")
    ap.add_argument("--seed", type=int, default=1000, help="first seed")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--final_pairs", type=int, default=50, help="fresh seeds for the final check")
    ap.add_argument("--keys", type=str, default=None, help="comma list of weights to tune (default: all but win_next)")
    a = ap.parse_args()

    keys = a.keys.split(",") if a.keys else [k for k in DEFAULT_WEIGHTS if k != "win_next"]
    champion = dict(DEFAULT_WEIGHTS)
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        for rnd in range(a.rounds):
            seeds = list(range(a.seed + rnd * 1000, a.seed + rnd * 1000 + a.pairs)) #same seeds for every candidate in a round
            for k in keys:
                for factor in (1.5, 1 / 1.5):
                    cand = dict(champion)
                    cand[k] = round(champion[k] * factor, 3)
                    rate = match(pool, cand, champion, seeds, a.depth)
                    ok = rate >= a.accept
                    print("round %d  %-8s %7.3f -> %7.3f   score rate vs champion %.2f  %s   (%.0f s)"
                          % (rnd + 1, k, champion[k], cand[k], rate, "ACCEPT" if ok else "reject", time.time() - t0), flush=True)
                    if ok:
                        champion = cand
                        break #keep the change & go to the next weight
        #final check on fresh seeds: tuned weights against the original weights
        fs = list(range(a.seed + 50000, a.seed + 50000 + a.final_pairs))
        final = match(pool, champion, dict(DEFAULT_WEIGHTS), fs, a.depth)
    print("\nFINAL CHECK: tuned vs original weights on %d fresh pairs: score rate %.2f" % (a.final_pairs, final))
    print("BEST WEIGHTS (paste into DEFAULT_WEIGHTS only if the final score rate is clearly above 0.50):")
    print("{")
    for k, v in champion.items():
        print('    "%s": %s,' % (k, v))
    print("}")


if __name__ == "__main__":
    main()