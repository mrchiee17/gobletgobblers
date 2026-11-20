"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

# ===================================================================================
# ===== EVALUATION (role B) =========================================================
# ===================================================================================
import constants
from helpers import LINES

# Weights (all tunable later by self-play). Every feature is "mine minus opponent's".
DEFAULT_WEIGHTS = {
    "line1": 1.0,      # open line (no enemy piece on top) with 1 of my pieces
    "line2": 5.0,      # ... with 2 of my pieces
    "line3": 20.0,     # ... with 3 of my pieces
    "threat": 40.0,    # per distinct cell where I could complete a line next move
    "fork": 150.0,     # extra when I have 2+ such cells (opponent can't stop both)
    "win_next": 1000.0,  # I am to move and I have a threat: I win next move
    "pin": 6.0,        # an enemy piece must stay put or my line appears (uncovering rule)
    "large": 4.0,      # per large piece on top (can never be covered)
    "medium": 1.5,     # per medium piece on top
    "med_safe": 2.0,   # extra per medium on top when the opponent has no large left to cover it
    "res_l": 2.0,      # per large piece still in reserve (grows toward the endgame)
    "res_m": 1.0,      # per medium piece in reserve
    "res_s": 0.5,      # per small piece in reserve
    "cell": 0.5,       # per live line through each cell I hold on top
}


def board_to_flat(board):
    """Convert the numpy board (4,4,3) into three flat lists of 16 entries (cell = row*4 + col).
    owners: owner of the top piece (0 empty, 1, 2, 3 obstacle)
    sizes : size of the top piece (-1 if none)
    below : owner of the piece directly under the top piece (0 if none)"""
    bl = board.tolist()
    owners = [0] * 16
    sizes = [-1] * 16
    below = [0] * 16
    for r in range(4):
        for c in range(4):
            stack = bl[r][c]
            i = r * 4 + c
            if stack[0] == 3:                      # obstacle fills all three slots
                owners[i] = 3
                continue
            for s in (2, 1, 0):                    # find the top piece: largest occupied slot
                if stack[s]:
                    owners[i] = stack[s]
                    sizes[i] = s
                    for t in range(s - 1, -1, -1):  # next occupied slot below = covered piece
                        if stack[t]:
                            below[i] = stack[t]
                            break
                    break
    return owners, sizes, below


class Evaluator:
    """Scores a position. Create once in the agent's __init__, call setup(board) on the first
    step() of the game, then call score(...) at every leaf of the search."""

    def __init__(self, weights=None):
        w = dict(DEFAULT_WEIGHTS)
        if weights:
            w.update(weights)
        self.w = w
        self.lines = ()
        self.cellval = [0] * 16
        self.n = 4

    def setup(self, board):
        """Find the obstacle, keep only the live lines (no obstacle), count lines per cell."""
        k = constants.WIN_LENGTH                   # never hard-code 4
        obstacle = -1
        for r in range(4):
            for c in range(4):
                if board[r][c][0] == constants.OBSTACLE:
                    obstacle = r * 4 + c
        lines = []
        for ln in LINES[k]:
            cells = tuple(r * 4 + c for r, c in ln)
            if obstacle not in cells:
                lines.append(cells)
        self.lines = tuple(lines)
        cv = [0] * 16
        for cells in self.lines:
            for i in cells:
                cv[i] += 1
        self.cellval = cv
        self.n = k

    def score(self, owners, sizes, below, res, me, to_move, ply):
        """Value of the position for player `me` (higher = better for me).
        owners, sizes, below : flat lists of 16 (see board_to_flat)
        res     : res[p][s] = pieces of size s that player p still has (reserves.tolist())
        to_move : whose turn it is at this leaf (1 or 2)
        ply     : plies played so far (used for the game phase)"""
        w = self.w
        n = self.n
        line_w = (0.0, w["line1"], w["line2"], w["line3"])
        pts = [0.0, 0.0, 0.0]                      # score of player 1 and player 2 (index 0 unused)
        threats = [None, set(), set()]             # cells where each player could complete a line

        for cells in self.lines:
            c1 = c2 = 0
            for i in cells:
                o = owners[i]
                if o == 1:
                    c1 += 1
                elif o == 2:
                    c2 += 1
            # f1: line potential - a line is "open" for a player if the other has no top piece in it
            if c2 == 0 and c1 > 0:
                pts[1] += line_w[c1 if c1 < 3 else 3]
            if c1 == 0 and c2 > 0:
                pts[2] += line_w[c2 if c2 < 3 else 3]
            # f2/f5: a line with all but one cell owned by p
            cnt = (0, c1, c2)
            for p in (1, 2):
                if cnt[p] == n - 1:
                    cell = -1
                    for i in cells:
                        if owners[i] != p:
                            cell = i               # the one missing cell
                    if owners[cell] == 0:          # empty: any piece from my reserve completes it
                        rp = res[p]
                        if rp[0] + rp[1] + rp[2] > 0:
                            threats[p].add(cell)
                    else:                          # an enemy piece sits there
                        s = sizes[cell]
                        if any(res[p][s + 1:]):    # I own a strictly larger piece to cover it
                            threats[p].add(cell)
                        if below[cell] == p:       # it covers MY piece: it can never leave (pinned)
                            pts[p] += w["pin"]

        # f4/f7: pieces on top: size permanence and cell value
        large = [0, 0, 0]
        med = [0, 0, 0]
        cellval = self.cellval
        for i in range(16):
            o = owners[i]
            if o == 1 or o == 2:
                s = sizes[i]
                if s == 2:
                    large[o] += 1
                elif s == 1:
                    med[o] += 1
                pts[o] += w["cell"] * cellval[i]

        phase = ply / 100.0 if ply < 100 else 1.0
        for p in (1, 2):
            q = 3 - p
            pts[p] += w["large"] * large[p] + w["medium"] * med[p]
            if res[q][2] == 0 and large[q] == 0:   # opponent has no large anywhere to cover my mediums
                pts[p] += w["med_safe"] * med[p]
            # f6: reserves = future gobbling power (large worth more later in the game)
            pts[p] += w["res_l"] * (1.0 + phase) * res[p][2] + w["res_m"] * res[p][1] + w["res_s"] * res[p][0]
            # f2/f3: threats and forks
            t = len(threats[p])
            pts[p] += w["threat"] * t
            if t >= 2:
                pts[p] += w["fork"]
        if threats[to_move]:                       # side to move can complete a line right now
            pts[to_move] += w["win_next"]
        return pts[me] - pts[3 - me]

    def score_board(self, board, reserves, me, to_move=None, ply=0):
        """Convenience for tests and the v1 helpers-based search: takes the numpy arrays."""
        if not self.lines:
            self.setup(board)
        if to_move is None:
            to_move = me                           # negamax convention: value for the side to move
        owners, sizes, below = board_to_flat(board)
        return self.score(owners, sizes, below, reserves.tolist(), me, to_move, ply)
# ===================================================================================

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        return random_move(board, reserves, player)
