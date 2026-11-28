"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

#Evaluation part (v1) - marchie

import constants
from helpers import LINES

#weights - all features works by "mine minus opponent's"
#weights set by hand already - updated today & result of my run are already in the github named tuning_log.txt
#hill climbing (tools/tune_weights.py, depth 2, 52 comparisons x 40 games)
#found no change reaching a 0.60 score rate, so these values were kept
DEFAULT_WEIGHTS = {
    "line1": 1.0,      #open line (no enemy piece on top) with 1 of my pieces
    "line2": 5.0,      #with 2 of my pieces
    "line3": 20.0,     #with 3 of my pieces
    "threat": 40.0,    #per distinct cell where i could complete a line next move
    "fork": 150.0,     #extra when I have 2+ such cells (opponent can't stop both)
    "win_next": 1000.0,  #i'll move & i might win next move
    "pin": 6.0,        #an enemy piece must stay put/ my line appears
    "large": 4.0,      #per large piece on top (can never be covered)
    "medium": 1.5,     #per medium piece on top
    "med_safe": 2.0,   #extra per medium on top when the opponent has no large left to cover it
    "res_l": 2.0,      #per large piece still in reserve (grows toward the endgame)
    "res_m": 1.0,      #per medium piece in reserve
    "res_s": 0.5,      #per small piece in reserve
    "cell": 0.5,       #per live line through each cell I hold on top
}


def board_to_flat(board):
    #converting the board (4,4,3) into three flat lists of 16 entries (cell = row*4 + col)
    #owners: owner of the top piece (0 empty, 1, 2, 3)
    #sizes : size of the top piece (-1 if none)
    #below : owner of the piece directly under the top piece (0 if none)
    bl = board.tolist()
    owners = [0] * 16
    sizes = [-1] * 16
    below = [0] * 16
    for r in range(4):
        for c in range(4):
            stack = bl[r][c]
            i = r * 4 + c
            if stack[0] == 3: #obstacle fills all three slots
                owners[i] = 3
                continue
            for s in (2, 1, 0): #finding the top piece: largest occupied slot
                if stack[s]:
                    owners[i] = stack[s]
                    sizes[i] = s
                    for t in range(s - 1, -1, -1): #finding the next occupied slot below=covered piece
                        if stack[t]:
                            below[i] = stack[t]
                            break
                    break
    return owners, sizes, below


class Evaluator:
    #scores a position
    #step() of the game, then call score(..) at every leaf of the search

    def __init__(self, weights=None):
        w = dict(DEFAULT_WEIGHTS)
        if weights:
            w.update(weights)
        self.w = w
        self.lines = ()
        self.cellval = [0] * 16
        self.n = 4

    def setup(self, board):
        #find the obstacle, keep only the no obstacle & count lines per cell
        k = constants.WIN_LENGTH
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
        #value of the position for me (higher = better for me)
        #owners, sizes & below : flat lists of 16
        #res: res[p][s]=pieces of size s that player p still has (reserves.tolist())
        #to_move: whose turn it is at this leaf (1 or 2)
        #ply: plies played so far (used for the game phase)
        w = self.w
        n = self.n
        line_w = (0.0, w["line1"], w["line2"], w["line3"])
        pts = [0.0, 0.0, 0.0] #score of player 1 & player 2 (index 0 unused)
        threats = [None, set(), set()] #cells where each player could complete a line

        for cells in self.lines:
            c1 = c2 = 0
            for i in cells:
                o = owners[i]
                if o == 1:
                    c1 += 1
                elif o == 2:
                    c2 += 1
            #f1: line potential - a line is "open" for a player if the other has no top piece in it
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
                            cell = i #the one missing cell
                    if owners[cell] == 0: #empty: any piece from my reserve completes it
                        rp = res[p]
                        if rp[0] + rp[1] + rp[2] > 0:
                            threats[p].add(cell)
                    else: #an enemy piece sits there
                        s = sizes[cell]
                        if any(res[p][s + 1:]): #i have a strictly larger piece to cover it
                            threats[p].add(cell)
                        if below[cell] == p: #it covers my piece: it can never leave
                            pts[p] += w["pin"]

        #f4/f7: pieces on top: size permanence & cell value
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
            if res[q][2] == 0 and large[q] == 0: #opponent has no large anywhere to cover my mediums
                pts[p] += w["med_safe"] * med[p]
            #f6: reserves=future gobbling power (large ones worth more later in the game)
            pts[p] += w["res_l"] * (1.0 + phase) * res[p][2] + w["res_m"] * res[p][1] + w["res_s"] * res[p][0]
            #f2/f3: threats & forks
            t = len(threats[p])
            pts[p] += w["threat"] * t
            if t >= 2:
                pts[p] += w["fork"]
        if threats[to_move]: #side to move can complete a line right now
            pts[to_move] += w["win_next"]
        return pts[me] - pts[3 - me]

    def score_board(self, board, reserves, me, to_move=None, ply=0):
        """Convenience for tests and the v1 helpers-based search: takes the numpy arrays."""
        if not self.lines:
            self.setup(board)
        if to_move is None:
            to_move = me #negamax convention: value for the side to move
        owners, sizes, below = board_to_flat(board)
        return self.score(owners, sizes, below, reserves.tolist(), me, to_move, ply)
#stops here (end of the evaluation part)


#Search part (Noa's alpha-beta idea, with iterative deepening so it always answers in time)

WIN_SCORE = 10000                      #value of a finished game (a faster win scores a bit higher)


class SearchTimeout(Exception):
    #raised inside the search when the time budget is used up
    pass


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    TIME_BUDGET = STEP_TIME_LIMIT - 0.1                  #seconds we allow ourselves per move (the hard limit is 2.0)

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.evaluator = Evaluator()   #Marchie's evaluation
        self.fixed_depth = None        #None = iterative deepening by time. A number = search exactly that deep (used for tuning)
        self.depth = 2                 #kept so the tuning script that sets agent.depth still works
        self.deadline = float("inf")

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        self.evaluator.setup(board)
        self.deadline = float("inf") if self.fixed_depth else start + self.TIME_BUDGET

        #1) play any move that wins at once; otherwise remember each move's position and a quick
        #   static score, so the best-looking moves are searched first (better alpha-beta pruning)
        scored = []
        for mv in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, mv)
            if check_winner(b, player) == player:
                return mv
            scored.append((self.evaluator.score_board(b, r, player, opponent), mv, b, r))
        scored.sort(key=lambda x: -x[0])
        best_move = scored[0][1]

        #2) iterative deepening: depth 1, 2, 3 ... until the time is up. Keep the best move of the
        #   last COMPLETED depth; an interrupted depth is thrown away
        depth = 1
        while depth <= (self.fixed_depth or 30):
            try:
                best_score, best_i = -float("inf"), 0
                for i, (_, mv, b, r) in enumerate(scored):
                    score = self.minimax(b, r, opponent, player, depth - 1, best_score, float("inf"), player)
                    if score > best_score:
                        best_score, best_i = score, i
            except SearchTimeout:
                break
            best_move = scored[best_i][1]
            scored.insert(0, scored.pop(best_i))        #search the best move first at the next depth
            if best_score >= WIN_SCORE:                 #a forced win is found: no need to go deeper
                break
            depth += 1
        return best_move

    def minimax(self, board, reserves, current_player, opponent, depth, alpha, beta, root_player):
        #minimax with alpha-beta pruning. Scores are always from root_player's point of view.
        #current_player is to move; `opponent` is the player who has just moved.
        if time.perf_counter() > self.deadline:
            raise SearchTimeout()
        #the player who just moved is `opponent`: check_winner applies the uncovering rule for it
        w = check_winner(board, opponent)
        if w != 0:
            return WIN_SCORE + depth if w == root_player else -WIN_SCORE - depth
        if depth == 0:
            return self.evaluator.score_board(board, reserves, root_player, current_player)
        moves = get_valid_moves(board, reserves, current_player)
        if not moves:                                    #no legal move: that player loses
            return -WIN_SCORE - depth if current_player == root_player else WIN_SCORE + depth
        if current_player == root_player:                #maximizing player
            best = -float("inf")
            for move in moves:
                nb, nr = copy_state(board, reserves)
                execute_move(nb, nr, current_player, move)
                best = max(best, self.minimax(nb, nr, opponent, current_player, depth - 1, alpha, beta, root_player))
                alpha = max(alpha, best)
                if alpha >= beta:                        #alpha-beta cutoff
                    break
            return best
        best = float("inf")                              #minimizing player (the opponent)
        for move in moves:
            nb, nr = copy_state(board, reserves)
            execute_move(nb, nr, current_player, move)
            best = min(best, self.minimax(nb, nr, opponent, current_player, depth - 1, alpha, beta, root_player))
            beta = min(beta, best)
            if alpha >= beta:                            #alpha-beta cutoff
                break
        return best