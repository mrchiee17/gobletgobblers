"""Student agent: edit ONLY this file."""

# UPDATE: it went up against the random/ greedy and won so it is a working algorithm. Most moves took about 1.9 s so there is not a lot of margin left but it does work.
# I also added a lot of comments so it should be easy to find certain bits of code.
# It also wins from the first version of the alpha beta but it loses from marchies updated version of alpha beta.
# It is fun to play around with, because its different
# https://github.com/shehio/monte-carlo-tree-search/blob/master/montecarlotreesearch.py
# https://github.com/int8/monte-carlo-tree-search/blob/master/mctspy/tree/search.py


from __future__ import annotations 
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner, copy_state)
from constants import *
import numpy as np
import time
import math #IDK if we are allowed to import math

'''Noa's engine (including path)'''

WIN_SCORE = 10000 #added myself so number can be changed
INF = 100000000 #added myself so number can be changed

# This function creates a copy of the current game state and plays a move on that copy.
# This is important because we don't want to accidentally change the real game board while searching future moves.

#def after(board, reserves, player, move): 
    # Make copies of the board and reserves.
    #b,r = copy_state(board, reserves) 
    # Play the move on the copied board.
    #execute_move(b, r, player, move) 
    # Return the new board and reserves.
    #return b, r 
    
class _MCTSNode:
    #one position in the Monte Carlo search tree.

    def __init__(self, board, reserves, player_to_move, parent=None, move=None, prior_score=0.0):
        self.board = board
        self.reserves = reserves
        self.player_to_move = player_to_move
        self.parent = parent
        self.move = move
        self.children = []
        self.untried_moves = None
        self.visits = 0
        # Values are always stored from the root player's point of view.
        self.value_sum = 0.0
        self.prior_score = prior_score  # heuristic score of this position (from the root player's perspective)

@register_agent("monte_agent")          # do not change this string, Monte Carlo agent
class MonteAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "MonteAgent"
        # Create the evaluator. This is Marchies code already.
        self.evaluator = Evaluator()
        self.rng = np.random.default_rng() 
        # MCTS settings. The time limit, rather than a fixed iteration count,
        # determines how many simulations fit into each turn.
        # MCTS tuning parameters:
        self.exploration = 1.35
        # Maximum number of moves in one rollout (a short simulated game).
        self.rollout_depth = 10
        # At each rollout turn, inspect only this many randomly sampled moves.
        self.rollout_candidates = 3
        # Leave a small safety margin so the agent returns before the deadline.
        self.time_margin = 0.10

    # This is the main function called by the game.
    # It receives the current board and must return a move.
    def step(self, board, reserves, player, opponent): # This is the part that hannah wanted to do be i couldn't make a running code without it
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
        player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        
        """Choose and return a legal move using time-limited MCTS.

        MCTS repeats four stages:
          1. Selection: walk down the tree using UCT.
          2. Expansion: add one not-yet-tried legal move to the tree.
          3. Simulation: play a short sample game from that new position.
          4. Backpropagation: send the result back up the tree.

        The search runs until the move time budget is almost used up.
        """
        #start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        #return random_move(board, reserves, player)
        
        # Start a timer so that we ensure the time limit.
        start = time.perf_counter()
        deadline = start + max(0.01, STEP_TIME_LIMIT - self.time_margin)
        # Get all moves that are currently allowed.
        moves = get_valid_moves(board, reserves, player)

        # If there are no legal moves, return None.
        if not moves:
            return None
        
        # Set up the evaluator for the current board.
        self.evaluator.setup(board)
        
        # Never miss a win that is available immediately.
        for move in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)
            if check_winner(b, player) == player:
                return move

        best_move = moves[0]

        # Evaluate every legal move using the Alpha-Beta evaluation function.
        # The score is from our perspective, after our move, with the opponent
        # being the player who moves next.
        scored_moves = []

        for move in moves:
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, move)

            score = self.evaluator.score_board(
                b, r, player, opponent, ply=0
            )

            scored_moves.append((score, move))

        # Put the most promising moves first.
        scored_moves.sort(key=lambda item: item[0], reverse=True)

        root = _MCTSNode(board, reserves, player)
        root.untried_moves = [move for score, move in scored_moves]
        
        # Keep running complete MCTS iterations until we approach the deadline.
        while time.perf_counter() < deadline:
            node = root
        
            # 1. SELECTION
            # If this node has no unexplored moves but has children, descend to the child with the best UCT score. Continue until we reach a node where there is something new to try.
            
            while (
                node.untried_moves == []
                        and node.children
                and time.perf_counter() < deadline
            ):
                node = self._select_child(node, player)

            if time.perf_counter() >= deadline:
                break

            
            # 2. EXPANSION
            # Pick one move that has not been explored from this node. Apply it to copies of the board/reserves, then create a child node for the resulting position.
            
            if node.untried_moves:
                # Randomly choose an untried move so move ordering does not
                # always favour whichever move happened to be listed first.
                # At the root, favour the moves with the best evaluator scores.
                # Still choose randomly among the top few to preserve exploration.
                if node is root:
                    top_count = min(3, len(node.untried_moves))
                    index = int(self.rng.integers(top_count))
                else:
                    # Deeper in the tree, keep the original random exploration.
                    index = int(self.rng.integers(len(node.untried_moves)))

                move = node.untried_moves.pop(index)

                new_board, new_reserves = copy_state(node.board, node.reserves)
                execute_move(new_board, new_reserves, node.player_to_move, move)

                # This is a two-player, alternating-turn game.
                next_player = (
                    opponent if node.player_to_move == player else player
                )
                # Evaluate the new position from the original root player's perspective.
                prior_score = self.evaluator.score_board(
                    new_board,
                    new_reserves,
                    player,
                    next_player,
                    ply=0,
                )

                child = _MCTSNode(
                    new_board,
                    new_reserves,
                    next_player,
                    parent=node,
                    move=move,
                    prior_score=prior_score
                )

                # Generate the next player's legal moves now, so selection
                # can continue into this node on later MCTS iterations.
                child.untried_moves = get_valid_moves(
                    new_board, new_reserves, next_player
                )
                node.children.append(child)
                node = child

            # 3. SIMULATION / ROLLOUT
            # From the selected/expanded position, play a short sample game. The rollout uses some randomness, but it also consults the existing evaluator to prefer promising moves.
            
            result = self._rollout(
                node.board,
                node.reserves,
                node.player_to_move,
                player,
                opponent,
                deadline,
            )
            
            # 4. BACKPROPAGATION
            # Add this simulation's result to this node and every ancestor. Results are always from the original root player's perspective: +1 means good for us, -1 means good for the opponent.

            while node is not None:
                node.visits += 1
                node.value_sum += result
                node = node.parent

        if root.children:
            # Visits remain the main factor.
            # Evaluator score and average simulation result break ties.
            best_child = max(
                root.children,
                key=lambda child: (
                    child.visits,
                    child.value_sum / max(1, child.visits),
                    child.prior_score
                )
            )

            best_move = best_child.move

        return best_move
        
    def _select_child(self, node, root_player):
        """Choose a child using UCT (Upper Confidence Bound for Trees).

        UCT combines two ideas:
          - Exploitation: prefer moves that have produced good results so far.
          - Exploration: also try moves that have been visited less often.

        Since the opponent is assumed to play against us, at opponent nodes
        the exploitation value is viewed from the opponent's perspective.
        """
        log_parent_visits = math.log(max(1, node.visits))
        is_root_players_turn = node.player_to_move == root_player

        def uct_score(child):
            # An unvisited child should be explored before repeatedly choosing
            # children whose results are already known.
            if child.visits == 0:
                return float("inf")

            # Average result of simulations through this child.
            average_result = child.value_sum / child.visits

            # The stored result is always root-player-relative. When it is
            # the opponent's turn, flip the sign so the opponent prefers
            # outcomes that are bad for the root player.
            if is_root_players_turn:
                exploitation = average_result
            else:
                exploitation = -average_result

            # Exploration bonus: larger when this child has fewer visits.
            exploration_bonus = self.exploration * math.sqrt(
                log_parent_visits / child.visits
            )

            return exploitation + exploration_bonus

        return max(node.children, key=uct_score)

    def _rollout(
        self, board, reserves, current_player, root_player, opponent, deadline
    ):
        """Simulate a short continuation and return a result between -1 and 1.

        This is not a completely random rollout. On each turn:
        1. Randomly sample a small subset of legal moves.
        2. Evaluate the resulting positions with Marchie's evaluator.
        3. Keep the best sampled move for the player whose turn it is.

        If the rollout reaches its depth/time limit without a winner, the
        evaluator estimates which side has the better position.
        """
        # Work on copies so simulations never change the real game board
        # or the board stored in the search tree.
        sim_board, sim_reserves = copy_state(board, reserves)
        player_to_move = current_player

        for ply in range(self.rollout_depth):
            if time.perf_counter() >= deadline:
                break

            # Check whether the game ended before trying another move.
            if check_winner(sim_board, root_player) == root_player:
                return 1.0
            if check_winner(sim_board, opponent) == opponent:
                return -1.0

            legal_moves = get_valid_moves(
                sim_board, sim_reserves, player_to_move
            )
            if not legal_moves:
                break

            # Sampling only a few moves saves time compared with evaluating
            # every legal move at every simulated turn.
            sample_count = min(self.rollout_candidates, len(legal_moves))
            if sample_count == len(legal_moves):
                candidates = legal_moves
            else:
                sampled_indices = self.rng.choice(
                    len(legal_moves), size=sample_count, replace=False
                )
                candidates = [
                    legal_moves[int(i)] for i in sampled_indices
                ]

            # Root player maximizes the evaluator score; opponent minimizes it.
            best_candidate_state = None
            if player_to_move == root_player:
                best_value = -float("inf")
            else:
                best_value = float("inf")

            for move in candidates:
                if time.perf_counter() >= deadline:
                    break

                candidate_board, candidate_reserves = copy_state(
                    sim_board, sim_reserves
                )
                execute_move(
                    candidate_board, candidate_reserves, player_to_move, move
                )

                # If the sampled move wins immediately, the rollout is over.
                if check_winner(candidate_board, player_to_move) == player_to_move:
                    return (
                        1.0 if player_to_move == root_player else -1.0
                    )

                # Reuse the evaluator from the original project. Its score is
                # positive when the root player is ahead and negative when
                # the opponent is ahead.
                value = self.evaluator.score_board(
                    candidate_board,
                    candidate_reserves,
                    root_player,
                    opponent if player_to_move == root_player else root_player,
                    ply=ply,
                )

                # Select the candidate that is best for the player moving.
                if player_to_move == root_player:
                    if value > best_value:
                        best_value = value
                        best_candidate_state = (
                            candidate_board, candidate_reserves
                        )
                else:
                    if value < best_value:
                        best_value = value
                        best_candidate_state = (
                            candidate_board, candidate_reserves
                        )

            # If time ran out before any candidate was evaluated, stop safely.
            if best_candidate_state is None:
                break

            sim_board, sim_reserves = best_candidate_state

            # Alternate between the two players for the next simulated turn.
            player_to_move = (
                opponent if player_to_move == root_player else root_player
            )

        # No winner was found within the rollout. Convert the heuristic score
        # to a bounded range so it is comparable to terminal results (+/- 1).
        final_score = self.evaluator.score_board(
            sim_board,
            sim_reserves,
            root_player,
            player_to_move,
            ply=self.rollout_depth,
        )
        return math.tanh(final_score / 500.0)
        
#Evaluation part (v1) - marchie

import constants
from helpers import LINES

#Weights - all features works by "mine minus opponent's"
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
#stops here
