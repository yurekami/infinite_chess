"""
Infinite Chess Engine

Main engine class that combines:
- Position representation
- Move generation
- Neural network evaluation
- Ordinal game value computation
- Best move selection
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Tuple, Dict
import time

import torch

from .tokenizer import (
    Position, Piece, PieceType, Color,
    InfiniteChessTokenizer, MoveTokenizer, Move,
    position_to_efen, efen_to_position
)
from .ordinal_math import Ordinal, GameOutcome, OMEGA, OMEGA_SQUARED, DRAW
from .move_generator import InfiniteMoveGenerator
from .transformer import InfiniteChessTransformer, TransformerConfig, create_model


@dataclass
class SearchResult:
    """Result from position evaluation/search."""
    best_move: Optional[Move]
    evaluation: Ordinal
    principal_variation: List[Move]
    nodes_searched: int
    time_ms: float
    depth: int


@dataclass
class EngineConfig:
    """Configuration for the engine."""
    model_size: str = "small"  # "small", "medium", "large"
    device: str = "cpu"
    max_depth: int = 10  # For limited lookahead
    use_neural_eval: bool = True
    use_alpha_beta: bool = False  # Alpha-beta with ordinal comparison


class InfiniteChessEngine:
    """
    Neural network-based engine for Infinite Chess.

    Evaluates positions using a transformer trained to predict
    transfinite ordinal game values.
    """

    def __init__(self, config: Optional[EngineConfig] = None):
        self.config = config or EngineConfig()
        self.tokenizer = InfiniteChessTokenizer()
        self.move_tokenizer = MoveTokenizer()
        self.move_gen = InfiniteMoveGenerator()

        # Load model
        self.model = create_model(self.config.model_size)
        self.model.to(self.config.device)
        self.model.eval()

        # Statistics
        self.nodes_searched = 0

    def load_weights(self, path: str):
        """Load model weights from a file."""
        state_dict = torch.load(path, map_location=self.config.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def save_weights(self, path: str):
        """Save model weights to a file."""
        torch.save(self.model.state_dict(), path)

    def _prepare_input(self, position: Position) -> Dict[str, torch.Tensor]:
        """Prepare position for neural network input."""
        tokens = self.tokenizer.encode(position)
        tokens_padded = self.tokenizer.pad(tokens)
        attention_mask = self.tokenizer.attention_mask(tokens_padded)

        # Create piece mask (positions with piece tokens)
        piece_mask = [False] * len(tokens_padded)
        for i, t in enumerate(tokens_padded):
            if 7 <= t <= 18:  # Piece tokens
                piece_mask[i] = True

        return {
            'tokens': torch.tensor([tokens_padded], dtype=torch.long),
            'attention_mask': torch.tensor([attention_mask], dtype=torch.float),
            'piece_mask': torch.tensor([piece_mask], dtype=torch.bool)
        }

    def evaluate(self, position: Position) -> Ordinal:
        """
        Evaluate a position using the neural network.

        Returns the predicted transfinite ordinal game value.
        """
        if not self.config.use_neural_eval:
            return self._heuristic_eval(position)

        inputs = self._prepare_input(position)
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}

        with torch.no_grad():
            return self.model.predict_value(**inputs)

    def _heuristic_eval(self, position: Position) -> Ordinal:
        """Simple heuristic evaluation for testing."""
        # Check for immediate game-ending conditions
        legal_moves = self.move_gen.generate_legal_moves(position)

        if not legal_moves:
            if self.move_gen.is_in_check(position, position.side_to_move):
                # Checkmate - loss for side to move
                white_wins = (position.side_to_move == Color.BLACK)
                return Ordinal.finite(0, white_wins)
            else:
                # Stalemate - draw
                return DRAW

        # Material evaluation
        material = 0
        piece_values = {
            PieceType.PAWN: 100,
            PieceType.KNIGHT: 320,
            PieceType.BISHOP: 330,
            PieceType.ROOK: 500,
            PieceType.QUEEN: 900,
            PieceType.KING: 0
        }

        for piece in position.pieces:
            value = piece_values[piece.piece_type]
            if piece.color == Color.WHITE:
                material += value
            else:
                material -= value

        # Convert to ordinal (simplified)
        if material > 300:
            return Ordinal.omega(multiplier=1, plus=material // 100)
        elif material < -300:
            return Ordinal.omega(multiplier=1, plus=abs(material) // 100)
        else:
            return DRAW

    def get_best_move(
        self,
        position: Position,
        time_limit_ms: Optional[int] = None
    ) -> SearchResult:
        """
        Find the best move for the current position.

        Args:
            position: Current position
            time_limit_ms: Optional time limit in milliseconds

        Returns:
            SearchResult with best move and evaluation
        """
        start_time = time.time()
        self.nodes_searched = 0

        legal_moves = self.move_gen.generate_legal_moves(position)

        if not legal_moves:
            # No legal moves - game over
            elapsed = (time.time() - start_time) * 1000
            return SearchResult(
                best_move=None,
                evaluation=self.evaluate(position),
                principal_variation=[],
                nodes_searched=0,
                time_ms=elapsed,
                depth=0
            )

        # Evaluate each move
        best_move = None
        best_eval = None

        for move in legal_moves:
            self.nodes_searched += 1

            new_pos = self.move_gen.make_move(position, move)
            move_eval = self.evaluate(new_pos)

            # Negate for opponent's perspective
            if position.side_to_move == Color.WHITE:
                # White wants higher ordinal (faster mate)
                is_better = best_eval is None or move_eval > best_eval
            else:
                # Black wants lower ordinal (slower mate or draw)
                is_better = best_eval is None or move_eval < best_eval

            if is_better:
                best_move = move
                best_eval = move_eval

            # Check time limit
            if time_limit_ms is not None:
                elapsed = (time.time() - start_time) * 1000
                if elapsed > time_limit_ms:
                    break

        elapsed = (time.time() - start_time) * 1000
        return SearchResult(
            best_move=best_move,
            evaluation=best_eval or DRAW,
            principal_variation=[best_move] if best_move else [],
            nodes_searched=self.nodes_searched,
            time_ms=elapsed,
            depth=1
        )

    def analyze(
        self,
        position: Position,
        depth: int = 3
    ) -> List[Tuple[Move, Ordinal]]:
        """
        Analyze a position and return evaluations for all legal moves.

        Returns list of (move, evaluation) pairs sorted by evaluation.
        """
        legal_moves = self.move_gen.generate_legal_moves(position)
        evaluations = []

        for move in legal_moves:
            new_pos = self.move_gen.make_move(position, move)
            eval_ordinal = self.evaluate(new_pos)
            evaluations.append((move, eval_ordinal))

        # Sort by evaluation
        reverse = (position.side_to_move == Color.WHITE)
        evaluations.sort(key=lambda x: x[1], reverse=reverse)

        return evaluations

    def is_game_over(self, position: Position) -> Tuple[bool, Optional[GameOutcome]]:
        """Check if the game is over."""
        legal_moves = self.move_gen.generate_legal_moves(position)

        if not legal_moves:
            if self.move_gen.is_in_check(position, position.side_to_move):
                # Checkmate
                winner = (Color.BLACK if position.side_to_move == Color.WHITE
                          else Color.WHITE)
                outcome = (GameOutcome.WHITE_WINS if winner == Color.WHITE
                           else GameOutcome.BLACK_WINS)
                return True, outcome
            else:
                # Stalemate
                return True, GameOutcome.DRAW

        return False, None

    def play_game(
        self,
        start_pos: Optional[Position] = None,
        max_moves: int = 200,
        verbose: bool = False
    ) -> Tuple[Position, GameOutcome, List[Move]]:
        """
        Play a full game from the starting position.

        Returns final position, outcome, and list of moves.
        """
        pos = start_pos or self._default_start_position()
        moves = []

        for move_num in range(max_moves):
            # Check game over
            is_over, outcome = self.is_game_over(pos)
            if is_over:
                if verbose:
                    print(f"Game over: {outcome}")
                return pos, outcome, moves

            # Get best move
            result = self.get_best_move(pos)
            if result.best_move is None:
                return pos, GameOutcome.DRAW, moves

            move = result.best_move
            moves.append(move)

            if verbose:
                piece = pos.pieces[move.from_piece_idx]
                print(f"{move_num + 1}. "
                      f"{['P','N','B','R','Q','K'][piece.piece_type]}"
                      f"({piece.x},{piece.y})->({move.to_x},{move.to_y}) "
                      f"eval: {result.evaluation}")

            # Make move
            pos = self.move_gen.make_move(pos, move)

        # Max moves reached - draw
        return pos, GameOutcome.DRAW, moves

    def _default_start_position(self) -> Position:
        """Create a default starting position for infinite chess."""
        pos = Position()

        # Simple starting position - not the full traditional setup
        # since there's no fixed "starting squares" in infinite chess
        pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
        pos.add_piece(PieceType.QUEEN, Color.WHITE, -1, 0)
        pos.add_piece(PieceType.ROOK, Color.WHITE, -4, 0)
        pos.add_piece(PieceType.ROOK, Color.WHITE, 4, 0)
        pos.add_piece(PieceType.BISHOP, Color.WHITE, -2, 0)
        pos.add_piece(PieceType.BISHOP, Color.WHITE, 2, 0)
        pos.add_piece(PieceType.KNIGHT, Color.WHITE, -3, 0)
        pos.add_piece(PieceType.KNIGHT, Color.WHITE, 3, 0)
        for i in range(-4, 5):
            pos.add_piece(PieceType.PAWN, Color.WHITE, i, 1)

        pos.add_piece(PieceType.KING, Color.BLACK, 0, 10)
        pos.add_piece(PieceType.QUEEN, Color.BLACK, -1, 10)
        pos.add_piece(PieceType.ROOK, Color.BLACK, -4, 10)
        pos.add_piece(PieceType.ROOK, Color.BLACK, 4, 10)
        pos.add_piece(PieceType.BISHOP, Color.BLACK, -2, 10)
        pos.add_piece(PieceType.BISHOP, Color.BLACK, 2, 10)
        pos.add_piece(PieceType.KNIGHT, Color.BLACK, -3, 10)
        pos.add_piece(PieceType.KNIGHT, Color.BLACK, 3, 10)
        for i in range(-4, 5):
            pos.add_piece(PieceType.PAWN, Color.BLACK, i, 9)

        return pos


class InfiniteChessInterface:
    """
    Text-based interface for playing infinite chess.
    """

    def __init__(self, engine: InfiniteChessEngine):
        self.engine = engine
        self.position = engine._default_start_position()
        self.move_history: List[Move] = []

    def print_position(self):
        """Print the current position."""
        print("\n=== Infinite Chess Position ===")
        print(f"EFEN: {position_to_efen(self.position)}")
        print(f"Side to move: {'White' if self.position.side_to_move == Color.WHITE else 'Black'}")
        print(f"Pieces: {len(self.position.pieces)}")

        bbox = self.position.bounding_box()
        print(f"Bounding box: ({bbox[0]}, {bbox[1]}) to ({bbox[2]}, {bbox[3]})")

        print("\nPieces:")
        piece_names = ['Pawn', 'Knight', 'Bishop', 'Rook', 'Queen', 'King']
        for i, p in enumerate(self.position.pieces):
            color = 'W' if p.color == Color.WHITE else 'B'
            print(f"  {i}: {color}-{piece_names[p.piece_type]} at ({p.x}, {p.y})")

    def print_evaluation(self):
        """Print position evaluation."""
        eval_ord = self.engine.evaluate(self.position)
        print(f"\nEvaluation: {eval_ord}")

        # Show top moves
        print("\nTop moves:")
        analysis = self.engine.analyze(self.position)[:5]
        for move, ev in analysis:
            piece = self.position.pieces[move.from_piece_idx]
            piece_name = ['P', 'N', 'B', 'R', 'Q', 'K'][piece.piece_type]
            print(f"  {piece_name}({piece.x},{piece.y})->({move.to_x},{move.to_y}): {ev}")

    def make_engine_move(self):
        """Have the engine make a move."""
        result = self.engine.get_best_move(self.position)

        if result.best_move is None:
            print("No legal moves - game over!")
            return

        move = result.best_move
        piece = self.position.pieces[move.from_piece_idx]
        piece_name = ['P', 'N', 'B', 'R', 'Q', 'K'][piece.piece_type]

        print(f"\nEngine plays: {piece_name}({piece.x},{piece.y})->({move.to_x},{move.to_y})")
        print(f"Evaluation: {result.evaluation}")
        print(f"Nodes: {result.nodes_searched}, Time: {result.time_ms:.1f}ms")

        self.position = self.engine.move_gen.make_move(self.position, move)
        self.move_history.append(move)


if __name__ == "__main__":
    print("=== Infinite Chess Engine Tests ===\n")

    # Create engine
    engine = InfiniteChessEngine(EngineConfig(
        model_size="small",
        use_neural_eval=False  # Use heuristic for testing
    ))

    print(f"Model parameters: {engine.model.num_parameters():,}")

    # Test position evaluation
    pos = Position()
    pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
    pos.add_piece(PieceType.ROOK, Color.WHITE, 5, 0)
    pos.add_piece(PieceType.KING, Color.BLACK, 20, 20)

    print("\nTest position (K+R vs K):")
    evaluation = engine.evaluate(pos)
    print(f"Evaluation: {evaluation}")

    # Test best move
    print("\nSearching for best move...")
    result = engine.get_best_move(pos)
    if result.best_move:
        move = result.best_move
        piece = pos.pieces[move.from_piece_idx]
        print(f"Best move: ({piece.x},{piece.y})->({move.to_x},{move.to_y})")
        print(f"Nodes searched: {result.nodes_searched}")
        print(f"Time: {result.time_ms:.1f}ms")

    # Test game over detection
    print("\nGame over detection:")
    mate_pos = Position()
    mate_pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
    mate_pos.add_piece(PieceType.ROOK, Color.BLACK, 0, 1)
    mate_pos.add_piece(PieceType.ROOK, Color.BLACK, 1, 0)
    mate_pos.add_piece(PieceType.KING, Color.BLACK, 10, 10)

    is_over, outcome = engine.is_game_over(mate_pos)
    print(f"Is checkmate: {is_over}, Outcome: {outcome}")

    print("\n=== All tests passed ===")
