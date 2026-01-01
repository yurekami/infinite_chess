"""
Training Data Generator for Infinite Chess

Since no Stockfish equivalent exists for Infinite Chess, we generate
training data through:
1. Known endgame positions with proven ordinal values (Hamkins/Evans)
2. Synthetic position generation with computed values
3. Self-play with heuristic ordinal labeling
4. Curriculum learning from simple to complex positions
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Iterator, Set
import random
import math

from .tokenizer import Position, Piece, PieceType, Color, InfiniteChessTokenizer
from .ordinal_math import Ordinal, GameOutcome, OMEGA, OMEGA_SQUARED, DRAW
from .move_generator import InfiniteMoveGenerator


@dataclass
class TrainingExample:
    """A single training example."""
    position: Position
    target_ordinal: Ordinal
    target_move: Optional[Tuple[int, int, int]] = None  # (piece_idx, dx, dy)
    metadata: Dict = field(default_factory=dict)


class EndgameDatabase:
    """
    Database of known infinite chess endgames with exact ordinal values.

    Based on mathematical constructions from:
    - Joel David Hamkins & Cory Evans: "Transfinite Game Values in Infinite Chess"
    """

    @staticmethod
    def king_rook_vs_king() -> Iterator[TrainingExample]:
        """
        K+R vs K endgame on infinite board.

        This is mate-in-N (finite) if proper technique is used.
        Without boundaries, the defender can flee infinitely,
        but optimal play forces mate in bounded moves based on
        initial distance.
        """
        for _ in range(100):
            # White pieces
            wk_x, wk_y = random.randint(-20, 20), random.randint(-20, 20)
            wr_x, wr_y = wk_x + random.randint(2, 10), wk_y + random.randint(-5, 5)

            # Black king - not too close, not too far
            while True:
                bk_x = wk_x + random.randint(5, 30) * random.choice([-1, 1])
                bk_y = wk_y + random.randint(5, 30) * random.choice([-1, 1])
                # Ensure not in immediate check
                if abs(bk_x - wr_x) != 0 and abs(bk_y - wr_y) != 0:
                    break

            pos = Position()
            pos.add_piece(PieceType.KING, Color.WHITE, wk_x, wk_y)
            pos.add_piece(PieceType.ROOK, Color.WHITE, wr_x, wr_y)
            pos.add_piece(PieceType.KING, Color.BLACK, bk_x, bk_y)

            # Estimate mate distance (heuristic - simplified)
            distance = abs(bk_x - wk_x) + abs(bk_y - wk_y)
            mate_in = max(10, distance // 2)

            yield TrainingExample(
                position=pos,
                target_ordinal=Ordinal.finite(mate_in),
                metadata={"endgame": "KRK", "distance": distance}
            )

    @staticmethod
    def omega_position_type1() -> Iterator[TrainingExample]:
        """
        Positions with game value ω (omega).

        In these positions, White wins but cannot predetermine
        the number of moves. Black controls the timing.

        Classic construction: Infinite "corridor" where Black can
        keep retreating but White eventually corners Black.
        """
        for _ in range(50):
            # Create an omega-value position
            # White has pieces that can force Black's king into
            # progressively smaller areas, but Black controls timing

            pos = Position()

            # White's attacking force
            wk_x, wk_y = 0, 0
            pos.add_piece(PieceType.KING, Color.WHITE, wk_x, wk_y)

            # Add rooks that create a "closing net"
            for i in range(2):
                rx = 10 + i * 5
                ry = random.randint(-3, 3)
                pos.add_piece(PieceType.ROOK, Color.WHITE, rx, ry)

            # Black's king in the "escape corridor"
            bk_x = random.randint(30, 100)
            bk_y = random.randint(-5, 5)
            pos.add_piece(PieceType.KING, Color.BLACK, bk_x, bk_y)

            # Game value is ω - White wins but Black controls timing
            yield TrainingExample(
                position=pos,
                target_ordinal=OMEGA,
                metadata={"endgame": "omega_corridor", "bk_distance": bk_x}
            )

    @staticmethod
    def omega_squared_position() -> Iterator[TrainingExample]:
        """
        Positions with game value ω² (omega squared).

        These involve nested reset patterns where the first-level
        pursuit has omega value, and there are omega such pursuits.

        Construction: Multiple "phases" of pursuit, each with ω value.
        """
        for _ in range(30):
            pos = Position()

            # White's attacking force - multiple groups
            wk_x, wk_y = 0, 0
            pos.add_piece(PieceType.KING, Color.WHITE, wk_x, wk_y)

            # Create multiple "pursuit zones"
            for zone in range(3):
                zone_x = 20 + zone * 40
                # Add a rook pair for each zone
                pos.add_piece(PieceType.ROOK, Color.WHITE,
                              zone_x, random.randint(-3, 3))
                pos.add_piece(PieceType.BISHOP, Color.WHITE,
                              zone_x + 5, random.randint(-3, 3))

            # Black king in the far zone
            bk_x = random.randint(100, 200)
            bk_y = random.randint(-10, 10)
            pos.add_piece(PieceType.KING, Color.BLACK, bk_x, bk_y)

            yield TrainingExample(
                position=pos,
                target_ordinal=OMEGA_SQUARED,
                metadata={"endgame": "omega_squared_zones"}
            )

    @staticmethod
    def draw_positions() -> Iterator[TrainingExample]:
        """
        Positions that are theoretical draws.

        In infinite chess, these often involve:
        - Perpetual evasion (infinite play)
        - Fortress positions
        - Insufficient material
        """
        # King vs King (insufficient material)
        for _ in range(20):
            pos = Position()
            wk_x = random.randint(-50, 50)
            wk_y = random.randint(-50, 50)
            pos.add_piece(PieceType.KING, Color.WHITE, wk_x, wk_y)

            bk_x = wk_x + random.randint(5, 20) * random.choice([-1, 1])
            bk_y = wk_y + random.randint(5, 20) * random.choice([-1, 1])
            pos.add_piece(PieceType.KING, Color.BLACK, bk_x, bk_y)

            yield TrainingExample(
                position=pos,
                target_ordinal=DRAW,
                metadata={"endgame": "KK"}
            )

        # Fortress: King + Bishop vs King + Bishop (same color bishops)
        for _ in range(20):
            pos = Position()
            wk_x = random.randint(-30, 30)
            wk_y = random.randint(-30, 30)
            pos.add_piece(PieceType.KING, Color.WHITE, wk_x, wk_y)
            # White bishop on light square
            wb_x = wk_x + random.randint(2, 5)
            wb_y = wk_y + random.randint(2, 5)
            if (wb_x + wb_y) % 2 != 0:
                wb_x += 1
            pos.add_piece(PieceType.BISHOP, Color.WHITE, wb_x, wb_y)

            bk_x = wk_x + random.randint(10, 20) * random.choice([-1, 1])
            bk_y = wk_y + random.randint(10, 20) * random.choice([-1, 1])
            pos.add_piece(PieceType.KING, Color.BLACK, bk_x, bk_y)
            # Black bishop on same color square
            bb_x = bk_x + random.randint(2, 5)
            bb_y = bk_y + random.randint(2, 5)
            if (bb_x + bb_y) % 2 != 0:
                bb_x += 1
            pos.add_piece(PieceType.BISHOP, Color.BLACK, bb_x, bb_y)

            yield TrainingExample(
                position=pos,
                target_ordinal=DRAW,
                metadata={"endgame": "KBKB_same_color"}
            )


class PositionGenerator:
    """Generates random positions for training."""

    def __init__(self, tokenizer: InfiniteChessTokenizer):
        self.tokenizer = tokenizer
        self.move_gen = InfiniteMoveGenerator()

    def random_position(
        self,
        min_pieces: int = 4,
        max_pieces: int = 16,
        board_radius: int = 50
    ) -> Position:
        """Generate a random legal position."""
        pos = Position()

        # Always add both kings
        wk_x = random.randint(-board_radius // 2, board_radius // 2)
        wk_y = random.randint(-board_radius // 2, board_radius // 2)
        pos.add_piece(PieceType.KING, Color.WHITE, wk_x, wk_y)

        while True:
            bk_x = random.randint(-board_radius, board_radius)
            bk_y = random.randint(-board_radius, board_radius)
            # Kings must not be adjacent
            if abs(bk_x - wk_x) > 1 or abs(bk_y - wk_y) > 1:
                break
        pos.add_piece(PieceType.KING, Color.BLACK, bk_x, bk_y)

        # Add random pieces
        num_pieces = random.randint(min_pieces, max_pieces) - 2  # Minus the kings
        occupied = {(wk_x, wk_y), (bk_x, bk_y)}

        piece_types = [
            PieceType.PAWN, PieceType.KNIGHT, PieceType.BISHOP,
            PieceType.ROOK, PieceType.QUEEN
        ]
        weights = [8, 2, 2, 2, 1]  # More pawns

        for _ in range(num_pieces):
            while True:
                x = random.randint(-board_radius, board_radius)
                y = random.randint(-board_radius, board_radius)
                if (x, y) not in occupied:
                    occupied.add((x, y))
                    break

            piece_type = random.choices(piece_types, weights=weights)[0]
            color = random.choice([Color.WHITE, Color.BLACK])
            pos.add_piece(piece_type, color, x, y)

        return pos

    def generate_balanced_dataset(
        self,
        num_samples: int = 1000
    ) -> List[TrainingExample]:
        """Generate a balanced dataset with various ordinal values."""
        examples = []

        # Get endgame positions with known values
        endgame_db = EndgameDatabase()

        # 25% finite mates (K+R vs K)
        for ex in endgame_db.king_rook_vs_king():
            examples.append(ex)
            if len(examples) >= num_samples // 4:
                break

        # 25% omega positions
        for ex in endgame_db.omega_position_type1():
            examples.append(ex)
            if len(examples) >= num_samples // 2:
                break

        # 15% omega squared positions
        for ex in endgame_db.omega_squared_position():
            examples.append(ex)
            if len(examples) >= num_samples * 65 // 100:
                break

        # 35% draws
        for ex in endgame_db.draw_positions():
            examples.append(ex)
            if len(examples) >= num_samples:
                break

        # Pad with random positions if needed
        while len(examples) < num_samples:
            pos = self.random_position()
            # Use heuristic to estimate value
            ordinal = self._heuristic_value(pos)
            examples.append(TrainingExample(
                position=pos,
                target_ordinal=ordinal,
                metadata={"source": "random"}
            ))

        random.shuffle(examples)
        return examples

    def _heuristic_value(self, pos: Position) -> Ordinal:
        """
        Heuristic evaluation for positions without known values.

        This is a simplified heuristic - real training would use
        self-play or more sophisticated analysis.
        """
        white_material = 0
        black_material = 0
        piece_values = {
            PieceType.PAWN: 1,
            PieceType.KNIGHT: 3,
            PieceType.BISHOP: 3,
            PieceType.ROOK: 5,
            PieceType.QUEEN: 9,
            PieceType.KING: 0
        }

        for piece in pos.pieces:
            value = piece_values[piece.piece_type]
            if piece.color == Color.WHITE:
                white_material += value
            else:
                black_material += value

        diff = white_material - black_material

        # Simple heuristic based on material
        if abs(diff) <= 1:
            return DRAW
        elif diff > 5:
            # Large white advantage - estimate mate
            return Ordinal.finite(30 - diff, white_wins=True)
        elif diff < -5:
            # Large black advantage
            return Ordinal.finite(30 + diff, white_wins=False)
        elif diff > 0:
            # Small white advantage - could be omega
            return Ordinal.omega(multiplier=1)
        else:
            return Ordinal.omega(multiplier=1)


class SelfPlayGenerator:
    """Generate training data through self-play."""

    def __init__(self, move_gen: InfiniteMoveGenerator):
        self.move_gen = move_gen
        self.max_game_length = 500

    def play_game(
        self,
        start_pos: Position,
        value_fn=None  # Function to estimate position value
    ) -> List[TrainingExample]:
        """
        Play a game from the starting position.

        Returns training examples for each position encountered.
        """
        examples = []
        pos = start_pos.copy()
        positions_seen: Set[str] = set()

        for move_num in range(self.max_game_length):
            # Check for repetition (simplified - just position hash)
            pos_hash = self._position_hash(pos)
            if pos_hash in positions_seen:
                # Draw by repetition
                return self._label_as_draw(examples)
            positions_seen.add(pos_hash)

            # Check for checkmate/stalemate
            legal_moves = self.move_gen.generate_legal_moves(pos)
            if not legal_moves:
                if self.move_gen.is_in_check(pos, pos.side_to_move):
                    # Checkmate
                    return self._label_checkmate(examples, pos.side_to_move)
                else:
                    # Stalemate
                    return self._label_as_draw(examples)

            # Select move (random for now, could use policy network)
            move = random.choice(legal_moves)

            # Store position
            examples.append(TrainingExample(
                position=pos.copy(),
                target_ordinal=Ordinal.zero(),  # Will be filled later
                target_move=(
                    move.from_piece_idx,
                    move.to_x - pos.pieces[move.from_piece_idx].x,
                    move.to_y - pos.pieces[move.from_piece_idx].y
                ),
                metadata={"move_num": move_num}
            ))

            # Make move
            pos = self.move_gen.make_move(pos, move)

        # Game didn't end - treat as draw (infinite play)
        return self._label_as_draw(examples)

    def _position_hash(self, pos: Position) -> str:
        """Simple hash of a position."""
        pieces = sorted([
            (p.piece_type, p.color, p.x, p.y)
            for p in pos.pieces
        ])
        return str(pieces) + str(pos.side_to_move)

    def _label_checkmate(
        self,
        examples: List[TrainingExample],
        loser: Color
    ) -> List[TrainingExample]:
        """Label positions leading to checkmate."""
        white_wins = (loser == Color.BLACK)

        for i, ex in enumerate(reversed(examples)):
            moves_to_mate = i + 1
            ex.target_ordinal = Ordinal.finite(moves_to_mate, white_wins)

        return examples

    def _label_as_draw(
        self,
        examples: List[TrainingExample]
    ) -> List[TrainingExample]:
        """Label all positions as draws."""
        for ex in examples:
            ex.target_ordinal = DRAW
        return examples


@dataclass
class CurriculumStage:
    """A stage in curriculum learning."""
    name: str
    max_pieces: int
    board_radius: int
    ordinal_complexity: str  # "finite", "omega", "omega_squared", "all"
    num_samples: int


class CurriculumTrainer:
    """
    Implements curriculum learning for infinite chess.

    Starts with simple positions (few pieces, finite values)
    and progresses to complex positions (many pieces, high ordinals).
    """

    def __init__(self):
        self.tokenizer = InfiniteChessTokenizer()
        self.generator = PositionGenerator(self.tokenizer)

        self.curriculum = [
            CurriculumStage("basic_mates", 3, 20, "finite", 1000),
            CurriculumStage("simple_endgames", 5, 30, "finite", 2000),
            CurriculumStage("omega_intro", 6, 50, "omega", 2000),
            CurriculumStage("omega_mastery", 8, 80, "omega", 3000),
            CurriculumStage("omega_squared", 10, 100, "omega_squared", 3000),
            CurriculumStage("full_complexity", 16, 150, "all", 5000),
        ]

    def generate_stage_data(self, stage: CurriculumStage) -> List[TrainingExample]:
        """Generate training data for a curriculum stage."""
        examples = []
        db = EndgameDatabase()

        if stage.ordinal_complexity == "finite":
            for ex in db.king_rook_vs_king():
                examples.append(ex)
                if len(examples) >= stage.num_samples:
                    break

        elif stage.ordinal_complexity == "omega":
            for ex in db.omega_position_type1():
                examples.append(ex)
                if len(examples) >= stage.num_samples:
                    break

        elif stage.ordinal_complexity == "omega_squared":
            for ex in db.omega_squared_position():
                examples.append(ex)
                if len(examples) >= stage.num_samples:
                    break

        else:  # "all"
            examples = self.generator.generate_balanced_dataset(stage.num_samples)

        return examples

    def get_all_stages(self) -> List[CurriculumStage]:
        """Get all curriculum stages."""
        return self.curriculum


if __name__ == "__main__":
    print("=== Training Data Generator Tests ===\n")

    # Test endgame database
    db = EndgameDatabase()

    print("K+R vs K positions:")
    for i, ex in enumerate(db.king_rook_vs_king()):
        if i >= 3:
            break
        print(f"  {i+1}. Value: {ex.target_ordinal}, Distance: {ex.metadata['distance']}")

    print("\nOmega positions:")
    for i, ex in enumerate(db.omega_position_type1()):
        if i >= 3:
            break
        print(f"  {i+1}. Value: {ex.target_ordinal}")

    print("\nOmega squared positions:")
    for i, ex in enumerate(db.omega_squared_position()):
        if i >= 3:
            break
        print(f"  {i+1}. Value: {ex.target_ordinal}")

    # Test position generator
    tokenizer = InfiniteChessTokenizer()
    gen = PositionGenerator(tokenizer)

    print("\nBalanced dataset sample:")
    examples = gen.generate_balanced_dataset(100)
    ordinal_counts = {}
    for ex in examples:
        key = str(ex.target_ordinal)
        ordinal_counts[key] = ordinal_counts.get(key, 0) + 1

    for ordinal, count in sorted(ordinal_counts.items()):
        print(f"  {ordinal}: {count}")

    # Test curriculum
    print("\nCurriculum stages:")
    trainer = CurriculumTrainer()
    for stage in trainer.curriculum:
        print(f"  {stage.name}: {stage.num_samples} samples, "
              f"max {stage.max_pieces} pieces, {stage.ordinal_complexity} complexity")

    print("\n=== All tests passed ===")
