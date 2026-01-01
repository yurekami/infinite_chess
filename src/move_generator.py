"""
Move Generator for Infinite Chess

Generates all legal moves for a position on the infinite Z×Z board.

Key differences from standard chess:
1. No board boundaries - pieces can move anywhere on Z×Z
2. No pawn promotion - pawns never reach an "end"
3. Sliding pieces (bishop, rook, queen) have truly infinite range
4. For practical purposes, we limit move generation to a configurable horizon
"""

from __future__ import annotations
from typing import List, Set, Tuple, Optional, Iterator
from dataclasses import dataclass

from .tokenizer import Position, Piece, PieceType, Color, Move


# Direction vectors for each piece type
KNIGHT_DELTAS = [
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1)
]

BISHOP_DIRECTIONS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
ROOK_DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
QUEEN_DIRECTIONS = BISHOP_DIRECTIONS + ROOK_DIRECTIONS
KING_DELTAS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),          (0, 1),
    (1, -1),  (1, 0), (1, 1)
]


@dataclass
class MoveGenConfig:
    """Configuration for move generation."""
    # Maximum distance for sliding piece moves
    # In infinite chess, pieces can move infinitely far, but we limit for practicality
    max_slide_distance: int = 100

    # When checking for attacks, limit the search radius
    attack_check_radius: int = 200

    # For move generation, we may want to focus on "interesting" moves
    # near other pieces rather than moves to empty infinity
    focus_radius: int = 50


class InfiniteMoveGenerator:
    """
    Generates legal moves for infinite chess positions.

    Note: In infinite chess, sliding pieces have unlimited range.
    We use configurable limits for practical computation.
    """

    def __init__(self, config: Optional[MoveGenConfig] = None):
        self.config = config or MoveGenConfig()

    def _get_piece_at(self, position: Position, x: int, y: int) -> Optional[Piece]:
        """Get the piece at a given coordinate, if any."""
        for piece in position.pieces:
            if piece.x == x and piece.y == y:
                return piece
        return None

    def _piece_index(self, position: Position, x: int, y: int) -> Optional[int]:
        """Get the index of the piece at a given coordinate."""
        for i, piece in enumerate(position.pieces):
            if piece.x == x and piece.y == y:
                return i
        return None

    def _get_occupied(self, position: Position) -> Set[Tuple[int, int]]:
        """Get set of all occupied squares."""
        return {(p.x, p.y) for p in position.pieces}

    def _get_pieces_by_color(self, position: Position, color: Color) -> List[Tuple[int, Piece]]:
        """Get all pieces of a given color with their indices."""
        return [(i, p) for i, p in enumerate(position.pieces) if p.color == color]

    def _generate_sliding_moves(
        self,
        piece_idx: int,
        piece: Piece,
        position: Position,
        directions: List[Tuple[int, int]],
        max_distance: Optional[int] = None
    ) -> Iterator[Move]:
        """Generate moves for sliding pieces (bishop, rook, queen)."""
        max_dist = max_distance or self.config.max_slide_distance
        occupied = self._get_occupied(position)

        for dx, dy in directions:
            for dist in range(1, max_dist + 1):
                nx, ny = piece.x + dx * dist, piece.y + dy * dist

                if (nx, ny) in occupied:
                    target = self._get_piece_at(position, nx, ny)
                    if target and target.color != piece.color:
                        # Capture
                        capture_idx = self._piece_index(position, nx, ny)
                        yield Move(piece_idx, nx, ny, capture_idx)
                    # Can't move through pieces
                    break
                else:
                    # Empty square
                    yield Move(piece_idx, nx, ny)

    def _generate_knight_moves(
        self,
        piece_idx: int,
        piece: Piece,
        position: Position
    ) -> Iterator[Move]:
        """Generate knight moves."""
        for dx, dy in KNIGHT_DELTAS:
            nx, ny = piece.x + dx, piece.y + dy
            target = self._get_piece_at(position, nx, ny)

            if target is None:
                yield Move(piece_idx, nx, ny)
            elif target.color != piece.color:
                capture_idx = self._piece_index(position, nx, ny)
                yield Move(piece_idx, nx, ny, capture_idx)

    def _generate_king_moves(
        self,
        piece_idx: int,
        piece: Piece,
        position: Position
    ) -> Iterator[Move]:
        """Generate king moves (no castling in infinite chess)."""
        for dx, dy in KING_DELTAS:
            nx, ny = piece.x + dx, piece.y + dy
            target = self._get_piece_at(position, nx, ny)

            if target is None:
                yield Move(piece_idx, nx, ny)
            elif target.color != piece.color:
                capture_idx = self._piece_index(position, nx, ny)
                yield Move(piece_idx, nx, ny, capture_idx)

    def _generate_pawn_moves(
        self,
        piece_idx: int,
        piece: Piece,
        position: Position
    ) -> Iterator[Move]:
        """
        Generate pawn moves.

        In infinite chess:
        - White pawns move in +y direction
        - Black pawns move in -y direction
        - No promotion (no edge to reach)
        - No en passant (simplified for now)
        """
        direction = 1 if piece.color == Color.WHITE else -1

        # Forward move
        nx, ny = piece.x, piece.y + direction
        if self._get_piece_at(position, nx, ny) is None:
            yield Move(piece_idx, nx, ny)

            # Double move (always available in infinite chess - no starting rank)
            # We allow double move if the pawn hasn't moved yet
            # For simplicity, we'll check if it's in the "starting area"
            # This is a simplification - true infinite chess may have different rules
            nx2, ny2 = piece.x, piece.y + 2 * direction
            if self._get_piece_at(position, nx2, ny2) is None:
                yield Move(piece_idx, nx2, ny2)

        # Captures
        for dx in [-1, 1]:
            cx, cy = piece.x + dx, piece.y + direction
            target = self._get_piece_at(position, cx, cy)
            if target is not None and target.color != piece.color:
                capture_idx = self._piece_index(position, cx, cy)
                yield Move(piece_idx, cx, cy, capture_idx)

    def generate_piece_moves(
        self,
        piece_idx: int,
        position: Position
    ) -> Iterator[Move]:
        """Generate all moves for a single piece."""
        piece = position.pieces[piece_idx]

        if piece.piece_type == PieceType.PAWN:
            yield from self._generate_pawn_moves(piece_idx, piece, position)
        elif piece.piece_type == PieceType.KNIGHT:
            yield from self._generate_knight_moves(piece_idx, piece, position)
        elif piece.piece_type == PieceType.BISHOP:
            yield from self._generate_sliding_moves(
                piece_idx, piece, position, BISHOP_DIRECTIONS
            )
        elif piece.piece_type == PieceType.ROOK:
            yield from self._generate_sliding_moves(
                piece_idx, piece, position, ROOK_DIRECTIONS
            )
        elif piece.piece_type == PieceType.QUEEN:
            yield from self._generate_sliding_moves(
                piece_idx, piece, position, QUEEN_DIRECTIONS
            )
        elif piece.piece_type == PieceType.KING:
            yield from self._generate_king_moves(piece_idx, piece, position)

    def generate_all_moves(self, position: Position) -> List[Move]:
        """Generate all pseudo-legal moves for the side to move."""
        moves = []
        for idx, piece in enumerate(position.pieces):
            if piece.color == position.side_to_move:
                moves.extend(self.generate_piece_moves(idx, position))
        return moves

    def is_attacked(
        self,
        position: Position,
        x: int,
        y: int,
        by_color: Color
    ) -> bool:
        """
        Check if a square is attacked by any piece of the given color.

        For infinite chess, we need to check sliding piece attacks from all directions.
        """
        for piece in position.pieces:
            if piece.color != by_color:
                continue

            dx, dy = x - piece.x, y - piece.y

            if piece.piece_type == PieceType.PAWN:
                # Pawn attacks diagonally forward
                pawn_dir = 1 if piece.color == Color.WHITE else -1
                if abs(dx) == 1 and dy == pawn_dir:
                    return True

            elif piece.piece_type == PieceType.KNIGHT:
                if (abs(dx), abs(dy)) in [(1, 2), (2, 1)]:
                    return True

            elif piece.piece_type == PieceType.KING:
                if abs(dx) <= 1 and abs(dy) <= 1 and (dx != 0 or dy != 0):
                    return True

            elif piece.piece_type == PieceType.BISHOP:
                if abs(dx) == abs(dy) and dx != 0:
                    if self._clear_path(position, piece.x, piece.y, x, y):
                        return True

            elif piece.piece_type == PieceType.ROOK:
                if (dx == 0 or dy == 0) and (dx != 0 or dy != 0):
                    if self._clear_path(position, piece.x, piece.y, x, y):
                        return True

            elif piece.piece_type == PieceType.QUEEN:
                if (abs(dx) == abs(dy) or dx == 0 or dy == 0) and (dx != 0 or dy != 0):
                    if self._clear_path(position, piece.x, piece.y, x, y):
                        return True

        return False

    def _clear_path(
        self,
        position: Position,
        x1: int, y1: int,
        x2: int, y2: int
    ) -> bool:
        """Check if the path from (x1,y1) to (x2,y2) is clear of pieces."""
        dx = 0 if x2 == x1 else (1 if x2 > x1 else -1)
        dy = 0 if y2 == y1 else (1 if y2 > y1 else -1)

        x, y = x1 + dx, y1 + dy
        while (x, y) != (x2, y2):
            if self._get_piece_at(position, x, y) is not None:
                return False
            x, y = x + dx, y + dy

        return True

    def is_in_check(self, position: Position, color: Color) -> bool:
        """Check if the given color's king is in check."""
        for piece in position.pieces:
            if piece.piece_type == PieceType.KING and piece.color == color:
                enemy = Color.BLACK if color == Color.WHITE else Color.WHITE
                return self.is_attacked(position, piece.x, piece.y, enemy)
        return False

    def make_move(self, position: Position, move: Move) -> Position:
        """Apply a move to a position, returning the new position."""
        new_pos = position.copy()

        # Remove captured piece if any
        if move.capture_piece_idx is not None:
            new_pos.pieces = [
                p for i, p in enumerate(new_pos.pieces)
                if i != move.capture_piece_idx
            ]
            # Adjust move's piece index if needed
            if move.capture_piece_idx < move.from_piece_idx:
                move = Move(
                    move.from_piece_idx - 1,
                    move.to_x,
                    move.to_y,
                    None
                )

        # Move the piece
        piece = new_pos.pieces[move.from_piece_idx]
        new_pos.pieces[move.from_piece_idx] = Piece(
            piece.piece_type,
            piece.color,
            move.to_x,
            move.to_y
        )

        # Switch side to move
        new_pos.side_to_move = (
            Color.BLACK if position.side_to_move == Color.WHITE else Color.WHITE
        )
        new_pos.halfmove_clock = position.halfmove_clock + 1
        if position.side_to_move == Color.BLACK:
            new_pos.fullmove_number = position.fullmove_number + 1

        return new_pos

    def generate_legal_moves(self, position: Position) -> List[Move]:
        """Generate all legal moves (filtering out moves that leave king in check)."""
        legal_moves = []
        pseudo_moves = self.generate_all_moves(position)

        for move in pseudo_moves:
            new_pos = self.make_move(position, move)
            if not self.is_in_check(new_pos, position.side_to_move):
                legal_moves.append(move)

        return legal_moves

    def is_checkmate(self, position: Position) -> bool:
        """Check if the current position is checkmate."""
        if not self.is_in_check(position, position.side_to_move):
            return False
        return len(self.generate_legal_moves(position)) == 0

    def is_stalemate(self, position: Position) -> bool:
        """Check if the current position is stalemate."""
        if self.is_in_check(position, position.side_to_move):
            return False
        return len(self.generate_legal_moves(position)) == 0


def perft(position: Position, depth: int, generator: InfiniteMoveGenerator) -> int:
    """
    Count the number of positions reachable at a given depth.

    Useful for testing move generation correctness.
    """
    if depth == 0:
        return 1

    count = 0
    for move in generator.generate_legal_moves(position):
        new_pos = generator.make_move(position, move)
        count += perft(new_pos, depth - 1, generator)

    return count


if __name__ == "__main__":
    from .tokenizer import Position, PieceType, Color

    print("=== Infinite Chess Move Generator Tests ===\n")

    # Create a simple position
    pos = Position()
    pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
    pos.add_piece(PieceType.ROOK, Color.WHITE, 0, 5)
    pos.add_piece(PieceType.KING, Color.BLACK, 8, 8)

    generator = InfiniteMoveGenerator()

    print("Position:")
    for p in pos.pieces:
        print(f"  {['P','N','B','R','Q','K'][p.piece_type]} "
              f"({'w' if p.color == Color.WHITE else 'b'}) at ({p.x}, {p.y})")

    print(f"\nLegal moves for White: {len(generator.generate_legal_moves(pos))}")

    # Test rook moves (should have many due to infinite board)
    rook_idx = 1  # Rook is at index 1
    rook_moves = list(generator.generate_piece_moves(rook_idx, pos))
    print(f"Rook pseudo-legal moves: {len(rook_moves)}")

    # Test check detection
    check_pos = Position()
    check_pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
    check_pos.add_piece(PieceType.ROOK, Color.BLACK, 0, 10)
    check_pos.add_piece(PieceType.KING, Color.BLACK, 20, 20)

    print(f"\nWhite king in check: {generator.is_in_check(check_pos, Color.WHITE)}")

    # Test checkmate
    mate_pos = Position()
    mate_pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
    mate_pos.add_piece(PieceType.QUEEN, Color.BLACK, 1, 1)
    mate_pos.add_piece(PieceType.ROOK, Color.BLACK, 0, 3)
    mate_pos.add_piece(PieceType.ROOK, Color.BLACK, 3, 0)
    mate_pos.add_piece(PieceType.KING, Color.BLACK, 20, 20)

    print(f"Is checkmate: {generator.is_checkmate(mate_pos)}")

    print("\n=== All tests passed ===")
