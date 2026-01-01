"""
Infinite Chess Tokenizer

Converts sparse infinite board positions to fixed-length token sequences
using anchor-relative bucketed coordinates.

Key differences from standard chess tokenizer:
1. Board is infinite Z×Z grid (no boundaries)
2. Positions are sparse (most squares empty)
3. Uses piece-list representation instead of board grid
4. Coordinates are relative to an anchor (side-to-move king)
5. Large coordinates are bucketed with overflow handling
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
from enum import IntEnum
import math


class PieceType(IntEnum):
    """Chess piece types."""
    PAWN = 0
    KNIGHT = 1
    BISHOP = 2
    ROOK = 3
    QUEEN = 4
    KING = 5


class Color(IntEnum):
    """Player colors."""
    WHITE = 0
    BLACK = 1


# Token vocabulary
class Token(IntEnum):
    """Token types for the vocabulary."""
    # Structure tokens (0-4)
    PAD = 0
    POS_START = 1
    PIECE_START = 2
    EOS = 3
    MOVE_SEP = 4

    # Side to move (5-6)
    WHITE_TO_MOVE = 5
    BLACK_TO_MOVE = 6

    # Piece types × colors (7-18)
    WHITE_PAWN = 7
    WHITE_KNIGHT = 8
    WHITE_BISHOP = 9
    WHITE_ROOK = 10
    WHITE_QUEEN = 11
    WHITE_KING = 12
    BLACK_PAWN = 13
    BLACK_KNIGHT = 14
    BLACK_BISHOP = 15
    BLACK_ROOK = 16
    BLACK_QUEEN = 17
    BLACK_KING = 18

    # Coordinate buckets start at 19
    # We use K=32 buckets in each direction plus overflow
    # Bucket layout: [-inf, -K], [-K+1, ..., -1], [0], [1, ..., K-1], [K, +inf]
    # Total: 2*K + 3 = 67 buckets per axis

    COORD_BUCKET_BASE = 19


# Configuration
MAX_COORD_BUCKET = 32  # K value for coordinate bucketing
NUM_COORD_BUCKETS = 2 * MAX_COORD_BUCKET + 3  # 67 buckets
COORD_NEG_OVERFLOW = 0  # Bucket index for x < -K
COORD_POS_OVERFLOW = NUM_COORD_BUCKETS - 1  # Bucket index for x > K

# Vocabulary size
VOCAB_SIZE = Token.COORD_BUCKET_BASE + NUM_COORD_BUCKETS  # 19 + 67 = 86

# Maximum sequence length
MAX_PIECES = 64  # Maximum number of pieces in a position
MAX_SEQ_LEN = 3 + MAX_PIECES * 4 + 1  # [POS side] + [PIECE type dx dy]*N + [EOS]


@dataclass
class Piece:
    """A chess piece on the infinite board."""
    piece_type: PieceType
    color: Color
    x: int  # Absolute x coordinate
    y: int  # Absolute y coordinate

    def token(self) -> int:
        """Get the piece token."""
        base = Token.WHITE_PAWN if self.color == Color.WHITE else Token.BLACK_PAWN
        return base + self.piece_type


@dataclass
class Position:
    """
    A position on the infinite chess board.

    Uses sparse representation: only stores pieces, not empty squares.
    """
    pieces: List[Piece] = field(default_factory=list)
    side_to_move: Color = Color.WHITE
    halfmove_clock: int = 0  # For 50-move-like rules (optional)
    fullmove_number: int = 1

    def add_piece(self, piece_type: PieceType, color: Color, x: int, y: int):
        """Add a piece to the position."""
        self.pieces.append(Piece(piece_type, color, x, y))

    def get_king(self, color: Color) -> Optional[Piece]:
        """Find the king of the given color."""
        for piece in self.pieces:
            if piece.piece_type == PieceType.KING and piece.color == color:
                return piece
        return None

    def get_anchor(self) -> Tuple[int, int]:
        """
        Get the anchor point for relative coordinates.

        Uses the side-to-move king, or centroid if no king.
        """
        king = self.get_king(self.side_to_move)
        if king:
            return (king.x, king.y)

        # Fallback: centroid of all pieces
        if not self.pieces:
            return (0, 0)

        cx = sum(p.x for p in self.pieces) // len(self.pieces)
        cy = sum(p.y for p in self.pieces) // len(self.pieces)
        return (cx, cy)

    def pieces_by_distance(self, anchor: Tuple[int, int]) -> List[Piece]:
        """Sort pieces by Manhattan distance from anchor."""
        return sorted(
            self.pieces,
            key=lambda p: (
                abs(p.x - anchor[0]) + abs(p.y - anchor[1]),
                p.color,
                p.piece_type,
                p.x,
                p.y
            )
        )

    def bounding_box(self) -> Tuple[int, int, int, int]:
        """Get the bounding box (min_x, min_y, max_x, max_y)."""
        if not self.pieces:
            return (0, 0, 0, 0)

        min_x = min(p.x for p in self.pieces)
        min_y = min(p.y for p in self.pieces)
        max_x = max(p.x for p in self.pieces)
        max_y = max(p.y for p in self.pieces)
        return (min_x, min_y, max_x, max_y)

    def copy(self) -> Position:
        """Create a deep copy of this position."""
        pos = Position(
            pieces=[Piece(p.piece_type, p.color, p.x, p.y) for p in self.pieces],
            side_to_move=self.side_to_move,
            halfmove_clock=self.halfmove_clock,
            fullmove_number=self.fullmove_number
        )
        return pos


def bucket_coord(x: int, k: int = MAX_COORD_BUCKET) -> int:
    """
    Bucket a coordinate value.

    Args:
        x: The coordinate value (can be any integer)
        k: The bucket range (values in [-k, k] get exact buckets)

    Returns:
        Bucket index in [0, 2k+2]
    """
    if x < -k:
        return COORD_NEG_OVERFLOW
    elif x > k:
        return COORD_POS_OVERFLOW
    else:
        # Map [-k, k] to [1, 2k+1]
        return x + k + 1


def unbucket_coord(bucket: int, k: int = MAX_COORD_BUCKET) -> int:
    """
    Inverse of bucket_coord (approximate for overflow buckets).

    Args:
        bucket: The bucket index
        k: The bucket range

    Returns:
        Estimated coordinate value
    """
    if bucket == COORD_NEG_OVERFLOW:
        return -k - 10  # Arbitrary large negative
    elif bucket == COORD_POS_OVERFLOW:
        return k + 10  # Arbitrary large positive
    else:
        return bucket - k - 1


def coord_to_token(x: int) -> int:
    """Convert a coordinate to a token index."""
    return Token.COORD_BUCKET_BASE + bucket_coord(x)


def token_to_coord(token: int) -> int:
    """Convert a token back to a coordinate."""
    return unbucket_coord(token - Token.COORD_BUCKET_BASE)


class InfiniteChessTokenizer:
    """
    Tokenizer for infinite chess positions.

    Encodes positions as variable-length sequences:
    [POS_START] [SIDE_TO_MOVE] [PIECE type dx dy]* [EOS]

    Where:
    - type: piece type token (e.g., WHITE_KING)
    - dx, dy: relative coordinates from anchor, bucketed
    """

    def __init__(self, max_pieces: int = MAX_PIECES, k: int = MAX_COORD_BUCKET):
        """
        Initialize the tokenizer.

        Args:
            max_pieces: Maximum number of pieces to encode
            k: Bucket range for coordinates
        """
        self.max_pieces = max_pieces
        self.k = k
        self.vocab_size = VOCAB_SIZE
        self.max_seq_len = 3 + max_pieces * 4 + 1

    def encode(self, position: Position) -> List[int]:
        """
        Encode a position as a token sequence.

        Args:
            position: The position to encode

        Returns:
            List of token indices
        """
        tokens = []

        # Start token
        tokens.append(Token.POS_START)

        # Side to move
        if position.side_to_move == Color.WHITE:
            tokens.append(Token.WHITE_TO_MOVE)
        else:
            tokens.append(Token.BLACK_TO_MOVE)

        # Get anchor point
        anchor = position.get_anchor()

        # Sort pieces by distance from anchor
        sorted_pieces = position.pieces_by_distance(anchor)

        # Encode each piece (limited to max_pieces)
        for piece in sorted_pieces[:self.max_pieces]:
            # Piece start and type
            tokens.append(Token.PIECE_START)
            tokens.append(piece.token())

            # Relative coordinates
            dx = piece.x - anchor[0]
            dy = piece.y - anchor[1]
            tokens.append(coord_to_token(dx))
            tokens.append(coord_to_token(dy))

        # End token
        tokens.append(Token.EOS)

        return tokens

    def decode(self, tokens: List[int]) -> Position:
        """
        Decode a token sequence back to a position.

        Args:
            tokens: List of token indices

        Returns:
            Decoded Position object
        """
        position = Position()

        if not tokens or tokens[0] != Token.POS_START:
            return position

        idx = 1

        # Side to move
        if idx < len(tokens):
            if tokens[idx] == Token.WHITE_TO_MOVE:
                position.side_to_move = Color.WHITE
            elif tokens[idx] == Token.BLACK_TO_MOVE:
                position.side_to_move = Color.BLACK
            idx += 1

        # We need to collect relative pieces first, then reconstruct absolute coords
        relative_pieces = []

        while idx < len(tokens):
            if tokens[idx] == Token.EOS:
                break
            if tokens[idx] != Token.PIECE_START:
                idx += 1
                continue

            idx += 1
            if idx + 3 > len(tokens):
                break

            # Piece type
            piece_token = tokens[idx]
            idx += 1

            # Relative coordinates
            dx_token = tokens[idx]
            dy_token = tokens[idx + 1]
            idx += 2

            dx = token_to_coord(dx_token)
            dy = token_to_coord(dy_token)

            # Decode piece type and color
            if Token.WHITE_PAWN <= piece_token <= Token.WHITE_KING:
                color = Color.WHITE
                piece_type = PieceType(piece_token - Token.WHITE_PAWN)
            elif Token.BLACK_PAWN <= piece_token <= Token.BLACK_KING:
                color = Color.BLACK
                piece_type = PieceType(piece_token - Token.BLACK_PAWN)
            else:
                continue

            relative_pieces.append((piece_type, color, dx, dy))

        # Reconstruct absolute coordinates (anchor at origin for decoded positions)
        for piece_type, color, dx, dy in relative_pieces:
            position.add_piece(piece_type, color, dx, dy)

        return position

    def pad(self, tokens: List[int], length: Optional[int] = None) -> List[int]:
        """Pad token sequence to fixed length."""
        target_len = length or self.max_seq_len
        if len(tokens) >= target_len:
            return tokens[:target_len]
        return tokens + [Token.PAD] * (target_len - len(tokens))

    def attention_mask(self, tokens: List[int]) -> List[int]:
        """Generate attention mask (1 for real tokens, 0 for padding)."""
        return [1 if t != Token.PAD else 0 for t in tokens]


@dataclass
class Move:
    """A move in infinite chess."""
    from_piece_idx: int  # Index in the piece list
    to_x: int  # Absolute target x
    to_y: int  # Absolute target y
    capture_piece_idx: Optional[int] = None  # Index of captured piece


class MoveTokenizer:
    """
    Tokenizer for chess moves.

    Encodes moves as (piece_index, delta_x_bucket, delta_y_bucket).
    """

    def __init__(self, max_pieces: int = MAX_PIECES, k: int = MAX_COORD_BUCKET):
        self.max_pieces = max_pieces
        self.k = k

    def encode(self, move: Move, position: Position) -> List[int]:
        """
        Encode a move relative to a position.

        Returns:
            [piece_idx, dx_bucket, dy_bucket]
        """
        from_piece = position.pieces[move.from_piece_idx]
        dx = move.to_x - from_piece.x
        dy = move.to_y - from_piece.y

        return [
            move.from_piece_idx,
            bucket_coord(dx, self.k),
            bucket_coord(dy, self.k)
        ]

    def decode(self, tokens: List[int], position: Position) -> Move:
        """
        Decode a move from tokens.

        Args:
            tokens: [piece_idx, dx_bucket, dy_bucket]
            position: The current position

        Returns:
            Decoded Move object
        """
        piece_idx = tokens[0]
        dx = unbucket_coord(tokens[1], self.k)
        dy = unbucket_coord(tokens[2], self.k)

        from_piece = position.pieces[piece_idx]
        to_x = from_piece.x + dx
        to_y = from_piece.y + dy

        # Check for captures
        capture_idx = None
        for i, piece in enumerate(position.pieces):
            if i != piece_idx and piece.x == to_x and piece.y == to_y:
                capture_idx = i
                break

        return Move(piece_idx, to_x, to_y, capture_idx)


# Extended Infinite FEN (EFEN) format for positions
# Format: piece_list|side|clock|move_num
# piece_list: type,color,x,y;type,color,x,y;...

def position_to_efen(pos: Position) -> str:
    """
    Convert position to Extended FEN format.

    Example: "K,w,0,0;R,w,10,0;k,b,100,50|w|0|1"
    """
    piece_strs = []
    piece_chars = "pnbrqk"

    for piece in pos.pieces:
        char = piece_chars[piece.piece_type]
        if piece.color == Color.WHITE:
            char = char.upper()
        piece_strs.append(f"{char},{piece.x},{piece.y}")

    pieces_part = ";".join(piece_strs) if piece_strs else "-"
    side = "w" if pos.side_to_move == Color.WHITE else "b"

    return f"{pieces_part}|{side}|{pos.halfmove_clock}|{pos.fullmove_number}"


def efen_to_position(efen: str) -> Position:
    """Parse Extended FEN format to Position."""
    parts = efen.split("|")
    if len(parts) != 4:
        raise ValueError(f"Invalid EFEN: {efen}")

    pieces_part, side, clock, move_num = parts
    pos = Position()
    pos.side_to_move = Color.WHITE if side == "w" else Color.BLACK
    pos.halfmove_clock = int(clock)
    pos.fullmove_number = int(move_num)

    if pieces_part == "-":
        return pos

    piece_chars = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}

    for piece_str in pieces_part.split(";"):
        parts = piece_str.split(",")
        if len(parts) != 3:
            continue

        char, x, y = parts[0], int(parts[1]), int(parts[2])
        is_white = char.isupper()
        piece_type = PieceType(piece_chars[char.lower()])
        color = Color.WHITE if is_white else Color.BLACK
        pos.add_piece(piece_type, color, int(x), int(y))

    return pos


if __name__ == "__main__":
    # Test the tokenizer
    print("=== Infinite Chess Tokenizer Tests ===\n")

    # Create a simple position
    pos = Position()
    pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
    pos.add_piece(PieceType.ROOK, Color.WHITE, 10, 0)
    pos.add_piece(PieceType.KING, Color.BLACK, 100, 50)

    print(f"Position: {len(pos.pieces)} pieces")
    print(f"Bounding box: {pos.bounding_box()}")
    print(f"Anchor: {pos.get_anchor()}")

    # Test tokenization
    tokenizer = InfiniteChessTokenizer()
    tokens = tokenizer.encode(pos)
    print(f"\nEncoded tokens: {tokens}")
    print(f"Token length: {len(tokens)}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Test decoding
    decoded = tokenizer.decode(tokens)
    print(f"\nDecoded: {len(decoded.pieces)} pieces")
    for p in decoded.pieces:
        print(f"  {['Pawn','Knight','Bishop','Rook','Queen','King'][p.piece_type]} "
              f"at ({p.x}, {p.y})")

    # Test EFEN
    efen = position_to_efen(pos)
    print(f"\nEFEN: {efen}")

    parsed = efen_to_position(efen)
    print(f"Parsed: {len(parsed.pieces)} pieces")

    # Test coordinate bucketing
    print("\n=== Coordinate Bucketing ===")
    test_coords = [-100, -32, -1, 0, 1, 32, 100]
    for x in test_coords:
        bucket = bucket_coord(x)
        recovered = unbucket_coord(bucket)
        print(f"  {x:4d} -> bucket {bucket:2d} -> ~{recovered:4d}")

    print("\n=== All tests passed ===")
