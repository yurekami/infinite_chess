"""
Infinite Chess Neural Engine

A transformer-based chess engine for Infinite Chess,
where the board extends infinitely in all directions (Z×Z grid).

Key features:
- Sparse position encoding for infinite boards
- Transfinite ordinal game value prediction (ω, ω², ω³, ...)
- No pawn promotion (no board edges)
- Infinite play = draw rule

Based on architectural ideas from DeepMind's searchless_chess,
adapted for the unique challenges of infinite chess.
"""

from .ordinal_math import (
    Ordinal,
    GameOutcome,
    OrdinalValueHead,
    ZERO, ONE, TWO,
    OMEGA, OMEGA_PLUS_1, OMEGA_TIMES_2,
    OMEGA_SQUARED, OMEGA_CUBED,
    DRAW,
    compare_ordinals,
    ordinal_distance
)

from .tokenizer import (
    Position,
    Piece,
    PieceType,
    Color,
    Move,
    Token,
    InfiniteChessTokenizer,
    MoveTokenizer,
    position_to_efen,
    efen_to_position,
    VOCAB_SIZE,
    MAX_SEQ_LEN
)

from .move_generator import (
    InfiniteMoveGenerator,
    MoveGenConfig,
    perft
)

from .transformer import (
    InfiniteChessTransformer,
    TransformerConfig,
    create_model
)

from .engine import (
    InfiniteChessEngine,
    EngineConfig,
    SearchResult,
    InfiniteChessInterface
)

from .training_data import (
    TrainingExample,
    EndgameDatabase,
    PositionGenerator,
    SelfPlayGenerator,
    CurriculumTrainer,
    CurriculumStage
)

__version__ = "0.1.0"
__author__ = "Infinite Chess Project"

__all__ = [
    # Ordinal math
    "Ordinal", "GameOutcome", "OrdinalValueHead",
    "ZERO", "ONE", "TWO", "OMEGA", "OMEGA_PLUS_1",
    "OMEGA_TIMES_2", "OMEGA_SQUARED", "OMEGA_CUBED", "DRAW",
    "compare_ordinals", "ordinal_distance",

    # Tokenizer
    "Position", "Piece", "PieceType", "Color", "Move", "Token",
    "InfiniteChessTokenizer", "MoveTokenizer",
    "position_to_efen", "efen_to_position",
    "VOCAB_SIZE", "MAX_SEQ_LEN",

    # Move generation
    "InfiniteMoveGenerator", "MoveGenConfig", "perft",

    # Transformer
    "InfiniteChessTransformer", "TransformerConfig", "create_model",

    # Engine
    "InfiniteChessEngine", "EngineConfig", "SearchResult",
    "InfiniteChessInterface",

    # Training
    "TrainingExample", "EndgameDatabase", "PositionGenerator",
    "SelfPlayGenerator", "CurriculumTrainer", "CurriculumStage",
]
