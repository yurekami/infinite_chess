# Infinite Chess Neural Engine

A transformer-based chess engine for **Infinite Chess**, where the board extends infinitely in all directions (Z×Z integer grid).

Based on architectural ideas from [DeepMind's Searchless Chess](https://github.com/google-deepmind/searchless_chess), adapted for the unique mathematical properties of Infinite Chess.

## What is Infinite Chess?

Infinite Chess is a variant of chess played on an unbounded board:

- **No boundaries**: The board extends infinitely in all directions
- **Same piece movements**: Pieces move according to standard chess rules
- **No pawn promotion**: Since there's no "end" of the board
- **Infinite play = draw**: Unlike the 3-fold repetition rule, truly infinite play is a draw
- **Transfinite game values**: Positions can have game values that are transfinite ordinals (ω, ω², ω³, ...)

### Transfinite Ordinals in Chess

The most fascinating aspect of Infinite Chess is the appearance of **transfinite ordinals** as game values:

| Value | Meaning |
|-------|---------|
| n (finite) | Mate in n moves |
| ω (omega) | White wins, but Black controls timing |
| ω·2 | Two sequential omega pursuits |
| ω² | Nested omega pursuits (omega × omega) |
| ω³, ω⁴, ... | Higher ordinal complexities |

**Key insight**: In an ω-position, White wins with optimal play, but cannot predetermine how many moves it will take. Black can "count down from infinity" - for any N Black names, Black can delay until at least move N, but cannot avoid losing.

## Project Structure

```
infinite_chess/
├── src/
│   ├── __init__.py          # Package exports
│   ├── ordinal_math.py      # Transfinite ordinal arithmetic (CNF)
│   ├── tokenizer.py         # Sparse infinite board encoding
│   ├── move_generator.py    # Legal move generation
│   ├── transformer.py       # Neural network architecture
│   ├── training_data.py     # Training data generation
│   └── engine.py            # Main engine interface
├── examples/
│   └── famous_positions.py  # Known positions with ordinal values
├── train.py                 # Training script
└── requirements.txt
```

## Key Innovations

### 1. Sparse Position Encoding

Standard chess uses a fixed 8×8 grid. We use a **piece-list representation** with anchor-relative coordinates:

```python
# Instead of 64 squares, encode only pieces
[POS_START] [SIDE] [PIECE type dx dy]* [EOS]

# Coordinates relative to side-to-move king
# Bucketed for large distances: |x| > K → overflow bucket
```

### 2. Ordinal Value Head

The neural network predicts transfinite ordinals in **Cantor Normal Form**:

```
α = ω² · a₂ + ω · a₁ + a₀
```

Three classification heads for coefficients (a₂, a₁, a₀) plus outcome classification.

### 3. Training Without Stockfish

Since no Infinite Chess engine exists, we generate training data through:
- Known endgames with proven ordinal values (Hamkins/Evans constructions)
- Heuristic position evaluation
- Self-play with ordinal labeling
- Curriculum learning from simple to complex

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Evaluate a Position

```python
from src import (
    InfiniteChessEngine, Position, PieceType, Color,
    position_to_efen
)

# Create engine
engine = InfiniteChessEngine()

# Create a position
pos = Position()
pos.add_piece(PieceType.KING, Color.WHITE, 0, 0)
pos.add_piece(PieceType.ROOK, Color.WHITE, 10, 0)
pos.add_piece(PieceType.KING, Color.BLACK, 100, 50)

# Evaluate
value = engine.evaluate(pos)
print(f"Game value: {value}")  # e.g., "ω" or "15"

# Get best move
result = engine.get_best_move(pos)
print(f"Best move: {result.best_move}")
```

### Train a Model

```bash
python train.py --model-size small --epochs 50 --samples 5000
```

### Explore Famous Positions

```bash
cd examples
python famous_positions.py
```

## Mathematical Background

This project is inspired by the groundbreaking work of:

- **Joel David Hamkins** (City University of New York)
- **Cory Evans** (National Chess Master)

Their paper "Transfinite Game Values in Infinite Chess" proved that:

> All countable ordinals can appear as game values in Infinite Chess.

This means positions exist with game values ω, ω², ω³, ..., ω^ω, ε₀, and beyond!

### The ω Analogy

Think of an ω-position like a clock that counts down from infinity:

```
..., 5, 4, 3, 2, 1, 0 (checkmate!)
```

Black can make the "..." as long as desired, but the clock eventually reaches zero.

## Architecture Details

### Tokenizer (77→Variable tokens)
- Original searchless_chess: 77 fixed tokens for 8×8 board
- Infinite Chess: Variable-length piece list with bucketed coordinates
- Vocabulary: 86 tokens (structure, pieces, coordinate buckets)

### Transformer
- Decoder-only architecture with SwiGLU activation
- Rotary positional embeddings
- Optional relational attention bias for piece distances
- Three model sizes: Small (9M), Medium (136M), Large (270M)

### Output Heads
1. **Ordinal Value Head**: Predicts ω², ω, finite coefficients + outcome
2. **Policy Head**: Pointer over pieces + delta coordinate buckets
3. **Draw Head**: Binary classification for infinite play detection

## Limitations

- Transfinite ordinals beyond ω² require extended CNF representation
- No formal verification of ordinal values (would require theorem proving)
- Training data quality limited by heuristic evaluation
- Decidability issues: some positions are undecidable (Halting Problem connection)

## License

Apache 2.0

## References

1. Hamkins, J.D., & Evans, C. (2014). "Transfinite Game Values in Infinite Chess"
2. Ruoss et al. (2024). "Amortized Planning with Large-Scale Transformers: A Case Study on Chess" (NeurIPS 2024)
3. DeepMind Searchless Chess: https://github.com/google-deepmind/searchless_chess
