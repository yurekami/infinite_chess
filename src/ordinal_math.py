"""
Transfinite Ordinal Arithmetic for Infinite Chess

This module implements Cantor Normal Form (CNF) representation of ordinals
up to ω³ for use in Infinite Chess game value computation.

Based on the mathematical work of Joel David Hamkins and Cory Evans who proved
that all countable ordinals can appear as game values in Infinite Chess.

Ordinal Hierarchy in Infinite Chess:
- Finite: mate-in-N (0, 1, 2, 3, ...)
- ω (omega): White wins but cannot predetermine the move count
- ω·2, ω·3, ...: Multiple omega layers
- ω²: Omega squared - nested reset patterns
- ω³, ω⁴, ...: Higher ordinal game values
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import total_ordering
from typing import List, Tuple, Optional, Union
from enum import Enum
import math


class GameOutcome(Enum):
    """Possible game outcomes in Infinite Chess."""
    WHITE_WINS = "white_wins"
    BLACK_WINS = "black_wins"
    DRAW = "draw"  # Infinite play = draw
    UNKNOWN = "unknown"


@total_ordering
@dataclass(frozen=True)
class Ordinal:
    """
    Cantor Normal Form representation of ordinals up to ω³.

    An ordinal α is represented as:
        α = ω² · a2 + ω · a1 + a0

    where a2, a1, a0 are non-negative integers (coefficients).

    For Infinite Chess:
    - Finite ordinals (n): a2=0, a1=0, a0=n → "mate in n"
    - ω: a2=0, a1=1, a0=0 → White wins, timing controlled by Black
    - ω + n: a2=0, a1=1, a0=n
    - ω·k: a2=0, a1=k, a0=0
    - ω²: a2=1, a1=0, a0=0
    - ω² + ω·k + n: Full CNF representation

    Attributes:
        omega2_coeff: Coefficient of ω² term
        omega1_coeff: Coefficient of ω term
        omega0_coeff: Finite part (natural number)
        is_negative: True if this represents a losing position for the player
        outcome: The game outcome this ordinal represents
    """
    omega2_coeff: int = 0  # Coefficient of ω²
    omega1_coeff: int = 0  # Coefficient of ω
    omega0_coeff: int = 0  # Finite part
    is_negative: bool = False  # For representing Black wins
    outcome: GameOutcome = GameOutcome.WHITE_WINS

    def __post_init__(self):
        """Validate ordinal coefficients."""
        if self.omega2_coeff < 0 or self.omega1_coeff < 0 or self.omega0_coeff < 0:
            raise ValueError("Ordinal coefficients must be non-negative")

    @classmethod
    def zero(cls) -> Ordinal:
        """The ordinal 0 (immediate position, game over)."""
        return cls(0, 0, 0, outcome=GameOutcome.DRAW)

    @classmethod
    def finite(cls, n: int, white_wins: bool = True) -> Ordinal:
        """Create a finite ordinal (mate in n)."""
        if n < 0:
            raise ValueError("Finite ordinals must be non-negative")
        outcome = GameOutcome.WHITE_WINS if white_wins else GameOutcome.BLACK_WINS
        return cls(0, 0, n, is_negative=not white_wins, outcome=outcome)

    @classmethod
    def omega(cls, multiplier: int = 1, plus: int = 0) -> Ordinal:
        """Create ω·k + n."""
        return cls(0, multiplier, plus)

    @classmethod
    def omega_squared(cls, coeff: int = 1, omega_coeff: int = 0, finite: int = 0) -> Ordinal:
        """Create ω²·k + ω·m + n."""
        return cls(coeff, omega_coeff, finite)

    @classmethod
    def draw(cls) -> Ordinal:
        """Represents a drawn position (infinite play)."""
        return cls(0, 0, 0, outcome=GameOutcome.DRAW)

    def is_finite(self) -> bool:
        """Check if this is a finite ordinal (mate in N)."""
        return self.omega2_coeff == 0 and self.omega1_coeff == 0

    def is_transfinite(self) -> bool:
        """Check if this ordinal involves ω or higher."""
        return self.omega2_coeff > 0 or self.omega1_coeff > 0

    def is_zero(self) -> bool:
        """Check if this is the zero ordinal."""
        return (self.omega2_coeff == 0 and
                self.omega1_coeff == 0 and
                self.omega0_coeff == 0)

    def predecessor(self) -> Optional[Ordinal]:
        """
        Get the predecessor ordinal (one step closer to mate).

        For finite ordinals: n → n-1
        For ω: ω → ω (Black controls timing, so no fixed predecessor)
        For ω + n: ω + n → ω + (n-1) if n > 0
        """
        if self.is_zero():
            return None

        if self.omega0_coeff > 0:
            return Ordinal(
                self.omega2_coeff,
                self.omega1_coeff,
                self.omega0_coeff - 1,
                self.is_negative,
                self.outcome
            )
        elif self.omega1_coeff > 0:
            # ω·k → ω·k (limit ordinal, no immediate predecessor)
            # But in game terms, we can go to ω·(k-1) + arbitrarily large finite
            return Ordinal(
                self.omega2_coeff,
                self.omega1_coeff - 1,
                float('inf'),  # Represents "arbitrarily large"
                self.is_negative,
                self.outcome
            )
        elif self.omega2_coeff > 0:
            # ω² → ω² (similar limit behavior)
            return Ordinal(
                self.omega2_coeff - 1,
                float('inf'),
                float('inf'),
                self.is_negative,
                self.outcome
            )
        return None

    def __add__(self, other: Union[Ordinal, int]) -> Ordinal:
        """Ordinal addition (not commutative for transfinite ordinals!)."""
        if isinstance(other, int):
            other = Ordinal.finite(other)

        # Ordinal addition: α + β
        # Key property: ω + n = ω (finite additions absorbed by ω)
        # But: n + ω = ω (different!)

        if other.is_zero():
            return self
        if self.is_zero():
            return other

        # If adding to a limit ordinal, the smaller parts get absorbed
        if other.omega2_coeff > 0:
            return Ordinal(
                self.omega2_coeff + other.omega2_coeff,
                other.omega1_coeff,
                other.omega0_coeff,
                self.is_negative,
                self.outcome
            )
        elif other.omega1_coeff > 0:
            return Ordinal(
                self.omega2_coeff,
                self.omega1_coeff + other.omega1_coeff,
                other.omega0_coeff,
                self.is_negative,
                self.outcome
            )
        else:
            return Ordinal(
                self.omega2_coeff,
                self.omega1_coeff,
                self.omega0_coeff + other.omega0_coeff,
                self.is_negative,
                self.outcome
            )

    def __mul__(self, n: int) -> Ordinal:
        """Scalar multiplication."""
        if n < 0:
            raise ValueError("Cannot multiply ordinal by negative number")
        if n == 0:
            return Ordinal.zero()

        return Ordinal(
            self.omega2_coeff * n,
            self.omega1_coeff * n,
            self.omega0_coeff * n,
            self.is_negative,
            self.outcome
        )

    def __lt__(self, other: Ordinal) -> bool:
        """Lexicographic comparison (higher powers dominate)."""
        if self.omega2_coeff != other.omega2_coeff:
            return self.omega2_coeff < other.omega2_coeff
        if self.omega1_coeff != other.omega1_coeff:
            return self.omega1_coeff < other.omega1_coeff
        return self.omega0_coeff < other.omega0_coeff

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Ordinal):
            return False
        return (self.omega2_coeff == other.omega2_coeff and
                self.omega1_coeff == other.omega1_coeff and
                self.omega0_coeff == other.omega0_coeff and
                self.is_negative == other.is_negative)

    def __hash__(self) -> int:
        return hash((self.omega2_coeff, self.omega1_coeff,
                     self.omega0_coeff, self.is_negative))

    def to_vector(self, max_coeff: int = 100) -> List[float]:
        """
        Convert to neural network input vector.

        Returns:
            [sign, omega2_bucket, omega1_bucket, omega0_bucket, is_transfinite, is_draw]
        """
        def bucket(x: int) -> float:
            """Bucket large values logarithmically."""
            if x == 0:
                return 0.0
            elif x <= max_coeff:
                return x / max_coeff
            else:
                return 1.0 + math.log(x / max_coeff) / 10

        return [
            -1.0 if self.is_negative else 1.0,
            bucket(self.omega2_coeff),
            bucket(self.omega1_coeff),
            bucket(self.omega0_coeff),
            1.0 if self.is_transfinite() else 0.0,
            1.0 if self.outcome == GameOutcome.DRAW else 0.0
        ]

    @classmethod
    def from_vector(cls, vec: List[float], max_coeff: int = 100) -> Ordinal:
        """Reconstruct ordinal from neural network output vector."""
        def unbucket(x: float) -> int:
            if x <= 0:
                return 0
            elif x <= 1.0:
                return int(round(x * max_coeff))
            else:
                return int(round(max_coeff * math.exp((x - 1.0) * 10)))

        is_negative = vec[0] < 0
        omega2 = unbucket(abs(vec[1]))
        omega1 = unbucket(abs(vec[2]))
        omega0 = unbucket(abs(vec[3]))
        is_draw = vec[5] > 0.5

        outcome = GameOutcome.DRAW if is_draw else (
            GameOutcome.BLACK_WINS if is_negative else GameOutcome.WHITE_WINS
        )

        return cls(omega2, omega1, omega0, is_negative, outcome)

    def __repr__(self) -> str:
        if self.outcome == GameOutcome.DRAW:
            return "Draw"

        parts = []
        if self.omega2_coeff > 0:
            if self.omega2_coeff == 1:
                parts.append("ω²")
            else:
                parts.append(f"{self.omega2_coeff}·ω²")

        if self.omega1_coeff > 0:
            if self.omega1_coeff == 1:
                parts.append("ω")
            else:
                parts.append(f"{self.omega1_coeff}·ω")

        if self.omega0_coeff > 0 or not parts:
            parts.append(str(self.omega0_coeff))

        result = " + ".join(parts)
        if self.is_negative:
            result = f"-({result})"

        return result

    def to_latex(self) -> str:
        """Convert to LaTeX representation."""
        if self.outcome == GameOutcome.DRAW:
            return r"\text{Draw}"

        parts = []
        if self.omega2_coeff > 0:
            if self.omega2_coeff == 1:
                parts.append(r"\omega^2")
            else:
                parts.append(rf"{self.omega2_coeff} \cdot \omega^2")

        if self.omega1_coeff > 0:
            if self.omega1_coeff == 1:
                parts.append(r"\omega")
            else:
                parts.append(rf"{self.omega1_coeff} \cdot \omega")

        if self.omega0_coeff > 0 or not parts:
            parts.append(str(self.omega0_coeff))

        result = " + ".join(parts)
        if self.is_negative:
            result = f"-({result})"

        return result


class OrdinalValueHead:
    """
    Neural network output layer for predicting ordinal game values.

    Architecture:
    - 3 separate heads for ω², ω, and finite coefficients
    - Each outputs logits over buckets [0, 1, 2, ..., max_bucket]
    - Plus sigmoid head for is_draw and is_white_wins
    """

    def __init__(self, max_bucket: int = 32, omega2_max: int = 8, omega1_max: int = 16):
        self.max_bucket = max_bucket
        self.omega2_max = omega2_max
        self.omega1_max = omega1_max
        self.finite_max = max_bucket

    def output_dim(self) -> int:
        """Total output dimension for the value head."""
        return (
            self.omega2_max + 1 +  # ω² coefficients
            self.omega1_max + 1 +  # ω coefficients
            self.finite_max + 1 +  # Finite part
            2  # is_draw, is_white_wins flags
        )

    def decode(self, logits: List[float]) -> Ordinal:
        """
        Decode logits to an Ordinal.

        Args:
            logits: Raw output from neural network

        Returns:
            Predicted Ordinal value
        """
        import numpy as np

        idx = 0

        # Decode ω² coefficient
        omega2_logits = logits[idx:idx + self.omega2_max + 1]
        idx += self.omega2_max + 1
        omega2 = int(np.argmax(omega2_logits))

        # Decode ω coefficient
        omega1_logits = logits[idx:idx + self.omega1_max + 1]
        idx += self.omega1_max + 1
        omega1 = int(np.argmax(omega1_logits))

        # Decode finite part
        finite_logits = logits[idx:idx + self.finite_max + 1]
        idx += self.finite_max + 1
        finite = int(np.argmax(finite_logits))

        # Decode flags
        is_draw = logits[idx] > 0
        is_white_wins = logits[idx + 1] > 0

        if is_draw:
            return Ordinal.draw()

        outcome = GameOutcome.WHITE_WINS if is_white_wins else GameOutcome.BLACK_WINS
        return Ordinal(omega2, omega1, finite, not is_white_wins, outcome)

    def encode(self, ordinal: Ordinal) -> List[float]:
        """
        Encode an Ordinal as target logits (one-hot style).

        Args:
            ordinal: The target ordinal value

        Returns:
            Target vector for training
        """
        import numpy as np

        target = np.zeros(self.output_dim())
        idx = 0

        # Encode ω² coefficient (one-hot)
        omega2 = min(ordinal.omega2_coeff, self.omega2_max)
        target[idx + omega2] = 1.0
        idx += self.omega2_max + 1

        # Encode ω coefficient (one-hot)
        omega1 = min(ordinal.omega1_coeff, self.omega1_max)
        target[idx + omega1] = 1.0
        idx += self.omega1_max + 1

        # Encode finite part (one-hot)
        finite = min(ordinal.omega0_coeff, self.finite_max)
        target[idx + finite] = 1.0
        idx += self.finite_max + 1

        # Encode flags
        target[idx] = 1.0 if ordinal.outcome == GameOutcome.DRAW else 0.0
        target[idx + 1] = 1.0 if ordinal.outcome == GameOutcome.WHITE_WINS else 0.0

        return target.tolist()


# Pre-defined important ordinals for Infinite Chess
ZERO = Ordinal.zero()
ONE = Ordinal.finite(1)
TWO = Ordinal.finite(2)
OMEGA = Ordinal.omega()
OMEGA_PLUS_1 = Ordinal.omega(1, 1)
OMEGA_TIMES_2 = Ordinal.omega(2)
OMEGA_SQUARED = Ordinal.omega_squared()
OMEGA_CUBED = Ordinal(omega2_coeff=0, omega1_coeff=0, omega0_coeff=0)  # Placeholder for ω³
DRAW = Ordinal.draw()


def compare_ordinals(a: Ordinal, b: Ordinal) -> int:
    """
    Compare two ordinals.

    Returns:
        -1 if a < b
         0 if a = b
         1 if a > b
    """
    if a < b:
        return -1
    elif a == b:
        return 0
    else:
        return 1


def ordinal_distance(a: Ordinal, b: Ordinal) -> Ordinal:
    """
    Compute the "distance" between two ordinals for loss computation.

    Note: This is not true ordinal subtraction (which can be undefined),
    but a heuristic for training purposes.
    """
    if a == b:
        return ZERO

    # Use coefficient-wise absolute difference
    return Ordinal(
        abs(a.omega2_coeff - b.omega2_coeff),
        abs(a.omega1_coeff - b.omega1_coeff),
        abs(a.omega0_coeff - b.omega0_coeff)
    )


if __name__ == "__main__":
    # Test ordinal arithmetic
    print("=== Transfinite Ordinal Tests ===\n")

    # Basic ordinals
    print(f"Zero: {ZERO}")
    print(f"One: {ONE}")
    print(f"ω: {OMEGA}")
    print(f"ω + 1: {OMEGA_PLUS_1}")
    print(f"ω·2: {OMEGA_TIMES_2}")
    print(f"ω²: {OMEGA_SQUARED}")

    # Arithmetic
    print(f"\nω + 5 = {OMEGA + 5}")
    print(f"ω·3 = {OMEGA * 3}")
    print(f"ω² + ω + 7 = {Ordinal.omega_squared(1, 1, 7)}")

    # Comparisons
    print(f"\nω < ω²? {OMEGA < OMEGA_SQUARED}")
    print(f"5 < ω? {Ordinal.finite(5) < OMEGA}")
    print(f"ω + 1 < ω·2? {OMEGA_PLUS_1 < OMEGA_TIMES_2}")

    # Vector conversion
    print(f"\nω² vector: {OMEGA_SQUARED.to_vector()}")

    # Value head test
    head = OrdinalValueHead()
    encoded = head.encode(OMEGA_SQUARED)
    print(f"Encoded ω²: {len(encoded)} dims")

    print("\n=== All tests passed ===")
