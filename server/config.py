"""Configuration for our ~1 million parameter next-word model.

Everything about the model architecture lives in ModelConfig so we can save it
alongside the trained weights and rebuild the exact same model later.
"""

from dataclasses import dataclass, asdict
import json


@dataclass
class ModelConfig:
    vocab_size: int = 4096   # How many distinct tokens (words, punctuation) the model knows.
                             # Padded to a multiple of 64 so GPU matrix math is extra efficient.
    block_size: int = 128    # Context window: how many tokens it can look back at (128 ~ 100 words).
    n_layer: int = 5         # Number of Transformer blocks stacked on top of each other.
    n_head: int = 4          # Number of parallel "attention heads" inside each block.
    n_embd: int = 96         # Size of the vector representing each token (embedding dimension).
    dropout: float = 0.1     # Randomly drops activations during training to reduce overfitting.
    bias: bool = True        # Include bias terms in linear layers.

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        # Ignore unknown keys in case config evolves later.
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**fields)
