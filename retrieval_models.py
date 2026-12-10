"""Models used in the Flickr30k comparison."""

from collections import Counter
import re

import torch
from torch import nn
from torch.nn import functional as F


WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
MAX_WORDS = 48


def scratch_vocabulary(records, limit: int = 16000) -> dict[str, int]:
    counts = Counter(
        token for _, captions in records for caption in captions
        for token in WORD.findall(caption.lower())
    )
    return {token: index for index, (token, _) in enumerate(counts.most_common(limit), 2)}


def scratch_tokens(records, vocab: dict[str, int]) -> torch.Tensor:
    encoded = torch.zeros(len(records), 5, MAX_WORDS, dtype=torch.int32)
    for image, (_, captions) in enumerate(records):
        for index, caption in enumerate(captions):
            tokens = [vocab.get(word, 1) for word in WORD.findall(caption.lower())[:MAX_WORDS]] or [1]
            encoded[image, index, :len(tokens)] = torch.tensor(tokens)
    return encoded


class ScratchMatcher(nn.Module):
    def __init__(self, vocabulary_size: int):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 7, stride=4, padding=3, bias=False), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(),
            nn.Conv2d(96, 160, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(160), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(640, 256),
        )
        self.words = nn.Embedding(vocabulary_size, 96, padding_idx=0)
        self.gru = nn.GRU(96, 192, batch_first=True)
        self.text_projection = nn.Linear(192, 256)

    def image_vectors(self, images):
        return F.normalize(self.vision(images))

    def text_vectors(self, tokens):
        lengths = tokens.ne(0).sum(dim=1)
        # All padding is at the end, so the last real token contains the full caption.
        # Skip the tail that consists entirely of padding across this batch.
        tokens = tokens[:, :int(lengths.max().item())]
        states, _ = self.gru(self.words(tokens))
        rows = torch.arange(len(tokens), device=tokens.device)
        return F.normalize(self.text_projection(states[rows, lengths - 1]))


class TransferMatcher(nn.Module):
    """The final vision block and both projections with cached encoder inputs."""

    def __init__(self, vision_tail: nn.Module, projections: nn.ModuleDict):
        super().__init__()
        self.vision_tail = vision_tail
        self.projections = projections

    def image_vectors(self, maps):
        features = self.vision_tail(maps)
        pooled = features.mean(dim=(2, 3))
        return F.normalize(self.projections["image"](pooled))

    def text_vectors(self, features):
        return F.normalize(self.projections["text"](features))
