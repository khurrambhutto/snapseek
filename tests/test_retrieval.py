import pytest
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import Compose, Resize, ToTensor

from compare_models import metrics
from search_photos import PhotoSearch


def test_retrieval_counts_any_of_five_captions():
    photos = torch.eye(3)
    captions = photos.repeat_interleave(5, dim=0)
    captions[0] = .8 * photos[1]

    scores = metrics(photos, captions)

    assert scores["photo_to_text"]["R@1"] == 1
    assert abs(scores["text_to_photo"]["R@1"] - 14 / 15) < 1e-6
    assert scores["text_to_photo"]["R@5"] == 1
    assert scores["photo_to_text"]["median_rank"] == 1


def test_index_keeps_valid_paths_and_previous_folder(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    valid = folder / "unlabelled.png"
    Image.new("RGB", (8, 8), "red").save(valid)
    (folder / "broken.jpg").write_bytes(b"not a photo")

    index = PhotoSearch.__new__(PhotoSearch)
    index.device = torch.device("cpu")
    index.transform = Compose([Resize((8, 8)), ToTensor()])
    index.vision_encoder = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    index.projections = nn.ModuleDict({"image": nn.Identity()})
    progress = []
    index.set_folder(folder, lambda *values: progress.append(values))

    assert index.paths == [valid]
    assert progress == [(0, 2, 0), (2, 2, 1)]
    vectors = index.image_vectors.clone()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No supported, readable images"):
        index.set_folder(tmp_path / "empty")
    assert index.paths == [valid]
    torch.testing.assert_close(index.image_vectors, vectors)
