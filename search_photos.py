import argparse
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoModel, AutoTokenizer


CHECKPOINT = Path(__file__).with_name("resnet18-distilbert-projections.pt")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class PhotoSearch:
    def __init__(self, folder: Path, device: torch.device, checkpoint_path: Path = CHECKPOINT):
        self.device = device
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        tuned_weights = None
        if checkpoint.get("base") == CHECKPOINT.name:
            tuned_weights = checkpoint["model"]
            checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        weights = ResNet18_Weights[checkpoint["image_weights"]]
        self.vision_encoder = resnet18(weights=weights)
        if tuned_weights is not None:
            self.vision_encoder.layer4.load_state_dict({
                key.removeprefix("vision_tail."): value
                for key, value in tuned_weights.items() if key.startswith("vision_tail.")
            })
        image_features = self.vision_encoder.fc.in_features
        self.vision_encoder.fc = nn.Identity()
        self.vision_encoder.to(device).eval()

        text_model = checkpoint["text_model"]
        revision = checkpoint["text_revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(text_model, revision=revision, token=False)
        self.text_encoder = AutoModel.from_pretrained(
            text_model, revision=revision, use_safetensors=True, token=False,
        ).to(device).eval()
        self.max_text_tokens = checkpoint["max_text_tokens"]

        embedding_size = checkpoint["embedding_size"]
        self.projections = nn.ModuleDict({
            "image": nn.Linear(image_features, embedding_size),
            "text": nn.Linear(self.text_encoder.config.dim, embedding_size),
        }).to(device).eval()
        projection_weights = checkpoint["projections"] if tuned_weights is None else {
            key.removeprefix("projections."): value
            for key, value in tuned_weights.items() if key.startswith("projections.")
        }
        self.projections.load_state_dict(projection_weights)
        self.transform = transforms.Compose([
            transforms.Resize(tuple(checkpoint["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(**checkpoint["image_normalization"]),
        ])
        self.set_folder(folder)

    @torch.inference_mode()
    def set_folder(
        self, folder: Path, on_progress: Callable[[int, int, int], None] | None = None,
    ) -> None:
        candidates = sorted(
            path for path in folder.rglob("*")
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()
        )
        paths = []
        image_vectors = []
        batch_size = 8
        total = len(candidates)
        if on_progress is not None:
            on_progress(0, total, 0)
        for start in range(0, total, batch_size):
            batch = []
            for path in candidates[start:start + batch_size]:
                try:
                    with Image.open(path) as image:
                        pixels = self.transform(image.convert("RGB"))
                except (OSError, Image.DecompressionBombError):
                    continue
                paths.append(path)
                batch.append(pixels)
            if batch:
                features = self.vision_encoder(torch.stack(batch).to(self.device))
                image_vectors.append(F.normalize(self.projections["image"](features)))
            if on_progress is not None:
                on_progress(min(start + batch_size, total), total, len(paths))
        if not image_vectors:
            raise ValueError("No supported, readable images found in this folder.")
        self.image_vectors = torch.cat(image_vectors)
        self.paths = paths

    @torch.inference_mode()
    def search(self, query: str, top_k: int = 5) -> list[tuple[Path, float]]:
        tokens = self.tokenizer(
            query, truncation=True, max_length=self.max_text_tokens, return_tensors="pt",
        ).to(self.device)
        features = self.text_encoder(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled = (features * mask).sum(dim=1) / mask.sum(dim=1)
        text_vector = F.normalize(self.projections["text"](pooled))
        scores = (self.image_vectors @ text_vector.T).squeeze(1)
        values, indices = scores.topk(min(top_k, len(self.paths)))
        return [(self.paths[index], score) for index, score in zip(indices.tolist(), values.tolist())]


def main() -> None:
    parser = argparse.ArgumentParser(description="Find photos that match a text description.")
    parser.add_argument("folder", type=Path, help="Folder containing photos")
    parser.add_argument("query", help="A description of the photo to find")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help="ResNet-18 and DistilBERT checkpoint")
    args = parser.parse_args()
    if not args.folder.is_dir() or not args.query.strip():
        parser.error("Provide an existing photo folder and a nonempty description.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    search = PhotoSearch(args.folder, device, args.checkpoint)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Indexed {len(search.paths)} photos on {hardware}")
    for rank, (path, score) in enumerate(search.search(args.query), start=1):
        print(f"{rank:>2}. {score:.3f}  {path}")


if __name__ == "__main__":
    main()
