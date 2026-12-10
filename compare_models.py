"""Train the Flickr30k retrieval baselines and evaluate the fixed test split."""

import argparse
from itertools import chain
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18
from transformers import AutoModel, AutoTokenizer, CLIPModel, CLIPProcessor

from flickr_data import CachedInputs, load_splits, open_images, prepare_images
from retrieval_models import ScratchMatcher, TransferMatcher, scratch_tokens, scratch_vocabulary


SEED = 380
CHECKPOINT = Path(__file__).with_name("resnet18-distilbert-projections.pt")
CLIP_ID = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def save_json(path: Path, value) -> None:
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def encoder_precision(device: torch.device):
    use_fp16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7
    return torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16)


def metrics(image_vectors, text_vectors):
    scores = image_vectors.float() @ text_vectors.float().T
    image_ids = torch.arange(len(image_vectors), device=scores.device)
    owners = image_ids.repeat_interleave(5)
    results = {}
    for name, similarities, candidates, expected in (
        ("photo_to_text", scores, owners, image_ids),
        ("text_to_photo", scores.T, image_ids, owners),
    ):
        ranked = similarities.argsort(dim=1, descending=True, stable=True)
        correct = candidates[ranked] == expected[:, None]
        first = correct.int().argmax(dim=1).float() + 1
        results[name] = {
            **{f"R@{k}": (first <= k).float().mean().item() for k in (1, 5, 10)},
            "median_rank": first.quantile(.5).item(),
        }
    return results


def inputs_loader(path, batch_size, shuffle=False):
    return DataLoader(
        CachedInputs(path), batch_size=batch_size, shuffle=shuffle,
        num_workers=2, pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(SEED) if shuffle else None,
        persistent_workers=shuffle,
    )


def as_pixels(pixels, device):
    return pixels.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)


@torch.inference_mode()
def evaluate(model, images, texts, image_input, device):
    model.eval()
    image_vectors = torch.cat([
        model.image_vectors(image_input(values, device))
        for _, values in images
    ])
    text_vectors = torch.cat([
        model.text_vectors(batch.float() if batch.is_floating_point() else batch)
        for batch in texts.flatten(0, 1).split(256)
    ])
    return metrics(image_vectors, text_vectors)


def mean_recall_at_5(results):
    return sum(item["R@5"] for item in results.values()) / 2


def train_model(
    name, model, optimizer, epochs, batch_size, inputs, text, image_input, output, device,
    metadata=None, starting_validation=None,
):
    train = inputs_loader(inputs["train"], batch_size, shuffle=True)
    val = inputs_loader(inputs["val"], batch_size)
    test = inputs_loader(inputs["test"], batch_size)
    report = {
        "model": name,
        "seed": SEED,
        "batch_size": batch_size,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "images_per_split": {split: len(values) for split, values in text.items()},
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "history": [],
    }
    best = -1 if starting_validation is None else mean_recall_at_5(starting_validation)
    best_epoch = 0
    sampler = torch.Generator(device=device).manual_seed(SEED)
    model_path = output / f"{name}.pt"

    def checkpoint(epoch):
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save({"epoch": epoch, "model": weights, **(metadata or {})}, model_path)

    if starting_validation is not None:
        checkpoint(0)
        report["starting_validation"] = starting_validation

    for epoch in range(1, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        start = perf_counter()
        loss_sum = torch.zeros((), device=device)
        for indices, values in train:
            indices = indices.to(device, non_blocking=True)
            choices = torch.randint(5, (len(indices),), device=device, generator=sampler)
            features = text["train"][indices, choices]
            image_vectors = model.image_vectors(image_input(values, device))
            text_vectors = model.text_vectors(features.float() if features.is_floating_point() else features)
            scores = (image_vectors @ text_vectors.T) / 0.07
            labels = torch.arange(len(indices), device=device)
            loss = (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(indices)
        synchronize(device)
        train_seconds = perf_counter() - start
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
        validation = evaluate(model, val, text["val"], image_input, device)
        score = mean_recall_at_5(validation)
        epoch_report = {
            "epoch": epoch,
            "train_loss": (loss_sum / len(train.dataset)).item(),
            "train_seconds": train_seconds,
            "peak_training_allocated_mib": peak_mib,
            "validation": validation,
            "mean_validation_r5": score,
        }
        if score > best:
            best = score
            best_epoch = epoch
            checkpoint(epoch)
        report["history"].append(epoch_report)
        report["best_epoch"] = best_epoch
        save_json(output / f"{name}.json", report)
        print(name, json.dumps(epoch_report), flush=True)

    checkpoint_state = torch.load(model_path, weights_only=True, map_location=device)
    model.load_state_dict(checkpoint_state["model"])
    report["test"] = evaluate(model, test, text["test"], image_input, device)
    save_json(output / f"{name}.json", report)
    print(name, "test", json.dumps(report["test"]), flush=True)


def run_scratch(args, splits, inputs, device):
    vocab = scratch_vocabulary(splits["train"])
    text = {name: scratch_tokens(records, vocab).to(device) for name, records in splits.items()}
    model = ScratchMatcher(len(vocab) + 2).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    train_model(
        "scratch-cnn-gru", model, optimizer, args.scratch_epochs, args.batch_size,
        inputs, text, as_pixels, args.out, device, metadata={"vocab": vocab},
    )


@torch.inference_mode()
def cache_transfer_images(stem, inputs, directory, checkpoint, device):
    maps = {}
    mean = torch.tensor(checkpoint["image_normalization"]["mean"], device=device)[None, :, None, None]
    std = torch.tensor(checkpoint["image_normalization"]["std"], device=device)[None, :, None, None]
    for split, path in inputs.items():
        target = directory / (path.stem + "-resnet18-layer3.npy")
        maps[split] = target
        if target.exists():
            print(f"{split}: reusing ResNet-18 features", flush=True)
            continue
        temporary = target.with_suffix(".partial.npy")
        loader = inputs_loader(path, 64)
        cached = None
        for batch, (indices, pixels) in enumerate(loader, 1):
            with encoder_precision(device):
                features = stem((as_pixels(pixels, device) - mean) / std)
            values = features.cpu().half().numpy()
            if cached is None:
                cached = np.lib.format.open_memmap(
                    temporary, mode="w+", dtype=np.float16,
                    shape=(len(loader.dataset), *values.shape[1:]),
                )
            cached[indices.numpy()] = values
            if batch % 75 == 0:
                print(f"{split}: cached ResNet-18 features {batch}/{len(loader)}", flush=True)
        cached.flush()
        del cached
        temporary.replace(target)
        print(f"{split}: cached ResNet-18 features for {len(loader.dataset):,} photos", flush=True)
    return maps


@torch.inference_mode()
def cache_transfer_texts(checkpoint, splits, inputs, directory, device):
    model_id, revision = checkpoint["text_model"], checkpoint["text_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=False)
    encoder = None
    texts = {}
    for split, records in splits.items():
        path = directory / (inputs[split].stem + "-distilbert.pt")
        if path.exists():
            texts[split] = torch.load(path, weights_only=True).to(device)
            continue

        if encoder is None:
            encoder = AutoModel.from_pretrained(
                model_id, revision=revision, use_safetensors=True, token=False,
            ).to(device).eval()
        captions = list(chain.from_iterable(captions for _, captions in records))
        # Reduce padding by batching similar-length captions and restore image order.
        order = sorted(range(len(captions)), key=lambda index: len(captions[index]))
        features = torch.empty((len(captions), encoder.config.dim), dtype=torch.float16)
        batch_size = 128
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            tokens = tokenizer(
                [captions[index] for index in batch], padding=True, truncation=True,
                max_length=checkpoint["max_text_tokens"], return_tensors="pt",
            ).to(device)
            with encoder_precision(device):
                tokens_out = encoder(**tokens).last_hidden_state.float()
            mask = tokens.attention_mask.unsqueeze(-1)
            features[batch] = ((tokens_out * mask).sum(1) / mask.sum(1)).cpu().half()
            if start and (start // batch_size) % 100 == 0:
                print(f"{split}: cached DistilBERT features {start:,}/{len(order):,}", flush=True)
        features = features.reshape(len(records), 5, -1)
        temporary = path.with_suffix(".partial")
        torch.save(features, temporary)
        temporary.replace(path)
        texts[split] = features.to(device)
        print(f"{split}: cached DistilBERT features for {len(captions):,} captions", flush=True)
    return texts


def as_maps(maps, device):
    return maps.to(device, dtype=torch.float32, non_blocking=True)


def run_transfer(args, splits, inputs, device):
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    start = perf_counter()
    vision = resnet18(weights=ResNet18_Weights[checkpoint["image_weights"]]).to(device).eval()
    stem = nn.Sequential(*list(vision.children())[:-3])
    maps = cache_transfer_images(stem, inputs, args.cache, checkpoint, device)
    tail = vision.layer4
    del stem, vision
    texts = cache_transfer_texts(checkpoint, splits, inputs, args.cache, device)
    print(f"Transfer cache ready in {perf_counter() - start:.1f} seconds.", flush=True)
    projections = nn.ModuleDict({
        "image": nn.Linear(512, checkpoint["embedding_size"]),
        "text": nn.Linear(768, checkpoint["embedding_size"]),
    }).to(device)
    projections.load_state_dict(checkpoint["projections"])
    model = TransferMatcher(tail, projections)
    test = inputs_loader(maps["test"], args.batch_size)
    val = inputs_loader(maps["val"], args.batch_size)
    beginning = evaluate(model, val, texts["val"], as_maps, device)
    # The test split is evaluated for each fixed checkpoint and never used for selection.
    reference = evaluate(model, test, texts["test"], as_maps, device)
    save_json(args.out / "frozen-resnet18-distilbert.json", {"test": reference, "validation": beginning})
    print("frozen-resnet18-distilbert test", json.dumps(reference), flush=True)
    optimizer = torch.optim.AdamW([
        {"params": model.vision_tail.parameters(), "lr": 1e-5},
        {"params": model.projections.parameters(), "lr": 1e-4},
    ])
    # If all fine-tuned epochs lose to the original, preserve the validation winner.
    train_model(
        "fine-tuned-resnet18-distilbert", model, optimizer, args.fine_tune_epochs,
        args.batch_size, maps, texts, as_maps, args.out, device,
        metadata={"base": CHECKPOINT.name}, starting_validation=beginning,
    )


@torch.inference_mode()
def run_clip(args, records, device):
    model = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REVISION, token=False).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID, revision=CLIP_REVISION, token=False)
    start = perf_counter()
    photos = []
    with open_images(args.images) as (entries, open_photo):
        for offset in range(0, len(records), 24):
            images = []
            for filename, _ in records[offset:offset + 24]:
                with open_photo(entries[filename]) as file, Image.open(file) as image:
                    images.append(image.convert("RGB"))
            batch = processor(images=images, return_tensors="pt").to(device)
            with encoder_precision(device):
                output = model.get_image_features(**batch)
            photos.append(F.normalize(getattr(output, "pooler_output", output).float()))
    captions = list(chain.from_iterable(captions for _, captions in records))
    texts = []
    for offset in range(0, len(captions), 128):
        batch = processor(text=captions[offset:offset + 128], padding=True, truncation=True, return_tensors="pt").to(device)
        with encoder_precision(device):
            output = model.get_text_features(**batch)
        texts.append(F.normalize(getattr(output, "pooler_output", output).float()))
    result = {
        "model": CLIP_ID,
        "revision": CLIP_REVISION,
        "test_images": len(records),
        "test_captions": len(captions),
        "parameters": sum(p.numel() for p in model.parameters()),
        "encode_seconds": perf_counter() - start,
        "test": metrics(torch.cat(photos), torch.cat(texts)),
    }
    save_json(args.out / "clip-zero-shot.json", result)
    print("clip-zero-shot test", json.dumps(result["test"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=("scratch", "transfer", "clip"), default=("clip", "scratch", "transfer"))
    parser.add_argument("--scratch-epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if min(args.scratch_epochs, args.fine_tune_epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive.")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_splits(args.annotations)
    print(f"Comparing on {device}: { {name: len(records) for name, records in splits.items()} }", flush=True)

    inputs = None
    for name in args.models:
        if name == "clip":
            run_clip(args, splits["test"], device)
        else:
            if inputs is None:
                inputs = prepare_images(args.images, splits, args.cache)
            if name == "scratch":
                run_scratch(args, splits, inputs, device)
            else:
                run_transfer(args, splits, inputs, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
