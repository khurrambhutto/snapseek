# SnapSeek

Image and text matching, a CS380 semester project. Search an unlabelled photo folder with a description such as “a dog jumping over a log.” The app indexes the photo pixels and ranks the five closest matches. The code runs the search on the machine that holds the photos.

## Screenshots

The start screen shows a sample of the folder, with similar photos placed near each other.

![SnapSeek start screen with photos scattered around the search box](docs/snapseek-table.jpg)

Results for "a man playing guitar". The best match is circled, and each photo shows its similarity score.

![SnapSeek results showing five photos, with the best match circled in red](docs/snapseek-results.jpg)

The screenshots use photos from the Flickr30k test split.

## Run the local demo

Use Python 3.12. PyTorch uses CUDA when it is available. On the first run, the app downloads the published ResNet-18 weights and pinned DistilBERT base model. The trained projection checkpoint is already in this repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python wallpaper_search.py /path/to/a/photo-folder \
  --checkpoint comparison/fine-tuned-resnet18-distilbert.pt
```

Open [Photo Search](http://127.0.0.1:8765/). Use **Choose folder** to browse folders or paste a folder path, then click **Use this folder**. After indexing completes, up to 40 of the photos lie on the page, with similar photos near each other. Type a description and click **Search** to bring the five closest photos forward. The best match is circled, and clicking another match enlarges it. **Clear** returns to the table. The app includes subfolders and skips unreadable images. The local server binds to `127.0.0.1`, and a caption search uses the index in memory.

For a single search in the terminal, run:

```bash
python search_photos.py /path/to/photos "a person walking a dog" --device auto
```

## Model and evaluation

The demo uses ImageNet-pretrained ResNet-18 and English DistilBERT. A learned linear projection maps the output of each encoder to 256 dimensions. L2 normalization makes the dot product equivalent to cosine similarity. Symmetric contrastive training increases the score of each matched photo and caption within a batch. The original Colab run trained the projections for 12 epochs with both encoders frozen. The checkpoint in the demo command applies the three-epoch fine-tuning result, selected on validation.

The Karpathy annotations provide 29,000 training images, 1,014 validation images and 1,000 test images, with five captions per image. The notebook selects the checkpoint on validation and reports held-out test results in both directions. Recall@K is the share of queries whose correct match appears in the first K results. Photo-to-text counts a hit if any of the photo’s five captions appears there.

| Original checkpoint | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Text → photo | 14.78% | 39.50% | 52.56% |
| Photo → text | 19.40% | 44.90% | 58.90% |

See the [executed Colab notebook](CS380_Flickr30k_Colab_output.ipynb) and [raw metrics](retrieval-metrics.json). This benchmark measures caption matching on Flickr30k. Performance can vary on personal photos, wallpapers, and descriptions unlike Flickr captions.

The [complete comparison](comparison/RESULTS.md) includes both retrieval directions, median rank and resource measurements. The fine-tuned model reached 41.84% text-to-photo Recall@5. Zero-shot CLIP reached 83.44%.

## Reproduce the comparison

1. Download the Flickr30k images from the [dataset mirror](https://huggingface.co/datasets/nlphuji/flickr30k/blob/main/flickr30k-images.zip).
2. Download the [Karpathy caption annotations](https://cs.stanford.edu/people/karpathy/deepimagesent/) and extract `dataset_flickr30k.json`, or keep the archive containing it.
3. Run the full comparison on a GPU. The command accepts an image ZIP or a directory of extracted images. It caches resized pixels and frozen features locally.

```bash
python compare_models.py \
  --images data/flickr30k-images.zip \
  --annotations data/dataset_flickr30k.json.zip \
  --cache data/cache --out comparison
```

The comparison trains a small CNN and GRU from scratch for 12 epochs, re-evaluates the frozen projection checkpoint, and fine-tunes ResNet-18’s last block and both projections for three more epochs. Validation selects the fine-tuning winner, with the starting checkpoint eligible. The OpenAI CLIP ViT-B/32 reference is evaluated zero-shot. All four use the same set of test photos and captions. CLIP uses its own pretrained image preprocessing and tokenizer.

## Files

| File | Role |
| --- | --- |
| `CS380_Flickr30k_Colab.ipynb` | Original feature extraction, training, and test evaluation |
| `flickr_data.py` | Split validation and on-disk image preparation |
| `retrieval_models.py` | Scratch CNN–GRU and transfer model |
| `compare_models.py` | Comparison training, validation selection, and retrieval metrics |
| `search_photos.py` | Local model and command-line photo search |
| `wallpaper_search.py`, `wallpaper_search.html` | Local server, photo table layout, folder picker, indexing progress, and photo results |
| `docs/` | README screenshots |
| `fonts/` | Familjen Grotesk and its Open Font License, served locally |

Run the focused tests with `python -m pytest -q` after installing `pytest`.

The [presentation](presentation/CS380_Image_and_Text_Matching.pptx) includes a demo sequence. The [report workbook](REPORT_WORKBOOK.md) maps the project evidence to the sections required in the course report.

## Sources

- [Flickr30k paper by Young et al.](https://aclanthology.org/Q14-1006/)
- [Karpathy and Fei-Fei split and paper](https://cs.stanford.edu/people/karpathy/deepimagesent/)
- [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)
- [CLIP paper by Radford et al.](https://proceedings.mlr.press/v139/radford21a.html)
