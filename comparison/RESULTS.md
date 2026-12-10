# Flickr30k comparison results

All models used the same held-out Karpathy gallery of 1,000 photos and 5,000 captions. Text-to-photo runs 5,000 caption queries. Photo-to-text runs 1,000 photo queries with five acceptable captions per query. Recall@K counts the share of queries with a correct answer among the first K results.

| Model | Direction | R@1 | R@5 | R@10 | Median rank |
| --- | --- | ---: | ---: | ---: | ---: |
| Scratch CNN–GRU | Text to photo | 1.74% | 8.04% | 13.28% | 97 |
| Scratch CNN–GRU | Photo to text | 2.30% | 8.30% | 13.80% | 103 |
| Frozen ResNet-18 and DistilBERT | Text to photo | 14.78% | 39.42% | 52.62% | 9 |
| Frozen ResNet-18 and DistilBERT | Photo to text | 19.40% | 44.90% | 58.90% | 7 |
| Fine-tuned ResNet-18 and DistilBERT | Text to photo | 16.18% | 41.84% | 55.64% | 8 |
| Fine-tuned ResNet-18 and DistilBERT | Photo to text | 22.10% | 49.50% | 63.60% | 6 |
| Zero-shot CLIP ViT-B/32 | Text to photo | 58.74% | 83.44% | 90.04% | 1 |
| Zero-shot CLIP ViT-B/32 | Photo to text | 79.30% | 95.00% | 98.10% | 1 |

## Training and resources

- The scratch CNN–GRU trained for 12 epochs. Validation selected epoch 10. The model trained 2,111,000 parameters using AdamW at 0.0003.
- The original transfer run trained two projection layers for 12 epochs and selected epoch 12. The published Colab output recorded 39.50% text-to-photo Recall@5. The frozen row above is a rerun using the common comparison script, with cached intermediate image and text features.
- The fine-tuning run trained ResNet-18’s last block and both projections for three epochs. It kept DistilBERT frozen. Validation selected fine-tuning epoch 3, which raised mean validation Recall@5 from 41.75% to 44.35%. Compared with the frozen rerun, test Recall@5 increased by 2.42 percentage points for text-to-photo and 4.60 points for photo-to-text.
- CLIP ViT-B/32 uses 151,277,313 parameters. The reference run performed evaluation with its published pretrained weights and carries a different pretraining budget. [CLIP paper](https://proceedings.mlr.press/v139/radford21a.html)

| Training run on Tesla T4 | First epoch | Median after first epoch | Peak PyTorch training allocation |
| --- | ---: | ---: | ---: |
| Scratch CNN–GRU | 45.0 s | 8.0 s | 361 MiB |
| Last-block fine-tuning | 26.4 s | 9.9 s | 609 MiB |

Epoch time covers the training loop. Image preparation, feature caching and validation run separately. Transfer feature preparation took approximately 110 seconds in this run. The original projection-only notebook did not record epoch timings.

The frozen model’s warmed local search call took a median of 9.3 ms across 30 queries on the Quadro P1000. The measured range was 6.7–12.5 ms. This small gallery contained six photos. The timer covers query encoding and ranking. Loading, indexing and browser requests are outside the timed interval.

Raw metrics are available alongside this summary. Flickr30k recall describes this labelled gallery. Personal photo performance depends on subject matter and wording.
