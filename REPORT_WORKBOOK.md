# CS380 final report workbook

Use this plan and the project’s measured results to write the 8–10 page report in your own words. The course guidelines permit AI assistance and require original report writing. The proposal records the group members and registration numbers.

| Pages | Section | Evidence to use |
| --- | --- | --- |
| 1 | Title, abstract and problem | Explain the problem of finding unlabelled local photos and describe the prototype’s input and output. State the dataset and report one measured retrieval result. |
| 2 | Dataset and preprocessing | Flickr30k provides photos paired with English descriptions. The Karpathy files used here contain 29,000 training photos, 1,014 validation photos and 1,000 test photos. Each has five captions. Explain how separating photos by split keeps their captions together. |
| 3 | System architecture | Draw the image and caption encoders as parallel paths into a shared 256-dimensional space. Show L2 normalization and dot-product ranking. Explain why normalized dot products give cosine similarity. |
| 4 | Model design | Describe the randomly initialized CNN and GRU, then ImageNet-pretrained ResNet-18 and pretrained DistilBERT. Discuss the original projection training and the separate last-block experiment. Identify CLIP as a pretrained reference evaluated zero-shot. |
| 5 | Training and checkpoint selection | Describe the symmetric cross-entropy, temperature 0.07, batch size 128 and one randomly chosen caption per image and epoch. Explain the mean of the two validation Recall@5 scores and the selection of the best checkpoint. |
| 6 | Test protocol and results | Use the fixed 1,000-photo, 5,000-caption gallery. Explain why a photo has five possible correct captions while a caption has one annotated photo. Include the comparison table with Recall@1, Recall@5, Recall@10 and median rank. |
| 7 | Learning curves and resources | Discuss loss and validation recall curves. Separate training time per epoch, feature-cache time, device memory and warmed search latency. State the hardware and scope for each measurement. |
| 8 | Prototype and requirement coverage | Include a screenshot of the live search, preferably with a Flickr30k example. Explain folder indexing, per-query ranking, progress feedback, batching, module boundaries, Git and testing. Discuss how gallery size changes indexing cost and memory. |
| 9 | Limitations, conclusion and references | Discuss uncertain transfer to wallpapers and other personal collections, ambiguous captions, English-language training, and the different pretraining exposure of CLIP. Explain what the project’s measured results support and future work. |

## Checks for the results section

- Report the actual evaluation split sizes. The image archive contains more photos than the annotated split file uses.
- A Recall@5 value of 39.50% means 1,975 of 5,000 caption queries found their annotated image within the first five results, allowing for reporting precision.
- The original two-head checkpoint uses 328,192 trainable projection parameters. Report frozen encoder parameters separately if discussing model size.
- If fine-tuning improves some metrics and lowers others, state each direction and metric. Use the validation score when discussing the checkpoint choice.
- CLIP’s creators report pretraining on 400 million pairs. Treat it as a practical reference with a different training budget. The class project uses a shared Flickr30k test gallery.
- The live application returns ranked photos from unlabelled folders. The image-to-text benchmark retrieves existing Flickr30k captions. Prose generation would require a different task and decoder.
- An embedding index holds 256 float32 values per image, or 1,024 bytes per image before overhead. The current exact ranking compares the query with every indexed image.

## References and provenance

- [CS380 original evaluation and history](retrieval-metrics.json)
- [Project comparison artifacts](comparison)
- [Young et al., Flickr30k](https://aclanthology.org/Q14-1006/)
- [Karpathy and Fei-Fei, split annotations and paper](https://cs.stanford.edu/people/karpathy/deepimagesent/)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Sanh et al., DistilBERT](https://arxiv.org/abs/1910.01108)
- [Radford et al., CLIP](https://proceedings.mlr.press/v139/radford21a.html)
