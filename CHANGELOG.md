# Changelog

## December 26, 2026

- Redesigned the browser app as SnapSeek, a light table where a sample of the indexed photos is arranged by visual similarity.
- Search now lifts the five closest photos off the table and circles the best match. Selecting another match enlarges it.
- Bundled the interface font so the page needs no internet connection.

## December 10, 2026

- Trained and evaluated 256-dimensional projections on frozen ResNet-18 and DistilBERT encoders using the Flickr30k Karpathy split.
- Added a Python CLI and local browser app for searching unlabelled photo folders by description.
- Added a live indexing count, unreadable-image reporting, and ranked photo thumbnails.
- Moved folder selection into the page so a hidden desktop dialog cannot block a new selection.
- Added a reproducible comparison runner for scratch CNN–GRU, last-block fine-tuning, and zero-shot CLIP.
- Finished the full held-out model comparison, saved both trained checkpoints, and wired the fine-tuned model into the demo command.
- Packaged the results, report evidence and presentation.
