# AnimalCLEF 2026 — MPV semester project

This project addresses individual animal re-identification in AnimalCLEF 2026: given photos of lynx, fire salamanders, sea turtles, and Texas horned lizards, determine which images show the same animal.

Original competition: [AnimalCLEF26 @ CVPR & CLEF](https://www.kaggle.com/competitions/animal-clef-2026). The original dataset can be downloaded from the competition's [Data page](https://www.kaggle.com/competitions/animal-clef-2026/data).

## Pipeline overview

![Animal re-identification pipeline](assets/pipeline.png)

## Methods

**LynxID2025:** MiewID fine-tuned on CzechLynx; similarity calibration; a mutual-neighbor graph clustered with Chinese Whispers; and voting against the training gallery.

**SeaTurtleID2022:** MiewID fine-tuned on sea turtles and MegaDescriptor embeddings; average-linkage clustering; ALIKED/LightGlue verification of proposed merges; and attachment of confident singletons.

**SalamanderID2025:** SAM 3 segmentation; MiewID and MegaDescriptor embeddings; DISK, ALIKED, and SuperPoint local matches plus ROI features; a gradient-boosted pair classifier; and agglomerative clustering by view.

**TexasHornedLizards:** SAM 3 segmentation and belly crops; DINOv2 embeddings; RootSIFT geometric verification; and automatic pair merges.
