# Semantic Segmentation: person / car / chair / clock

Multi-class semantic segmentation on a combined subset of the ADE20K and COCO datasets (700 images). Every pixel is labelled as one of 5 classes: background, person, car, chair or clock.

The whole pipeline is in one Google Colab notebook: `segmentation_assignment.ipynb`.

## What the notebook does

1. **Data loading:** reads the COCO-style JSON and builds 5-class masks (0 = background, 1 = person, 2 = car, 3 = chair, 4 = clock). Larger objects are painted first so small objects are not overwritten.
2. **EDA:** class pixel share, images per class, image resolutions, object-size distributions, class co-occurrence matrix, and sample images with mask overlays.
3. **Pre-processing:** images resized to 384x384 (nearest-neighbour for masks) and cached in memory. The train/val/test split is 70/15/15, stratified by the rarest class in each image. Class weights are computed from training pixels.
4. **Augmentation:** three levels (`none`, `basic`, `strong`) using Albumentations.
5. **Models:**
   - Trained by you: U-Net or DeepLabV3+ (`segmentation_models_pytorch`) with a configurable encoder, pretrained or random weights, and loss function.
   - Pretrained baseline: SegFormer-B0 (ADE20K), evaluated zero-shot by mapping its labels to the four classes by name.
6. **Experiments:** a list of configurations in the `EXPERIMENTS` cell. Each run trains, selects the best checkpoint on validation mIoU, and reports test metrics.
7. **Metrics:** per-class IoU, per-class Dice, mIoU and mDice (foreground classes), pixel accuracy, and a confusion matrix.
8. **Gemini test images:** loads a zip of AI-generated images, predicts with the best model and SegFormer, and plots overlays at the original resolution.

## Requirements

- Google account with Colab access
- GPU runtime (Runtime > Change runtime type > T4 GPU). The notebook falls back to CPU, which is very slow.
- Python packages are installed by the first cell: `segmentation-models-pytorch`, `albumentations`, `pycocotools`, `transformers`.

## How to run

1. Open `segmentation_assignment.ipynb` in Colab and enable the GPU runtime.
2. Upload the dataset zip (`RMDS_segmentation_dataset_semA_2026.zip`) to `/content/` and check `ZIP_PATH` in the config cell.
3. Run the cells from top to bottom.
4. Edit the `EXPERIMENTS` cell to define the experiments you want. Change one factor at a time so each comparison isolates a single aspect.
5. Upload your Gemini images as `/content/gemini_images.zip` (or change `GEMINI_ZIP` in section 8 to your zip's name, for example `gemini_tests.zip`) and run the final cells.

## Configuration

Set in the config cell:

| Setting | Default | Notes |
|---|---|---|
| `IMG_SIZE` | 384 | Lower to 320 if you run out of GPU memory |
| `BATCH_SIZE` | 8 | Lower to 4 if you run out of GPU memory |
| `SEED` | 42 | Used for splits, initialisation and reproducibility |
| `EPOCHS` | 30 | Set to about 5 for a quick test run |

Experiment options (in the `EXPERIMENTS` cell):

- `arch`: `Unet`, `DeepLabV3Plus`, `FPN`, etc.
- `encoder`: for example `resnet34`
- `weights`: `'imagenet'` or `None` (training from scratch)
- `loss`: `ce`, `ce_weighted`, `ce_dice`, `wce_dice`, `focal`
- `aug`: `none`, `basic`, `strong`

## Outputs

- Checkpoints: `/content/<experiment_name>.pt` (best validation mIoU)
- Results table: `/content/results.csv`
- Figures: EDA plots, training curves, per-class IoU chart, confusion matrix, qualitative comparisons, and Gemini image predictions

Colab sessions reset and delete `/content`, so copy checkpoints and `results.csv` to Google Drive after each experiment.

## Notes and limitations

- **Possible overlap with SegFormer's training data:** SegFormer-B0 was trained on ADE20K, and part of this dataset comes from ADE20K, so the zero-shot baseline may have seen some images.
- **Resizing:** resizing every image to a square changes the aspect ratio. This may affect small or thin objects.
- **Gemini images:** these are evaluated qualitatively unless you hand-annotate some of them.
- **Dataset format:** the loader assumes COCO-style JSON. If your category names differ, use `NAME_ALIASES` in the notebook.

## AI use declaration

AI tools were used to help generate the code, as permitted by the assignment rules, and to generate the test images. The report and experimental choices are the author's own. A summary of AI prompts is given in Appendix 2 of the report.

## References

Check each reference yourself before citing it in the report.

- Ronneberger, O., Fischer, P. and Brox, T. (2015) U-Net: Convolutional Networks for Biomedical Image Segmentation.
- Chen, L.-C. et al. (2018) Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation (DeepLabV3+).
- Xie, E. et al. (2021) SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.
- Lin, T.-Y. et al. (2014) Microsoft COCO: Common Objects in Context.
- Zhou, B. et al. (2017) Scene Parsing through ADE20K Dataset.
