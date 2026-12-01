# Disaster Damage Classification from Satellite Imagery

Classifying how badly an area was hit by a disaster from post-disaster satellite images. Two models are built from scratch in PyTorch and compared: a DenseNet-style CNN and a Vision Transformer (ViT).

Built by an ACM AI Project Team at UC San Diego (March – June 2026).

## Results

Best validation epoch out of 300 for each model, on the same 448-image validation split:

| Model | Parameters | Accuracy | Macro F1 |
|---|---|---|---|
| **DenseCNN** | 0.75M | **67.4%** | **0.505** |
| Vision Transformer | 2.85M | 60.3% | 0.441 |
| Random guess | | 25% | |

Per-class F1:

| Model | No damage | Minor damage | Major damage | Destroyed |
|---|---|---|---|---|
| DenseCNN | 0.753 | 0.000 | 0.529 | 0.737 |
| ViT | 0.673 | 0.000 | 0.422 | 0.670 |

![Per-class F1 and precision](images/per_class_f1_precision.png)

![DenseCNN confusion matrix](images/densecnn_confusion_matrix.png)

![Validation loss and accuracy](images/validation_history.png)

**What the results show**

- The smaller DenseCNN beats the ViT on every class either model can predict. With about 1,800 training images, the CNN's built-in bias toward local patterns helps more than the ViT's global attention.
- Neither model ever predicts **minor damage**. It is the smallest class and looks a lot like its neighbours, so both models push those images into "no damage", "major damage" or "destroyed".
- Both models stop improving on validation after roughly 50–120 epochs while training accuracy keeps rising, which is classic overfitting on a small dataset.

## Task and data

- **Data:** post-disaster images from the [xBD / xView2 dataset](https://www.kaggle.com/datasets/tunguz/xview2-challenge-dataset-train-and-test), covering events such as hurricanes, wildfires, floods and tsunamis. 2,241 images have usable building labels (1,793 train / 448 validation, 80/20 split, fixed seed).
- **Label:** each image gets one label, the most severe damage class among its buildings: no damage, minor damage, major damage or destroyed.
- **Preprocessing:** images resized to 224×224 and normalized; training uses random flips, rotations and brightness/contrast jitter.

## Models

- **DenseCNN:** every dense layer receives the concatenation of all earlier feature maps, so early features (like edges) stay visible to later blocks. Transition layers use a 1×1 convolution to compress channels and halve the spatial size, which keeps the channel count under control. 3 dense blocks with 4 layers each and growth rate 32.
- **Vision Transformer:** the image is split into 196 patches of 16×16 pixels. A learned [CLS] token and positional embeddings are added, followed by 6 pre-norm transformer blocks (6 heads, 192-dim embeddings). The [CLS] token is used for classification.

Both are trained with AdamW (learning rate 3e-4, weight decay 1e-4), cross-entropy loss, and `ReduceLROnPlateau`.

## Limitations and next steps

- **Validation set:** the reported numbers come from the same validation set used to choose the best epoch, so they are slightly optimistic. A separate test split would give an unbiased number.
- **Minor damage:** class weighting, oversampling or focal loss should help the model predict the minor-damage class.
- **Pre-disaster images:** using the pre-disaster image alongside the post-disaster one, as a change-detection task, is the natural next step.
- **Per-building labels:** classifying each building crop separately, instead of one label per image, would match the original xView2 task more closely.

## Running it

The notebook was built and run on Kaggle. The full run (300 epochs per model) took about 8 hours on 2× T4 GPUs. To run it, open it in a Kaggle notebook with a GPU enabled and attach the xView2 dataset linked above. The data paths are detected automatically.

- Original Kaggle notebook: https://www.kaggle.com/code/garvlamba999/updated-disaster-image-cnn-concat-metrics

## Team

ACM AI Project Teams, UC San Diego: Garv Lamba, with Kaggle collaborators Yelbuzz, nicole and MasonMakes.

## License

Apache 2.0, the same license the notebook was released under on Kaggle.
