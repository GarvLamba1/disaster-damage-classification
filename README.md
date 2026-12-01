# Satellite-Imagery Disaster Damage Classification

Classifying how badly each building was damaged after a disaster, from pre- and post-disaster satellite images. The project compares two models built from scratch in PyTorch: a DenseNet-style CNN and a Vision Transformer (ViT).

Built by an ACM AI Project Team at UC San Diego (March – June 2026).

## Results

| Model | Accuracy (held-out, 4 classes) |
|---|---|
| DenseCNN (concatenation + residual compression) | **67.4%** |
| Vision Transformer (from scratch) | 60.3% |
| Random guess | 25% |

The test set is class-imbalanced, so both models are also evaluated with confusion matrices and per-class precision, recall and F1.

## Task and data

- **Labels:** each building is classified as no damage, minor damage, major damage or destroyed.
- **Data:** the [xBD / xView2 dataset](https://www.kaggle.com/datasets/tunguz/xview2-challenge-dataset-train-and-test), with 5,000+ pre/post-disaster image pairs covering hurricanes, wildfires and tsunamis.

## Models

- **DenseCNN:** every dense layer receives the concatenation of all earlier feature maps, so early features (like edges) stay visible to later blocks. Transition layers use a 1x1 convolution to compress channels and halve the spatial size, which keeps the channel count under control.
- **Vision Transformer:** the image is split into patches. Self-attention lets any patch influence any other in a single layer, and a learned [CLS] token summarises the whole image for classification.

## Use case

The model outputs flag the most heavily damaged structures in each image. This prototypes a pipeline that could help prioritise evacuation routes and barricade placement after a disaster.

## Running it

The notebook was built and run on Kaggle (the full run took about 8 hours on 2x T4 GPUs). To run it, attach the xView2 dataset above in a Kaggle notebook with a GPU enabled.

- Original Kaggle notebook: https://www.kaggle.com/code/garvlamba999/updated-disaster-image-cnn-concat-metrics

## Team

ACM AI Project Teams, UC San Diego: Garv Lamba, with Kaggle collaborators Yelbuzz, nicole and MasonMakes.

## License

Apache 2.0, the same license the notebook was released under on Kaggle.
