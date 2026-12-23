# Osteoporosis from knee X-rays: how much of the score is real?

A ConvNeXt V2 and Transformer hybrid sorts knee X-rays into normal, osteopenia and
osteoporosis. It scores 0.882 macro ROC-AUC on X-rays it has never seen, which sounds good.

**But a model that never looks at the bone scores 0.871.** It only knows the size,
borders, brightness and contrast of each picture. So these datasets can't show that the
hybrid has learned osteoporosis.

![Results](results/results.png)

## What was wrong with the data

- The two public datasets hold 2,186 images, but only about 479 different X-rays. The rest are resized or mirrored copies.
- 69 of those X-rays appear under more than one diagnosis. I left them out, which leaves 410.
- My first version copied images to balance the classes before splitting. Repeating that here, every test image had a copy in training.

## Results

Macro ROC-AUC: 0.5 is guessing and 1.0 is perfect. Balanced accuracy: 33.3% is guessing.

| Model | Old way (AUC) | Honest way (AUC, 95% range) | Honest balanced accuracy |
|---|---|---|---|
| Image shape only | not run | 0.871 (0.845 to 0.895) | 76.3% |
| Elastic net | 0.926 | 0.877 (0.849 to 0.902) | 77.3% |
| Random forest | 0.973 | 0.877 (0.850 to 0.903) | 77.5% |
| GAM | 0.880 | 0.879 (0.852 to 0.905) | 76.5% |
| ConvNeXt + Transformer | 0.949 | 0.882 (0.855 to 0.909) | 77.6% |

- **Old way:** balance with copies, then split at random. The hybrid had a shorter training run here, and its best epoch was picked on the test images, as in my first version.
- **Honest way:** one copy of each X-ray and five-fold cross-validation. Balancing uses training data only.
- **Hybrid minus image shape:** the 95% range is -0.015 to +0.037. It includes zero, so there is no clear gain.

### It fails on the smaller dataset

| X-rays kept from | Number | Hybrid | Image shape only |
|---|---|---|---|
| Large dataset | 303 | 87.5% | 83.5% |
| Small dataset | 107 | 46.8% | 50.2% |

Balanced accuracy, from the same honest predictions. A model that recognised bone loss should
do well on both. I added this check after seeing the results.

![Where it looks](results/where_it_looks.png)

Grad-CAM on six unseen X-rays, all from the small dataset. The model called all six
osteoporosis, and only two were. In the fourth, part of its attention is on the black border.

## How it works

1. **Copies:** two images are the same X-ray if small versions of them, or a mirrored one, correlate at 0.98 or more.
2. **Simple models:** elastic net, random forest and a GAM on features from a pretrained ConvNeXt V2.
3. **Hybrid:** ConvNeXt V2 features go into a two-layer Transformer. The new layers train first, then the whole network.
4. **Baseline:** a random forest that sees only image size, borders, brightness and contrast.

## Run it

Open `osteoporosis_knee_xray.ipynb` in Google Colab, choose a T4 GPU and run all cells. It
downloads the data itself and takes about 15 minutes.

## Limits

- 410 X-rays is a small number, and only 86 show osteopenia.
- The datasets don't identify patients, so two different X-rays of one person could be in both training and test.
- Copies were found by similarity, so a few may be missed or wrongly matched.
- This is a learning project, not a medical tool.

## Data

- [Knee X-ray Osteoporosis Database](https://www.kaggle.com/datasets/orvile/knee-x-ray-osteoporosis-database), CC BY 4.0
- [Multi-Class Knee Osteoporosis X-Ray Dataset](https://www.kaggle.com/datasets/mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset), Apache 2.0

The X-rays shown here come from these datasets, resized, with heat maps added.
