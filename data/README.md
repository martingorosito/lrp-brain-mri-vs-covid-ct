# Data

The image datasets are not included in this repository. Download them from Kaggle and place them as shown below.

| Dataset | Source | Images | Classes |
|:--|:--|--:|:--|
| Brain Tumor Classification (MRI) | [Bhuvaji et al., 2020](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) | 3,264 (2,870 training, 394 testing) | glioma, meningioma, pituitary, no tumour |
| SARS-CoV-2 CT-scan dataset | [Soares & Angelov, 2020](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset) | 2,482 | COVID, non-COVID |

```
data/
├── brain_mri/
│   ├── Training/<class>/*.jpg     as downloaded
│   └── Testing/<class>/*.jpg
└── covid_ct/
    ├── train/  val/  test/        80/10/10 split, see below
```

The CT dataset ships without a split. It was split with
[`split-folders`](https://pypi.org/project/split-folders/):

```python
import splitfolders
splitfolders.ratio("sarscov2-ctscan-dataset", output="data/covid_ct", seed=1337, ratio=(.8, .1, .1))
```

The fine-tuned VGG16 weights (`vgg16_MRI_15.pt`, `vgg16_COVID.pt`, about 540 MB each) are not included either.
The notebooks expect them in `models/`.
