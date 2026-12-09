# Layer-wise relevance propagation on brain MRI and COVID-19 CT scans

An exploratory study from the M.Sc. Bionics (Hochschule Rhein-Waal, 2021). It applies **layer-wise relevance
propagation (LRP)** to VGG16 networks fine-tuned on two medical imaging datasets, and asks whether a network's
accuracy says anything about whether it relies on the right image features.

This work led to the M.Sc. thesis:
[**msc-thesis-lrp-feature-detection**](https://github.com/martingorosito/msc-thesis-lrp-feature-detection).

## Key findings

| | Brain MRI (4 classes) | Chest CT (COVID vs non-COVID) |
|:--|:--|:--|
| VGG16 test accuracy | **0.76** (300 of 394 test images) | **0.98** (one test batch) |
| What LRP highlights | The **tumour**, even next to other round structures, and even in many misclassified images | Small **circular structures** in the lungs, lung edges and the trachea, in both correct and misclassified images |

* **The less accurate model looks at the right thing.** Most MRI errors were confusions between tumour types, and
  the tumour was still marked as relevant. Blurred tumours were sometimes missed.
* **The more accurate model gives mixed signals.** The same structures that support a correct COVID prediction also
  appear as positive evidence in a COVID scan misclassified as healthy. Without radiological expertise, we could not
  tell whether these are meaningful signs.
* **Open question.** Does higher accuracy mean the network learned the relevant features? This question became the
  M.Sc. thesis, which studied it under controlled conditions with synthetic images.

**Brain MRI.** Correct and misclassified examples (relevance on the left of each pair: red = positive, blue = negative):

![Brain MRI LRP examples](figures/brain_mri_lrp_examples.jpg)

**Chest CT.** A healthy lung and a COVID lung, both classified correctly:

![COVID CT LRP examples](figures/covid_ct_lrp_examples.png)

**Chest CT.** A COVID lung misclassified as healthy:

![Misclassified COVID CT](figures/covid_ct_misclassified.png)

## Method

* **Model.** ImageNet-pretrained VGG16 (torchvision) with the last classifier layer replaced, fine-tuned on each
  dataset. Images are resized to 255×255.
* **LRP.** Implemented after Montavon's tutorial and DeepFindr's VGG16 adaptation. The dense layers are converted to
  convolutions, max pooling is treated as average pooling, and relevance is propagated back to the pixels with
  LRP-γ in the lower layers, LRP-ε in the middle layers and LRP-0 in the top layers.
* **Analysis.** Qualitative. Correct and misclassified test images were picked by hand and their relevance maps
  compared with the input.

## Data

* [Brain Tumor Classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri):
  glioma, meningioma, pituitary tumour and no tumour; 2,870 training and 394 test images.
* [SARS-CoV-2 CT-scan dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset):
  2,482 CT slices (COVID / non-COVID), split 80/10/10.

Neither the datasets nor the fine-tuned weights (about 540 MB each) are redistributed. See
[`data/README.md`](data/README.md) for the expected layout.

## Repository structure

```
├── notebooks/
│   ├── brain_mri_lrp.ipynb      evaluation + LRP on brain MRI (with saved outputs)
│   └── covid_ct_lrp.ipynb       evaluation + LRP on chest CT (with saved outputs)
├── figures/                     relevance maps used above
├── data/README.md               download and layout instructions
└── models/                      (not tracked) fine-tuned VGG16 weights
```

## How to run

```bash
pip install -r requirements.txt
# download the datasets into data/ (see data/README.md) and place the weights in models/
cd notebooks && jupyter notebook
```

The notebooks keep their original outputs, so they can be read without the data or the weights.

## Notes and limitations

* The fine-tuning code is not part of this repository. The models were trained following DeepFindr's training
  recipe (Adam, learning rate 1e-5).
* The CT accuracy comes from one shuffled batch of the test split, not a full evaluation with confidence intervals.
* The CT model keeps a 4-unit output layer from the MRI setup, although the CT task has only two classes.
* Relevance is propagated from all output scores, not just the predicted class. `apply_lrp_on_vgg16` computes a
  one-hot of the winning output but never applies it, in both notebooks. The maps therefore mix evidence for every
  class, which may explain some of the contradictory CT patterns. There is also no dedicated input-layer rule (such as z^B).
* The interpretation is qualitative and was not reviewed by radiologists.

## References

* Montavon, G., Binder, A., Lapuschkin, S., Samek, W. & Müller, K.-R. (2019).
  [Layer-wise relevance propagation: an overview](https://doi.org/10.1007/978-3-030-28954-6_10).
  In *Explainable AI: Interpreting, Explaining and Visualizing Deep Learning*, Springer.
* Montavon, G. (2019). [Tutorial: implementing layer-wise relevance propagation](https://git.tu-berlin.de/gmontavon/lrp-tutorial).
* DeepFindr (2021). [Explainable AI series: LRP with MRI data](https://github.com/deepfindr/xai-series).
* Soares, E. & Angelov, P. (2020). [SARS-CoV-2 CT-scan dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset).
* Bhuvaji, S., Kadam, A., Bhumkar, P., Dedge, S. & Kanchan, S. (2020). [Brain tumor classification (MRI)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri).

## License

Code: [MIT](LICENSE). The LRP functions are adapted from the tutorial and repository cited above. Datasets: see
their Kaggle pages.
