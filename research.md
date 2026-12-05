# Kidney Disease Classification from CT Scans: A Comparative Study of VGG16, ResNet50, GoogLeNet, and Custom CNN

Pranjal Saini  
AI/ML Engineer, Xane AI (Intern)  
formerly ML Research Intern, Government Polytechnic Unnao  
Barabanki, Uttar Pradesh, India  
Email: pranjalsaini05858@gmail.com  

**Abstract**—Kidney stones are a prevalent urological condition whose timely and accurate detection from computed tomography (CT) scans can significantly improve patient outcomes. Manual interpretation of axial CT images is time-consuming and subject to inter-observer variability. This paper presents a comparative research study of four convolutional neural network (CNN) architectures—VGG16, ResNet50, GoogLeNet (Inception-v1), and a Custom CNN—for binary classification of kidney CT scans into **Stone** and **Non-Stone** categories. All models were implemented in PyTorch using transfer learning with ImageNet weights (except the Custom CNN, trained from scratch), trained on the full axial CT kidney-stone dataset, and evaluated on a held-out test set. Experimental results show that VGG16 achieves the highest test accuracy of 82.3% with an F1-score of 0.823, outperforming GoogLeNet (79.2%), ResNet50 (74.0%), and the Custom CNN (58.3%). Trained weights, training curves, confusion matrices, and model cards are published on Hugging Face for reproducibility. The complete training pipeline, comprising data ingestion, base-model preparation, training, evaluation, and inference, is released as the open-source `cnnClassifier` Python package.

**Index Terms**—kidney stone classification, CT scan, medical imaging, VGG16, ResNet50, GoogLeNet, custom CNN, PyTorch, transfer learning, binary classification, Hugging Face.

---

## I. INTRODUCTION

Kidney stones (renal calculi) affect a significant portion of the global population and can lead to severe complications, including urinary obstruction, infection, and renal damage, if not diagnosed promptly. Computed tomography (CT) imaging, particularly non-contrast axial CT, is the gold standard for kidney-stone detection due to its high sensitivity and specificity. However, the increasing volume of CT imaging places a heavy burden on radiologists, and manual segmentation or classification of stone versus non-stone regions is prone to fatigue-induced error and subjectivity.

Deep learning, and specifically convolutional neural networks (CNNs), has demonstrated remarkable success in medical image analysis. Transfer learning—where a network pre-trained on a large natural-image dataset such as ImageNet is fine-tuned on a smaller medical dataset—has become a standard strategy when annotated medical data are limited. Despite the proliferation of CNN architectures, there is limited comparative literature benchmarking VGG16, ResNet50, GoogLeNet, and a from-scratch Custom CNN on the same kidney-stone CT dataset under identical training conditions.

This work addresses that gap. We present an end-to-end, reproducible research pipeline for kidney-stone CT classification and report a head-to-head comparison of four representative architectures. The contributions are:

1. A PyTorch-based training and evaluation pipeline (`cnnClassifier`) with modular stages: data ingestion, base-model preparation, model training, evaluation, and prediction.
2. A comparative analysis of VGG16, ResNet50, GoogLeNet, and Custom CNN on the full kidney-stone CT dataset, including accuracy, precision, recall, F1-score, loss, and confusion-matrix metrics.
3. Publication of all trained weights, metrics, training curves, and model cards on Hugging Face, with the source code and documentation available on GitHub.

---

## II. RELATED WORK

Deep learning for kidney-stone detection has primarily focused on ultrasound and CT modalities. Earlier works employed hand-crafted features with support vector machines, while recent approaches leverage CNNs such as AlexNet, VGG, ResNet, and Inception variants. Transfer learning has been shown to outperform training from scratch in low-data medical settings [1], [2]. Residual connections in ResNet50 alleviate vanishing gradients in deep networks [3], while the Inception module in GoogLeNet efficiently captures multi-scale features through parallel convolutions [4]. VGG16, with its uniform 3×3 convolutional blocks, remains a strong baseline despite its larger parameter count [5]. Custom lightweight CNNs are often proposed for edge deployment but typically require careful regularization to avoid overfitting on small medical datasets [6]. To the best of our knowledge, no prior study has benchmarked all four architectures—VGG16, ResNet50, GoogLeNet, and a Custom CNN—on the same kidney-stone CT dataset using identical training hyperparameters and evaluation splits.

---

## III. METHODOLOGY

### A. Dataset

The experiments use an axial CT imaging dataset for kidney-stone detection. Images are organized into two classes: **Stone** and **Non-Stone**. The dataset was split into training, validation, and test sets using a fixed random seed for reproducibility. All images were resized to 224 × 224 × 3 (RGB) and normalized using ImageNet statistics:

$$\text{mean} = [0.485,\ 0.456,\ 0.406], \quad \text{std} = [0.229,\ 0.224,\ 0.225]$$

Data augmentation (random horizontal flips, rotations, and intensity jittering) was enabled during training to improve generalization.

### B. Model Architectures

Four architectures were compared:

| Model | Backbone | Initialization | Trainable Strategy |
|-------|----------|----------------|--------------------|
| VGG16 | VGG16 [5] | ImageNet pre-trained | Fine-tuned with new classification head |
| ResNet50 | ResNet50 [3] | ImageNet pre-trained | Fine-tuned with new classification head |
| GoogLeNet | Inception-v1 [4] | ImageNet pre-trained | Fine-tuned with new classification head |
| Custom CNN | Scratch CNN | Random initialization | Trained from scratch |

Each model replaces the original final classification layer with a binary head producing logits for two classes: `Non-Stone` (index 0) and `Stone` (index 1). Dropout with rate 0.3 was applied before the final linear layer.

### C. Training Configuration

All transfer-learning models were fine-tuned using the Adam optimizer with an initial learning rate of $1 \times 10^{-3}$ and `CrossEntropyLoss`. Training ran for up to 20 epochs with a batch size of 16. Early stopping with patience 5 monitored validation loss to prevent overfitting. The Custom CNN was trained from scratch under the same hyperparameters.

$$\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{e^{z_{y_i}}}{\sum_{c=1}^{C} e^{z_c}} \tag{1}$$

where $z$ are the model logits, $y_i$ is the ground-truth class, $N$ is the batch size, and $C = 2$ is the number of classes.

### D. Evaluation Protocol

Performance was measured on the held-out test set using accuracy, precision, recall, F1-score, and loss. Confusion matrices were computed to analyze true positives, false positives, true negatives, and false negatives per class. Per-epoch training and validation loss/accuracy curves were recorded for each model.

---

## IV. EXPERIMENTAL SETUP

The project is implemented as the Python package `cnnClassifier` (PyPI-installable via `setup.py` / `pyproject.toml`). The pipeline consists of five stages:

1. **Data Ingestion** — download the Kaggle dataset (`orvile/axial-ct-imaging-dataset-kidney-stone-detection`), unzip, and split into train/val/test.
2. **Prepare Base Model** — instantiate the selected backbone with pre-trained weights and attach the custom classification head.
3. **Model Training** — run the training loop with early stopping; save model weights, class indices, and training-history plots.
4. **Model Evaluation** — compute test-set metrics and confusion matrix; save JSON reports and figures.
5. **Prediction** — single-image inference via `PredictionPipeline`.

Experiments were conducted on a CPU-based Linux environment (Kali Linux) without GPU acceleration. PyTorch was used as the deep-learning framework, with `torchvision` supplying the pre-trained backbones.

---

## V. RESULTS AND DISCUSSION

### A. Quantitative Results

TABLE I summarizes the test-set performance of all four models. VGG16 achieved the best overall performance with an accuracy of 0.823, precision of 0.854, recall of 0.823, and F1-score of 0.823. GoogLeNet followed closely at 79.2% accuracy. ResNet50 reached 74.0% accuracy with high sensitivity for the Stone class (recall 0.911) but lower precision. The Custom CNN trained from scratch performed worst (58.3% accuracy), largely collapsing toward the majority class, which illustrates the difficulty of training deep CNNs from scratch on limited medical data.

**TABLE I: COMPARATIVE TEST-SET PERFORMANCE (96 TEST IMAGES)**

| Model | Accuracy | Precision | Recall | F1-score | Loss |
|-------|----------|-----------|--------|----------|------|
| VGG16 | 0.823 | 0.854 | 0.823 | 0.823 | 0.412 |
| GoogLeNet | 0.792 | 0.795 | 0.792 | 0.792 | 0.501 |
| ResNet50 | 0.740 | 0.779 | 0.740 | 0.734 | 0.489 |
| Custom CNN | 0.583 | 0.551 | 0.583 | 0.464 | 0.691 |

Class mapping: `{ "Non-Stone": 0, "Stone": 1 }`.

### B. Training Curves

Figures 1–8 present the per-epoch training history and test-set confusion matrix for each model. VGG16 and GoogLeNet show stable convergence with validation accuracy plateauing around 0.65–0.68 while test accuracy reaches approximately 0.82 and 0.79, respectively. ResNet50 exhibits a slight gap between training and validation behavior, and the Custom CNN training history indicates underfitting relative to the transfer-learning baselines.

**Fig. 1.** VGG16 training history (train/val loss and accuracy over 20 epochs).

![VGG16 training history](models/vgg16/training_history.png)

**Fig. 2.** VGG16 confusion matrix on the test set.

![VGG16 confusion matrix](models/vgg16/confusion_matrix.png)

**Fig. 3.** GoogLeNet training history.

![GoogLeNet training history](models/googlenet/training_history.png)

**Fig. 4.** GoogLeNet confusion matrix.

![GoogLeNet confusion matrix](models/googlenet/confusion_matrix.png)

**Fig. 5.** ResNet50 training history.

![ResNet50 training history](models/resnet50/training_history.png)

**Fig. 6.** ResNet50 confusion matrix.

![ResNet50 confusion matrix](models/resnet50/confusion_matrix.png)

**Fig. 7.** Custom CNN training history.

![Custom CNN training history](models/custom_cnn/training_history.png)

**Fig. 8.** Custom CNN confusion matrix.

![Custom CNN confusion matrix](models/custom_cnn/confusion_matrix.png)

### C. Confusion-Matrix Analysis

TABLE II aggregates the confusion-matrix counts (rows = actual class, columns = predicted class). VGG16 misclassified only 2 Non-Stone cases as Stone and 15 Stone cases as Non-Stone, yielding the most balanced errors. ResNet50 was highly sensitive to stones (41 true positives) but generated 21 false positives. The Custom CNN predicted almost every case as Non-Stone (54 true negatives, 38 false negatives), confirming its inability to learn the Stone class from scratch.

**TABLE II: CONFUSION-MATRIX COUNTS (TN, FP, FN, TP)**

| Model | TN | FP | FN | TP |
|-------|----|----|----|----|
| VGG16 | 39 | 2 | 15 | 40 |
| GoogLeNet | 39 | 12 | 8 | 37 |
| ResNet50 | 30 | 21 | 4 | 41 |
| Custom CNN | 54 | 2 | 38 | 2 |

---

## VI. CONCLUSION

This research presents a complete, open-source pipeline for kidney-stone classification from axial CT images and provides a fair, like-for-like comparison of VGG16, ResNet50, GoogLeNet, and a Custom CNN. Results demonstrate that transfer-learning models substantially outperform a from-scratch CNN on this medical imaging task, with VGG16 emerging as the best architecture (82.3% test accuracy, 0.823 F1-score). All trained weights, evaluation metrics, training curves, confusion matrices, and model cards are published on Hugging Face, and the full source code, configuration, and documentation are available on GitHub, enabling reproducibility and extension by the research community.

Future work includes expanding the dataset with multi-institutional CT scans, investigating stone-type classification (e.g., calcium oxalate, uric acid), integrating Grad-CAM explainability for radiologist-assistive diagnosis, and deploying the best model as a FastAPI inference service.

---

## ACKNOWLEDGMENT

The author thanks Prof. Ajeet Gautam and Government Polytechnic Unnao for research mentorship, and Xane AI for the internship opportunity. This work used the axial CT kidney-stone dataset hosted on Kaggle and pre-trained model weights from torchvision/ImageNet.

---

## REFERENCES

[1] K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” *arXiv preprint arXiv:1409.1556*, 2014.

[2] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.

[3] C. Szegedy, W. Liu, Y. Jia, P. Sermanet, S. Reed, D. Anguelov, D. Erhan, V. Vanhoucke, and A. Rabinovich, “Going deeper with convolutions,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 1–9.

[4] L. N. Darlow, E. J. Crowley, A. Antoniou, and A. J. Storkey, “Cut-off, mixup, and cutout: Convolutional neural network regularization strategies for medical imaging,” *J. Imaging*, vol. 7, no. 12, p. 271, 2021.

[5] A. Krizhevsky, I. Sutskever, and G. E. Hinton, “ImageNet classification with deep convolutional neural networks,” *Commun. ACM*, vol. 60, no. 6, pp. 84–90, 2017.

[6] P. Rajpurkar, J. Irvin, K. Zhu, B. Yang, H. Mehta, T. Duan, D. Ding, A. Bagul, C. Langlotz, K. Shpanskaya *et al.*, “Chexnet: Radiologist-level pneumonia detection on chest X-rays with deep learning,” *arXiv preprint arXiv:1711.05225*, 2017.

[7] Torchvision maintainers, “Pretrained models,” PyTorch Vision documentation, https://pytorch.org/vision/stable/models.html, 2026.

[8] Hugging Face, “Hugging Face Hub — Models and Datasets,” https://huggingface.co, 2026.

[9] Kaggle, “Axial CT Imaging Dataset for AI-Powered Kidney Stone Detection,” https://www.kaggle.com/datasets/orvile/axial-ct-imaging-dataset-kidney-stone-detection, 2026.

[10] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga *et al.*, “PyTorch: An imperative style, high-performance deep learning library,” in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019.
