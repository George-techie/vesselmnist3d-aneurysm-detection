# VesselMNIST3D Intracranial Aneurysm Detection

A top-scoring competition solution for detecting intracranial aneurysms from 3D vessel volumes, built on the MedMNIST VesselMNIST3D dataset.

## Task

Binary classification of 3D vessel volumes: aneurysm present or not. The dataset is imbalanced toward the negative class, so the modelling focuses on minority (aneurysm) exposure and a well-chosen decision threshold rather than raw accuracy.

## Approach

- **Model**: a 3D ResNet-style network with residual `BasicBlock3D` units operating directly on volumetric data.
- **Imbalance handling**: a `WeightedRandomSampler` for balanced minority exposure during training, plus a weighted focal loss.
- **Augmentation**: random 3D axis flips and other label-preserving volume transforms.
- **Ensemble**: a multi-seed ensemble (5 seeds by default, scalable to 7-9 with more GPU time) for stability.
- **Threshold search**: the operating threshold is tuned on held-out predictions rather than fixed at 0.5, which matters under class imbalance.

## Files

- `vesselmnist3d_ensemble.ipynb` - end-to-end notebook (data manifest loading, augmentation, 3D model, focal loss, multi-seed ensemble, threshold search, submission).

## Running

Built for Google Colab with a GPU runtime. It reads the train/test manifests and `.npz` image assets, trains the seed ensemble, searches the decision threshold, and writes the submission. Run all cells top to bottom.
