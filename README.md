## GreenViT

🍃Urban green-space monitoring often suffers from an accuracy–efficiency trade-off and the lack of integrated, auditable area estimation. We present GreenViT—a ViT-L/14 backbone with a single-path progressive upsampling decoder (Green Head)—that preserves global context while recovering thin structures and converts pixel masks into physical areas. On five-fold evaluation, it achieves **mIoU 0.9200±0.0243**, **Dice 0.9580±0.0135**, **PA 0.9570**, with **1.10%** relative error in area estimation.

**Contrastive Model**: Swin-T + FPN & SegFormer-B0 + FPN

📧If you have any questions, feel free to contact me email: [xzq@knu.ac.kr](mailto:xzq@knu.ac.kr).

![结果示意图](./image/greenvit_graphical_abstract.png)

## Prediction Results Preview

![示例图片](./image/comparative.png)

## Experimental Environment

Python 3.9.5

PyTorch 2.3.1

CUDA 11.8

numpy 1.23.5

opencv-python 4.11.0.86

pandas 2.3.0

Pillow 11.2.1

scikit-learn 1.6.1

scipy 1.13.1

timm 1.0.15

tqdm 4.67.1

👇You can directly run the following code to install the main dependencies.

`pip install -r requirements.txt`

## Dataset Preparation

Due to the confidentiality of this study, the original dataset cannot be made publicly available until the official publication of the research results. However, it may be provided upon request by contacting the authors ([xzq@knu.ac.kr](mailto:xzq@knu.ac.kr)), subject to approval. Here, we provide the CCF dataset used for cross-dataset validation.

👉[CCF datasets](https://pan.baidu.com/share/init?surl=LWBMklOr39yI7fYRQ185Og)  PW:3ih2

```
dataset
├── origin 
    ├── 1-5.png
    ├── 1-5_class.png   
    ├── 
    └── labels
```




1️⃣ **datapre.py**

```
python pre.py
```

This script iterates through the data using a sliding window, saves the sub-images to the specified directory, and generates a `path_list.csv` file. In the example, the default paths are given as Windows absolute paths; it is recommended to change them to **relative paths** or to match the **actual paths** on your local machine.



## Dataset Loading

`MyDataset` reads image and label paths from `path_list.csv`.

- **Image Augmentations:** color jitter, flipping, ±5° rotation

- **Label Handling:** nearest-neighbor interpolation with `fill=0` to strictly align with image augmentations

Example CSV (`path_list.csv`):

```
image_path,label_path
./data/images/1.png,./data/labels/1_class.png
./data/images/2.png,./data/labels/2_class.png
```

## Loss Functions

Directly supported combinations:

- **CE / Dice / Focal / Tversky** (can be mixed and weighted)
  
  ```
  loss:
    ce: { weight: 0.5 }
    dice: { weight: 0.5, smooth: 1e-5 }
    focal: { weight: 0.0, gamma: 2.0, alpha: 0.25 }
    tversky: { weight: 0.0, alpha: 0.7, beta: 0.3 }
  ```

## Key Hyperparameters

| Name          | Value (example)   | Notes                          |
| ------------- | ----------------- | ------------------------------ |
| `IMG_SIZE`    | 224               | input resolution               |
| `BATCH_SIZE`  | 16                | adjust to GPU memory           |
| `KFOLD_SPLIT` | 5                 | K-fold cross-validation        |
| `PATIENCE`    | 20                | early stopping patience        |
| Optimizer     | AdamW             |                                |
| LR Scheduler  | CosineAnnealingLR |                                |
| LR (backbone) | 1e-4              | different LR for backbone/head |
| LR (head)     | 1e-3              |                                |

## Training

2️⃣**training.py**

```
python train.py
```

The training script periodically evaluates **Dice**, **mIoU**, and **PA**, logs **inference latency**, **FLOPs**, and **peak GPU memory usage**, and **saves checkpoints whenever the metrics improve**.

## Output

*Example*

GreenViT：F5 step 0041000 | loss 0.0820 Dice 0.9543 mIoU 0.9323 PA 0.9643 mPA 0.9629 Focal 0.0359 Tversky 0.0693    

 ─ Inference latency 11845.53 ms (0.1 FPS)     

─ Test-Dice 0.8884 | AreaAcc(pixel) 95.86% | Pred Area 78569.81 m², GT 81960.52 m²     ─ Model Stats: Params 576.16M | FLOPs 177.66G | Peak Memory 2372.4MB     

─ Per-class IoU: Background 91.2%, Green 96.6%, Building 90.2%, Road 92.8%, Water 94.8%

......




```
output

├── GreenViT+Green Head
    ├── GreenViT+Green Head_F1_S0001000
    ├── .......
    ├── GreenViT+Green Head_F2_S0001000
    ├── .......
    ├── GreenViT+Green Head_F3_S0001000
    ├── .......
    ├── GreenViT+Green Head_F4_S0001000
    ├── .......
    ├── GreenViT+Green Head_F5_S0001000
├── SegFormer-B0HF+FPN
    ├── SegFormer-B0HF+FPN_F1_S0001000
    ├── .......
    ├── SegFormer-B0HF+FPN_F2_S0001000
    ├── .......
    ├── SegFormer-B0HF+FPN_F3_S0001000
    ├── .......
    ├── SegFormer-B0HF+FPN_F4_S0001000
    ├── .......
    ├── SegFormer-B0HF+FPN_F5_S0001000
├── Swin-T+FPN
    ├── Swin-T+FPN_F1_S0001000
    ├── .......
    ├── Swin-T+FPN_F2_S0001000
    ├── .......
    ├── Swin-T+FPN_F3_S0001000
    ├── .......
    ├── Swin-T+FPN_F4_S0001000
    ├── .......
    └── Swin-T+FPN_F5_S0001000
    
```
