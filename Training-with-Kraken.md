## Training Kraken with NZZ-black-letter-ground-truth

### 2022-05

It was tested on 2022-05-25 with latest [NZZ-black-letter-ground-truth](https://github.com/UB-Mannheim/NZZ-black-letter-ground-truth) and [Kraken](https://github.com/mittagessen/kraken) from GitHub. Prepare the lists of PAGE XML files for training and evaluation first.

```
python3.9 -m venv venv3.9
source venv3.9/bin/activate
pip install -U pip setuptools wheel
pip install kraken protobuf~=3.20.0 torch torchvision --extra-index-url https://download.pytorch.org/whl/cu113

(venv3.9) stweil@ocr-02:~/src/github/UB-Mannheim/NZZ-black-letter-ground-truth$ time nice ketos train -f page -t list.train -e list.eval -o nzz -d cuda:0 -r 0.0001 -B 1 -w 0 -s '[1,120,0,1 Cr3,13,32 Do0.1,2 Mp2,2 C
r3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 S1(1x0)1,3 Lbx200 Do0.1,2 Lbx200 Do.1,2 Lbx200 Do]'
WARNING:root:Torch version 1.11.0+cu113 has not been tested with coremltools. You may run into unexpected errors. Torch 1.10.2 is the most recent version that has been tested.
[05/26/22 08:07:46] WARNING  Text line " " is empty after transformations                                                                                                                                 train.py:351
[05/26/22 08:07:48] WARNING  alphabet mismatch: chars in training set only: {'«', '♉', '–', '•', '‰', '”', 'Ä', 'Ƨ', '✝', 'ϯ', 'ë', '÷', '⅓', 'ψ', 'î', 'Ü', '△', 'â', '□', '%', '♋', '⅔', '†', '<',    train.py:304
                             '[', '♱', '+', 'ñ', '♎', 'á', 'ô', '#', ']', 'ó', '‟', '‚', 'Ω', '♀', '»', '>', '‧', '♂', 'à', '″', '°'} (not included in accuracy test during training)                                
                    WARNING  alphabet mismatch: chars in validation set only: {'¹', '⅐'} (not trained)                                                                                                    train.py:308
Trainer already configured with model summary callbacks: [<class 'pytorch_lightning.callbacks.rich_model_summary.RichModelSummary'>]. Skipping setting a default `ModelSummary` callback.
GPU available: True, used: True
TPU available: False, using: 0 TPU cores
IPU available: False, using: 0 IPUs
HPU available: False, using: 0 HPUs
`Trainer(val_check_interval=1.0)` was configured so validation will run at the end of the training epoch..
[05/26/22 08:07:59] WARNING  Non-encodable sequence ⅐ des... encountered. Advancing one code point.                                                                                                       codec.py:131
                    WARNING  Non-encodable sequence ¹)... encountered. Advancing one code point.                                                                                                          codec.py:131
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
┏━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃    ┃ Name      ┃ Type                     ┃ Params ┃
┡━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ 0  │ net       │ MultiParamSequential     │  4.1 M │
│ 1  │ net.C_0   │ ActConv2D                │  1.3 K │
│ 2  │ net.Do_1  │ Dropout                  │      0 │
│ 3  │ net.Mp_2  │ MaxPool                  │      0 │
│ 4  │ net.C_3   │ ActConv2D                │ 40.0 K │
│ 5  │ net.Do_4  │ Dropout                  │      0 │
│ 6  │ net.Mp_5  │ MaxPool                  │      0 │
│ 7  │ net.C_6   │ ActConv2D                │ 55.4 K │
│ 8  │ net.Do_7  │ Dropout                  │      0 │
│ 9  │ net.Mp_8  │ MaxPool                  │      0 │
│ 10 │ net.C_9   │ ActConv2D                │  110 K │
│ 11 │ net.Do_10 │ Dropout                  │      0 │
│ 12 │ net.S_11  │ Reshape                  │      0 │
│ 13 │ net.L_12  │ TransposedSummarizingRNN │  1.9 M │
│ 14 │ net.Do_13 │ Dropout                  │      0 │
│ 15 │ net.L_14  │ TransposedSummarizingRNN │  963 K │
│ 16 │ net.Do_15 │ Dropout                  │      0 │
│ 17 │ net.L_16  │ TransposedSummarizingRNN │  963 K │
│ 18 │ net.Do_17 │ Dropout                  │      0 │
│ 19 │ net.O_18  │ LinSoftmax               │ 58.1 K │
└────┴───────────┴──────────────────────────┴────────┘
Trainable params: 4.1 M                                                                                                                                                                                               
Non-trainable params: 0                                                                                                                                                                                               
Total params: 4.1 M                                                                                                                                                                                                   
Total estimated model params size (MB): 16                                                                                                                                                                            
stage 0/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:50 val_accuracy: 0.94003  early_stopping: 0/5 0.94003
stage 1/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:33 val_accuracy: 0.96013  early_stopping: 0/5 0.96013
stage 2/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:23 val_accuracy: 0.96268  early_stopping: 0/5 0.96268
stage 3/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:36 val_accuracy: 0.96736  early_stopping: 0/5 0.96736
stage 4/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:38 val_accuracy: 0.96882  early_stopping: 0/5 0.96882
stage 5/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:31 val_accuracy: 0.96893  early_stopping: 0/5 0.96893
stage 6/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:29 val_accuracy: 0.97057  early_stopping: 0/5 0.97057
stage 7/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:41 val_accuracy: 0.97188  early_stopping: 0/5 0.97188
stage 8/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:08:33 val_accuracy: 0.97305  early_stopping: 0/5 0.97305
stage 9/∞  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:43 val_accuracy: 0.97373  early_stopping: 0/5 0.97373
stage 10/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:35 val_accuracy: 0.97524  early_stopping: 0/5 0.97524
stage 11/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:47 val_accuracy: 0.97520  early_stopping: 1/5 0.97524
stage 12/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:32 val_accuracy: 0.97518  early_stopping: 2/5 0.97524
stage 13/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:37 val_accuracy: 0.97525  early_stopping: 0/5 0.97525
stage 14/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:09:20 val_accuracy: 0.97602  early_stopping: 0/5 0.97602
stage 15/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:10 val_accuracy: 0.97416  early_stopping: 1/5 0.97602
stage 16/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:06:49 val_accuracy: 0.97573  early_stopping: 2/5 0.97602
stage 17/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:22 val_accuracy: 0.97613  early_stopping: 0/5 0.97613
stage 18/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:22 val_accuracy: 0.97536  early_stopping: 1/5 0.97613
stage 19/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:06:59 val_accuracy: 0.97567  early_stopping: 2/5 0.97613
stage 20/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:23 val_accuracy: 0.97655  early_stopping: 0/5 0.97655
stage 21/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:06:59 val_accuracy: 0.97681  early_stopping: 0/5 0.97681
stage 22/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:30 val_accuracy: 0.97737  early_stopping: 0/5 0.97737
stage 23/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:08:34 val_accuracy: 0.97562  early_stopping: 1/5 0.97737
stage 24/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:21 val_accuracy: 0.97597  early_stopping: 2/5 0.97737
stage 25/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:05 val_accuracy: 0.97598  early_stopping: 3/5 0.97737
stage 26/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:25 val_accuracy: 0.97420  early_stopping: 4/5 0.97737
stage 27/∞ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 43171/43171 0:00:00 1:07:12 val_accuracy: 0.97646  early_stopping: 5/5 0.97737
Moving best model nzz_22.mlmodel (0.977369487285614) to nzz_best.mlmodel

real    1912m46.111s
user    18336m55.316s
sys     60814m39.062s
```

### Training with HTR+ like parameters

According to [Ströbel et al.](https://aclanthology.org/2020.lrec-1.436.pdf) Transkribus HTR+
uses a neural network specification which can be simulated in kraken with VGSL
`[256,64,0,1 Cr4,2,8,4,2 Cr4,2,32,1,1 Mp4,2,4,2 Cr3,3,64,1,1 Mp1,2,1,2 S1(1x0)1,3 Lbx256 Do0.5 Lbx256 Do0.5 Lbx256 Do0.5 Cr255,1,85,1,1]`.

```
time nice ketos train -f page -t list.train -e list.eval -o nzz -d cuda:0 --augment --workers 16 --min-epochs 200 -r 0.0001 -B 1 -w 0 -s '[256,64,0,1 Cr4,2,8,4,2 Cr4,2,32,1,1 Mp4,2,4,2 Cr3,3,64,1,1 Mp1,2,1,2 S1(1x0)1,3 Lbx256 Do0.5 Lbx256 Do0.5 Lbx256 Do0.5 Cr255,1,85,1,1]'
```

```
(venv3.9) stweil@ocr-02:~/src/github/UB-Mannheim/NZZ-black-letter-ground-truth$ time nice ketos train -f page -t list.train -e list.eval -o nzz+ -d cuda:0 --augment --workers 24 --lag 10 -r 0.0001 -B 1 -w 0 -s '[256,64,0,1 Cr4,2,8,4,2 Cr4,2,32,1,1 Mp4,2,4,2 Cr3,3,64,1,1 Mp1,2,1,2 S1(1x0)1,3 Lbx256 Do0.5 Lbx256 Do0.5 Lbx256 Do0.5 Cr255,1,85,1,1]'
WARNING:root:scikit-learn version 1.1.1 is not supported. Minimum required version: 0.17. Maximum required version: 0.19.2. Disabling scikit-learn conversion API.
WARNING:root:Torch version 1.11.0+cu113 has not been tested with coremltools. You may run into unexpected errors. Torch 1.10.2 is the most recent version that has been tested.
```
