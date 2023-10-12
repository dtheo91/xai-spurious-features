<link rel="stylesheet" type="text/css" href="plots/styles.css">

## Are interpretable models better than post-hoc explanation methods in detecting shortcut learning?

### Abstract
While neural networks perform remarkably on various tasks, they often do not generalize well for commonly occurring domain shifts. 
Due to a model's inborn preference for simple features, also known as shortcut bias, it has a strong proclivity in learning spurious correlations during training. Multiple post-hoc methods and inherent interpretable models were proposed and claim to explain the models decision-making process with mixed evidence on their actual ability to correctly identify spurious cues. We present a thorough evaluation technique on their ability to detect those signals and assess the overall quality of their provided explanations on multiple dimensions. 

<img src="plots/benchmark_results/spiderplot_posthoc_aug_averaged.png" alt="Benchmark Analysis" class="rounded_image">

### How to Download and Contaminate Data
The Small CheXpert Dataset can be downloaded here: https://www.kaggle.com/datasets/ashery/chexpert 

If you have downloaded the CheXpert dataset, you can contaminate your data as follows: Example for 100% Contamination with Spurious Signal Tag.

```
$ python data/contaminate.py --src_csv path/to/train/csv \
                 --src_folder path/to/train/folder \
                 --tgt_root_folder path/to/image/folder \
                 --contamination_type tag \
                 --contamination_degree 1.0
```

### How to Train Model

For any ResNet-Like Architecture (everyone except Attri-Net):

```
$ python model_train/train_resnet.py --exp_name=experiment_name/ \
                 --dataset_dir path/to/contaminated/dataset \
                 --save_path path/to/save \ 
                 --mode train \
                 --use_gpu True \
                 --use_wandb True
```

For Attri-Net:

```
$ python model_train/train_attri.py --dataset_dir path/to/contaminated/dataset \
                 --save_path path/to/save 
                 --mode train \
                 --use_gpu True \
                 --use_wandb True
```

### How to Evaluate Model

For any ResNet-Like Architecture (everyone except Attri-Net). Example for Post-hoc gradient-based methods on a ResNet50 on a Spurious Signal Tag:


```
$ python model_train/train_resnet.py --dataset_dir path/to/contaminated/dataset \
                --dataset_dir_nocont path/to/zerocontaminated/dataset \
                --test_model_path path/to/saved/model \
                --exp_name resnet
                --mode attribution \
                --attr_method gradient_methods \
                --num_attr_samples 100 \
                --contamination_type tag \
                --font_path path/to/font \ # Only for tag contamination: We used font FreeMonoBold.ttf
                --use_gpu True \
                --use_wandb True
```

For any ResNet-Like Architecture (everyone except Attri-Net). Example for Inherent Interpretable Model B-Cos on Spurious Signal Tag:

```
$ python model_train/train_resnet.py --dataset_dir path/to/contaminated/dataset \
                --dataset_dir_nocont path/to/zerocontaminated/dataset \
                --test_model_path path/to/saved/model \
                --exp_name bcos-resnet
                --mode attribution \
                --attr_method bcos-resnet \
                --num_attr_samples 100 \
                --contamination_type tag \
                --font_path path/to/font \ # Only for tag contamination: We used font FreeMonoBold.ttf
                --use_gpu True \
                --use_wandb True
```

For Attri-Net:

```
$ python model_train/train_resnet.py --dataset_dir path/to/contaminated/dataset \
                --dataset_dir_nocont path/to/zerocontaminated/dataset \
                --test_model_path path/to/saved/model \
                --mode attribution \
                --num_attr_samples 100 \
                --contamination_type tag \
                --font_path path/to/font \ # Only for tag contamination: We used font FreeMonoBold.ttf
                --use_gpu True \
                --use_wandb True
```

### License

```
Copyright (c) 2021-present NAVER Corp.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```