## Are interpretable models better than post-hoc explanation methods in detecting shortcut learning?

### Abstract
While neural networks perform remarkably on various tasks, they often do not generalize well for commonly occurring domain shifts. 
Due to a model's inborn preference for simple features, also known as shortcut bias, it has a strong proclivity in learning spurious correlations during training. Multiple post-hoc methods and inherent interpretable models were proposed and claim to explain the models decision-making process with mixed evidence on their actual ability to correctly identify spurious cues. We present a thorough evaluation technique on their ability to detect those signals and assess the overall quality of their provided explanations on multiple dimensions. 

### How to Download and Contaminate Data
Test
### How to Train Model

For any ResNet-Like Architecture (everyone except Attri-Net):

```
$ python model_train/train_resnet.py --exp_name=experiment_name/ \
                 --dataset_dir path/to/dataset \
                 --save_path path/to/save 
                 --containment_details run/details \
```

For Attri-Net:

```
$ python model_train/train_attri.py --dataset_dir path/to/dataset \
                 --save_path path/to/save 
                 --containment_details run/details \
```

### How to Evaluate Model
Test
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