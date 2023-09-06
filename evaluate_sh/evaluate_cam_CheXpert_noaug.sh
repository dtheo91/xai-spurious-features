#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=1         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-2080ti # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../data/errorlogs/eval_cam.out  # File to which STDOUT will be written
#SBATCH --error=../data/errorlogs/eval_cam.err   # File to which STDERR will be written
#SBATCH --mail-type=FAIL           # Type of email notification- BEGIN,END,FAIL,ALL
#SBATCH --mail-user=dustin.theobald@student.uni-tuebingen.de  # Email to which notifications will be sent

# print info about current job
echo "---------- JOB INFOS ------------"
scontrol show job $SLURM_JOB_ID 
echo -e "---------------------------------\n"

# Due to a potential bug, we need to manually load our bash configurations first
source $HOME/.bashrc

# Next activate the conda environment 
conda activate dustin 

# Run our code
echo "-------- PYTHON OUTPUT ----------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_100%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100  --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_25%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100  --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_5%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:16-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000  --exp_name cam --attr_method cam --randomization True
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_5%_tag_Softmax-False_DataAug-False_2023-08-20 12:01:53-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000  --exp_name cam --attr_method cam --randomization True
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_5%_tag_Softmax-False_DataAug-False_2023-08-20 12:03:45-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000  --exp_name cam --attr_method cam --randomization True
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_1%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:30-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100  --exp_name cam --attr_method cam
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_100%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_50%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:44-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_25%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_5%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:16-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_1%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:30-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_0%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:42-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_100%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_50%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:44-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_25%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_5%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:16-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_1%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:30-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_0%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:42-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_100%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_50%_tag_Softmax-False_DataAug-False_2023-07-23 20:30:44-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_25%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_5%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:16-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_5%_tag_Softmax-False_DataAug-False_2023-08-20 12:01:53-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_5%_tag_Softmax-False_DataAug-False_2023-08-20 12:03:45-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_1%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:30-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_1%_tag_Softmax-False_DataAug-False_2023-08-31 10:21:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/data_noaug_multiple/cam_1%_tag_Softmax-False_DataAug-False_2023-08-31 10:24:40-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/cam/tag/no_data_aug/cam_0%_tag_Softmax-False_DataAug-False_2023-07-23 20:31:42-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name cam --attr_method cam
echo "---------------------------------"

# Deactivate environment again
conda deactivate