#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=2         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-2080ti # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../data/errorlogs/eval_calm.out  # File to which STDOUT will be written
#SBATCH --error=../data/errorlogs/eval_calm.err   # File to which STDERR will be written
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
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_100%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 100 --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_25%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 100 --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_5%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --use_softmax True --exp_name calm --attr_method calm --randomization True
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_5%_tag_Softmax-True_DataAug-False_2023-08-23 09:35:52-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --use_softmax True --exp_name calm --attr_method calm --randomization True
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_5%_tag_Softmax-True_DataAug-False_2023-08-23 09:37:09-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --use_softmax True --exp_name calm --attr_method calm --randomization True
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_1%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 100 --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"


#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_100%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_50%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_25%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_5%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_1%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_0%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:54-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_100%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_50%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_25%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_5%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_1%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_0%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:54-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_100%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_50%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_25%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:41-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_5%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_5%_tag_Softmax-True_DataAug-False_2023-08-23 09:35:52-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_5%_tag_Softmax-True_DataAug-False_2023-08-23 09:37:09-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_1%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:45-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_1%_tag_Softmax-True_DataAug-False_2023-08-31 10:24:01-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/data_noaug_multiple/calm_1%_tag_Softmax-True_DataAug-False_2023-08-31 10:24:59-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/calm/tag/no_data_aug/calm_0%_tag_Softmax-True_DataAug-False_2023-07-30 11:23:54-chexpert-bs=60-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --use_softmax True --exp_name calm --attr_method calm
echo "---------------------------------"

# Deactivate environment again
conda deactivate