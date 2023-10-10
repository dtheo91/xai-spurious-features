#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=2         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-v100 # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../data/errorlogs/eval_bagnet.out  # File to which STDOUT will be written
#SBATCH --error=../data/errorlogs/eval_bagnet.err   # File to which STDERR will be written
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
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-09-01 21:24:43-chexpert-bs=32-lr=0.001-epochs=10-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-09-02 17:20:08-chexpert-bs=32-lr=0.001-epochs=10-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet
#echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:49-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:08-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet --randomization True
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-24 15:38:18-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet --randomization True
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-24 22:34:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet --randomization True
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-09-16 09:59:35-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet --randomization True
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug_multiple/bagnet_5%_tag_Softmax-False_DataAug-True_2023-09-19 11:34:53-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet --randomization True
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 21:55:38-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-03 11:40:01-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-03 13:12:51-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-16 09:18:51-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-16 10:21:33-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_50%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:49-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:08-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 21:55:38-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_0%_tag_Softmax-False_DataAug-True_2023-08-12 16:13:47-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_50%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:49-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:08-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 21:55:38-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_0%_tag_Softmax-False_DataAug-True_2023-08-12 16:13:47-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-09-01 21:24:43-chexpert-bs=32-lr=0.001-epochs=10-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_100%_tag_Softmax-False_DataAug-True_2023-09-02 17:20:08-chexpert-bs=32-lr=0.001-epochs=10-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_50%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:48-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 17:01:49-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:15:08-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-24 15:38:18-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-08-24 22:34:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-09-16 09:22:47-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-09-16 09:59:35-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-09-19 11:34:53-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_5%_tag_Softmax-False_DataAug-True_2023-09-19 11:39:45-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 21:55:38-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-03 11:40:01-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-03 13:12:51-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-16 09:18:51-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-16 10:21:33-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_1%_tag_Softmax-False_DataAug-True_2023-09-20 11:11:16-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/data_aug/bagnet_0%_tag_Softmax-False_DataAug-True_2023-08-12 16:13:47-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"

# Deactivate environment again
conda deactivate