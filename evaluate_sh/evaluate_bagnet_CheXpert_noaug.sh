#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=2         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-v100 # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../data/errorlogs/experiment.out  # File to which STDOUT will be written
#SBATCH --error=../data/errorlogs/experiment.err   # File to which STDERR will be written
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
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_100%_tag_Softmax-False_DataAug-False_2023-07-28 12:23:22-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_25%_tag_Softmax-False_DataAug-False_2023-07-31 10:05:40-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-07-24 08:49:01-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet 
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-09-13 09:17:52-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet 
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-09-13 09:22:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 1000 --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-07-21 09:38:09-chexpert-bs=32-lr=0.001-epochs=30-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-09-13 09:18:33-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-09-13 09:22:33-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --num_attr_samples 100 --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_100%_tag_Softmax-False_DataAug-False_2023-07-28 12:23:22-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_50%_tag_Softmax-False_DataAug-False_2023-07-27 14:13:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_25%_tag_Softmax-False_DataAug-False_2023-07-31 10:05:40-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-07-24 08:49:01-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-07-21 09:38:09-chexpert-bs=32-lr=0.001-epochs=30-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_0%_tag_Softmax-False_DataAug-False_2023-07-23 20:40:10-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_100%_tag_Softmax-False_DataAug-False_2023-07-28 12:23:22-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_50%_tag_Softmax-False_DataAug-False_2023-07-27 14:13:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_25%_tag_Softmax-False_DataAug-False_2023-07-31 10:05:40-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-07-24 08:49:01-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-07-21 09:38:09-chexpert-bs=32-lr=0.001-epochs=30-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_0%_tag_Softmax-False_DataAug-False_2023-07-23 20:40:10-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_100%_tag_Softmax-False_DataAug-False_2023-07-28 12:23:22-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_50%_tag_Softmax-False_DataAug-False_2023-07-27 14:13:04-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_25%_tag_Softmax-False_DataAug-False_2023-07-31 10:05:40-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-07-24 08:49:01-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet 
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-09-13 09:17:52-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_5%_tag_Softmax-False_DataAug-False_2023-09-13 09:22:28-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-07-21 09:38:09-chexpert-bs=32-lr=0.001-epochs=30-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-09-13 09:18:33-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_1%_tag_Softmax-False_DataAug-False_2023-09-13 09:22:33-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bagnet/tag/no_data_aug/bagnet_0%_tag_Softmax-False_DataAug-False_2023-07-23 20:40:10-chexpert-bs=32-lr=0.001-epochs=50-weight_decay=0.0001" --use_wandb False  --exp_name bagnet --attr_method bagnet
echo "---------------------------------"

# Deactivate environment again
conda deactivate