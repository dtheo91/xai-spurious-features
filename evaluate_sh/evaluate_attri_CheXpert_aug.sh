#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=2         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-v100 # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../data/errorlogs/eval_attri.out  # File to which STDOUT will be written
#SBATCH --error=../data/errorlogs/eval_attri.err   # File to which STDERR will be written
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
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-07-30 20:55:08--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 1000
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-08-29 21:27:11--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 1000
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-08-29 21:31:07--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 1000
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug/attri-net_25%_tag_DataAug-True_2023-07-30 20:55:12--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 5
echo "---------------------------------"
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-08-14 08:01:20--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 1000 #--randomization True
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-07-16 17:50:40--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 1000 #--randomization True
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-08-18 21:16:24--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 1000 #--randomization True
echo "---------------------------------"
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-02 21:56:15--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 100
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-27 09:41:01--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 100
python3 ../model_train/train_attri.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-27 18:33:24--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False --num_attr_samples 100
echo "---------------------------------"

#python3 ../model_train/train_attri.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-07-30 20:55:08--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_50%_tag_DataAug-True_2023-07-30 20:55:11--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_25%_tag_DataAug-True_2023-07-30 20:55:12--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-08-14 08:01:20--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-02 21:56:15--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_0%_tag_DataAug-True_2023-08-11 07:43:09--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"

#python3 ../model_train/train_attri.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-07-30 20:55:08--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_50%_tag_DataAug-True_2023-07-30 20:55:11--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_25%_tag_DataAug-True_2023-07-30 20:55:12--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-08-14 08:01:20--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-02 21:56:15--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_0%_tag_DataAug-True_2023-08-11 07:43:09--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"

#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-07-30 20:55:08--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-08-29 21:27:11--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_100%_tag_DataAug-True_2023-08-29 21:31:07--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_50%_tag_DataAug-True_2023-07-30 20:55:11--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False 
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_25%_tag_DataAug-True_2023-07-30 20:55:12--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-08-14 08:01:20--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-07-16 17:50:40--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_5%_tag_DataAug-True_2023-08-18 21:16:24--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-02 21:56:15--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-27 09:41:01--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_1%_tag_DataAug-True_2023-08-27 18:33:24--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"
#python3 ../model_train/train_attri.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/attri-net/tag/data_aug_multiple/attri-net_0%_tag_DataAug-True_2023-08-11 07:43:09--chexpert--bs=4--lg_ds=32--l_cri=1.0--l1=100--l2=200--l3=100--l_ctr=0.01" --use_wandb False
echo "---------------------------------"


# Deactivate environment again
conda deactivate