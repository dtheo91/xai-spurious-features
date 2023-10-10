#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=1         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-v100 # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../data/errorlogs/eval_bcos.out  # File to which STDOUT will be written
#SBATCH --error=../data/errorlogs/eval_bcos.err   # File to which STDERR will be written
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
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-08-07 15:32:34-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-09-01 21:31:32-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-09-02 19:00:27-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 16:50:20-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:40-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet --randomization True
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-21 21:19:01-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet --randomization True
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-23 19:19:35-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 1000 --exp_name bcos-resnet --attr_method bcos-resnet --randomization True
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 16:59:37-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 100 --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-09-06 15:53:53-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 100 --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode attribution --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-09-06 15:56:07-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --num_attr_samples 100 --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-08-07 15:32:34-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_50%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:41-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 16:50:20-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:40-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 16:59:37-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_0%_tag_Softmax-False_DataAug-True_2023-08-12 16:14:08-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-08-07 15:32:34-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_50%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:41-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 16:50:20-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:40-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 16:59:37-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode test_norm --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_0%_tag_Softmax-False_DataAug-True_2023-08-12 16:14:08-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"

#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-08-07 15:32:34-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-09-01 21:31:32-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_100%_tag_Softmax-False_DataAug-True_2023-09-02 19:00:27-chexpert-bs=40-lr=1e-05-epochs=5-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_50%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:41-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_25%_tag_Softmax-False_DataAug-True_2023-08-02 16:50:20-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-12 16:16:40-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-21 21:19:01-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_5%_tag_Softmax-False_DataAug-True_2023-08-23 19:19:35-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-08-02 16:59:37-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-09-06 15:53:53-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_1%_tag_Softmax-False_DataAug-True_2023-09-06 15:56:07-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"
#python3 ../model_train/train_resnet.py  --mode count_samples --test_model_path "/mnt/qb/work/baumgartner/bkc446/experiments/bcos/tag/data_aug/bcos-resnet_0%_tag_Softmax-False_DataAug-True_2023-08-12 16:14:08-chexpert-bs=40-lr=1e-05-epochs=50-weight_decay=0.0" --use_wandb False --exp_name bcos-resnet --attr_method bcos-resnet
echo "---------------------------------"

# Deactivate environment again
conda deactivate