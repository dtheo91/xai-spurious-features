#!/bin/bash
#SBATCH --ntasks=1                # Number of tasks (see below)
#SBATCH --cpus-per-task=1         # Number of CPU cores per task
#SBATCH --nodes=1                 # Ensure that all cores are on one machine
#SBATCH --time=3-00:00            # Runtime in D-HH:MM
#SBATCH --partition=gpu-v100 # Partition to submit to
#SBATCH --gres=gpu:1              # optionally type and number of gpus
#SBATCH --mem=50G                 # Memory pool for all cores (see also --mem-per-cpu)
#SBATCH --output=../model_train/errorlogs/train_bcos25.out  # File to which STDOUT will be written
#SBATCH --error=../model_train/errorlogs/train_bcos25.err   # File to which STDERR will be written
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
python3 ../model_train/train_resnet.py --epochs 50 --containment_details "25%" --contamination_type "stripe" --dataset_dir "/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay/stripe/degree0.25" --exp_name "bcos-resnet" --save_path '/mnt/qb/work/baumgartner/bkc446/experiments/bcos' --batch_size 40 --lr 1e-5 --weight_decay 0 --data_aug_train True
echo "---------------------------------"

# Deactivate environment again
conda deactivate