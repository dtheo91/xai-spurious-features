import torch.nn as nn
import torch.optim as optim
from torch import cuda, save, backends
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import os
import argparse
import wandb
import torchvision.models as models
import tqdm

#internal imports
from model import Net
from utils import train, evaluate, CheXpertDataModule

def main(args):
    # Check if CUDA is available
    if cuda.is_available():
        device = torch.device("cuda")
    elif backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu") 

    print(f'Using device: {device}')
    # Initialize wandb
    if args.wandb_allow: 
        wandb.init(
            # set the wandb project where this run will be logged
            project="master_thesis",
            # track hyperparameters and run metadata
            config={
            "name": args.model_name,
            "learning_rate": args.lr,
            "architecture": "ResNet50",
            "dataset": "ChestXRay Contamination",
            "epochs": args.epochs,
            }
        )

    # Define the batch size for training
    batch_size = args.batch_size

    # Create the data loaders for training and testing
    chexpert_dict = {
        "dataset_dir": args.dataset_dir,
        "train_diseases": ["Cardiomegaly"],
    }

    data_default_params = {
            "img_size": 320,
            "batch_size": batch_size,
        }

    datamodule = CheXpertDataModule(chexpert_dict,
                                    img_size=data_default_params['img_size'],
                                    seed=42)

    datamodule.setup()
    train_loader = datamodule.train_dataloader(batch_size=batch_size)
    val_loader = datamodule.valid_dataloader(batch_size=batch_size)

    # Create an instance of the ConvNet model
    model = models.resnet50(pretrained=False)
    new_layer = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.conv1 = new_layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1)
    model = model.to(device)

    # Define the optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    # Train the model for a specified number of epochs
    num_epochs = args.epochs
    for epoch in range(1, num_epochs + 1):
        #with tqdm.tqdm(train_loader, unit="batch", disable=args.tqdm_notallow) as bar:
         #   train_loss, train_correct, train_roc_auc, train_conf_matrix = train(model, bar, optimizer, criterion, device)
          #  print('Epoch [{}/{}], Training Loss: {:.4f}, Training Accuracy: {:.2f}%'
           #     .format(epoch, num_epochs, train_loss / len(train_loader.dataset) , 100.0 * train_correct / len(train_loader.dataset), train_roc_auc/ len(train_loader.dataset)))
            
        with tqdm.tqdm(val_loader, unit="batch", disable=args.tqdm_notallow) as bar2:
            val_loss, val_correct, val_roc_auc, val_conf_matrix = evaluate(model, bar2, criterion, device)
            print('Epoch [{}/{}], Validation Loss: {:.4f}, Validation Accuracy: {:.2f}%'
                .format(epoch, num_epochs, val_loss / len(val_loader.dataset), 100.0 * val_correct / len(val_loader.dataset), val_roc_auc/ len(val_loader.dataset)))
            
            # log metrics to wandb
            if args.wandb_allow: 
                wandb.log({"Training Accuracy": 100.0 * train_correct / len(train_loader.dataset), 
                           "Training Loss": train_loss / len(train_loader.dataset), 
                           "Training Roc-Auc": train_roc_auc,
                           "Training TP": train_conf_matrix[3],
                           "Training FP": train_conf_matrix[1],
                           "Training FN": train_conf_matrix[2],
                           "Training TN": train_conf_matrix[0],
                           "Validation Accuracy": 100.0 * val_correct / len(val_loader.dataset), 
                           "Validation Loss": val_loss / len(val_loader.dataset), 
                           "Validation Roc-Auc": val_roc_auc,
                            "Validation TP": val_conf_matrix[3],
                            "Validation FP": val_conf_matrix[1],
                            "Validation FN": val_conf_matrix[2],
                            "Validation TN": val_conf_matrix[0],
                            }, step=epoch)
            
    # Save the model
    if args.directory:
        directory = os.path.join(os.environ['WORK'], 'models/model_checkpoints')
        save(model.state_dict(), os.path.join(directory, args.model_name + '.pth'))
    else:
        save(model.state_dict(), args.model_name + '.pth')

if __name__ == "__main__":

    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Script for Resnet50 training on contaminated ChestXRay dataset.")
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=4)
    parser.add_argument('--lr', dest='lr', type=int, default=1e-3)
    parser.add_argument('--epochs', dest='epochs', type=int, default=10)
    parser.add_argument('--model-name', dest='model_name', type=str, default="resnet50")
    parser.add_argument('--dataset-dir', dest='dataset_dir', type=str, default="/mnt/qb/work/baumgartner/bkc446/datasets/ContaminatedChestXRay/tag/degree1.0")
    parser.add_argument('--directory', dest='directory', action='store_true')
    parser.add_argument('--no-directory', dest='directory', action='store_false')
    parser.add_argument('--no-tqdm', dest='tqdm_notallow', action='store_true')
    parser.add_argument('--tqdm', dest='tqdm_notallow', action='store_false')
    parser.add_argument('--wandb', dest='wandb_allow', action='store_true')
    parser.add_argument('--no-wandb', dest='wandb_allow', action='store_false')
    parser.set_defaults(wandb_allow=True, tqdm_notallow=True, directory=True)
    args = parser.parse_args()
    main(args)


