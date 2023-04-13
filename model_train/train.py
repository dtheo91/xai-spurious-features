import torch.nn as nn
import torch.optim as optim
from torch import device, cuda, save, backends
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import os
import argparse
import wandb

#internal imports
from model import Net
from utils import train

if __name__ == "__main__":

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Tescript for Singularity and SLURM on GPU. It times the multiplication of two matrices, repeated `timer_repetition` times."
    )

    parser.add_argument('--batch-size', dest='batch_size', type=int, default=64)
    parser.add_argument('--lr', dest='lr', type=int, default=1e-3)
    parser.add_argument('--epochs', dest='epochs', type=int, default=10)
    args = parser.parse_args()

    # Check if CUDA is available
    if cuda.is_available():
        device = device("cuda")
    elif backends.mps.is_available():
        device = device("mps")
    else:
        device = device("cpu") 

    print(f'Using device: {device}')

    # Initialize wandb
    wandb.init(
        # set the wandb project where this run will be logged
        project="master_thesis",
        
        # track hyperparameters and run metadata
        config={
        "learning_rate": args.lr,
        "architecture": "Simple CNN",
        "dataset": "Mnist",
        "epochs": args.epochs,
        }
    )

    # Define the batch size for training
    batch_size = args.batch_size

    # Create the data loaders for training and testing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root=os.path.join(os.environ['WORK'], 'datasets'), train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=os.path.join(os.environ['WORK'], 'datasets'), train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Create an instance of the ConvNet model
    model = Net().to(device)

    # Define the optimizer and loss function
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    # Train the model for a specified number of epochs
    num_epochs = args.epochs
    for epoch in range(1, num_epochs + 1):
        train_loss, train_correct = train(model, train_loader, optimizer, criterion, device)
        print('Epoch [{}/{}], Training Loss: {:.4f}, Training Accuracy: {:.2f}%'
            .format(epoch, num_epochs, train_loss, 100.0 * train_correct / len(train_dataset)))
        
        # log metrics to wandb
        wandb.log({"train-acc": 100.0 * train_correct / len(train_dataset), "train-loss": train_loss})
        
    # Save the model
    directory = os.path.join(os.environ['WORK'], 'models/model_checkpoints')
    save(model.state_dict(), os.path.join(directory, 'mnist_cnn.pth'))


