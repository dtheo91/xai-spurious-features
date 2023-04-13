import torch.nn as nn
import torch.optim as optim
from torch import device, cuda, save
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torch.utils.tensorboard import SummaryWriter
import os

#internal imports
from model import Net
from utils import train

if __name__ == "__main__":
    device = device('cuda' if cuda.is_available() else 'cpu')

    print(f'Using device: {device}')

    # Define the batch size for training
    batch_size = 64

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
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Create a SummaryWriter for logging
    log_dir = os.path.join(os.environ['WORK'], 'models/tensorboard_logs')
    writer = SummaryWriter(log_dir)

    # Train the model for a specified number of epochs
    num_epochs = 10
    for epoch in range(1, num_epochs + 1):
        train_loss, train_correct = train(model, train_loader, optimizer, criterion, device)
        print('Epoch [{}/{}], Training Loss: {:.4f}, Training Accuracy: {:.2f}%'
            .format(epoch, num_epochs, train_loss, 100.0 * train_correct / len(train_dataset)))
        
        # Log the training loss and accuracy to TensorBoard
        writer.add_scalar('Training Loss', train_loss, epoch)
        writer.add_scalar('Training Accuracy', 100.0 * train_correct / len(train_dataset), epoch)

    #directory = os.path.join(os.environ['WORK'], 'models/model_checkpoints')
    #save(model.state_dict(), os.path.join(directory, 'mnist_cnn.pth'))


