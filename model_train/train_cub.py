from models.calm_cam import calm_resnet50
import torch
from tqdm import tqdm
import os
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None):
        self.dataset = ImageFolder(root_dir, transform=transform)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

def train(model, data_loader, optimizer, criterion, device, batch_size=32):
    """
    Train the model.

    This method performs the training of the model on the provided data loader.

    Parameters:
    - data_loader (torch.utils.data.DataLoader): The data loader for training data.

    """
    # Set model to training mode
    model.train()

    # Set metrics
    total_loss = 0.0
    total = 0

    # Train model
    for data, target in tqdm(data_loader, disable=True):
        # Move data to device
        data = data.to(device)
        target = target.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        # Forward pass
        output = model(data)

        # Calculate loss
        features = output["features"]
        loss = criterion(features, target)

        # Backward pass
        loss.backward()
        # Update weights
        optimizer.step()
        # Update Total Loss
        total_loss += loss.item() * batch_size
        total += batch_size

    return total_loss / total

def evaluate(model, data_loader, criterion, device, batch_size):
    """
    Evaluate the model.

    This method evaluates the performance of the model on the provided data loader.

    Parameters:
    - data_loader (torch.utils.data.DataLoader): The data loader for evaluation data.
    - name (str): The name of the evaluation set (e.g., "Validation", "Test").

    Returns:
    - auc (float): The Area Under the ROC Curve (AUC) score.
    - true (numpy.ndarray): The true labels of the evaluation set.
    - pred (numpy.ndarray): The predicted probabilities of the evaluation set.
    """
    # Set model to evaluation mode
    model.eval()

    # Set metrics
    total_loss = 0.0
    total = 0

    # Set predictions and targets
    pred = []
    true = []

    # Evaluate model
    #i = 0
    with torch.no_grad():
        for data, target in tqdm(data_loader, disable=True):
            # Move data to device
            data = data.to(device)
            target = target.to(device)

            # Forward pass
            output = model(data)
            features = output["features"]
            # Calculate loss
            loss = criterion(features, target)
            # Update Total Loss
            total_loss += loss.item() * batch_size
            total += batch_size

            # Append predictions and targets
            probs = output["probs"] 
            pred.append(torch.max(probs, dim=1).indices.detach().cpu())
            true.append(target.detach().cpu())

    # Concatenate predictions and targets
    true = torch.concatenate(true)
    pred = torch.concatenate(pred)

    return accuracy_score(true, pred)

if __name__ == "__main__":

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    batch_size = 128
    dataset = CustomDataset('/mnt/qb/work/baumgartner/bkc446/datasets/dataset/CUB_200_2011/images', transform=transform)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    device =  torch.device("cuda")
    model = calm_resnet50(pretrained=True, num_classes=200, attribution_method='CALM-ML').to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    criterion = torch.nn.NLLLoss()

    loss_plot = []
    acc_plot = []

    best_valid_auc = 0.0
    for epoch in range(1, 201):
        loss = train(model, train_loader, optimizer, criterion, device, batch_size=batch_size)
        loss_plot.append(loss)
        

        valid_auc = evaluate(model, val_loader, criterion, device, batch_size=batch_size)
        acc_plot.append(valid_auc)

        if best_valid_auc <= valid_auc:
            best_valid_auc = valid_auc
            print(f"Saving best model at epoch {epoch}")
            torch.save(model.state_dict(), '/mnt/qb/work/baumgartner/bkc446/cub_test/best_classifier_cub.pth')

            print(f"Best Validation AUC: {best_valid_auc}")