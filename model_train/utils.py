def train(model, train_loader, optimizer, criterion, device):
    """
    Trains the model on the training data using the specified optimizer and loss criterion.

    Args:
        model (torch.nn.Module): The PyTorch model to train.
        train_loader (torch.utils.data.DataLoader): The PyTorch DataLoader object containing the training data.
        optimizer (torch.optim.Optimizer): The PyTorch optimizer to use for training.
        criterion (torch.nn.modules.loss._Loss): The PyTorch loss criterion to use for training.
        device (str or torch.device): The device to use for training (e.g., "cpu" or "cuda").

    Returns:
        Tuple of float and int: A tuple containing the average training loss and the total number of correct
        predictions during training.

    """
    model.train()
    train_loss = 0.0
    train_acc = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1, keepdim=True)
        train_acc += pred.eq(target.view_as(pred)).sum().item()

    train_loss /= len(train_loader.dataset)

    return train_loss, train_acc