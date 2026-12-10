import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# PARAMETERS
EPOCHS = 50
BATCH_SIZE = 32 # 32*32= 1024, close to 1000
LR = 1e-3
SEED = 67
DATA_DIR = Path(__file__).resolve().parent / 'hydrogen_dataset'
OUTPUT_DIR = Path(__file__).resolve().parent / 'hydrogen_results'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# CNN ARCHITECTURES
class CNN1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.last_pool = nn.MaxPool2d(kernel_size=3, stride=1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 3)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(self.pool(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = F.relu(self.last_pool(self.conv5(x)))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class CNN2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.last_pool = nn.MaxPool2d(kernel_size=3, stride=1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, 3)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(self.pool(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = F.relu(self.last_pool(self.conv5(x)))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class CNN3(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.last_pool = nn.MaxPool2d(kernel_size=3, stride=1)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, 3)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(self.pool(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        x = F.relu(self.pool(self.conv4(x)))
        x = F.relu(self.last_pool(self.conv5(x)))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# DATA: q columns = n, l, m, a0, rot_k
# Only X and y are passed to the networks.
def load_dataset(split):
    with np.load(DATA_DIR / f'{split}.npz') as data:
        X = data['X']
        y = data['y']
        q = data['q']
        
    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
    print(f'{split}: {len(dataset)} images', flush=True)
    return dataset, q

def make_loaders():
    train, _ = load_dataset('train')
    val, _ = load_dataset('val')
    test, q_test = load_dataset('test')

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader, q_test

# TRAINING AND VALIDATION
# optimizer=None means evaluation, without updating weights.
def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None # obsługa kiedy model jest w trybie treningu lub ewaluacji
    model.train(training) # obsługa kiedy model jest w trybie treningu lub ewaluacji
    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for X, y in loader: # pętla po bachach 
            X, y = X.to(DEVICE), y.to(DEVICE)
            if training:
                optimizer.zero_grad()

            logits = model(X)
            loss = F.cross_entropy(logits, y)

            if training:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)

    return loss_sum / total, correct / total

def train_model(model, train_loader, val_loader):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = []
    best_score = (-1.0, -float('inf'))
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader)
        history.append([epoch, train_loss, train_acc, val_loss, val_acc])

        # Select by validation accuracy; break ties by lower validation loss.
        if (val_acc, -val_loss) > best_score:
            best_score = (val_acc, -val_loss)
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch

        print(f'Epoch {epoch:2d}/{EPOCHS} | '
              f'Train loss: {train_loss:.4f}, acc: {100*train_acc:.2f}% | '
              f'Val loss: {val_loss:.4f}, acc: {100*val_acc:.2f}%', flush=True)

    model.load_state_dict(best_state)
    return np.array(history), best_epoch, best_score[0]

# TEST: evaluate once, using the best validation checkpoint.
@torch.no_grad()
def test_model(model, test_loader):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    predictions = []

    for X, y in test_loader:
        X, y = X.to(DEVICE), y.to(DEVICE)
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        pred = logits.argmax(dim=1)
        loss_sum += loss.item() * len(y)
        correct += (pred == y).sum().item()
        total += len(y)
        predictions.extend(pred.cpu().numpy() + 2)

    return loss_sum / total, correct / total, np.array(predictions)

# CONFUSION MATRIX
# Rectangular confusion matrix: actual (n,l) vs predicted n.
def save_confusion_matrix(q_test, predictions, name):
    states = [(n, l) for n in (2, 3, 4) for l in range(n)]
    matrix = np.zeros((len(states), 3), dtype=int)

    for i, (n, l) in enumerate(states):
        mask = (q_test[:, 0] == n) & (q_test[:, 1] == l)
        for j, predicted_n in enumerate((2, 3, 4)):
            matrix[i, j] = np.sum(predictions[mask] == predicted_n)

    np.savetxt(OUTPUT_DIR / f'confusion_n_l_{name}.csv',
               np.column_stack((states, matrix)), fmt='%d', delimiter=',',
               header='n,l,predicted_n2,predicted_n3,predicted_n4', comments='')
    return matrix

# COMPLETE PROCEDURE FOR ONE NETWORK
# The class is passed, not an already initialized instance, for reproducible initialization.
def run_model(model_class):
    torch.manual_seed(SEED)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = model_class().to(DEVICE)
    name = model_class.__name__
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n{name} | Trainable parameters: {n_params}', flush=True)

    train_loader, val_loader, test_loader, q_test = make_loaders()
    history, best_epoch, val_acc = train_model(model, train_loader, val_loader)
    test_loss, test_acc, predictions = test_model(model, test_loader)

    torch.save(model.state_dict(), OUTPUT_DIR / f'{name}.pt')
    np.savetxt(OUTPUT_DIR / f'history_{name}.csv', history, delimiter=',', header='epoch,train_loss,train_accuracy,val_loss,val_accuracy', comments='')
    save_confusion_matrix(q_test, predictions, name)
    np.savetxt(OUTPUT_DIR / f'predictions_{name}.csv',np.column_stack((q_test, predictions)), delimiter=',', fmt=['%d', '%d', '%d', '%.9g', '%d', '%d'], header='n,l,m,a0,rot_k,predicted_n', comments='')
    print(f'Best epoch: {best_epoch} | Test loss: {test_loss:.4f} | ' f'Test accuracy: {100*test_acc:.2f}%', flush=True)
    return [name, n_params, best_epoch, val_acc, test_loss, test_acc]

def train_CNN1():
    return run_model(CNN1)

def train_CNN2():
    return run_model(CNN2)

def train_CNN3():
    return run_model(CNN3)

def save_results(results):
    with (OUTPUT_DIR / 'results_CNN.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['architecture', 'trainable_parameters', 'best_epoch', 'best_val_accuracy', 'test_loss', 'test_accuracy'])
        writer.writerows(results)

# +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
def main():
    print(f'Device: {DEVICE}', flush=True)
    results = []
    results.append(train_CNN1())
    save_results(results)
    results.append(train_CNN2())
    save_results(results)
    results.append(train_CNN3())
    save_results(results)

if __name__ == '__main__':
    main()
