import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from dataset import CustomDataset
from model import Model
from utils import get_device


# device
device = get_device()
print(f"Using Device : {device}")


# LOAD DATA

train_data = pd.read_csv("../data/fashion-mnist_train.csv")
test_data = pd.read_csv("../data/fashion-mnist_test.csv")


# INPUT & LABELS

x_train = train_data.iloc[:, 1:].to_numpy()
y_train = train_data.iloc[:, 0].to_numpy()

x_test = test_data.iloc[:, 1:].to_numpy()
y_test = test_data.iloc[:, 0].to_numpy()

# NORMALIZATION

x_train = x_train / 255.0
x_test = x_test / 255.0

# TENSOR CONVERSION

x_train_tensor = torch.tensor(
    x_train,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
)

x_test_tensor = torch.tensor(
    x_test,
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
)


# DATASET & DATALOADER


train_dataset = CustomDataset(
    x_train_tensor,
    y_train_tensor
)

test_dataset = CustomDataset(
    x_test_tensor,
    y_test_tensor
)

train_dataloader = DataLoader(
    train_dataset,
    batch_size=100,
    shuffle=True
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=100,
    shuffle=True
)

# MODEL

model = Model(
    x_train_tensor.shape[1]
)

model.apply(
    model.weight_initialize
)

model.to(device)

# LOSS & OPTIMIZER

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-5
)



# TRAINING LOOP


epochs = 25

train_losses = []
train_accuracy = []

for epoch in range(epochs):
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    for batch_features, batch_labels in train_dataloader:

        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)
        # forward pass
        y_pred = model(batch_features)

        # loss
        loss = criterion(y_pred,batch_labels.to(torch.long))

        # clear gradients
        optimizer.zero_grad()

        # backpropagation
        loss.backward()

        # update weights
        optimizer.step()

        # metadata
        running_loss += loss.item()
        predicted_class = torch.argmax(
            y_pred,
            dim=1
        )
        correct += (
            predicted_class == batch_labels
        ).sum().item()
        total += batch_labels.size(0)

    avg_loss = (running_loss /len(train_dataloader))
    accuracy = correct / total
    train_losses.append(avg_loss)
    train_accuracy.append(accuracy)

    print("-" * 50)
    print(f"Epoch : {epoch+1}")
    print(f"Loss : {avg_loss:.4f}")
    print(f"Accuracy : {accuracy:.4f}")



# SAVE TRAINING CURVES


# loss curve
plt.figure(figsize=(8, 5))
plt.plot(train_losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.grid(True)
plt.savefig("../output/training_loss.png")
plt.show()


# accuracy curve
plt.figure(figsize=(8, 5))
plt.plot(train_accuracy)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy Curve")
plt.grid(True)
plt.savefig("../output/training_accuracy.png")
plt.show()


# SAVE MODEL

torch.save(model.state_dict(),"../models/Fashion_model_weights.pth")
torch.save(model,"../models/Fashion_model.pth")
print("Model Saved Successfully")