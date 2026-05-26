import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from dataset import CustomDataset
from model import Model
from utils import get_device, calculate_accuracy


device = get_device()

test_data = pd.read_csv(
    "../data/fashion-mnist_test.csv"
)

x_test = test_data.iloc[:, 1:].to_numpy()
y_test = test_data.iloc[:, 0].to_numpy()

x_test = x_test / 255.0

x_test_tensor = torch.tensor(
    x_test,
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
)

test_dataset = CustomDataset(
    x_test_tensor,
    y_test_tensor
)

test_dataloader = DataLoader(
    test_dataset,
    batch_size=100,
    shuffle=True
)

model = Model(
    x_test_tensor.shape[1]
)

model.load_state_dict(
    torch.load(
        "../models/Fashion_model_weights.pth"
    )
)

model.to(device)

overall_accuracy = calculate_accuracy(
    model,
    test_dataloader,
    device
)

print(
    f"Test Accuracy : {overall_accuracy*100:.2f}%"
)

classes = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

all_predictions = []
all_labels = []

model.eval()

with torch.no_grad():

    for batch_features, batch_labels in test_dataloader:

        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        y_pred = model(batch_features)

        predicted_class = torch.argmax(
            y_pred,
            dim=1
        )

        all_predictions.extend(
            predicted_class.cpu().numpy()
        )

        all_labels.extend(
            batch_labels.cpu().numpy()
        )

cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(10, 8))
plt.imshow(cm)
plt.colorbar()
plt.xticks(
    range(10),
    classes,
    rotation=45
)
plt.yticks(
    range(10),
    classes
)
for i in range(10):
    for j in range(10):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="white"
        )

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("../output/confusion_matrix.png")
plt.show()