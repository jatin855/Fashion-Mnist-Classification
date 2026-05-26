import torch


def get_device():

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def calculate_accuracy(model, dataloader, device):

    model.eval()

    accuracy = []

    with torch.no_grad():

        for batch_features, batch_labels in dataloader:

            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            y_pred = model(batch_features)

            predicted_class = torch.argmax(
                y_pred,
                dim=1
            )

            acc = (
                (predicted_class == batch_labels)
                .float()
                .mean()
            )

            accuracy.append(acc.item())

    return sum(accuracy) / len(accuracy)