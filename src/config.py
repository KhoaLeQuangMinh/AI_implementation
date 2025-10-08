# src/config.py

CONFIG = {
    "model_name": "resnet18",   # change to 'mobilenet_v2', 'vit_b_16', etc.
    "num_classes": 10,
    "batch_size": 32,
    "epochs": 2,
    "learning_rate": 0.001,
    "train_data_path": "data/",
    "save_model_path": "models/model.pth"
}
