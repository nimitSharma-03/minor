import os

# Root directory (current folder)
root = os.getcwd()

# Models list
models = [
    "srcnn",
    "esrgan",
    "bsrgan",
    "swinir",
    "restormer",
    "mirnetv2",
    "fenet",
    "haunet",
    "neuropdiff"
]

# Create checkpoint folders per model
for model in models:
    path = os.path.join(root, "checkpoints", model)
    os.makedirs(path, exist_ok=True)

# Create output subfolders
os.makedirs(os.path.join(root, "outputs", "logs"), exist_ok=True)
os.makedirs(os.path.join(root, "outputs", "comparisons"), exist_ok=True)
os.makedirs(os.path.join(root, "outputs", "samples"), exist_ok=True)

# Create model files if not exist
model_folder = os.path.join(root, "models")
os.makedirs(model_folder, exist_ok=True)

for model in models:
    file_path = os.path.join(model_folder, f"{model}.py")
    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            f.write(f"# {model.upper()} model placeholder\n")
            f.write("import torch\n")
            f.write("import torch.nn as nn\n\n")
            f.write(f"class {model.capitalize()}(nn.Module):\n")
            f.write("    def __init__(self):\n")
            f.write("        super().__init__()\n")
            f.write("        self.net = nn.Identity()\n\n")
            f.write("    def forward(self, x):\n")
            f.write("        return self.net(x)\n")

print("✔ Experiment folder structure created successfully.")