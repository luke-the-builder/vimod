import time, random, numpy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from vimod import MLP, Attention, Optimizer, PatchEmbed, LearnedAbsolutePosEmbed, Stack, MeanPoolHead

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 256
epochs = 100
lr = 5e-4

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

def set_seed(seed=42):
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.attn = Attention(dim, heads, pre_norm_layer=nn.LayerNorm)
        self.mlp = MLP(dim, pre_norm_layer=nn.LayerNorm)

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x

class ViT(nn.Module):
    def __init__(self, image_size, patch_size, dim, depth, heads, num_classes):
        super().__init__()

        self.patch_embed = PatchEmbed(3, dim, patch_size)
        self.pos_embed = LearnedAbsolutePosEmbed(dim, image_size // patch_size)
        self.blocks = Stack(Block, depth=depth, dim=dim, heads=heads)
        self.head = MeanPoolHead(dim, num_classes, norm_layer=nn.LayerNorm)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.pos_embed(x)
        x = self.blocks(x)
        return self.head(x)
        
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total

def main():
    set_seed()
    print(f"Using device: {device}")

    train_set = datasets.CIFAR10("data", train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    model = ViT(image_size=32, patch_size=4, dim=128, depth=6, heads=4, num_classes=10).to(device)
    opt = Optimizer(model, torch.optim.AdamW, lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=epochs)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        start = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        acc = evaluate(model, test_loader)
        print(f"epoch {epoch + 1}/{epochs} test acc {acc:.4f} time {time.time() - start:.1f}s")

if __name__ == "__main__":
    main()
