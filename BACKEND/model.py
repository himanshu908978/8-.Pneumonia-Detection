import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms,models
from pathlib import Path

model = models.densenet121(weights = None)
for param in model.parameters():
    param.requires_grad = False
num_filter = model.classifier.in_features
model.classifier = nn.Linear(num_filter,2)

Base_dir = Path(__file__).resolve().parent.parent
state_dict = torch.load(Base_dir/"MODEL"/"best_model.pth",map_location="cpu")
model.load_state_dict(state_dict["model_state_dict"])


def inference(img):
    model.eval()
    transform = transforms.Compose([
      transforms.Resize(256),
      transforms.CenterCrop(224),
      transforms.ToTensor(),
      transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
      ])
    img_inp = transform(Image.open(img).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        output = model(img_inp)
        probabilities = torch.softmax(output,dim = 1)
        pred_class = torch.argmax(probabilities,dim=1)
        conf = probabilities[0][pred_class]
    
    return pred_class,conf