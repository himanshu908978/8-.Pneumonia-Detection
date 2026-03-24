# THIS CODE IS WRITTEN IN GOOGLE COLAB AND MODEL TRAINED IN THE GOOGLE COLAB NOTEBOOK AND DATASET IN IN GOOGLE DRIVE


'''
# IMPORT LIBRARIES
import os
import argparse
import copy
import time
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets,transforms,models

from sklearn.metrics import f1_score,accuracy_score,precision_score,recall_score,confusion_matrix


# ----------------
# UTILITIES
# ----------------

data_path = "/content/drive/MyDrive/chest_xray"

# Har run me same output mile --- randomness control karta hai
def set_seed(seed = 42):
  import random
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# tensors image ko wapis normal photo me convert karta hai.
def imshow_tensor(img_tensor,title = None):
  img = img_tensor.cpu().numpy().transpose((1,2,0)) #Tensor → NumPy array

  mean = np.array([0.485,0.456,0.406])
  std = np.array([0.229,0.224,0.225])

  # IMG_NORMALIZED = (img_original - mean) / std

  img = std*img + mean # unnormalize
  img = np.clip(img,0,1) # Har pixel value ko 0-1 ke beech clip kara
  plt.imshow(img) # Display image
  if title:
    plt.title(title)
  plt.axis('off')


# ----------------
# MODEL TRANSFER LEARNING
# ----------------


# Ye function DenseNet ko pneumonia detection ke liye tailor-made classifier me convert karta hai.
def get_model(num_classes = 2,pretrained = True,feature_extract = False):

  #DenseNet121 transfer learning
  model = models.densenet121(pretrained = pretrained)
  if feature_extract:
    for param in model.parameters():
      param.requires_grad = False

  #Replace Classifier
  num_filter = model.classifier.in_features # model ki last layer ke input ka size kitna hai yeh pata lagana.
  model.classifier = nn.Linear(num_filter,num_classes) # # model.classifier ya model ki last layer ki jagah hamari given layer laga do
  return model


# ----------------
# TRAINING & EVALUATION
# ----------------


def train_model(model,dataloaders,criterion,optimizer,scheduler = None,num_epochs = 10,device = 'cpu',patience = 5,save_path = '/content/drive/MyDrive/Model_save/best_model.pth'):
  since = time.time()
  best_model_wts = copy.deepcopy(model.state_dict())
  best_f1 = 0.0
  epochs_no_improve = 0

  history = {'train_loss':[],'val_loss':[],'train_f1':[],'val_f1':[]}

  for epoch in range(num_epochs):
    print('-'*20)
    print(f'Epochs {epoch+1}/{num_epochs}')

    # Each epoch has a training and a validation phase
    for phase in ['train','val']:
      if phase == 'train':
        model.train()
      else:
        model.eval()

      running_loss = 0.0
      y_true = []
      y_pred = []

      for inputs,labels in dataloaders[phase]:
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        with torch.set_grad_enabled(phase == 'train'):
          output = model(inputs)
          loss = criterion(output,labels)
          _,preds = torch.max(output,1) # Max logit value wali class predict hoti hai.

          if phase == 'train': # Backprop only in training
            loss.backward()
            optimizer.step()
          running_loss += loss.item()*inputs.size(0) # Loss × batch_size add hota hai.

          # Predictions store for metrics
          y_true.extend(labels.detach().cpu().numpy().tolist())
          y_pred.extend(preds.detach().cpu().numpy().tolist())

      # Epoch Loss & Metrics
      epoch_loss = running_loss / len(dataloaders[phase].dataset)
      epoch_acc = accuracy_score(y_true,y_pred)
      epoch_prec = precision_score(y_true,y_pred,zero_division = 0)
      epoch_rec = recall_score(y_true,y_pred,zero_division = 0)
      epoch_f1 = f1_score(y_true,y_pred,zero_division =0)

      print(f'{phase} Loss : {epoch_loss:.4f} Acc : {epoch_acc:.4f} F1 : {epoch_f1:.4f}(Precision {epoch_prec:.4f} Recall {epoch_rec:.4f})')

      # SAVE METRICS
      # History Save
      if phase == 'train':
        history['train_loss'].append(epoch_loss)
        history['train_f1'].append(epoch_f1)
      else:
        history['val_loss'].append(epoch_loss)
        history['val_f1'].append(epoch_f1)

      # DEEP COPY THE MODEL
      if phase == 'val':
        if epoch_f1 > best_f1:
          best_f1 = epoch_f1
          best_model_wts = copy.deepcopy(model.state_dict())
          torch.save({'model_state_dict' : best_model_wts, 'Epoch' : epoch+1, 'f1' : best_f1},save_path)
          print(f'--> Saved new best model (F1 = {best_f1:.4f}) to {save_path}')
          epochs_no_improve = 0

        else:
          epochs_no_improve += 1

    if scheduler is not None:
      scheduler.step()

    # EARLY STOPPING
    if epochs_no_improve >= patience:
      print(f'Early stopping : no improvement for {patience} epochs')
      break

  # Training time calculate
  time_elapsed = time.time() - since
  print(f'Training complete in {time_elapsed//60:.0f}m {time_elapsed%60:.0f}')
  print(f'Best val F1 : {best_f1:.4f}')

  # Return values
  model.load_state_dict(best_model_wts)

  # model = ye wo model hota hai jiska Validation F1 sabse best tha
  # history = wahi history variable jisme dictionary store thi train_loss,train_f1,val_loss and val_f1 ki values
  return model, history


# ----------------
# DATALOADERS
# ----------------


def make_dataloaders(data_dir, batch_size = 16,input_size = 224, num_workers = 4):
  data_dir = Path(data_dir)
  train_dir = data_dir/'train'
  val_dir = data_dir/'val'
  test_dir = data_dir/'test'

  # TRANSFORMS
  train_tf = transforms.Compose([
      transforms.RandomResizedCrop(input_size),
      transforms.RandomHorizontalFlip(),
      transforms.RandomRotation(10),
      transforms.ColorJitter(brightness = 0.1, contrast = 0.1),
      transforms.ToTensor(),
      transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
  ])

  val_tf = transforms.Compose([
      transforms.Resize(int(input_size*1.14)),
      transforms.CenterCrop(input_size),
      transforms.ToTensor(),
      transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
  ])

  image_datasets = {
      'train': datasets.ImageFolder(str(train_dir),transform = train_tf),
      'val': datasets.ImageFolder(str(val_dir),transform = val_tf),
      'test': datasets.ImageFolder(str(test_dir),transform = val_tf)
  }

  dataloaders = {
      x : DataLoader(image_datasets[x],batch_size = batch_size, shuffle = (x=='train'),num_workers = num_workers,pin_memory=True)
      for x in ['train','val','test']
      }
  class_names = image_datasets['train'].classes
  print('Classes : ',class_names) # kyu ,taki hum dekh sake ki image_dataset ne jo data liya hai usme classes kya hai aur kaise assign hai ,helpful for prediction
  return dataloaders, image_datasets


# -------------------------
# Evaluation on test set
# -------------------------


def evaluate_model(model,dataloader,device = 'cpu'):
  model.eval()
  y_true = []
  y_pred = []
  probs = []

  with torch.no_grad():
    for inputs, labels in dataloader:
      inputs = inputs.to(device)
      labels = labels.to(device)
      outputs = model(inputs)
      soft = torch.softmax(outputs, dim = 1)
      _, preds = torch.max(outputs,1) # torch max do values return karta hai,so _ means first value ek tarike se ignore kar do aur second wali pred variable me store kar lo,aur hume 1st return values nahi chahyiye hame is case me 2nd indices chahyiye.

      # or preds = torch.max(output,1)[1] actually torch.max do chizen return karta hai values and indicies so we used [1] = indices for comparison
      y_true.extend(labels.cpu().numpy().tolist())
      y_pred.extend(preds.cpu().numpy().tolist())
      probs.extend(soft[:,1].cpu().numpy().tolist())

    acc = accuracy_score(y_true,y_pred)
    prec = precision_score(y_true,y_pred,zero_division = 0)
    rec = recall_score(y_true,y_pred,zero_division = 0)
    f1 = f1_score(y_true,y_pred,zero_division = 0)
    cm = confusion_matrix(y_true,y_pred)

    return {'accuracy': acc, 'precision' : prec, 'recall' : rec, 'f1' : f1, 'confusion_matrix' : cm, 'probs' : probs, 'y_true' : y_true, 'y_pred' : y_pred}


# -------------------------
# Inference for single image
# -------------------------


def predict_image(model,img_path,device = 'cpu', input_size = 224):
  model.eval()
  tf = transforms.Compose([
      transforms.Resize(int(input_size * 1.14)),
      transforms.CenterCrop(input_size),
      transforms.ToTensor(),
      transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
  ])
  img = Image.open(img_path).convert('RGB')
  inp = tf(img).unsqueeze(0).to(device)
  with torch.no_grad():
    out = model(inp)
    prob = torch.softmax(out,dim = 1)[0]
    cls = torch.argmax(prob).item()
  return cls,prob.cpu().numpy()


# -------------------------
# Simple Grad-CAM
# -------------------------


def grad_cam(model, input_tensor, target_layer_name = 'features.denseblock4',device = 'cpu'):
  # THIS IS A SIMPLE APPROACH THAT WORKS FOR DENSENET FEATURE NAMING

  model.eval()
  input_tensor = input_tensor.to(device)

  # HOOK TO CAPTURE ACTIVATION AND GRADIENTS
  activations = {}
  gradients = {}

  def forward_hook(module,inp,out):
    activations['value'] = out.detach()

  def backward_hook(module,grad_in,grad_out):
    gradients['value'] = grad_out[0].detach()

  # FIND LAYER BY NAME
  target_module = dict(model.named_modules()).get(target_layer_name,None)

  if target_module is None:
    print('Target layer not Found for grad-cam. Returning None')
    return None

  handle_f = target_module.register_forward_hook(forward_hook)
  handle_b = target_module.register_backward_hook(backward_hook)

  # FORWARD
  out = model(input_tensor)
  pred_class = out.argmax(dim = 1)
  score = out[0, pred_class]

  model.zero_grad()
  score.backward(retain_graph = True)

  act = activations['value'][0] # C x H x W
  grad = gradients['value'][0] # C x H x W
  weights = torch.mean(grad.view(grad.size(0),-1),dim = 1) #C
  cam = torch.zeros(act.shape[1:], dtype = torch.float32).to(device)
  for i, w in enumerate(weights):
    cam += w * act[i]

  cam = torch.relu(cam)
  cam = cam - cam.min()
  cam = cam / (cam.max() + 1e-9)
  cam = cam.cpu().numpy()

  handle_f.remove()
  handle_b.remove()

  return cam, pred_class.item()


# -------------------------
# Main
# -------------------------


def main(args):
  set_seed(42)
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  print('Device : ',device)

  dataloaders, datasets_obj = make_dataloaders(args.data_dir, batch_size = args.batch_size,input_size = args.input_size,num_workers = args.num_workers)

  model = get_model(num_classes = 2,pretrained = True, feature_extract = False)
  model = model.to(device)

  # COMPUTE CLASS WEIGHTS(train set)
  targets = [label for _, label in datasets_obj['train'].imgs]

  # IN IMAGEFOLDER, .imgs IS LIST OF (PATH< CLASS_INDEX)
  labels = [label for _, label in datasets_obj['train'].imgs]

  counts = np.bincount(labels)
  print('Class Counts (train) : ',counts)
  class_weights = torch.tensor([counts.sum()/(len(counts)*c) if c>0 else 1.0 for c in counts],dtype = torch.float32)
  class_weights = class_weights.to(device)

  criterion = nn.CrossEntropyLoss(weight = class_weights)

  optimizer = optim.Adam(model.parameters(),lr = args.lr)
  scheduler = optim.lr_scheduler.StepLR(optimizer, step_size = 5, gamma = 0.1)

  best_path = args.output_model if args.output_model else 'best_model.pth'
  model, history = train_model(model,dataloaders,criterion,optimizer,scheduler = scheduler, num_epochs = args.epochs,device = device, patience = args.patience, save_path = best_path)

  print('Evaluating on test set...')
  test_metrics = evaluate_model(model,dataloaders['test'],device = device)
  print('Test metrics : ')
  print(test_metrics)

  # SAVE FINAL MODEL
  final_path = args.final_model if args.final_model else 'final_model.pth'
  torch.save({'model_state_dict':model.state_dict()},final_path)
  print('Saved final model to',final_path)

  return model,dataloaders



class Args:
  data_dir = data_path
  epochs = 10
  batch_size = 16
  input_size = 224
  lr = 1e-4
  num_workers = 2
  patience = 4
  output_model = "/content/drive/MyDrive/Model_save/best_model.pth"
  final_model = "/content/drive/MyDrive/Model_save/final_model.pth"


args = Args()

model, dataloaders = main(args)

metrics = evaluate_model(model, dataloaders['test'])
metrics
'''