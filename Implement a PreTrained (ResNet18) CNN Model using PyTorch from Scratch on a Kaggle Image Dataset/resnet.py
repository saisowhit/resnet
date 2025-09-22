import os
from time import time
from tqdm import tqdm
import numpy
import torch
from torch.nn import  Linear,CrossEntropyLoss
from torch.optim import Adam
from torch.utils.data import DataLoader
import torchvision
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18
from torchvision.transforms import transforms
## device
import numpy as np
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

tfm=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(degrees=10),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
## Create Dataset
TRAIN_ROOT=r"C:\Users\prativadis\OneDrive - TESSCO Technologies\Desktop\diffusion_process\is that santa/train"
TEST_ROOT=r"C:\Users\prativadis\OneDrive - TESSCO Technologies\Desktop\diffusion_process\is that santa/test"
train_ds=ImageFolder(TRAIN_ROOT,transform=tfm)
test_ds=ImageFolder(TEST_ROOT,transform=tfm)
## Length of Train and Test Daataset
len_train=len(train_ds)
len_test=len(test_ds)
len_train,len_test
## data loader
train_loader=DataLoader(train_ds,batch_size=30,shuffle=True)
test_loader=DataLoader(train_ds,batch_size=30,shuffle=True)
## step 3: Build Model, Optimizer,and Loss FUnction
## Model
model=resnet18(pretrained=True)
## Replace output of Fully Connected Layer
model.fc=Linear(in_features=512,out_features=2)
model=model.to(device)
## optimizer
optimizers=Adam(model.parameters(), lr=3e-4)
## lOSS Function
loss_fn = CrossEntropyLoss()
outputs = model(xtrain)
loss = loss_fn(outputs, ytrain)
## step4: Train and Evaluate the Model
for epoch in range(3):
    tr_acc = 0
    test_acc = 0
    model.train()

    with tqdm(train_loader, unit="batch") as tepoch:
        for xtrain, ytrain in tepoch:
            optimizers.zero_grad()
            
            # Move data to device
            x_train = xtrain.to(device)
            y_train = ytrain.to(device)
            
            # Forward pass
            outputs = model(x_train)
            
            # Compute loss (don't overwrite loss_fn!)
            loss = loss_fn(outputs, y_train)
            
            # Backpropagation
            loss.backward()
            optimizers.step()

for x,y in train_loader:
    x,y
    break
x.shape,y.shape
x=x.to(device)
yprob=model(x.float())
yprob
torch.max(yprob,1).indices
yprob=yprob.cpu()
ypred=torch.max(yprob,1).indices
y==ypred
torch.sum(y==ypred)
## Model performance on Samples
sample_1='is that santa/test/santa/283.santa.jpg'
sample_2='is that santa/test/santa/474.santa.jpg'
sample_3='is that santa/test/not-a-santa/58.not-a-santa.jpg'
sample_4='is that santa/test/not-a-santa/340.not-a-santa.jpg'
sample_list=[sample_1,sample_2,sample_3,sample_4]
from PIL import Image
img=Image.open(r'C:\Users\prativadis\OneDrive - TESSCO Technologies\Desktop\Implement a PreTrained (ResNet18) CNN Model using PyTorch from Scratch on a Kaggle Image Dataset\santa.jpeg')
resized_img = img.resize((224, 224))  

# Display
display(resized_img)
tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # Converts PIL [H, W, C] -> Tensor [C, H, W]
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])
img = Image.open(sample_1)

# Apply transforms directly on the PIL image
img_tensor = tfm_2(img)

print(type(img_tensor))
img_tensor.shape ## to get the size
# Assuming img_tensor came from transforms
img_tensor = img_tensor.unsqueeze(0).to(device=device, dtype=torch.float)     
img_tensor = img_tensor.float().to(device)   
with torch.no_grad():
    pred_prob = model(img_tensor)
    pred = torch.max(pred_prob, 1).indices.item()

if pred == 0:
    print(f"Model Prediction {pred}, hence a Santa")
else:
    print(f"Model Prediction {pred}, hence not a Santa")

print(pred)
