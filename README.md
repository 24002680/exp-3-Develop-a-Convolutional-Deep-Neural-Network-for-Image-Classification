# exp-3-Develop-a-Convolutional-Deep-Neural-Network-for-Image-Classification
Developing a Neural Network Regression Model

AIM

To develop a neural network regression model for the given dataset.

THEORY

Explain the problem statement

Neural Network Model

<img width="1300" height="657" alt="592019689-444036a9-a81a-42fa-b699-0d6e2cd630c1" src="https://github.com/user-attachments/assets/87e5a6fe-b9da-4c73-8000-3fb347c9a6a2" />


DESIGN STEPS

STEP 1:

Create your dataset in a Google sheet with one numeric input and one numeric output.

STEP 2:

Split the dataset into training and testing

STEP 3

Create MinMaxScalar objects ,fit the model and transform the data.

STEP 4

Build the Neural Network Model and compile the model.

STEP 5:

Train the model with the training data.

STEP 6:

Plot the performance plot

STEP 7:

Evaluate the model with the testing data.

STEP 8:

Use the trained model to predict for a new input value .

PROGRAM

    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchvision
    import torchvision.transforms as transforms
    from torch.utils.data import DataLoader
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import confusion_matrix, classification_report
    import seaborn as sns

    ## Step 1: Load and Preprocess Data
    # Define transformations for images
    transform = transforms.Compose([
        transforms.ToTensor(),          # Convert images to tensors
        transforms.Normalize((0.5,), (0.5,))  # Normalize images
    ])


    # Load Fashion-MNIST dataset
    train_dataset = torchvision.datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)
    test_dataset = torchvision.datasets.FashionMNIST(root="./data", train=False, transform=transform, download=True)



    # Get the shape of the first image in the training dataset
    image, label = train_dataset[0]
    print(image.shape)
    print(len(train_dataset))



    # Get the shape of the first image in the test dataset
    image, label = test_dataset[0]
    print(image.shape)
    print(len(test_dataset))
    
    
    <img width="278" height="48" alt="image" src="https://github.com/user-attachments/assets/ccf5c8d7-b02b-4a02-9872-e3226fee594d" />


    # Create DataLoader for batch processing
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)



    class CNNClassifier(nn.Module):
        def __init__(self):
            super(CNNClassifier, self).__init__()
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
            self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.fc1 = nn.Linear(128 * 3 * 3, 128)
            self.fc2 = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, 10)
    
        def forward(self, x):
    
            x = self.pool(torch.relu(self.conv1(x)))
            x = self.pool(torch.relu(self.conv2(x)))
            x = self.pool(torch.relu(self.conv3(x)))
    
            x = x.view(x.size(0), -1)
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x
    


    from torchsummary import summary
    
    # Initialize model
    model = CNNClassifier()
    
    # Move model to GPU if available
    if torch.cuda.is_available():
        device = torch.device("cuda")
        model.to(device)
    
    # Print model summary
    print('Name:GUNASUNDARI B')
    print('Register Number: 212224040093')
    summary(model, input_size=(1, 28, 28))


```python
    # Initialize model, loss function, and optimizer
    model =CNNClassifier()
    criterion =nn.CrossEntropyLoss()
    optimizer =optim.Adam(model.parameters(),lr=0.001)




    ## Step 3: Train the Model
    def train_model(model, train_loader, num_epochs=3):
      for epoch in range(num_epochs):
            model.train()
            running_loss=0.0
            for images,labels in train_loader:
              optimizer.zero_grad()
              outputs=model(images)
              loss=criterion(outputs,labels)
              loss.backward()
              optimizer.step()
              running_loss+=loss.item()
    
    
    
            print('Name:Gunasundari B')
            print('Register Number:212224040093')
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}')



# Train the model
train_model(model, train_loader)

## Step 4: Test the Model
def test_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total
    print('Name:Gunasundari B')
    print('Register Number:212224040093')
    print(f'Test Accuracy: {accuracy:.4f}')

    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    print('Name:Gunasundari B')
    print('Register Number:212224040093')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=test_dataset.classes, yticklabels=test_dataset.classes)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.show()

    # Print classification report
    print('Name:Gunasundari B')
    print('Register Number:212224040093')
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=test_dataset.classes))

# Evaluate the model
test_model(model, test_loader)

## Step 5: Predict on a Single Image
import matplotlib.pyplot as plt
def predict_image(model, image_index, dataset):
    model.eval()
    image, label = dataset[image_index]
    with torch.no_grad():
        output = model(image.unsqueeze(0))  # Add batch dimension
        _, predicted = torch.max(output, 1)
    class_names = dataset.classes

    # Display the image
    print('Name:        ')
    print('Register Number:       ')
    plt.imshow(image.squeeze(), cmap="gray")
    plt.title(f'Actual: {class_names[label]}\nPredicted: {class_names[predicted.item()]}')
    plt.axis("off")
    plt.show()
    print(f'Actual: {class_names[label]}, Predicted: {class_names[predicted.item()]}')


# Example Prediction
predict_image(model, image_index=80, dataset=test_dataset)
```


## OUTPUT:

Training Loss per Epoch


<img width="332" height="117" alt="Screenshot 2026-05-14 124558" src="https://github.com/user-attachments/assets/ccd703d9-c17f-4980-b5d1-794abba4fc73" />

Confusion Matrix
<img width="930" height="861" alt="Screenshot 2026-05-14 124605" src="https://github.com/user-attachments/assets/8af2a0eb-ac23-44b7-9895-ecf5da33b23c" />

Classification Report   
<img width="725" height="464" alt="Screenshot 2026-05-14 124610" src="https://github.com/user-attachments/assets/ffd735ca-6a19-4d0c-9f25-cf9ac1e22bf0" />



<img width="666" height="716" alt="Screenshot 2026-05-14 124636" src="https://github.com/user-attachments/assets/7fdf4732-af76-4acd-babc-7b351f08e443" />


RESULT

Thus, a neural network regression model was successfully developed and trained using PyTorch.

