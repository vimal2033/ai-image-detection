import torch
import torchvision
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model load
model = torchvision.models.resnet18()
model.fc = torch.nn.Linear(512,2)

model.load_state_dict(torch.load("models/final_model.pth", map_location=device))

model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

classes = ["Fake","Real"]

def predict(image_path):

    img = Image.open(image_path).convert("RGB")

    img = transform(img)

    img = img.unsqueeze(0)

    img = img.to(device)

    with torch.no_grad():

        output = model(img)

        probs = F.softmax(output, dim=1)

        confidence, pred = torch.max(probs,1)

    prediction = classes[pred.item()]

    confidence = confidence.item() * 100

    return prediction, round(confidence,2)