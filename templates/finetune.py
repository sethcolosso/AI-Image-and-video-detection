import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from timm import create_model
import mysql.connector
import os

# Database config
db_config = {
    'user': 'root',
    'password': '',
    'host': '127.0.0.1',
    'database': 'ai_detector_db'
}

# Custom dataset for feedback images
class FeedbackDataset(Dataset):
    def __init__(self):
        self.image_paths = []
        self.labels = []
        conn = mysql.connector.connect(**db_config)
        cursor = conn.cursor()
        cursor.execute("SELECT filename, corrected_label FROM feedback")
        for filename, label in cursor.fetchall():
            filepath = os.path.join('Uploads', filename)
            if os.path.exists(filepath):
                self.image_paths.append(filepath)
                self.labels.append(0 if label == 'AI-Generated' else 1)
        cursor.close()
        conn.close()
        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return image, label

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_model('resnet50', pretrained=False, num_classes=2)
model.load_state_dict(torch.load('ai_detector.pth', map_location=device))
model.to(device)

# Fine-tuning setup
dataset = FeedbackDataset()
if len(dataset) == 0:
    print("No feedback data available")
    exit()
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

# Fine-tune for 3 epochs
model.train()
for epoch in range(3):
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# Save updated model
torch.save(model.state_dict(), 'ai_detector_updated.pth')
print("Model fine-tuned and saved as ai_detector_updated.pth")