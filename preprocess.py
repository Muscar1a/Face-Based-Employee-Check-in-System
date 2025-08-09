import pandas as pd
import os
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image
import numpy as np
from torchvision import transforms
import faiss
from tqdm import tqdm 

dataset_path = "./Dataset"
image_paths = []
labels = []
for filename in os.listdir(dataset_path):
    if filename.endswith(('.jpg', '.JPG', '.png', 'jpeg')):
        image_paths.append(os.path.join(dataset_path, filename))
        file_name = filename.split('.')[0]
        label = file_name[7:]
        labels.append(label)
        
df = pd.DataFrame({'image_path': image_paths, 'label': labels})

face_recognition_model = InceptionResnetV1(pretrained='vggface2').eval()

transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

def extract_feature(image_path, model):
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        features = model(img_tensor)
    return features.squeeze().numpy()

VECTOR_DIM = 512
index = faiss.IndexFlatIP(VECTOR_DIM)
label_map = []

for idx, row in tqdm(df.iterrows(), total=len(df)):
    features = extract_feature(row['image_path'], face_recognition_model)
    index.add(np.array([features]))
    label_map.append(row['label'])
    
faiss.write_index(index, "facenet_features.index")
np.save("facenet_label_map.npy", np.array(label_map))
