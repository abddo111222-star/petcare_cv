import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
import json

# ------------------------- إعداد الجهاز -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------- قراءة الـ classes من JSON -------------------------
with open("classes.json", "r") as f:
    classes = json.load(f)["classes"]  # الآن len(classes) = 28

# ------------------------- تحميل الموديل -------------------------
model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(classes))
)
model.load_state_dict(torch.load("animal_model_best_loss.pth", map_location=device))
model.to(device)
model.eval()

# ------------------------- Transform للصور -------------------------
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ------------------------- FastAPI -------------------------
app = FastAPI()

@app.get("/")
def home():
    return {"message": "Animal Classification Model API"}

@app.post("/predict")
async def predict(file: UploadFile, user_type: str = Form(...)):
    # فتح الصورة وتحويلها
    img = Image.open(file.file).convert("RGB")
    tens = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tens)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]

    # Threshold
    threshold = 0.4
    prob_user_class = 0.0
    for idx, cls in enumerate(classes):
        if cls.lower() == user_type.lower():
            prob_user_class = float(probs[idx])
            break

    accepted = prob_user_class >= threshold

    return JSONResponse({
        "user_input": user_type,
        "probability": prob_user_class,
        "accepted": accepted,
        "threshold": threshold
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("model_service:app", host="127.0.0.1", port=8000, reload=True)
