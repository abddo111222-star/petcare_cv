import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse, HTMLResponse
import json
import cv2
import numpy as np

# ------------------------- إعداد الجهاز -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------- قراءة الـ classes ديناميكي -------------------------
with open("classes.json", "r") as f:
    classes = json.load(f)["classes"]

# ------------------------- تحميل الموديل -------------------------
model = models.resnet50(weights=None)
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

# ------------------------- Auto-Crop Function -------------------------
def auto_crop(pil_img):
    img = np.array(pil_img)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return pil_img

    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)

    cropped = img[y:y+h, x:x+w]
    cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cropped)

# ------------------------- FastAPI -------------------------
app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <h2>🐶 رفع صورة الحيوان</h2>
    <form action="/predict" enctype="multipart/form-data" method="post">
      النوع المتوقع: <input name="user_type" required/>
      <br><br>
      اختر صورة: <input type="file" name="file" required/>
      <br><br>
      <button type="submit">تحقق</button>
    </form>
    """

@app.post("/predict")
async def predict(file: UploadFile, user_type: str = Form(...)):
    try:
        # 1) Load image
        img = Image.open(file.file).convert("RGB")

        # 2) Auto-Crop
        cropped_img = auto_crop(img)

        # 3) Transform
        tens = transform(cropped_img).unsqueeze(0).to(device)

        # 4) Prediction
        with torch.no_grad():
            out = model(tens)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]

        threshold = 0.6

        # ------------------------- RULE 1: لو اليوزر دخل human → False -------------------------
        if user_type.lower() == "human":
            return JSONResponse({
                "user_input": user_type,
                "probability": 0.0,
                "status": "False",
                # "threshold": threshold
            })

        # ------------------------- باقي الأنواع -------------------------
        prob_user_class = 0.0
        for idx, cls in enumerate(classes):
            if cls.lower() == user_type.lower():
                prob_user_class = float(probs[idx])
                break

        status = "True" if prob_user_class >= threshold else "False"

        return JSONResponse({
            "user_input": user_type,
            "probability": prob_user_class,
            "status": status,
            # "threshold": threshold
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("model_service:app", host="127.0.0.1", port=8000, reload=True)
# uvicorn model_service:app --reload
