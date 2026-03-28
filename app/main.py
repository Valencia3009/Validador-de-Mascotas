from io import BytesIO

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import torch
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

app = FastAPI(title="Pet Image Validator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)
model.eval()
model.to(device)

preprocess = weights.transforms()

DOG_RANGE = range(151, 269)
CAT_RANGE = range(281, 286)


def classify_pet_image(image_bytes: bytes):
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="La imagen no se pudo abrir correctamente."
        )

    tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probs, dim=1)

    idx = predicted_idx.item()
    conf = confidence.item()

    if idx in DOG_RANGE:
        label = "dog"
    elif idx in CAT_RANGE:
        label = "cat"
    else:
        label = "other"

    return {
        "label": label,
        "confidence": round(conf, 4),
        "imagenet_index": idx,
    }


@app.get("/")
def root():
    return {"message": "Pet Image Validator activo"}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/validate-pet-image")
async def validate_pet_image(
    file: UploadFile = File(...),
    expected_type: str = Form(...)
):
    expected_type_raw = expected_type
    expected_type = expected_type.strip().lower()

    if expected_type not in {"dog", "cat"}:
        raise HTTPException(
            status_code=400,
            detail="expected_type debe ser 'dog' o 'cat'."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="El archivo subido no parece ser una imagen."
        )

    image_bytes = await file.read()
    result = classify_pet_image(image_bytes)

    predicted_raw = result["label"]
    predicted = str(predicted_raw).strip().lower()
    confidence = float(result["confidence"])

    STRONG_THRESHOLD = 0.30
    SOFT_THRESHOLD = 0.20

    matches = predicted == expected_type

    if matches:
        if confidence >= STRONG_THRESHOLD:
            decision = "accept"
            message = f"La imagen parece ser '{predicted}' y coincide con '{expected_type}'."
        elif confidence >= SOFT_THRESHOLD:
            decision = "warning"
            message = (
                f"La imagen parece ser '{predicted}' y coincide con '{expected_type}', "
                f"pero con confianza media ({confidence:.3f})."
            )
        else:
            decision = "reject"
            message = (
                f"La imagen parece ser '{predicted}' y coincide con '{expected_type}', "
                f"pero la confianza es baja ({confidence:.3f})."
            )
    else:
        decision = "reject"
        if predicted == "other":
            message = "La imagen no parece corresponder a un perro o gato."
        else:
            message = f"La imagen parece ser '{predicted}' y no '{expected_type}'."

    return {
        "ok": True,
        "expected_type": expected_type,
        "expected_type_raw": expected_type_raw,
        "predicted_type": predicted,
        "predicted_type_raw": predicted_raw,
        "confidence": confidence,
        "decision": decision,
        "message": message,
        "imagenet_index": result["imagenet_index"],
        "debug": {
            "matches": matches,
            "expected_repr": repr(expected_type),
            "predicted_repr": repr(predicted),
            "strong_threshold": STRONG_THRESHOLD,
            "soft_threshold": SOFT_THRESHOLD,
        },
    }