from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import numpy as np
import torch
import io



#  initialize FastAPI app

app = FastAPI(
    title="Face Verification API (FaceNet)",
    description="Verifying whether the  two face images belong to the same person or not by  using FaceNet embeddings.",
    version="1.0.0",
)


# 2.initialize device and  models

device = torch.device("cpu")  

# MTCNN for face detection & alignment
mtcnn = MTCNN(image_size=165, margin=25, keep_all=True, device=device)

# InceptionResnetV1 for face embeddings
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)



# 3. Helper:- read uploaded image into PIL Image (RGB---> Red,Green,Green)

def read_img(file: UploadFile) -> Image.Image:
    image_bytes = file.file.read()
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB")  # ensure 3 channels
        return img
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file")



# 4. Helper: detect faces & get boxes + embeddings

def get_face_embeddings(img: Image.Image):
    """
    Returns:
        boxes_list: list of [x1, y1, x2, y2]
        embeddings: tensor of shape (N, 512) for N faces
        probs: list of detection probabilities
    """
    # Detect bounding boxes and probabilities
    boxes, probs = mtcnn.detect(img)

    if boxes is None or len(boxes) == 0:
        return [], None, []

 
    # mtcnn.extract returns: tensor (N, 3, 160, 160)
    face_tensors = mtcnn.extract(img, boxes, None)  

    # Move to device & get embeddings
    with torch.no_grad():
        face_tensors = face_tensors.to(device)
        embeddings = resnet(face_tensors) 

    boxes_list = boxes.tolist()
    probs_list = probs.tolist()

    return boxes_list, embeddings, probs_list




def get_main_face_embeddings(img: Image.Image):
    boxes, embeddings, probs = get_face_embeddings(img)

    if embeddings is None or len(boxes) == 0:
        return None, [], []

    
    probs_np = np.array(probs)
    best_idx = int(probs_np.argmax())

    best_embgs = embeddings[best_idx]  # (512,)
    # normalize for cosine similarity
    best_emb_norm = best_emb / best_embgs.norm(p=2)

    return best_emb_norm, boxes, probs



# 6. Helper: compute cosine similarity

def cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    # emb1, emb2 are normalized; cosine similarity = dot product
    sim = torch.dot(emb1, emb2).item()
    return float(sim)



# 7. API endpoint: /verify-faces

@app.post("/verify-faces")
async def verify_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
):
   
    valid_types = {"image/jpeg", "image/png", "image/jpg"}
    if image1.content_type not in valid_types:
        raise HTTPException(status_code=400, detail="image1 must be JPEG or PNG")
    if image2.content_type not in valid_types:
        raise HTTPException(status_code=400, detail="image2 must be JPEG or PNG")

    # Read images
    img1 = read_img(image1)
    img2 = read_img(image2)

    # Get main face embedding and all boxes for each image
    emb1, boxes1, probs1 = get_main_face_embeddings(img1)
    emb2, boxes2, probs2 = get_main_face_embeddings(img2)

    if emb1 is None:
        raise HTTPException(status_code=400, detail="No face detected in image1")
    if emb2 is None:
        raise HTTPException(status_code=400, detail="No face detected in image2")

    # Compute similarity
    similarity = cosine_similarity(emb1, emb2)

    # Threshold for same / different (can be tuned)
    THRESHOLD = 0.7  # typical FaceNet threshold range ~0.6–0.8

    if similarity >= THRESHOLD:
        result = "SAME PERSON"
    else:
        result = "DIFFERENT PERSONS"

    response_data = {
        "verification_result": result,
        "similarity_score": similarity,
        "image1": {
            "num_faces": len(boxes1),
            "bounding_boxes": boxes1,  # list of [x1, y1, x2, y2]
            "detection_probs": probs1,
        },
        "image2": {
            "num_faces": len(boxes2),
            "bounding_boxes": boxes2,
            "detection_probs": probs2,
        },
        "threshold_used": THRESHOLD,
        "model": "FaceNet (InceptionResnetV1, vggface2)",
    }

    return JSONResponse(content=response_data)