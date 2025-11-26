#pip install fastapi uvicorn torch torchvision facenet-pytorch pillow numpy
#pip install python-multipart pydantic
#uvicorn main:app --reload
#http://127.0.0.1:8000/docs
 #SAMPLE 
 {
  "verification_result": "SAME PERSON",
  "similarity_score": 0.82,
  "image1": {
    "num_faces": 1,
    "bounding_boxes": [[120.4, 90.2, 260.7, 230.1]],
    "detection_probs": [0.99]
  },
  "image2": {
    "num_faces": 1,
    "bounding_boxes": [[115.8, 95.1, 265.5, 235.9]],
    "detection_probs": [0.98]
  },
  "threshold_used": 0.7,
  "model": "FaceNet (InceptionResnetV1, vggface2)"
}
