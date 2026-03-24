from fastapi import FastAPI, UploadFile,File
from fastapi.middleware.cors import CORSMiddleware
from model import inference
import os

labels = ["NORMAL","PNEUMONIA"]

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_methods = ["*"],
    allow_credentials = True,
    allow_origins = ["*"],
    allow_headers = ["*"]
)


@app.post("/pneumonia_classifier")
async def classifier(data:UploadFile = File(...)):
    file_location = f"temp_{data.filename}"

    with open(file_location,"wb") as buffer:
        buffer.write(await data.read())

    pred_class ,conf = inference(file_location)
    pred_class = pred_class.item()
    conf = round(conf.item(),4)
    os.remove(file_location)

    return{
        "pred_label":labels[pred_class],
        "conf":conf*100
    }