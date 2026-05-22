from fastapi import FastAPI
from pydantic import BaseModel
from model import load_model,predict
app=FastAPI()
model,vectorizer=load_model()

class Input(BaseModel):
    input:str

@app.post("/predict")
def predict_function(inp:Input):
    output=predict(inp.input,model,vectorizer)
    if output[0]==1:
        out="Good review!"
    else:
        out="Bad review:("

    return f"My  prediction is {out}"
