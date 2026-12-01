import joblib
import pandas as pd 
from fastapi import FastAPI,HTTPException ,UploadFile ,File
from pydantic import BaseModel,Field
import io
from fastapi.responses import StreamingResponse



app= FastAPI()

model = joblib.load("housemodeljoblibe.joblib")
features = joblib.load("house_features.joblib")

# input schema 
class housefeatures(BaseModel):
    MedInc: float = Field(gt=0, description="median income of neighborhood (in $10,000s)") # always greater than = gt
    HouseAge: float = Field(gt=0, description="median house age in years")
    AveRooms: float = Field(gt=0, description="average number of rooms per household")
    AveBedrms: float = Field(gt=0, description="average number of bedrooms per household")
    Population: float = Field(gt=0, description="block group population")
    AveOccup: float = Field(gt=0, description="average number of household members")
    Latitude: float = Field(ge=-90, le=90, description="block group latitude")
    Longitude: float = Field(ge=-180, le=180, description="block group longitude")

@app.get("/")
def home():
    return {
        "msg ": "house predict ",
        "status ":"running" ,
        "endpoint":"send post req to /predict "

    }

@app.get("/health")
def health():

    return{
        "status":"running",
        "model":"radomforest",
        "festure":features,
        "avg error ":"verage error $32,784"

    }

@app.post("/predict")
def predictfeild(house:housefeatures):
    try:
        input_data = pd.DataFrame(
            [
                {
                    "MedInc": house.MedInc,
                    "HouseAge": house.HouseAge,
                    "AveRooms": house.AveRooms,
                    "AveBedrms": house.AveBedrms,
                    "Population": house.Population,
                    "AveOccup": house.AveOccup,
                    "Latitude": house.Latitude,
                    "Longitude": house.Longitude,
                }
            ]
        )

        input_data = input_data[features]
        predicted = model.predict(input_data)[0]
        price_usd=predicted*100000

        return{
            "predicted price is ": f"${price_usd:,.0f}",
            "predicted price short" :f"${predicted:.2f} hundred thousand",
            "fidence_range":f"${price_usd-39000:,.0f} to ${price_usd}"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"predicted failed : {str(e)}"
        )

@app.post("/predictfile")
async def predictfile(file:UploadFile=File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="NON-SENSE , upload CSV file only"
        )
    contentdatastorehere = await file.read() 
    df = pd.read_csv(io.BytesIO(contentdatastorehere)) # parse CSV bytes into DataFrame

    requiredcolumn = ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]
    missingcolumns = [col for col in requiredcolumn if col not in df.columns]
    if missingcolumns:
        raise HTTPException(
            status_code=400,
            detail=f"these colums are msising from file {missingcolumns}"
        )

    if len(df) == 0:
        raise HTTPException(
            status_code=400,
            detail="uploaded file has no data rows"
        )
    
    try:
        prediction = model.predict(df[requiredcolumn])
        df["predictedusd"] = [f"${p * 100000:,.0f}" for p in prediction]

        output = df.to_csv(index=False)

        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={
                "Content-Disposition": "attachment; filename=prediction.csv"
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"prediction failed : {str(e)}"
        )
