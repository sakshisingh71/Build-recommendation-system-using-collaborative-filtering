from fastapi import FastAPI, UploadFile, Form, HTTPException, File
from pydantic import BaseModel
import pymongo
import bcrypt
import pandas as pd
from surprise import Reader, Dataset, SVD
import datetime
import io

app = FastAPI(title="Recommender API")

MONGO_URI = "mongodb://localhost:27017/"
client = pymongo.MongoClient(MONGO_URI)
db = client["recommender_system"]
users_collection = db["users"]
history_collection = db["upload_history"]

def hash_password(password: str) -> bytes:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

def check_password(password: str, hashed: bytes) -> bool:
    return bcrypt.checkpw(password.encode('utf-8'), hashed)

class UserAuth(BaseModel):
    username: str
    password: str

@app.post("/signup")
def signup(user: UserAuth):
    if users_collection.find_one({"username": user.username}):
        raise HTTPException(status_code=400, detail="Username already exists")
    users_collection.insert_one({
        "username": user.username,
        "password": hash_password(user.password),
        "created_at": datetime.datetime.now()
    })
    return {"message": "User created successfully"}

@app.post("/login")
def login(user: UserAuth):
    db_user = users_collection.find_one({"username": user.username})
    if db_user and check_password(user.password, db_user["password"]):
        return {"message": "Login successful"}
    raise HTTPException(status_code=401, detail="Invalid credentials")

@app.post("/train")
async def train_model(
    username: str = Form(...),
    project_name: str = Form(...),
    user_col: str = Form(...),
    item_col: str = Form(...),
    rating_col: str = Form(...),
    file: UploadFile = File(...)
):
    try:
        contents = await file.read()
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(contents))
        else:
            df = pd.read_excel(io.BytesIO(contents))

        u_data = df[user_col].iloc[:, 0] if isinstance(df[user_col], pd.DataFrame) else df[user_col]
        i_data = df[item_col].iloc[:, 0] if isinstance(df[item_col], pd.DataFrame) else df[item_col]
        r_data = df[rating_col].iloc[:, 0] if isinstance(df[rating_col], pd.DataFrame) else df[rating_col]

        clean_df = pd.DataFrame({
            'user': u_data,
            'item': i_data,
            'rating': pd.to_numeric(r_data, errors='coerce')
        }).dropna()

        if clean_df.empty:
            raise HTTPException(status_code=400, detail="Data is empty after cleaning.")

        history_collection.insert_one({
            "username": username,
            "project_name": project_name,
            "filename": file.filename,
            "upload_date": datetime.datetime.now(),
            "row_count": len(clean_df),
            "data": clean_df.to_dict("records")
        })

        min_rating, max_rating = clean_df['rating'].min(), clean_df['rating'].max()
        reader = Reader(rating_scale=(min_rating, max_rating))
        data = Dataset.load_from_df(clean_df[['user', 'item', 'rating']], reader)
        trainset = data.build_full_trainset()
        algo = SVD()
        algo.fit(trainset)

        test_user = clean_df['user'].iloc[0]
        all_items = clean_df['item'].unique()
        user_items = clean_df[clean_df['user'] == test_user]['item'].unique()
        unseen_items = [i for i in all_items if i not in user_items]
        
        preds = [algo.predict(test_user, item) for item in unseen_items]
        preds.sort(key=lambda x: x.est, reverse=True)
        top_5 = [{"item": str(p.iid), "score": round(p.est, 2)} for p in preds[:5]]

        return {
            "message": "Model trained successfully!",
            "rows_processed": len(clean_df),
            "sample_user": str(test_user),
            "top_predictions": top_5
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{username}")
def get_history(username: str):
    try:
        records = list(history_collection.find({"username": username}).sort("upload_date", -1))
        
        for r in records:
            r['_id'] = str(r['_id']) 
            
            if 'upload_date' in r and isinstance(r['upload_date'], datetime.datetime):
                r['upload_date'] = r['upload_date'].isoformat()
            elif 'upload_date' not in r:
                r['upload_date'] = "Unknown Date"
                
        return records
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))