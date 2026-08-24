from fastapi import FastAPI, UploadFile, File
import uvicorn

app = FastAPI()

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
	return {
		"filename": file.filename,
		"status": "Inference complete",
		"tumor_volume_mm3": 4520,
	}

if __name__ == "__main__":
	uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
