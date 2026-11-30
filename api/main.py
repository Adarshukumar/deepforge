"""DeepForge API — 20+ endpoints. Owner: Adarsh Kumar. Run: uvicorn api.main:app --reload --port 8000"""
from fastapi import FastAPI
from api.routers import classify, detect, segment, nlp, forecast, generate, health, qa, ner, summarize, translate, recommend, anomaly, tabular, audio, video, explain
app = FastAPI(title="DeepForge API", version="1.0.0", description="20+ AI endpoints by Adarsh Kumar")
app.include_router(health.router)
app.include_router(classify.router, prefix="/classify", tags=["Classification"])
app.include_router(detect.router, prefix="/detect", tags=["Detection"])
app.include_router(segment.router, prefix="/segment", tags=["Segmentation"])
app.include_router(nlp.router, prefix="/nlp", tags=["NLP"])
app.include_router(forecast.router, prefix="/forecast", tags=["Time Series"])
app.include_router(generate.router, prefix="/generate", tags=["Generative"])
app.include_router(qa.router, prefix="/qa", tags=["QA"])
app.include_router(ner.router, prefix="/ner", tags=["NER"])
app.include_router(summarize.router, prefix="/summarize", tags=["Summarization"])
app.include_router(translate.router, prefix="/translate", tags=["Translation"])
app.include_router(recommend.router, prefix="/recommend", tags=["Recommender"])
app.include_router(anomaly.router, prefix="/anomaly", tags=["Anomaly"])
app.include_router(tabular.router, prefix="/tabular", tags=["Tabular"])
app.include_router(audio.router, prefix="/audio", tags=["Audio"])
app.include_router(video.router, prefix="/video", tags=["Video"])
app.include_router(explain.router, prefix="/explain", tags=["Explainability"])
@app.get("/")
def root(): return {"name": "DeepForge", "owner": "Adarsh Kumar", "github": "https://github.com/Adarshukumar", "endpoints": 20, "docs": "/docs"}
