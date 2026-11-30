"""Forecast router. Owner: Adarsh Kumar."""
from fastapi import APIRouter
from pydantic import BaseModel
router = APIRouter()
class ForecastRequest(BaseModel): history: list[float]; steps: int = 5
@router.post("/series")
def forecast(req: ForecastRequest):
    from deepforge.models.timeseries import ARIMA
    import numpy as np
    model = ARIMA(p=5).fit(np.array(req.history))
    return {"forecast": model.predict(np.array(req.history), req.steps).tolist(), "owner": "Adarsh Kumar"}
