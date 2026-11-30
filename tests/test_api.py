"""API tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src")); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from api.main import app
client = TestClient(app)
def test_health(): assert client.get("/health").json()["status"]=="ok"
def test_root(): assert client.get("/").json()["owner"]=="Adarsh Kumar"
def test_systems(): assert len(client.get("/systems").json()["systems"])==10
def test_sentiment(): assert client.post("/nlp/sentiment", json={"text":"I love this, great!"}).json()["label"]=="positive"
