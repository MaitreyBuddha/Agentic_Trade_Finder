from fastapi import FastAPI
from agents import get_analysis 

app = FastAPI()

@app.get("/")
def home():
   return {"message": "Financial Research Agent API is running."}


@app.get("/analyze/{ticker}")
def analyze_stock(ticker: str):
    analysis = get_analysis(ticker)
    return {"ticker": ticker, "analysis": analysis['final_report']}
