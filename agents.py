from typing import TypedDict, Dict, Any
from utils import fundamental_stats, technical_stats, news_stats, risk_stats
from dotenv import load_dotenv
import os
from langgraph.graph import StateGraph, START, END

load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")  



class ResearchState(TypedDict):
    ticker: str

    fundamentals: Dict[str, Any]
    technicals: Dict[str, Any]
    news: Dict[str, Any]
    risks: Dict[str, Any]

    final_report: str


def fundamental_agent(state):
    ticker = state["ticker"]

    return {
        "fundamentals": fundamental_stats(ticker)
    }


def technical_agent(state):
    ticker = state["ticker"]

    return {
        "technicals": technical_stats(ticker)
    }

def news_agent(state):
    ticker = state["ticker"]

    return {
        "news": news_stats(ticker)
    }

def risk_agent(state):
    ticker = state["ticker"]

    return {
        "risks": risk_stats(ticker)
    }   


### Create Research Writer Agent
from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.3-70b-versatile")


def research_writer(state):

    prompt = f"""
    Analyze this stock for a swing trade.

    Fundamentals:
    {state['fundamentals']}

    Technicals:
    {state['technicals']}

    News:
    {state['news']}

    Risks:
    {state['risks']}

    Generate:

    1. Fundamental Summary
    2. Technical Analysis
    3. Sector Outlook
    4. Risk Assessment
    5. Trading Thesis
    6. Entry
    7. Stop Loss
    8. Target
    9. Confidence Score

    Trade Criteria:
    You must trade like a swing trader who holds stocks for 1-4 weeks. Maximum risk per trade is 3% of the price. Rewards must be 10% or above.
    Fundamental Criteria: Must meet CANSLIM criteria. If it does not meet the criteria, you must reject the trade and explain why.
    Technical Criteria: 
        Must have a clear uptrend. SMA 20 > SMA 50 > SMA 200
        Chart must show either a breakout or or pullback to SMA 20 consolidation with drying volume
    """

    response = llm.invoke(prompt)

    return {
        "final_report": response.content
    }




builder = StateGraph(ResearchState)

builder.add_node("fundamental_agent", fundamental_agent)
builder.add_node("technical_agent", technical_agent)
builder.add_node("news_agent", news_agent)
builder.add_node("risk_agent", risk_agent)
builder.add_node("research_writer", research_writer)


builder.add_edge(START, "fundamental_agent")
builder.add_edge(START, "technical_agent")
builder.add_edge(START, "news_agent")
builder.add_edge(START, "risk_agent")

builder.add_edge("fundamental_agent", "research_writer")
builder.add_edge("technical_agent", "research_writer")
builder.add_edge("news_agent","research_writer")
builder.add_edge("risk_agent","research_writer")
builder.add_edge("research_writer", END)

research_graph = builder.compile()


def get_analysis(ticker: str) -> ResearchState:
    initial_state = ResearchState(
        ticker=ticker,
        fundamentals={},
        technicals={},
        news={},
        risks={},
        final_report=""
    )

    final_state = research_graph.invoke(initial_state)

    return final_state

    print(final_state["final_report"])
