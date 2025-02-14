import streamlit as st
import yfinance as yf
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from duckduckgo_search import DDGS


load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("Missing GROQ API key. Please set the GROQ_API_KEY environment variable.")
    exit(1)

llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="mixtral-8x7b-32768")

prompt_template = PromptTemplate(
    input_variables=["ticker", "revenue", "profit_margin", "debt_ratio"],
    template="""
    Analyze the financial health of {ticker} based on the following metrics:
    - Revenue: ${revenue} USD
    - Profit Margin: {profit_margin}
    - Debt Ratio: {debt_ratio}

    Recent News Summary:
    {news_summary}

    Provide insights on profitability, growth potential, and risks.
    """
)
ai_chain = LLMChain(llm=llm, prompt=prompt_template)

def fetch_financial_news(ticker):
    query = f"{ticker} stock financial news"
    results = list(DDGS().text(query, max_results=5))
    summary = "\n".join([f"- {res['title']}: {res['body']}" for res in results])
    return summary if summary else "No relevant news found."

# Streamlit UI
def main():
    st.title("Financial Data & Stock Analysis with AI Agent")
    
    ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, MSFT, TSLA):")
    if ticker:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period="1y")
            
            if hist.empty:
                st.error("No historical data found for the given ticker.")
                return
            
            st.subheader("Stock Price Chart")
            fig, ax = plt.subplots()
            ax.plot(hist.index, hist['Close'], label='Closing Price')
            ax.set_xlabel("Date")
            ax.set_ylabel("Price (USD)")
            ax.legend()
            st.pyplot(fig)
            
            financials = stock.financials if not stock.financials.empty else None
            revenue = financials.loc["Total Revenue"][0] if financials is not None else "N/A"
            profit_margin = financials.loc["Net Income"][0] / revenue if revenue != "N/A" else "N/A"
            total_debt = financials.loc["Total Debt"][0] if "Total Debt" in financials.index else None 
            total_assets = financials.loc["Total Assets"][0] if "Total Assets" in financials.index else None 
            debt_ratio = (total_debt / total_assets) if (total_debt is not None and total_assets is not None) else "N/A"

            news_summary = fetch_financial_news(ticker)

            st.subheader("Key Financial Metrics")
            st.write({"Revenue": f"${revenue} USD", "Profit Margin": profit_margin, "Debt Ratio": debt_ratio})
            
            if st.button("Analyze with AI Agent"):
                with st.spinner("Analyzing..."):
                    response = ai_chain.run({
                        "ticker": ticker,
                        "revenue": revenue,
                        "profit_margin": profit_margin,
                        "debt_ratio": debt_ratio,
                        "news_summary": news_summary
                        })
                    st.subheader("AI-Powered Analysis")
                    st.write(response)
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
                
if __name__ == "__main__":
    main()
