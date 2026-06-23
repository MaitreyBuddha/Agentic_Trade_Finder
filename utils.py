## Fundamental Analysis Agent
import yfinance as yf
from datetime import datetime
import pandas as pd
import numpy as np
import requests

def fundamental_stats(ticker: str) -> dict:
    """
    Fetch fundamental analysis statistics for a given ticker.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        
    Returns:
        dict: Dictionary containing fundamental metrics
    """
    try:
        # Create ticker object
        stock = yf.Ticker(ticker)
        
        # Get info dictionary containing fundamental data
        info = stock.info
        
        # Extract key fundamental metrics
        fundamental_data = {
            'ticker': ticker,
            'company_name': info.get('longName', 'N/A'),
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A'),
            'market_cap': info.get('marketCap', 'N/A'),
            'enterprise_value': info.get('enterpriseValue', 'N/A'),
            'trailing_pe': info.get('trailingPE', 'N/A'),
            'forward_pe': info.get('forwardPE', 'N/A'),
            'peg_ratio': info.get('pegRatio', 'N/A'),
            'price_to_book': info.get('priceToBook', 'N/A'),
            'dividend_yield': info.get('dividendYield', 'N/A'),
            'earnings_per_share': info.get('trailingEps', 'N/A'),
            'book_value': info.get('bookValue', 'N/A'),
            'revenue_per_share': info.get('revenuePerShare', 'N/A'),
            'profit_margins': info.get('profitMargins', 'N/A'),
            'return_on_equity': info.get('returnOnEquity', 'N/A'),
            'return_on_assets': info.get('returnOnAssets', 'N/A'),
            'debt_to_equity': info.get('debtToEquity', 'N/A'),
            'current_ratio': info.get('currentRatio', 'N/A'),
            'quick_ratio': info.get('quickRatio', 'N/A'),
            'revenue': info.get('totalRevenue', 'N/A'),
            'total_assets': info.get('totalAssets', 'N/A'),
            'total_debt': info.get('totalDebt', 'N/A'),
            '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
            '52_week_low': info.get('fiftyTwoWeekLow', 'N/A'),
            'current_price': info.get('currentPrice', 'N/A'),
        }
        
        return fundamental_data
        
    except Exception as e:
        print(f"Error fetching data for ticker {ticker}: {str(e)}")
        return None

## Technical Analysis Agent
def technical_stats(ticker: str) -> dict:
    """
    Fetch technical analysis statistics for a given ticker.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        
    Returns:
        dict: Dictionary containing technical metrics including trend, moving averages, 
              volume analysis, breakout status, and relative strength
    """
    try:
        # Download historical data (1 year)
        hist = yf.download(ticker, period="1y", progress=False)
        
        if hist.empty:
            print(f"Error: No data retrieved for ticker {ticker}")
            return None
        
        # Handle MultiIndex columns from yfinance
        if isinstance(hist.columns, pd.MultiIndex):
            close = hist[('Close', ticker)].squeeze()
            volume = hist[('Volume', ticker)].squeeze()
        else:
            close = hist['Close'].squeeze()
            volume = hist['Volume'].squeeze()
        
        # Calculate Moving Averages
        sma_50_series = close.rolling(window=50).mean()
        sma_200_series = close.rolling(window=200).mean()
        sma_20_series = close.rolling(window=20).mean()
        
        # Get latest values
        current_price = float(close.iloc[-1])
        sma_50 = float(sma_50_series.iloc[-1])
        sma_200 = float(sma_200_series.iloc[-1])
        sma_20 = float(sma_20_series.iloc[-1])
        current_volume = float(volume.iloc[-1])
        
        # Calculate Trend
        if current_price > sma_50 > sma_200:
            trend = "STRONG BULLISH"
        elif current_price > sma_50:
            trend = "BULLISH"
        elif current_price < sma_50 < sma_200:
            trend = "STRONG BEARISH"
        elif current_price < sma_50:
            trend = "BEARISH"
        else:
            trend = "NEUTRAL"
        
        # Volume Analysis
        avg_volume_series = volume.rolling(window=20).mean()
        avg_volume_value = float(avg_volume_series.iloc[-1])
        
        volume_trend = "Above Average" if current_volume > avg_volume_value else "Below Average"
        volume_change = ((current_volume - avg_volume_value) / avg_volume_value * 100) if avg_volume_value > 0 else 0
        
        # Breakout Status
        high_52week = float(close.tail(252).max())
        low_52week = float(close.tail(252).min())
        breakout_level = high_52week * 0.95
        resistance = high_52week
        support = low_52week
        
        if current_price >= breakout_level:
            breakout_status = "BREAKOUT IMMINENT/ACTIVE"
        elif current_price >= (support + (resistance - support) * 0.75):
            breakout_status = "APPROACHING RESISTANCE"
        elif current_price <= (support + (resistance - support) * 0.25):
            breakout_status = "NEAR SUPPORT"
        else:
            breakout_status = "NORMAL RANGE"
        
        # Calculate RSI (Relative Strength Index)
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        
        loss_value = float(loss.iloc[-1])
        gain_value = float(gain.iloc[-1])
        
        # Handle NaN values
        if pd.isna(loss_value) or pd.isna(gain_value) or loss_value == 0:
            rsi_value = 50.0
        else:
            rs = gain_value / loss_value
            rsi_value = 100.0 - (100.0 / (1.0 + rs))
        
        # Determine RSI Signal
        if rsi_value >= 70:
            rsi_signal = "OVERBOUGHT"
        elif rsi_value <= 30:
            rsi_signal = "OVERSOLD"
        else:
            rsi_signal = "NEUTRAL"
        
        # Compile technical data
        technical_data = {
            'ticker': ticker,
            'current_price': round(current_price, 2),
            
            # Trend
            'trend': trend,
            'price_vs_sma50': f"{((current_price - sma_50) / sma_50 * 100):.2f}%" if sma_50 > 0 else "N/A",
            'price_vs_sma200': f"{((current_price - sma_200) / sma_200 * 100):.2f}%" if sma_200 > 0 else "N/A",
            
            # Moving Averages
            'sma_50': round(sma_50, 2),
            'sma_200': round(sma_200, 2),
            'sma_20': round(sma_20, 2),
            
            # Volume Analysis
            'current_volume': int(current_volume),
            'avg_volume_20day': int(avg_volume_value),
            'volume_trend': volume_trend,
            'volume_change_percent': round(volume_change, 2),
            
            # Breakout Status
            'breakout_status': breakout_status,
            '52_week_high': round(high_52week, 2),
            '52_week_low': round(low_52week, 2),
            'resistance': round(resistance, 2),
            'support': round(support, 2),
            'distance_to_resistance': round((resistance - current_price) / current_price * 100, 2) if current_price > 0 else "N/A",
            'distance_to_support': round((current_price - support) / current_price * 100, 2) if current_price > 0 else "N/A",
            
            # Relative Strength Index
            'rsi_14': round(rsi_value, 2),
            'rsi_signal': rsi_signal,
        }
        
        return technical_data
        
    except Exception as e:
        print(f"Error fetching technical data for ticker {ticker}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

## News Agent
def news_stats(ticker: str) -> dict:
    """
    Fetch news statistics for a given ticker.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        
    Returns:
        dict: Dictionary containing news metrics including headlines, sentiment, 
              source information, and publication data
    """
    try:
        # Get company name from yfinance
        stock = yf.Ticker(ticker)
        company_name = stock.info.get('longName', ticker)
        
        # NewsAPI parameters - Using free tier (no key required for basic search)
        # For production, use: https://newsapi.org/
        search_query = f"{company_name} OR {ticker} stock"
        
        news_data = []
        try:
            # Using NewsAPI.org (free tier)
            newsapi_url = "https://newsapi.org/v2/everything"
            params = {
                'q': search_query,
                'sortBy': 'publishedAt',
                'language': 'en',
                'pageSize': 20,
                'searchIn': 'title,description'
            }
            
            response = requests.get(newsapi_url, params=params, timeout=5)
            
            if response.status_code == 401:
                # API key not set - use yfinance news instead
                raise ValueError("NewsAPI key not set")
                
            if response.status_code == 200:
                articles = response.json().get('articles', [])
                news_data = articles[:10]  # Get top 10 articles
        except:
            # Fallback: Use yfinance news
            news_data = fetch_yfinance_news(ticker, company_name)
        
        if not news_data:
            return None
        
        # Process news articles
        headlines = []
        sources = []
        sentiments = []
        
        for article in news_data:
            title = article.get('title', 'N/A')
            source = article.get('source', {}).get('name', 'Unknown')
            published_at = article.get('publishedAt', 'N/A')
            url = article.get('url', '#')
            description = article.get('description', '')
            
            # Simple sentiment analysis based on keywords
            sentiment = analyze_sentiment(title + " " + description)
            
            headlines.append({
                'title': title,
                'source': source,
                'published_at': published_at,
                'url': url,
                'sentiment': sentiment
            })
            
            sources.append(source)
            sentiments.append(sentiment)
        
        # Calculate sentiment distribution
        positive_count = sentiments.count('POSITIVE')
        negative_count = sentiments.count('NEGATIVE')
        neutral_count = sentiments.count('NEUTRAL')
        
        # Determine overall sentiment
        if positive_count > negative_count:
            overall_sentiment = "BULLISH"
        elif negative_count > positive_count:
            overall_sentiment = "BEARISH"
        else:
            overall_sentiment = "NEUTRAL"
        
        # Compile news data
        news_stats_data = {
            'ticker': ticker,
            'company_name': company_name,
            
            # Article counts
            'total_articles': len(headlines),
            'positive_articles': positive_count,
            'negative_articles': negative_count,
            'neutral_articles': neutral_count,
            
            # Sentiment analysis
            'overall_sentiment': overall_sentiment,
            'sentiment_percentage': {
                'positive': round((positive_count / len(headlines) * 100), 2) if headlines else 0,
                'negative': round((negative_count / len(headlines) * 100), 2) if headlines else 0,
                'neutral': round((neutral_count / len(headlines) * 100), 2) if headlines else 0
            },
            
            # Top sources
            'top_sources': list(dict.fromkeys(sources))[:5],  # Get unique sources, top 5
            
            # Recent headlines
            'recent_headlines': headlines[:5],  # Top 5 headlines
            'all_headlines': headlines  # All headlines for detailed analysis
        }
        
        return news_stats_data
        
    except Exception as e:
        print(f"Error fetching news data for ticker {ticker}: {str(e)}")
        return None


def fetch_yfinance_news(ticker: str, company_name: str):
    """
    Fallback method to fetch news using yfinance.
    """
    try:
        stock = yf.Ticker(ticker)
        news_list = stock.news
        
        if not news_list:
            return []
        
        articles = []
        for article in news_list[:10]:
            try:
                # Extract from nested content structure
                content = article.get('content', {})
                provider = article.get('provider', {}) or content.get('provider', {})
                
                title = content.get('title', 'N/A')
                description = content.get('summary') or content.get('description') or ''
                publisher = provider.get('displayName', 'Unknown')
                pub_date = content.get('pubDate') or content.get('displayTime') or 'N/A'
                
                url = '#'
                if 'canonicalUrl' in content:
                    url = content['canonicalUrl'].get('url', '#')
                elif 'clickThroughUrl' in content:
                    url = content['clickThroughUrl'].get('url', '#')
                
                if title and title != 'N/A':
                    articles.append({
                        'title': title,
                        'source': {'name': publisher},
                        'publishedAt': pub_date,
                        'url': url,
                        'description': description
                    })
            except:
                continue
        
        return articles
    except Exception as e:
        return []


def analyze_sentiment(text: str) -> str:
    """
    Simple sentiment analysis based on keywords.
    
    Args:
        text (str): Text to analyze
        
    Returns:
        str: Sentiment classification (POSITIVE, NEGATIVE, or NEUTRAL)
    """
    positive_keywords = [
        'surge', 'jump', 'gain', 'rally', 'rise', 'boom', 'strong', 'bullish',
        'growth', 'upbeat', 'positive', 'beat', 'upgrade', 'outperform', 'buy',
        'opportunity', 'soar', 'profit', 'earnings beat', 'success'
    ]
    
    negative_keywords = [
        'drop', 'fall', 'decline', 'crash', 'plunge', 'loss', 'bearish', 'weakness',
        'down', 'downbeat', 'negative', 'miss', 'downgrade', 'underperform', 'sell',
        'risk', 'concern', 'tumble', 'loss', 'earnings miss', 'failure'
    ]
    
    text_lower = text.lower()
    
    positive_score = sum(text_lower.count(word) for word in positive_keywords)
    negative_score = sum(text_lower.count(word) for word in negative_keywords)
    
    if positive_score > negative_score:
        return 'POSITIVE'
    elif negative_score > positive_score:
        return 'NEGATIVE'
    else:
        return 'NEUTRAL'

## Risk Agent
def risk_stats(ticker: str) -> dict:
    """
    Fetch risk analysis statistics for a given ticker.
    
    Args:
        ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT')
        
    Returns:
        dict: Dictionary containing risk metrics including volatility, beta, VaR,
              Sharpe ratio, max drawdown, and overall risk assessment
    """
    try:
        # Download historical data
        hist = yf.download(ticker, period="1y", progress=False)
        
        if hist.empty:
            print(f"Error: No data retrieved for ticker {ticker}")
            return None
        
        # Handle MultiIndex columns
        if isinstance(hist.columns, pd.MultiIndex):
            close = hist[('Close', ticker)].squeeze()
        else:
            close = hist['Close'].squeeze()
        
        # Get stock info for financial metrics
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # Calculate daily returns
        daily_returns = close.pct_change().dropna()
        
        # 1. Calculate Volatility (Annualized)
        daily_volatility = daily_returns.std()
        annualized_volatility = daily_volatility * np.sqrt(252)  # 252 trading days per year
        
        # 2. Calculate Beta (systematic risk)
        # Using S&P 500 as market benchmark
        try:
            market_data = yf.download("^GSPC", period="1y", progress=False)
            if isinstance(market_data.columns, pd.MultiIndex):
                market_close = market_data[('Close', '^GSPC')].squeeze()
            else:
                market_close = market_data['Close'].squeeze()
            
            market_returns = market_close.pct_change().dropna()
            
            # Align dates
            common_dates = daily_returns.index.intersection(market_returns.index)
            stock_returns = daily_returns[common_dates]
            market_returns_aligned = market_returns[common_dates]
            
            # Calculate covariance and variance
            covariance = np.cov(stock_returns, market_returns_aligned)[0][1]
            market_variance = np.var(market_returns_aligned)
            beta = covariance / market_variance if market_variance > 0 else 1.0
        except:
            beta = 1.0  # Default beta if calculation fails
        
        # 3. Calculate Value at Risk (VaR) - 95% confidence level
        var_95 = daily_returns.quantile(0.05)
        var_95_percent = var_95 * 100
        
        # 4. Calculate Sharpe Ratio (assuming 5% risk-free rate)
        risk_free_rate = 0.05 / 252  # Daily risk-free rate
        excess_returns = daily_returns - risk_free_rate
        sharpe_ratio = (excess_returns.mean() / excess_returns.std()) * np.sqrt(252) if excess_returns.std() > 0 else 0
        
        # 5. Calculate Maximum Drawdown
        cumulative_returns = (1 + daily_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdown.min()
        max_drawdown_percent = max_drawdown * 100
        
        # 6. Financial Health Risk Metrics
        debt_to_equity = info.get('debtToEquity', 'N/A')
        current_ratio = info.get('currentRatio', 'N/A')
        quick_ratio = info.get('quickRatio', 'N/A')
        
        # 7. Dividend Safety
        dividend_yield = info.get('dividendYield', 0) or 0
        trailing_eps = info.get('trailingEps', 0) or 0
        dividend_per_share = info.get('dividendRate', 0) or 0
        
        if trailing_eps > 0:
            payout_ratio = (dividend_per_share / trailing_eps) * 100 if dividend_per_share > 0 else 0
        else:
            payout_ratio = 0
        
        # 8. Price Range Volatility
        high_52week = close.tail(252).max()
        low_52week = close.tail(252).min()
        current_price = close.iloc[-1]
        price_volatility = ((high_52week - low_52week) / low_52week) * 100
        
        # 9. Overall Risk Rating
        risk_score = 0
        risk_factors = []
        
        # Volatility risk
        if annualized_volatility > 0.40:
            risk_score += 3
            risk_factors.append("High volatility (> 40%)")
        elif annualized_volatility > 0.25:
            risk_score += 2
            risk_factors.append("Moderate-High volatility")
        elif annualized_volatility > 0.15:
            risk_score += 1
            risk_factors.append("Moderate volatility")
        
        # Beta risk
        if beta > 1.5:
            risk_score += 2
            risk_factors.append("High systematic risk (Beta > 1.5)")
        elif beta > 1.0:
            risk_score += 1
            risk_factors.append("Above-market volatility (Beta > 1.0)")
        
        # Debt risk
        if isinstance(debt_to_equity, (int, float)):
            if debt_to_equity > 2:
                risk_score += 2
                risk_factors.append("High debt burden (D/E > 2.0)")
            elif debt_to_equity > 1:
                risk_score += 1
                risk_factors.append("Moderate debt levels")
        
        # Liquidity risk
        if isinstance(current_ratio, (int, float)) and current_ratio < 1:
            risk_score += 2
            risk_factors.append("Low current ratio (< 1.0)")
        
        # Dividend safety risk
        if 100 < payout_ratio < 200:
            risk_score += 1
            risk_factors.append("High dividend payout ratio")
        elif payout_ratio >= 200:
            risk_score += 2
            risk_factors.append("Unsustainable dividend payout ratio")
        
        # Determine risk level
        if risk_score >= 8:
            risk_level = "VERY HIGH"
        elif risk_score >= 5:
            risk_level = "HIGH"
        elif risk_score >= 3:
            risk_level = "MODERATE"
        elif risk_score >= 1:
            risk_level = "LOW"
        else:
            risk_level = "VERY LOW"
        
        # 10. Drawdown Risk Assessment
        if max_drawdown_percent < -20:
            drawdown_risk = "HIGH"
        elif max_drawdown_percent < -10:
            drawdown_risk = "MODERATE"
        else:
            drawdown_risk = "LOW"
        
        # Compile risk data
        risk_data = {
            'ticker': ticker,
            'company_name': info.get('longName', ticker),
            
            # Volatility Metrics
            'annualized_volatility': round(annualized_volatility * 100, 2),
            'daily_volatility': round(daily_volatility * 100, 2),
            'price_range_volatility': round(price_volatility, 2),
            
            # Systematic Risk
            'beta': round(beta, 2),
            'beta_interpretation': "High market sensitivity" if beta > 1 else "Low market sensitivity",
            
            # Value at Risk
            'var_95_daily': round(var_95_percent, 2),  # Daily VaR at 95% confidence
            'var_interpretation': f"Potential loss in worst 5% of days: {round(abs(var_95_percent), 2)}%",
            
            # Risk-Adjusted Returns
            'sharpe_ratio': round(sharpe_ratio, 2),
            'sharpe_interpretation': "Excellent risk-adjusted returns" if sharpe_ratio > 2 else "Good" if sharpe_ratio > 1 else "Fair" if sharpe_ratio > 0 else "Poor",
            
            # Drawdown Analysis
            'max_drawdown_percent': round(max_drawdown_percent, 2),
            'max_drawdown_days': len(drawdown) if len(drawdown) > 0 else 0,
            'drawdown_risk': drawdown_risk,
            
            # Financial Health
            'debt_to_equity': round(debt_to_equity, 2) if isinstance(debt_to_equity, (int, float)) else debt_to_equity,
            'current_ratio': round(current_ratio, 2) if isinstance(current_ratio, (int, float)) else current_ratio,
            'quick_ratio': round(quick_ratio, 2) if isinstance(quick_ratio, (int, float)) else quick_ratio,
            
            # Dividend Safety
            'dividend_yield': round(dividend_yield * 100, 2) if isinstance(dividend_yield, (int, float)) else 0,
            'payout_ratio': round(payout_ratio, 2),
            'dividend_safety': "Safe" if 0 <= payout_ratio <= 60 else "Moderate" if payout_ratio <= 100 else "Risky",
            
            # Overall Risk Assessment
            'overall_risk_level': risk_level,
            'risk_score': risk_score,
            'risk_factors': risk_factors if risk_factors else ["Low overall risk"],
            
            # Price Range
            '52_week_high': round(high_52week, 2),
            '52_week_low': round(low_52week, 2),
            'current_price': round(current_price, 2),
            'distance_from_high_percent': round(((high_52week - current_price) / high_52week * 100), 2),
            'distance_from_low_percent': round(((current_price - low_52week) / low_52week * 100), 2),
        }
        
        return risk_data
        
    except Exception as e:
        print(f"Error fetching risk data for ticker {ticker}: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def main():
    print("=" * 70)
    print("FINANCIAL RESEARCH AGENT - ANALYSIS DASHBOARD")
    print("=" * 70)
    
    ticker = input("\nEnter stock ticker symbol (e.g., AAPL, MSFT, GOOGL): ").strip().upper()
    
    if not ticker:
        print("Error: Ticker symbol cannot be empty!")
        return
    
    print("\nChoose analysis type:")
    print("1. Fundamental Analysis")
    print("2. Technical Analysis")
    print("3. News Analysis")
    print("4. Risk Analysis")
    print("5. Fundamental + Technical + Risk")
    print("6. All Analysis (Fundamental + Technical + News + Risk)")
    
    choice = input("\nEnter your choice (1-6): ").strip()
    
    # Fundamental Analysis
    if choice in ['1', '5', '6']:
        print(f"\nFetching fundamental analysis data for {ticker}...")
        stats = fundamental_stats(ticker)
        
        if stats is not None:
            print("\n" + "=" * 70)
            print(f"FUNDAMENTAL ANALYSIS: {stats['ticker']}")
            print("=" * 70)
            
            print(f"\nCompany Information:")
            print(f"  Name: {stats['company_name']}")
            print(f"  Sector: {stats['sector']}")
            print(f"  Industry: {stats['industry']}")
            
            print(f"\nValuation Metrics:")
            print(f"  Current Price: INR {stats['current_price']}")
            print(f"  Market Cap: INR {stats['market_cap']:,.0f}" if isinstance(stats['market_cap'], (int, float)) else f"  Market Cap: {stats['market_cap']}")
            print(f"  Enterprise Value: INR {stats['enterprise_value']:,.0f}" if isinstance(stats['enterprise_value'], (int, float)) else f"  Enterprise Value: {stats['enterprise_value']}")
            print(f"  Trailing P/E Ratio: {stats['trailing_pe']}")
            print(f"  Forward P/E Ratio: {stats['forward_pe']}")
            print(f"  PEG Ratio: {stats['peg_ratio']}")
            print(f"  Price to Book: {stats['price_to_book']}")
            
            print(f"\nProfitability Metrics:")
            print(f"  EPS (Trailing): {stats['earnings_per_share']}")
            print(f"  Profit Margins: {stats['profit_margins']}")
            print(f"  Return on Equity (ROE): {stats['return_on_equity']}")
            print(f"  Return on Assets (ROA): {stats['return_on_assets']}")
            
            print(f"\nFinancial Health:")
            print(f"  Debt to Equity: {stats['debt_to_equity']}")
            print(f"  Current Ratio: {stats['current_ratio']}")
            print(f"  Quick Ratio: {stats['quick_ratio']}")
            
            print(f"\nDividend Information:")
            print(f"  Dividend Yield: {stats['dividend_yield']}")
            
            print(f"\n52-Week Range:")
            print(f"  High: INR {stats['52_week_high']}")
            print(f"  Low: INR {stats['52_week_low']}")
    
    # Technical Analysis
    if choice in ['2', '5', '6']:
        print(f"\nFetching technical analysis data for {ticker}...")
        tech_stats = technical_stats(ticker)
        
        if tech_stats is not None:
            print("\n" + "=" * 70)
            print(f"TECHNICAL ANALYSIS: {tech_stats['ticker']}")
            print("=" * 70)
            
            print(f"\nPrice Information:")
            print(f"  Current Price: INR {tech_stats['current_price']}")
            
            print(f"\n📈 TREND Analysis:")
            print(f"  Trend Signal: {tech_stats['trend']}")
            print(f"  Price vs SMA 50: {tech_stats['price_vs_sma50']}")
            print(f"  Price vs SMA 200: {tech_stats['price_vs_sma200']}")
            
            print(f"\n📊 Moving Averages:")
            print(f"  SMA 50 (50-day): INR {tech_stats['sma_50']}")
            print(f"  SMA 200 (200-day): INR {tech_stats['sma_200']}")
            print(f"  SMA 20 (20-day): INR {tech_stats['sma_20']}")
            
            print(f"\n💧 Volume Analysis:")
            print(f"  Current Volume: {tech_stats['current_volume']:,.0f}")
            print(f"  20-Day Avg Volume: {tech_stats['avg_volume_20day']:,.0f}")
            print(f"  Volume Trend: {tech_stats['volume_trend']}")
            print(f"  Volume Change: {tech_stats['volume_change_percent']}%")
            
            print(f"\n🔓 Breakout Status:")
            print(f"  Status: {tech_stats['breakout_status']}")
            print(f"  52-Week High: INR {tech_stats['52_week_high']}")
            print(f"  52-Week Low: INR {tech_stats['52_week_low']}")
            print(f"  Resistance Level: INR {tech_stats['resistance']}")
            print(f"  Support Level: INR {tech_stats['support']}")
            print(f"  Distance to Resistance: {tech_stats['distance_to_resistance']}%")
            print(f"  Distance to Support: {tech_stats['distance_to_support']}%")
            
            print(f"\n💪 Relative Strength Index (RSI):")
            print(f"  RSI (14-day): {tech_stats['rsi_14']}")
            print(f"  RSI Signal: {tech_stats['rsi_signal']}")
    
    # News Analysis
    if choice in ['3', '6']:
        print(f"\nFetching news data for {ticker}...")
        news = news_stats(ticker)
        
        if news is not None:
            print("\n" + "=" * 70)
            print(f"NEWS ANALYSIS: {news['ticker']}")
            print("=" * 70)
            
            print(f"\n📰 News Summary:")
            print(f"  Company: {news['company_name']}")
            print(f"  Total Articles Analyzed: {news['total_articles']}")
            
            print(f"\n📊 Sentiment Analysis:")
            print(f"  Overall Sentiment: {news['overall_sentiment']}")
            print(f"  Positive Articles: {news['positive_articles']} ({news['sentiment_percentage']['positive']}%)")
            print(f"  Negative Articles: {news['negative_articles']} ({news['sentiment_percentage']['negative']}%)")
            print(f"  Neutral Articles: {news['neutral_articles']} ({news['sentiment_percentage']['neutral']}%)")
            
            print(f"\n🗞️ Top News Sources:")
            for i, source in enumerate(news['top_sources'], 1):
                print(f"  {i}. {source}")
            
            print(f"\n📌 Recent Headlines:")
            for headline in news['recent_headlines']:
                sentiment_emoji = "📈" if headline['sentiment'] == 'POSITIVE' else "📉" if headline['sentiment'] == 'NEGATIVE' else "➡️"
                print(f"\n  {sentiment_emoji} {headline['title']}")
                print(f"     Source: {headline['source']}")
                print(f"     Sentiment: {headline['sentiment']}")
    
    # Risk Analysis
    if choice in ['4', '5', '6']:
        print(f"\nFetching risk analysis data for {ticker}...")
        risk = risk_stats(ticker)
        
        if risk is not None:
            print("\n" + "=" * 70)
            print(f"RISK ANALYSIS: {risk['ticker']}")
            print("=" * 70)
            
            print(f"\n⚠️ Overall Risk Assessment:")
            print(f"  Risk Level: {risk['overall_risk_level']}")
            print(f"  Risk Score: {risk['risk_score']}/10")
            print(f"  Risk Factors:")
            for factor in risk['risk_factors']:
                print(f"    • {factor}")
            
            print(f"\n📊 Volatility Metrics:")
            print(f"  Annualized Volatility: {risk['annualized_volatility']}%")
            print(f"  Daily Volatility: {risk['daily_volatility']}%")
            print(f"  52-Week Price Range Volatility: {risk['price_range_volatility']}%")
            
            print(f"\n🎯 Systematic Risk:")
            print(f"  Beta: {risk['beta']}")
            print(f"  Interpretation: {risk['beta_interpretation']}")
            
            print(f"\n💰 Value at Risk (VaR):")
            print(f"  Daily VaR (95% confidence): {risk['var_95_daily']}%")
            print(f"  {risk['var_interpretation']}")
            
            print(f"\n📈 Risk-Adjusted Returns:")
            print(f"  Sharpe Ratio: {risk['sharpe_ratio']}")
            print(f"  Performance Quality: {risk['sharpe_interpretation']}")
            
            print(f"\n📉 Drawdown Analysis:")
            print(f"  Maximum Drawdown: {risk['max_drawdown_percent']}%")
            print(f"  Days in Max Drawdown: {risk['max_drawdown_days']}")
            print(f"  Drawdown Risk: {risk['drawdown_risk']}")
            
            print(f"\n💳 Financial Health:")
            print(f"  Debt-to-Equity: {risk['debt_to_equity']}")
            print(f"  Current Ratio: {risk['current_ratio']}")
            print(f"  Quick Ratio: {risk['quick_ratio']}")
            
            print(f"\n💸 Dividend Safety:")
            print(f"  Dividend Yield: {risk['dividend_yield']}%")
            print(f"  Payout Ratio: {risk['payout_ratio']}%")
            print(f"  Safety Level: {risk['dividend_safety']}")
            
            print(f"\n📍 Price Position:")
            print(f"  Current Price: INR {risk['current_price']}")
            print(f"  52-Week High: INR {risk['52_week_high']}")
            print(f"  52-Week Low: INR {risk['52_week_low']}")
            print(f"  Distance from High: {risk['distance_from_high_percent']}%")
            print(f"  Distance from Low: {risk['distance_from_low_percent']}%")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
