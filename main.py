import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from math import log, sqrt, exp, erf
import yfinance as yf

def normal_cdf(x: float) -> float:
    """
    This functions calculates the probability that a random variable will be less or equal to x based on the standard normal distribution
    The float returned should be in the interval (0,1)
    """
    return 0.5 * (1 + erf(x / sqrt(2)))

def black_scholes(S0: float, K: float, T: float, r:float, sigma: float) -> float:
    """
    This funcstion computes the price of an option for the stock of choice using the Black-Scholes model.
    """
    d1 = (log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    return S0 * normal_cdf(d1) - K * exp(-r * T) * normal_cdf(d2)

def goem_brown_motion(S0: float, r:float, sigma:float, T:float, steps: int = 252) -> list:
    """
    This function generates a trajectory of a stock
    I set the number of steps to 252. Roghly the numbre of stock exchange open-days
    """
    dt = T/steps

    Z = np.random.standard_normal(steps)

    d = np.sqrt(dt)*Z

    S = np.zeros(steps+1)
    S[0] = S0

    for t in range(1, steps+1):
        S[t] = S[t-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * d[t-1])
    
    return S

def monte_carlo(S0:float, K:float, T:float, r:float, sigma:float, n_simulations:int=10000, steps:int = 252) -> float:
    """
    This functions calculates many Brownian paths to guess the stocks future price
    """

    payoffs = np.zeros(n_simulations)

    for i in range(n_simulations):
        path = goem_brown_motion(S0, r, sigma, T, steps)

        ST = path[-1]
        payoffs[i] = max(ST - K, 0)

    price = np.exp(-r*T) *np.mean(payoffs)

    return price

ticker = yf.Ticker("AAPL") #here the muser may write the ticker he is interested in
data = ticker.history(period="1y")

returns = data["Close"].pct_change().dropna()

sigma = returns.std() * (252 ** 0.5) #we assume the stoc exchange to be opened for 252 days in a year
K = 270 #This is the price for which we may buy a stock in the future
T = 1.0 #Time to maturity in years
r = 0.05 #Risk free rate for discounting
S0 = ticker.history(period="1d")["Close"].iloc[-1]

bs_price = black_scholes(S0, K, T, r, sigma)
mc_price = monte_carlo(S0, K, T, r, sigma, n_simulations=100000)

print(f"Black-Scholes price: {bs_price:.4f}")
print(f"Monte Carlo price: {mc_price:.4f}")
print(f"Differance: {abs(bs_price - mc_price):.4f}")

def plot_black_scholes_to_price(S0: float, K: float, T:float, r: float, sigma: float, n_points: int =100) -> None:
    """
    Here we calculate the range in which the stock's price may be
    I chose +- 0.7
    """
    fig_range = 0.7
    S0_min = S0 * (1-fig_range)
    S0_max = S0 * (1+ fig_range)

    S_values = np.linspace(S0_min, S0_max, n_points)

    O_values = [black_scholes(S, K, T, r, sigma) for S in S_values]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x = S_values,
        y = O_values,
        mode="lines",
        ))

    fig.update_layout(
        title = "Option Price as a Function of Stock Price Based on the Black Scholes Model",
        xaxis_title = "Stock price",
        yaxis_title = "Option price",
        template = "plotly_white"
    )
    fig.show()

def plot_monte_carlo_convergence(S0:float, K:float, T: float, r:float, sigma:float, max_sim: int=50000, step: int=500) -> None:
    bs_price = black_scholes(S0, K, T, r, sigma)
    sims = []
    estimates = []
    payoffs = []
    
    for i in range(1, max_sim + 1):
        path = goem_brown_motion(S0, r, sigma, T)
        ST = path[-1]
        payoffs.append(max(ST - K, 0))
        
        if i % step == 0:
            price = np.exp(-r*T) * np.mean(payoffs)
            sims.append(i)
            estimates.append(price)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=sims,
        y=estimates,
        mode="lines",
        name="Monte Carlo estimate"
    ))

    fig.add_trace(go.Scatter(
        x=sims,
        y=[bs_price]*len(sims),
        mode="lines",
        name="Black-Scholes",
        line=dict(dash="dash")
    ))

    fig.update_layout(
        title="Monte Carlo convergence to Black-Scholes",
        xaxis_title="Number of simulations",
        yaxis_title="Option price"
    )

    fig.show()

def plot_payoff_distribution(S0: float, K: float, T: float, r: float, sigma: float, n_sim: int=50000)->None:
    payoffs = []
    
    for _ in range(n_sim):
        path = goem_brown_motion(S0, r, sigma, T)
        ST = path[-1]
        payoffs.append(max(ST - K, 0))

    fig = px.histogram(
        payoffs,
        nbins=50,
        title="Distribution of option payoffs (Monte Carlo)",
        labels={"value": "Payoff"}
    )

    fig.show()

plot_black_scholes_to_price(S0, K, T, r, sigma)
plot_monte_carlo_convergence(S0, K, T, r, sigma)
plot_payoff_distribution(S0, K, T, r, sigma)
