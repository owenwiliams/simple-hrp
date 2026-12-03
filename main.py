import pandas as pd

from hrp.data import generate_data
from hrp.allocation import hrp_weights
from benchmarks import ivp_weights, equal_weights, min_variance_weights, portfolio_variance


def main():
    x, _ = generate_data()
    cov = x.cov()

    weights = pd.DataFrame({
        "HRP": hrp_weights(x),
        "IVP": ivp_weights(x),      # Inverse-Variance Portfolio
        "MinVar": min_variance_weights(x),      # from mean-variance algo Markowitz (1952)
        "Equal": equal_weights(x),
    })
    print(weights.round(3))
    print("\nIn-sample variance:")
    print(weights.apply(lambda w: portfolio_variance(w, cov)).round(4))

if __name__ == "__main__":
    main()