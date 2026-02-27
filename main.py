import pandas as pd
import numpy as np
from transport_market.edge_detection import detect_infrastructure_edge, detect_ev_share_edge
import matplotlib.pyplot as plt

def generate_synthetic_fta_data(n=100):
    """Generates synthetic FTA project data."""
    np.random.seed(42)

    types = ['Rail', 'Road', 'Bus']
    data = []

    for _ in range(n):
        p_type = np.random.choice(types)
        est_cost = np.random.lognormal(mean=5, sigma=1) * 1e6 # Millions
        est_duration = np.random.lognormal(mean=6, sigma=0.5) # Days (~400 days)

        # Add biases based on type
        if p_type == 'Rail':
            cost_overrun = np.random.normal(1.4, 0.2)
            schedule_overrun = np.random.normal(1.5, 0.3)
        elif p_type == 'Road':
            cost_overrun = np.random.normal(1.1, 0.1)
            schedule_overrun = np.random.normal(1.2, 0.15)
        else: # Bus
            cost_overrun = np.random.normal(1.05, 0.05)
            schedule_overrun = np.random.normal(1.1, 0.1)

        actual_cost = est_cost * cost_overrun
        actual_duration = est_duration * schedule_overrun

        data.append({
            'project_type': p_type,
            'estimated_cost': est_cost,
            'actual_cost': actual_cost,
            'estimated_duration': est_duration,
            'actual_duration': actual_duration
        })

    return pd.DataFrame(data)

def generate_synthetic_ev_sales():
    """Generates synthetic EV market share history."""
    years = np.arange(2015, 2024)
    # Sigmoid growth
    shares = 0.5 / (1 + np.exp(-0.5 * (years - 2025)))
    # Add some noise
    shares += np.random.normal(0, 0.005, size=len(years))
    return years, shares

def main():
    print("=== Transportation Prediction Market System ===")

    # 1. Infrastructure Edge Detection
    print("\n--- Infrastructure Project Analysis ---")
    fta_data = generate_synthetic_fta_data()

    # Scenario: High Speed Rail Project
    # Market asks: Will it complete by Dec 31, 2028?
    # Project started Jan 1, 2024. Estimated duration 4 years (1460 days).
    start_date = pd.Timestamp("2024-01-01")
    est_duration = 1460
    market_target_date = pd.Timestamp("2028-12-31")

    print(f"Project: High Speed Rail")
    print(f"Start: {start_date.date()}")
    print(f"Est Duration: {est_duration} days")
    print(f"Market Target: {market_target_date.date()}")

    infra_result = detect_infrastructure_edge(
        historical_data=fta_data,
        current_project_type='Rail',
        current_project_start_date=start_date,
        current_project_estimated_duration_days=est_duration,
        market_target_date=market_target_date
    )

    if "error" in infra_result:
        print(f"Error: {infra_result['error']}")
    else:
        print(f"Predicted Completion: {infra_result['predicted_completion_date'].date()}")
        print(f"Probability of Success (by Target): {infra_result['probability_of_success']:.2%}")
        if infra_result['probability_of_success'] < 0.2:
            print("SIGNAL: SHORT (High probability of overrun)")
        elif infra_result['probability_of_success'] > 0.8:
            print("SIGNAL: LONG (High probability of completion)")
        else:
            print("SIGNAL: NEUTRAL")

    # 2. EV Market Share Edge Detection
    print("\n--- EV Market Share Analysis ---")
    years, shares = generate_synthetic_ev_sales()

    print("Historical Data:")
    for y, s in zip(years, shares):
        print(f"  {y}: {s:.2%}")

    # Scenario: Will EV share exceed 30% in 2026?
    target_year = 2026
    market_target_share = 0.30

    ev_result = detect_ev_share_edge(
        historical_years=years,
        historical_shares=shares,
        target_year=target_year,
        market_target_share=market_target_share
    )

    print(f"Target Year: {target_year}")
    print(f"Market Threshold: {market_target_share:.2%}")
    print(f"Predicted Share: {ev_result['predicted_share']:.2%}")
    print(f"Probability > Threshold: {ev_result['probability_exceeds_target']:.2%}")

    if ev_result['probability_exceeds_target'] > 0.7:
         print("SIGNAL: LONG (Likely to exceed)")
    elif ev_result['probability_exceeds_target'] < 0.3:
         print("SIGNAL: SHORT (Unlikely to exceed)")
    else:
         print("SIGNAL: NEUTRAL")

if __name__ == "__main__":
    main()
