from typing import Dict, Any, List
import pandas as pd
import numpy as np
from scipy.stats import norm
from transport_market.analysis.fta_analysis import FTAAnalyzer
from transport_market.analysis.ev_adoption import EVAdoptionModel

def detect_infrastructure_edge(
    historical_data: pd.DataFrame,
    current_project_type: str,
    current_project_start_date: pd.Timestamp,
    current_project_estimated_duration_days: int,
    market_target_date: pd.Timestamp
) -> Dict[str, Any]:
    """
    Detects edge in infrastructure completion market.

    Args:
        historical_data: DataFrame of historical projects.
        current_project_type: Type of the current project (e.g., 'Rail').
        current_project_start_date: Start date of the project.
        current_project_estimated_duration_days: Initial estimated duration in days.
        market_target_date: The date by which the market asks if it will be complete.

    Returns:
        Dict with 'edge_detected', 'predicted_completion_date', 'probability_of_success'.
    """
    analyzer = FTAAnalyzer()
    stats = analyzer.analyze_by_type(historical_data)

    if current_project_type not in stats.index:
        return {"error": f"No historical data for project type: {current_project_type}"}

    # Get mean and std of schedule overrun ratio
    mean_overrun = stats.loc[current_project_type, 'schedule_overrun_ratio']['mean']
    std_overrun = stats.loc[current_project_type, 'schedule_overrun_ratio']['std']

    # Predict duration
    # We use a simple probabilistic model: Duration ~ Normal(Est * Mean, (Est * Std)^2)
    predicted_duration_days = current_project_estimated_duration_days * mean_overrun

    predicted_completion_date = current_project_start_date + pd.Timedelta(days=predicted_duration_days)

    # Calculate probability of finishing by market_target_date
    # Z = (Target_Duration - Predicted_Mean_Duration) / (Est * Std)
    target_duration_days = (market_target_date - current_project_start_date).days

    # Standard deviation of the actual duration distribution
    sigma_days = current_project_estimated_duration_days * std_overrun

    if sigma_days == 0:
        if predicted_duration_days <= target_duration_days:
            prob_success = 1.0
        else:
            prob_success = 0.0
    else:
        # We want P(Actual Duration <= Target Duration)
        z_score = (target_duration_days - predicted_duration_days) / sigma_days
        prob_success = norm.cdf(z_score)

    return {
        "project_type": current_project_type,
        "predicted_completion_date": predicted_completion_date,
        "market_target_date": market_target_date,
        "probability_of_success": prob_success,
        "edge_detected": True
    }

def detect_ev_share_edge(
    historical_years: np.ndarray,
    historical_shares: np.ndarray,
    target_year: int,
    market_target_share: float
) -> Dict[str, Any]:
    """
    Detects edge in EV market share prediction.

    Args:
        historical_years: Array of years.
        historical_shares: Array of market shares.
        target_year: Year to predict for.
        market_target_share: The share value the market is betting on (e.g., "Will exceed X%").

    Returns:
        Dict with prediction and edge signal.
    """
    model = EVAdoptionModel()

    # Fit logistic model
    model.fit_model(historical_years, historical_shares, model_type='logistic')
    pred_logistic = model.predict(np.array([target_year]))[0]

    # Calculate simple confidence interval based on historical residuals
    y_pred_hist = model.predict(historical_years)
    residuals = historical_shares - y_pred_hist
    std_resid = np.std(residuals)

    # Probability that Actual Share > Market Target Share
    # Assuming prediction error is normally distributed N(0, std_resid^2) around the point estimate.
    # We want P(Share > Target) = P(Prediction + Error > Target) = P(Error > Target - Prediction)
    # = 1 - P(Error <= Target - Prediction)

    if std_resid > 0:
        z = (market_target_share - pred_logistic) / std_resid
        probability_exceeds = 1 - norm.cdf(z)
    else:
        probability_exceeds = 1.0 if pred_logistic > market_target_share else 0.0

    return {
        "target_year": target_year,
        "predicted_share": pred_logistic,
        "market_target_share": market_target_share,
        "probability_exceeds_target": probability_exceeds,
        "std_resid": std_resid
    }
