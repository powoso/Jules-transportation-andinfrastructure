import numpy as np
from scipy.optimize import curve_fit

class EVAdoptionModel:
    """
    Models EV adoption using S-curves (Logistic) and Bass Diffusion models.
    """

    def __init__(self):
        self.params = None
        self.model_type = None

    @staticmethod
    def logistic_function(t, L, k, t0):
        """
        Logistic Growth Function.

        Args:
            t: Time (years).
            L: Carrying capacity (max market share).
            k: Growth rate.
            t0: Midpoint of the sigmoid (year of peak growth).
        """
        return L / (1 + np.exp(-k * (t - t0)))

    @staticmethod
    def bass_diffusion_function(t, p, q, M):
        """
        Bass Diffusion Model for new product adoption.

        Args:
            t: Time (years).
            p: Coefficient of innovation (external influence).
            q: Coefficient of imitation (internal influence).
            M: Market potential (total adopters).

        Returns:
            Cumulative adoption at time t.
        """
        # Simplification: Integrating the rate of adoption
        # N(t) = M * (1 - e^(-(p+q)t)) / (1 + (q/p)e^(-(p+q)t))

        numerator = 1 - np.exp(-(p + q) * t)
        denominator = 1 + (q / p) * np.exp(-(p + q) * t)
        return M * (numerator / denominator)

    def fit_model(self, t, y, model_type='logistic', p0=None):
        """
        Fits the chosen model to the historical data.

        Args:
            t: Array of years (e.g., [2015, 2016, ...]).
            y: Array of market share or cumulative sales.
            model_type: 'logistic' or 'bass'.
            p0: Initial guess for parameters.
        """
        self.model_type = model_type

        if model_type == 'logistic':
            if p0 is None:
                p0 = [max(y) * 2, 0.5, np.mean(t)] # Simple heuristics

            try:
                self.params, _ = curve_fit(self.logistic_function, t, y, p0=p0, maxfev=10000)
            except RuntimeError as e:
                print(f"Error fitting logistic model: {e}")
                self.params = None

        elif model_type == 'bass':
            # For Bass model, t usually starts at 0. So we shift t if needed or assume t is relative.
            # Here we assume t is years, but Bass expects t=0, 1, 2...
            t_rel = t - t[0]

            if p0 is None:
                p0 = [0.03, 0.38, max(y) * 5] # Typical Bass p, q starting points

            try:
                self.params, _ = curve_fit(self.bass_diffusion_function, t_rel, y, p0=p0, maxfev=10000)
                # Store t_start to adjust predictions later
                self.t_start = t[0]
            except RuntimeError as e:
                print(f"Error fitting Bass model: {e}")
                self.params = None
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def predict(self, t_future):
        """
        Predicts market share for future years.

        Args:
            t_future: Array of future years.

        Returns:
            Predicted values.
        """
        if self.params is None:
            raise ValueError("Model has not been fitted yet.")

        if self.model_type == 'logistic':
            return self.logistic_function(t_future, *self.params)

        elif self.model_type == 'bass':
            t_rel = t_future - self.t_start
            return self.bass_diffusion_function(t_rel, *self.params)
