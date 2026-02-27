import pandas as pd
import numpy as np

class FTAAnalyzer:
    """
    Analyzes Federal Transit Administration (FTA) project data to model cost and schedule overruns.
    """

    def __init__(self):
        pass

    def calculate_overruns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates cost and schedule overruns for a given DataFrame of projects.

        Args:
            df: DataFrame containing project data. Must have columns:
                - 'estimated_cost'
                - 'actual_cost'
                - 'estimated_duration'
                - 'actual_duration'

        Returns:
            DataFrame with added 'cost_overrun_ratio' and 'schedule_overrun_ratio' columns.
        """
        # Ensure copy to avoid setting on copy warning
        df = df.copy()

        # Calculate Cost Overrun Ratio (Actual / Estimated)
        # A ratio > 1.0 indicates an overrun.
        if 'estimated_cost' in df.columns and 'actual_cost' in df.columns:
            df['cost_overrun_ratio'] = df['actual_cost'] / df['estimated_cost']

        # Calculate Schedule Overrun Ratio (Actual / Estimated)
        # A ratio > 1.0 indicates a delay.
        if 'estimated_duration' in df.columns and 'actual_duration' in df.columns:
            df['schedule_overrun_ratio'] = df['actual_duration'] / df['estimated_duration']

        return df

    def analyze_by_type(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregates overrun statistics by project type.

        Args:
            df: DataFrame with overrun ratios calculated. Must have 'project_type' column.

        Returns:
            DataFrame with aggregated statistics (mean, median, std) for cost and schedule overruns.
        """
        if 'cost_overrun_ratio' not in df.columns or 'schedule_overrun_ratio' not in df.columns:
            df = self.calculate_overruns(df)

        if 'project_type' not in df.columns:
            raise ValueError("DataFrame must contain 'project_type' column for analysis.")

        stats = df.groupby('project_type')[['cost_overrun_ratio', 'schedule_overrun_ratio']].agg(
            ['mean', 'median', 'std', 'count']
        )

        return stats
