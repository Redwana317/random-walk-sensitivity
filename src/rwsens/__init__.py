"""rwsens: random-walk rankings and their sensitivity to single-link changes.

Group 34, Direction 3 (CourseWorks). See README.md for usage.
"""
from .core import (
    build_graph,
    transition_matrix,
    damped_matrix,
    stationary_exact,
    power_iteration,
    simulate_walk,
    classify_pure,
    single_link_changes,
    apply_change,
    sensitivity_table,
    linear_prediction,
    kendall_tau_distance,
    period,
)

__version__ = "1.0.0"
