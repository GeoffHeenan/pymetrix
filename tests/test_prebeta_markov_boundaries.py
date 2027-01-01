"""Independent pre-beta regression cases; analytical expectations."""
import numpy as np
import pytest
from pymetrix import MarkovChain, tauchen_var
from pymetrix.errors import SpecificationError

def test_fractional_grid_count_rejected():
    with pytest.raises(SpecificationError):
        tauchen_var([3.5, 3], np.eye(2)*0.5, np.eye(2))

def test_single_state_mixing_time_zero():
    assert MarkovChain([[1.0]]).mixing_time() == 0

def test_initial_distribution_already_within_tolerance():
    chain = MarkovChain([[0.6, 0.4], [0.4, 0.6]])
    assert chain.mixing_time(tolerance=0.6) == 0
