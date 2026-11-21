def forecast(rows, origin, horizon):
    """Carry the latest Q1 estimate in the supplied archive forward one day."""
    return rows[-1]['value']
