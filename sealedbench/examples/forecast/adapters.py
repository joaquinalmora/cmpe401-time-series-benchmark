"""Synthetic scalar forecast adapters. The two causal examples filter by issue time."""


def scheduled_promo(rows, origin, horizon):
    # Promotion status for hour 4 was public at hour 0.
    return sum(row['value'] for row in rows if row['series'] == 'promo'
               and row['event_time'] == origin + horizon and row['available_at'] <= origin)


def causal_mean(rows, origin, horizon):
    vintages = {}
    for row in rows:
        if row['series'] == 'demand' and row['event_time'] <= origin and row['available_at'] <= origin:
            vintages[row['event_time']] = row['value']
    return sum(vintages.values()) / len(vintages)


def full_mean(rows, origin, horizon):
    values = [row['value'] for row in rows if row['series'] == 'demand']
    return sum(values) / len(values)


def centered(rows, origin, horizon):
    window = [row['value'] for row in rows if row['series'] == 'demand' and abs(row['event_time'] - origin) <= 1]
    return sum(window) / len(window)


def latest_revision(rows, origin, horizon):
    readings = [row for row in rows if row['series'] == 'demand' and row['event_time'] == 2]
    return readings[-1]['value']


def backlog(rows, origin, horizon):
    return sum(row['value'] for row in rows if row['series'] == 'backlog' and row['event_time'] <= origin)
