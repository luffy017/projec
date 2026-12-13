"""What-if search: change one controllable thing at a time and ask the models again."""
import datetime as dt
import calendar
import pandas as pd

def with_month(m, month):
    d = m["release_date"]
    day = min(d.day, 28)
    new = dt.date(d.year, month, day)
    new += dt.timedelta(days=(d.weekday()-new.weekday()) % 7)   # keep the weekday, which is not advised on
    return {**m, "release_date": new}

def candidates(m, genres):
    out = [("Release", f"Release in {calendar.month_name[i]}", with_month(m, i)) for i in range(1,13) if i != m["release_date"].month]
    out += [("Budget", f"{'Cut' if k<1 else 'Raise'} the budget to ${m['budget']*k/1e6:,.1f}M", {**m, "budget": m["budget"]*k}) for k in (.6,.8,1.2,1.5)]
    out += [("Runtime", f"Make the runtime {m['runtime']+k} minutes", {**m, "runtime": m["runtime"]+k}) for k in (-20,-10,10,20) if 75 <= m["runtime"]+k <= 180]
    out += [("Genre", f"Add the {g} genre", {**m, "genres": m["genres"]+[g]}) for g in genres if g not in m["genres"] and g != "Documentary"]
    return out

def recommend(P, movie, genres, min_gain=0.02):
    c = candidates(movie, genres)
    res = P.predict_many([movie] + [x[2] for x in c])
    base = res.iloc[0]
    t = res.iloc[1:].reset_index(drop=True)
    t["kind"], t["change"] = [x[0] for x in c], [x[1] for x in c]
    t["gain"] = t.probability - base.probability
    t["revenue_change"] = t.revenue - base.revenue
    best = t[t.gain >= min_gain].sort_values("gain", ascending=False)
    return best.groupby("kind", sort=False).head(2).head(6)
