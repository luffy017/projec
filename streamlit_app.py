import sys, html, json, datetime as dt
import pandas as pd
import plotly.graph_objects as go_
import plotly.express as px
from pathlib import Path
import streamlit as st

# Works whether this file is in app/ or at the repository root (Streamlit Cloud).
HERE = Path(__file__).resolve().parent
ROOT = next((d for d in (HERE, HERE.parent) if (d/"src"/"predict.py").exists()), None)
st.set_page_config(page_title="Greenlight: movie forecast", page_icon="🎬", layout="wide")
need = ["src/config.py","src/data.py","src/features.py","src/predict.py","src/recommend.py","models/classifier.cbm",
        "models/regressor.cbm","models/meta.json","models/metrics.json","data/processed/movies_clean.json"]
missing = [f for f in need if ROOT is None or not (ROOT/f).exists()]
if missing:
    st.error("These files are missing from the repository: " + ", ".join(missing)); st.stop()
sys.path.insert(0, str(ROOT/"src"))
from predict import Predictor
from features import GENRES
from recommend import recommend, with_month

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Figtree:wght@400;600&display=swap');
.stApp{background:radial-gradient(ellipse 80% 45% at 50% -5%,#3b2f6b,#161329 70%) fixed #161329}
.stApp p,.stApp label,.stApp input{font-family:'Figtree',sans-serif}
.stApp h1,.stApp h3,.big{font-family:'Bricolage Grotesque',sans-serif!important}
.stApp h1{font-size:clamp(2rem,5vw,3.6rem);color:#fbf7ee;line-height:1.05}
[data-testid="stHeader"]{background:transparent}
[data-testid="stForm"]{background:#211d3b;border:1px solid #3a3463;border-radius:18px;padding:1.4rem}
[data-testid="stForm"] button[kind="primaryFormSubmit"]{width:100%;background:#f2b441;color:#161329;border:0;border-radius:999px;padding:.8rem}
[data-testid="stForm"] button[kind="primaryFormSubmit"] p{font-weight:600;font-size:1.05rem}
[data-testid="stSidebar"]{background:#1c1833}
.ticket{background:#fbf7ee;color:#221d3d;border-radius:18px;overflow:hidden;box-shadow:0 18px 50px #0007}
.ticket div.part{padding:1.4rem 1.6rem}
.tear{border-top:3px dashed #221d3d55;position:relative}
.tear:before,.tear:after{content:"";position:absolute;top:-14px;width:26px;height:26px;border-radius:50%;background:#1c1833}
.tear:before{left:-13px}.tear:after{right:-13px}
.big{font-size:3.4rem;font-weight:800;line-height:1.1}
.verdict{display:inline-block;padding:.3rem .9rem;border-radius:999px;color:#fff;font-weight:600}
.meter{height:12px;background:#221d3d1c;border-radius:9px;position:relative;margin:.8rem 0}
.meter i{display:block;height:100%;border-radius:9px}
.meter b{position:absolute;top:-4px;width:3px;height:20px;background:#221d3d}
.row{display:grid;grid-template-columns:11rem 1fr;gap:.8rem;align-items:center;margin:.45rem 0;color:#e9e5f7;font-size:.92rem}
.track{height:12px;position:relative;background:linear-gradient(90deg,transparent calc(50% - 1px),#fff5 50%,transparent calc(50% + 1px))}
.track i{position:absolute;height:100%;border-radius:6px}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the models…")
def get():
    P = Predictor()
    opts = {c: P.options(c) for c in ["directors","cast","production_companies","countries"]}
    return P, opts, sorted(P.data.original_language.dropna().unique())

P, opts, langs = get()
import base64

logo = ROOT / "logo.png"
if logo.exists():
    data = base64.b64encode(logo.read_bytes()).decode()
    icon = f'<img src="data:image/png;base64,{data}" style="width:90px;height:90px;object-fit:cover;border-radius:50%">'
else:
    icon = '<span style="font-size:4rem">🎬</span>'

st.markdown(f"""
<div style="display:flex;justify-content:center;align-items:center;gap:1rem;flex-wrap:wrap;text-align:center">
  {icon}
  <div class="big" style="color:#3ddc84;font-size:clamp(1.8rem,4vw,3rem)">Made by my nose </div>
</div>
""", unsafe_allow_html=True)
st.title("Will your film earn back twice its budget?")
st.write("Enter what you know before release. Two CatBoost models estimate the chance of success and the box-office revenue.")

with st.sidebar, st.form("movie"):
    title = st.text_input("Film title", "Untitled project", max_chars=80)
    a, b, c = st.container(), st.container(), st.container()
    budget_m = a.number_input("Budget ($ million)", 0.0, 500.0, 40.0, 5.0)
    runtime = b.number_input("Runtime (minutes)", 40, 300, 110)
    date = c.date_input("Release date", dt.date(2017,6,16), min_value=dt.date(1980,1,1), max_value=dt.date(2030,12,31))
    genres = st.multiselect("Genres", GENRES, ["Action","Adventure"])
    st.subheader("Cast and crew")
    st.caption("Add the director, actors and studio: their track records change the forecast.")
    directors = st.multiselect("Director", opts["directors"], placeholder="Type a name", accept_new_options=True)
    cast = st.multiselect("Lead actors, main star first", opts["cast"], max_selections=5, placeholder="Up to five names", accept_new_options=True)
    companies = st.multiselect("Production companies", opts["production_companies"], placeholder="Type a studio", accept_new_options=True)
    with st.expander("Country and language"):
        countries = st.multiselect("Production countries", opts["countries"], ["United States of America"])
        language = st.selectbox("Original language code", langs, langs.index("en"))
        n_lang = st.number_input("Number of spoken languages", 1, 10, 1)
    go = st.form_submit_button("Forecast this film", type="primary", width="stretch")

LABELS = {"budget":"Budget","budget_vs_recent":"Budget vs recent films","main_director":"Director","lead_actor":"Lead actor",
    "company_prior_success_rate":"Studio hit rate","company_prior_log_revenue":"Studio past revenue","company_prior_films":"Studio experience",
    "director_prior_success_rate":"Director hit rate","director_prior_log_revenue":"Director past revenue","director_prior_films":"Director experience",
    "cast_prior_success_rate":"Cast hit rate","cast_prior_log_revenue":"Cast past revenue","cast_prior_films":"Cast experience",
    "release_weekday":"Release weekday","release_month":"Release month","release_year":"Release year","original_language":"Language",
    "n_companies":"Number of studios","n_genres":"Number of genres","n_countries":"Number of countries","n_languages":"Spoken languages","runtime":"Runtime","us_production":"US production"}

if go:
    st.session_state.film = {"title": title, "budget": budget_m*1e6, "runtime": runtime, "release_date": date, "genres": genres,
        "directors": directors, "cast": cast, "production_companies": companies, "countries": countries,
        "original_language": language, "n_languages": n_lang}
movie = st.session_state.get("film")
if not movie:
    st.info("Fill in your film in the side panel, then press **Forecast this film**."); st.stop()
try:
    r = P.predict(movie)
except ValueError as e:
    st.error(f"{e} Enter a budget of at least 0.01 million."); st.stop()
title, date, budget = movie["title"], movie["release_date"], movie["budget"]
if str(date) > P.meta["data_end"]:
    st.caption("⚠️ This date is beyond the data (which ends in 2016): read every number as a rough extrapolation.")

def show(fig, height=380):
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10,r=10,t=40,b=10))
    st.plotly_chart(fig, width="stretch", theme=None)

p, cut = r["probability"], P.meta["threshold"]
color, word = ("#17806f","Likely successful") if r["success"] else ("#c2414e","Likely unsuccessful")
money = lambda x: f"${x/1e6:,.1f}M"
overview, advice, lab, similar, compare, about = st.tabs(["🎟️ Forecast","💡 Recommendations","🎛️ What-if lab","🎞️ Similar films","⚖️ Compare","ℹ️ Reliability"])

with overview:
    left, right = st.columns(2, gap="large")
    left.markdown(f'''<div class="ticket"><div class="part"><h3 style="color:#221d3d">{html.escape(title or "Untitled")}</h3>
<span class="verdict" style="background:{color}">{word}</span></div><div class="tear"></div><div class="part">
Estimated box-office revenue<div class="big">{money(r["revenue"])}</div>Rough 80% range: {money(r["low"])} to {money(r["high"])}</div></div>''', unsafe_allow_html=True)
    with right:
        show(go_.Figure(go_.Indicator(mode="gauge+number", value=p*100, number={"suffix":"%"}, title={"text":"Chance of doubling the budget"},
            gauge={"axis":{"range":[0,100]}, "bar":{"color":color}, "threshold":{"value":cut*100,"line":{"color":"#f2b441","width":4}}})), 320)
    if r["success"] != (r["revenue"] > 2*budget):
        st.info("The two models disagree, so treat this film as borderline.")
    d = r["drivers"].iloc[::-1]
    names = [LABELS.get(k, k.replace("genre_","Genre: ").replace("_"," ")) for k in d.index]
    show(go_.Figure(go_.Bar(x=d.values, y=names, orientation="h", marker_color=["#3fd0b5" if v>0 else "#ff7a85" for v in d.values]))
         .update_layout(title="What moved the success score (right raises it)"))

with advice:
    st.write("Each idea changes **one** thing and asks the models again.")
    best = recommend(P, movie, GENRES)
    if best.empty:
        st.success("No single change tested raises the success chance by 2 points or more.")
    for x in best.itertuples():
        with st.container(border=True):
            a, b, c = st.columns([3,1,1])
            a.markdown(f"**{x.change}**  \n{x.kind}")
            b.metric("Success chance", f"{x.probability:.0%}", f"{x.gain*100:+.0f} pts")
            c.metric("Revenue", money(x.revenue), f"{x.revenue_change/1e6:+,.1f}M")
    missing_info = [n for n, k in [("director","directors"),("lead actors","cast"),("studio","production_companies")] if not movie[k]]
    if missing_info:
        st.info("Add the " + ", ".join(missing_info) + " for a better informed forecast.")
    st.warning("These are the model's reactions, not proven causes, and a genre only makes sense if it fits the story. Gains do not add up, and a small gain may be noise. "
               "Check revenue too: a smaller budget can raise the ratio while lowering earnings.")

with lab:
    k = st.slider("Budget ($ million)", 1.0, 300.0, float(min(max(budget/1e6,1),300)), 1.0)
    grid = sorted({1,3,5,10,15,20,30,40,50,65,80,100,125,150,200,250,300, k})
    res = P.predict_many([{**movie, "budget": g*1e6} for g in grid])
    now = res.iloc[grid.index(k)]
    a, b = st.columns(2)
    a.metric("Success chance", f"{now.probability:.0%}", f"{(now.probability-p)*100:+.0f} pts")
    b.metric("Revenue estimate", money(now.revenue), f"{(now.revenue-r['revenue'])/1e6:+,.1f}M")
    a, b = st.columns(2)
    with a: show(px.line(x=grid, y=res.probability*100, markers=True, title="Success chance by budget", labels={"x":"Budget ($M)","y":"%"}).add_vline(x=k, line_dash="dash"))
    with b: show(px.line(x=grid, y=res.revenue/1e6, markers=True, title="Revenue by budget", labels={"x":"Budget ($M)","y":"$M"}).add_vline(x=k, line_dash="dash"))
    mon = P.predict_many([with_month(movie, i) for i in range(1,13)])
    show(px.bar(x=list("JFMAMJJASOND"), y=mon.probability*100, title="Success chance by release month", labels={"x":"","y":"%"})
         .update_xaxes(tickvals=list(range(12)), ticktext="Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
         .update_traces(x=list(range(12))))

with similar:
    u = P.data.dropna(subset=["budget","revenue"])
    u = u[u.genres.map(lambda g: bool(set(g) & set(movie["genres"]))) & u.budget.between(budget*.5, budget*2)]
    if len(u) < 5:
        st.info("Too few past films share a genre and budget range.")
    else:
        u = u.assign(result=(u.revenue > 2*u.budget).map({True:"Doubled budget", False:"Did not"}))
        st.metric(f"Share of {len(u)} similar past films that doubled their budget", f"{(u.result=='Doubled budget').mean():.0%}")
        fig = px.scatter(u, x="budget", y="revenue", color="result", hover_name="title", log_y=True,
                         color_discrete_map={"Doubled budget":"#3fd0b5","Did not":"#ff7a85"})
        fig.add_scatter(x=[budget], y=[r["revenue"]], mode="markers", name="Your film", marker=dict(size=20, symbol="star", color="#f2b441"))
        show(fig, 460)

with compare:
    saved = st.session_state.setdefault("saved", [])
    if st.button("Save this scenario"):
        saved.append({"Scenario": f"{len(saved)+1}. {title}", "Budget ($M)": budget/1e6, "Month": date.strftime("%b"),
                      "Success (%)": round(p*100,1), "Revenue ($M)": round(r["revenue"]/1e6,1)})
    if saved:
        t = pd.DataFrame(saved)
        st.dataframe(t, hide_index=True, width="stretch")
        show(px.bar(t, x="Scenario", y=["Success (%)","Revenue ($M)"], barmode="group"))
        st.download_button("Download as CSV", t.to_csv(index=False), "scenarios.csv", "text/csv")
    else:
        st.caption("Save a forecast, change the film, and save again to compare.")

with about:
    m = json.loads((ROOT/"models"/"metrics.json").read_text())
    a, b, c = st.columns(3)
    a.metric("Classifier ROC AUC", f"{m['classifier']['test']['roc_auc']:.2f}")
    b.metric("Classifier accuracy", f"{m['classifier']['test']['accuracy']:.0%}")
    c.metric("Regressor R² (log)", f"{m['regressor']['test']['r2_log']:.2f}")
    st.write(f"Measured on {m['n']['test']} films newer than the training films. Calling every film a success would be "
             f"{m['classifier']['test_positive_rate']:.0%} accurate, so the classifier is only slightly better. "
             "Use this tool to explore, not to decide investments.")
