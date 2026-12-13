import sys, html, datetime as dt
from pathlib import Path
import streamlit as st

# Works whether this file is in app/ or at the repository root (Streamlit Cloud).
HERE = Path(__file__).resolve().parent
ROOT = next((d for d in (HERE, HERE.parent) if (d/"src"/"predict.py").exists()), None)
st.set_page_config(page_title="Greenlight: movie forecast", page_icon="🎬", layout="wide")
need = ["src/config.py","src/data.py","src/features.py","src/predict.py","models/classifier.cbm",
        "models/regressor.cbm","models/meta.json","data/processed/movies_clean.json"]
missing = [f for f in need if ROOT is None or not (ROOT/f).exists()]
if missing:
    st.error("These files are missing from the repository: " + ", ".join(missing)); st.stop()
sys.path.insert(0, str(ROOT/"src"))
from predict import Predictor
from features import GENRES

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
st.title("Will your film earn back twice its budget?")
st.write("Enter what you know before release. Two CatBoost models estimate the chance of success and the box-office revenue.")

left, right = st.columns([1.15, 1], gap="large")
with left, st.form("movie"):
    title = st.text_input("Film title", "Untitled project", max_chars=80)
    a, b, c = st.columns(3)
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
    "release_weekday":"Release weekday","release_month":"Release month","release_year":"Release year","original_language":"Language"}

with right:
    if not go:
        st.markdown('<div class="ticket"><div class="part"><div class="big">🎟️</div><h3 style="color:#221d3d">Your forecast appears here</h3>'
                    'Fill in the film, then press <b>Forecast this film</b>.</div></div>', unsafe_allow_html=True)
        st.stop()
    try:
        with st.spinner("Forecasting…"):
            r = P.predict({"title": title, "budget": budget_m*1e6, "runtime": runtime, "release_date": date, "genres": genres,
                "directors": directors, "cast": cast, "production_companies": companies, "countries": countries,
                "original_language": language, "n_languages": n_lang})
    except ValueError as e:
        st.error(f"{e} Enter a budget of at least 0.01 million."); st.stop()
    p, cut = r["probability"], P.meta["threshold"]
    color, word = ("#17806f","Likely successful") if r["success"] else ("#c2414e","Likely unsuccessful")
    money = lambda x: f"${x/1e6:,.1f}M"
    st.markdown(f'''<div class="ticket"><div class="part"><h3 style="color:#221d3d">{html.escape(title or "Untitled")}</h3>
<span class="verdict" style="background:{color}">{word}</span>
<div class="big">{p:.0%}</div>chance of earning more than twice the budget
<div class="meter"><i style="width:{p*100:.0f}%;background:{color}"></i><b style="left:{cut*100:.0f}%"></b></div>
<small>The marker shows the {cut:.0%} cut-off.</small></div>
<div class="tear"></div><div class="part">Estimated box-office revenue<div class="big">{money(r["revenue"])}</div>
Rough 80% range: {money(r["low"])} to {money(r["high"])}</div></div>''', unsafe_allow_html=True)
    st.write("")
    if r["success"] != (r["revenue"] > 2*budget_m*1e6):
        st.info("The two models disagree, so treat this film as borderline.")
    st.subheader("What moved the success score")
    st.caption("Green bars raise it. Red bars lower it.")
    top = r["drivers"].abs().max() or 1
    rows = ""
    for k, v in r["drivers"].items():
        name = LABELS.get(k, k.replace("genre_","Genre: ").replace("n_","Number of ",1) if k.startswith(("genre_","n_")) else k.replace("_"," ").capitalize())
        side = "left:50%;background:#3fd0b5" if v > 0 else "right:50%;background:#ff7a85"
        rows += f'<div class="row"><span>{html.escape(name)}</span><div class="track"><i style="{side};width:{abs(v)/top*50:.1f}%"></i></div></div>'
    st.markdown(rows, unsafe_allow_html=True)
    if str(date) > P.meta["data_end"]:
        st.warning("This date is beyond the data (which ends in 2016), so read the forecast as a rough extrapolation.")
    st.caption("A study tool based on past patterns. It is only moderately accurate and should not guide investments.")
