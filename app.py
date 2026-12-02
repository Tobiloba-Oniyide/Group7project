import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shop Customer Segments", page_icon="🛒", layout="wide")

# The same columns, in the same order, that the model was trained on in Colab
FEATURES = ["Income", "TotalSpending", "TotalPurchases", "TotalChildren"]

# Optional: once you have checked your groups in Colab, you can name them yourself.
# Example: CUSTOM_NAMES = {0: "Loyal big spenders", 1: "Budget families"}
CUSTOM_NAMES = {}

COLORS = ["#2F7D5B", "#E08A1E", "#3B6EA8", "#8A4F9E", "#C8553D", "#4D8F8B"]

# Marketing advice for each type of group
ADVICE = {
    "Premium shoppers": "Your best customers. Offer early access to new products, loyalty rewards and personal recommendations. They buy for quality, so avoid heavy discounts.",
    "Cautious high earners": "They can afford more but spend little. Show them the full range with bundles, tasting offers and limited-time launches to grow their basket.",
    "Enthusiastic spenders": "They spend a lot compared with their income and are likely loyal. Reward them with loyalty points and bundle deals to keep them.",
    "Budget shoppers": "Price-sensitive customers. Use discounts, coupons, multi-buy deals and value packs. Keep messages short and focused on savings.",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F4F7F5; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1100px; }
h1, h2, h3 { font-family: 'Bricolage Grotesque', sans-serif !important; color: #0F3D2E; }

.hero { background: #0F3D2E; color: white; border-radius: 20px; padding: 2.2rem 2.4rem; margin-bottom: 1.5rem; }
.hero h1 { color: white !important; font-size: 2.6rem; margin: 0 0 .4rem 0; font-weight: 800; }
.hero p { color: #BFDCCD; font-size: 1.1rem; margin: 0; max-width: 560px; }

.card { background: white; border-radius: 16px; padding: 1.4rem 1.6rem; border: 1px solid #DCE6E0; margin-bottom: 1rem; }
.result { border-left: 10px solid var(--c); }
.chip { display: inline-block; background: var(--c); color: white; border-radius: 99px; padding: .15rem .8rem; font-size: .85rem; font-weight: 700; }
.result h2 { font-size: 2rem; margin: .6rem 0 .4rem 0; }
.result p, .card p { color: #3D4F46; line-height: 1.6; margin: 0; }
.empty { color: #5A6B62; text-align: center; padding: 3rem 1rem; }
.empty h3 { margin-bottom: .3rem; }
.small { font-size: .95rem; color: #3D4F46; margin: .2rem 0; }
.selected { box-shadow: 0 0 0 3px var(--c); }

div[data-testid="stForm"] { background: white; border-radius: 16px; border: 1px solid #DCE6E0; padding: 1.4rem; }
.stButton button, div[data-testid="stFormSubmitButton"] button {
    background: #0F3D2E; color: white; border-radius: 10px; border: none; font-weight: 700; padding: .6rem 1.4rem; width: 100%;
}
.stButton button:hover, div[data-testid="stFormSubmitButton"] button:hover { background: #2F7D5B; color: white; }
button[data-baseweb="tab"] { font-weight: 700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


def build_segments(model, scaler):
    # Convert the scaled cluster centres back to real values (income, spending, ...)
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    average = centers.mean()

    segments = []
    for i in range(len(centers)):
        row = centers.iloc[i]
        high_income = row["Income"] > average["Income"]
        high_spending = row["TotalSpending"] > average["TotalSpending"]
        has_kids = row["TotalChildren"] > average["TotalChildren"]

        if high_income and high_spending:
            base = "Premium shoppers"
        elif high_income:
            base = "Cautious high earners"
        elif high_spending:
            base = "Enthusiastic spenders"
        else:
            base = "Budget shoppers"

        kids_text = "with kids" if has_kids else "without kids"
        name = CUSTOM_NAMES.get(i, base + " " + kids_text)
        if has_kids:
            extra = " Family-size packs and holiday or back-to-school offers work well."
        else:
            extra = " Convenience items, treats and premium products for one or two people work well."

        segments.append({"id": i, "name": name, "advice": ADVICE[base] + extra, "means": row})

    # If two groups ended up with the same name, add the group number
    names = [s["name"] for s in segments]
    for s in segments:
        if names.count(s["name"]) > 1:
            s["name"] = s["name"] + " (group " + str(s["id"] + 1) + ")"
    return segments


# ---------- Page ----------
st.markdown(
    """
    <div class="hero">
        <h1>Know your customers.</h1>
        <p>Enter a customer's details to see which group they belong to and how to market to them.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("Model files not found. Put kmeans_model.pkl and scaler.pkl in the same folder as app.py.")
    st.stop()

segments = build_segments(model, scaler)

tab1, tab2 = st.tabs(["Predict a customer", "All customer groups"])

with tab1:
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        with st.form("customer_form"):
            st.subheader("Customer details")
            income = st.number_input("Yearly income", min_value=0, value=50000, step=1000)
            spending = st.number_input(
                "Total spending", min_value=0, value=600, step=50,
                help="All product categories added together (wine, fruits, meat, fish, sweets, gold).",
            )
            purchases = st.number_input(
                "Total purchases", min_value=0, value=12, step=1,
                help="Web, catalog and store purchases added together.",
            )
            children = st.number_input(
                "Children at home", min_value=0, max_value=6, value=1, step=1,
                help="Kids and teenagers added together.",
            )
            submitted = st.form_submit_button("Find customer group")

    with right:
        if submitted:
            customer = pd.DataFrame([[income, spending, purchases, children]], columns=FEATURES)
            cluster = int(model.predict(scaler.transform(customer))[0])
            st.session_state["cluster"] = cluster

            seg = segments[cluster]
            color = COLORS[cluster % len(COLORS)]
            st.markdown(
                f"""
                <div class="card result" style="--c:{color}">
                    <span class="chip">Group {cluster + 1}</span>
                    <h2>{seg["name"]}</h2>
                    <p>{seg["advice"]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**This customer compared with the group average**")
            cols = st.columns(4)
            values = [income, spending, purchases, children]
            for col, feature, value in zip(cols, FEATURES, values):
                average = seg["means"][feature]
                col.metric(feature, f"{value:,.0f}", f"{value - average:+,.0f} vs group", delta_color="off")
        else:
            st.markdown(
                """
                <div class="card empty">
                    <h3>No customer yet</h3>
                    <p>Fill in the details and select Find customer group.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab2:
    st.subheader("Customer groups found by the model")
    chosen = st.session_state.get("cluster")
    cols = st.columns(2, gap="large")
    for seg in segments:
        color = COLORS[seg["id"] % len(COLORS)]
        selected = " selected" if seg["id"] == chosen else ""
        means = seg["means"]
        with cols[seg["id"] % 2]:
            st.markdown(
                f"""
                <div class="card{selected}" style="--c:{color}">
                    <span class="chip">Group {seg["id"] + 1}</span>
                    <h3>{seg["name"]}</h3>
                    <p class="small">Average income: <b>{means["Income"]:,.0f}</b></p>
                    <p class="small">Average spending: <b>{means["TotalSpending"]:,.0f}</b></p>
                    <p class="small">Average purchases: <b>{means["TotalPurchases"]:,.1f}</b></p>
                    <p class="small">Average children at home: <b>{means["TotalChildren"]:,.1f}</b></p>
                    <p style="margin-top:.7rem">{seg["advice"]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
