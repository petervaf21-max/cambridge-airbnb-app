"""
Name:       Peter Vafiadis
CS230:      Section 2
Data:       Airbnb Listings and Reviews (Cambridge, MA)
            Inside Airbnb, CC BY 4.0
            https://insideairbnb.com/get-the-data/
URL:        (add Streamlit Cloud link after deploying)

Description:
This app helps a summer intern find a place to stay in Cambridge for
1-3 months. It shows which neighborhoods have listings the intern can
book for their budget and stay length, how prices compare by room type,
and where the most in-demand listings are on a map.

LLMs used: Claude (Anthropic), ChatGPT (OpenAI)
References: Streamlit docs, pandas docs, matplotlib docs, pydeck docs
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import pydeck as pdk
import streamlit as st

#[DEPLOY] IDENTIFY & EXPLAIN – os.path.join() makes a portable path.
# Example: APP_FOLDER + airbnb_camb_listings.csv locates the data file.
APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
LISTINGS_FILE = os.path.join(APP_FOLDER, "airbnb_camb_listings.csv")

#[DICT_DRIVEN] IDENTIFY & EXPLAIN – dict lookup stores room details.
# Example: ROOM_TYPES["Private room"]["hex"] returns "#00A699".
ROOM_TYPES = {
    "Entire home/apt": {
        "label": "Entire home or apartment",
        "hex": "#FF5A5F",
        "rgb": [255, 90, 95],
        "about": "The whole place to yourself.",
    },
    "Private room": {
        "label": "Private room",
        "hex": "#00A699",
        "rgb": [0, 166, 153],
        "about": "Your own bedroom; kitchen and living areas are shared.",
    },
    "Shared room": {
        "label": "Shared room",
        "hex": "#767676",
        "rgb": [118, 118, 118],
        "about": "A sleeping space shared with others.",
    },
    "Hotel room": {
        "label": "Hotel room",
        "hex": "#FC642D",
        "rgb": [252, 100, 45],
        "about": "A room in a hotel or similar building.",
    },
}

NAME_KEYWORDS = {
    "parking": "Mentions parking",
    "mit": "Mentions MIT",
    "harvard": "Mentions Harvard",
}


@st.cache_data
def load_listings(path=LISTINGS_FILE):
    df = pd.read_csv(path)

    total_listings = len(df)
    df = df.drop(columns=["neighbourhood_group"], errors="ignore")
    df["price"] = pd.to_numeric(
        df["price"].astype(str).str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    df["minimum_nights"] = pd.to_numeric(df["minimum_nights"], errors="coerce")
    df["number_of_reviews_ltm"] = pd.to_numeric(
        df["number_of_reviews_ltm"], errors="coerce"
    )
    df = df.dropna(subset=["price", "minimum_nights"])
    df = df[(df["price"] > 0) & (df["minimum_nights"] >= 1)].copy()
    df["minimum_nights"] = df["minimum_nights"].astype(int)

    df["neighbourhood"] = df["neighbourhood"].str.strip()
    df["room_type"] = df["room_type"].str.strip()

    #[STR_CLEAN] IDENTIFY & EXPLAIN – strip() and lower() clean names.
    # Example: "  Near MIT  " becomes "near mit" for keyword matching.
    df["name_clean"] = df["name"].fillna("").str.strip().str.lower()
    df["name_clean"] = df["name_clean"].str.replace("&", "and")
    df["mentions_parking"] = df["name_clean"].str.contains("parking")
    df["mentions_mit"] = df["name_clean"].str.contains(r"\bmit\b")
    df["mentions_harvard"] = df["name_clean"].str.contains("harvard")
    return df, total_listings


def room_label(room_type):
    return ROOM_TYPES[room_type]["label"]


def keyword_label(keyword):
    if keyword == "Any":
        return "Anything"
    return NAME_KEYWORDS[keyword]


def filter_listings(df, max_price, stay_nights, keyword="Any"):
    under_budget = df["price"] <= max_price
    stay_fits = df["minimum_nights"] <= stay_nights
    matches = df[under_budget & stay_fits]

    if keyword != "Any":
        matches = matches[matches["mentions_" + keyword]]
    return matches


def show_home(df, total_listings):
    st.header("Welcome")
    st.write(
        "Moving to Cambridge for a summer internship? This app uses Airbnb "
        "listings from September 2026 to answer three questions:"
    )
    st.markdown(
        "1. **Where do listings meet my budget and stay length?**\n"
        "2. **How do prices compare by room type in the neighborhoods "
        "I like?**\n"
        "3. **Where are the most in-demand listings I can afford?**"
    )
    st.write(
        "Set your budget, stay length, and keyword filter in the sidebar, "
        "then pick a question from the menu."
    )

    st.subheader("Room types")
    for room_type in ROOM_TYPES:
        info = ROOM_TYPES[room_type]
        st.markdown(f"**{info['label']}:** {info['about']}")

    st.subheader("Cautions")
    st.write(
        f"Only {len(df)} of {total_listings} listings have a valid price and "
        "a minimum stay, so the rest are left out. Prices are the host's "
        "nightly price on the day the data was collected; actual availability "
        "is not verified. A long stay may "
        "get a discount or cost more with fees."
    )


def show_q1(df, max_price, stay_nights):
    st.header("Question 1: Where do listings meet my budget and stay length?")
    st.write(
        f"Neighborhoods with listings at or below **${max_price}/night** "
        "that allow "
        f"a stay of **{stay_nights} nights**."
    )

    if df.empty:
        st.warning(
            "No listings match. Try raising your maximum price, "
            "lengthening your stay, or setting the keyword filter to Any."
        )
        return

    summary = df.groupby("neighbourhood").agg(
        listings=("id", "count"),
        median_price=("price", "median"),
    )
    summary = summary.sort_values("listings", ascending=False)
    summary["median_price"] = summary["median_price"].round(0).astype(int)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(summary.index, summary["listings"], color="#FF5A5F")
    ax.invert_yaxis()
    ax.bar_label(bars, padding=3)
    ax.set_title(
        f"Matching listings at or below ${max_price}/night "
        f"for a {stay_nights}-night stay"
    )
    ax.set_xlabel("Number of listings")
    ax.set_ylabel("Neighborhood")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    table = summary.reset_index()
    table.columns = ["Neighborhood", "Listings", "Median price ($/night)"]
    st.dataframe(table, hide_index=True)

    st.caption(
        f"{len(df)} listings match. Prices use the median because a "
        "few very expensive listings pull the average up. Neighborhoods "
        "with fewer than 5 listings may not be representative."
    )


def show_q2(df, max_price, stay_nights):
    st.header("Question 2: How do prices compare by room type?")

    if df.empty:
        st.warning("No listings match your sidebar settings.")
        return

    counts = df["neighbourhood"].value_counts()
    neighborhood_options = sorted(counts.index)
    default_neighborhoods = list(counts.index[:4])

    chosen_neighborhoods = st.multiselect(
        "Neighborhoods I'm considering",
        neighborhood_options,
        default=default_neighborhoods,
    )
    room_options = [rt for rt in ROOM_TYPES if rt in df["room_type"].values]
    chosen_rooms = st.multiselect(
        "Room types",
        room_options,
        default=room_options,
        format_func=room_label,
    )

    #[INPUT_CHECK] IDENTIFY & EXPLAIN – if not checks empty selections.
    # Example: an empty room selection shows a message and stops Q2.
    if not chosen_neighborhoods or not chosen_rooms:
        st.info("Pick at least one neighborhood and one room type.")
        return

    in_neighborhoods = df["neighbourhood"].isin(chosen_neighborhoods)
    in_rooms = df["room_type"].isin(chosen_rooms)
    selected = df[in_neighborhoods & in_rooms]

    if selected.empty:
        st.warning(
            "None of those room types are available in those "
            "neighborhoods within your budget and stay length."
        )
        return

    pivot = selected.pivot_table(
        index="neighbourhood",
        columns="room_type",
        values="price",
        aggfunc="median",
    )
    pivot = pivot.round(0)

    fig, ax = plt.subplots(figsize=(9, 5))
    #[AI_REWRITE] REVISE / REWRITE – pivot.plot() replaces manual bars.
    # Example: kind="bar" groups room-type price bars by neighborhood.
    colors = [ROOM_TYPES[rt]["hex"] for rt in pivot.columns]  # Set colors.
    labels = [room_label(rt) for rt in pivot.columns]  # Get readable names.
    pivot.plot(kind="bar", ax=ax, color=colors, rot=20)  # Draw grouped bars.
    ax.legend(labels, title="Room type")  # Label the room types.
    plt.setp(ax.get_xticklabels(), ha="right")  # Align neighborhood names.
    ax.set_title(
        f"Median nightly price by room type (under ${max_price}, "
        f"{stay_nights}-night stay)"
    )
    ax.set_xlabel("Neighborhood")
    ax.set_ylabel("Median price ($ per night)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    count_table = selected.pivot_table(
        index="neighbourhood",
        columns="room_type",
        values="id",
        aggfunc="count",
        fill_value=0,
    )
    st.write("Number of listings behind each bar:")
    st.dataframe(count_table)

    st.caption(
        "A missing bar means there are no listings of that room type in "
        "that neighborhood within your filters. Bars based on only a few "
        "listings can swing a lot."
    )


def show_q3(df, max_price):
    st.header("Question 3: Where are the most in-demand listings?")
    st.write(
        "Reviews in the last 12 months are an imperfect indicator of "
        "how often a listing "
        "actually gets booked."
    )

    min_reviews = st.number_input(
        "Minimum reviews in the last 12 months",
        min_value=0,
        max_value=100,
        value=5,
    )

    popular = df[df["number_of_reviews_ltm"] >= min_reviews].dropna(
        subset=["latitude", "longitude"]
    )

    if popular.empty:
        st.warning(
            f"No listings under ${max_price} have at least {min_reviews} "
            "reviews in the last 12 months. Try a lower number."
        )
        return

    popular = popular.copy()
    popular["color"] = [
        ROOM_TYPES.get(rt, {"rgb": [128, 128, 128]})["rgb"]
        for rt in popular["room_type"]
    ]
    popular["price_text"] = [f"${p:,.0f}" for p in popular["price"]]

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=popular,
        get_position=["longitude", "latitude"],
        get_fill_color="color",
        get_radius=40,
        radius_min_pixels=4,
        pickable=True,
        opacity=0.8,
    )
    view = pdk.ViewState(
        latitude=popular["latitude"].mean(),
        longitude=popular["longitude"].mean(),
        zoom=13,
    )
    tooltip = {
        "html": "<b>{name}</b><br/>{neighbourhood}<br/>"
                "{price_text}/night, {minimum_nights}-night minimum<br/>"
                "{number_of_reviews_ltm} reviews in the last 12 months",
        "style": {"backgroundColor": "#333333", "color": "white"},
    }
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        tooltip=tooltip,
        map_provider="carto",
        map_style="light",
    )
    st.pydeck_chart(deck)

    legend = []
    for room_type in ROOM_TYPES:
        info = ROOM_TYPES[room_type]
        legend.append(
            f"<span style='color:{info['hex']}'>&#9679;</span> {info['label']}"
        )
    st.markdown(" &nbsp; ".join(legend), unsafe_allow_html=True)

    st.subheader("Top 10 by recent reviews")
    top = popular.sort_values(
        ["number_of_reviews_ltm", "price"], ascending=[False, True]
    ).head(10)
    top = top[["name", "neighbourhood", "room_type", "price",
               "minimum_nights", "number_of_reviews_ltm"]]
    top = top.copy()
    #[DICT_DRIVEN] AUGMENT – adds friendly room labels to the Q3 table.
    # Example: "Entire home/apt" becomes "Entire home or apartment".
    top["room_type"] = top["room_type"].map(
        lambda rt: ROOM_TYPES.get(rt, {"label": rt})["label"]
    )
    top.columns = ["Listing", "Neighborhood", "Room type", "Price ($/night)",
                   "Min nights", "Reviews (12 mo)"]
    st.dataframe(top, hide_index=True)

    st.caption(
        f"{len(popular)} listings shown. Not every guest leaves a review, "
        "so review counts undercount real bookings. Hover over a dot for "
        "details."
    )


st.set_page_config(page_title="Cambridge Summer Housing", layout="centered")
st.title("Cambridge Summer Housing Finder")
st.write(
    "For a summer intern looking for a 1-3 month stay in Cambridge, MA. "
    "Data: Inside Airbnb, September 2026."
)

try:
    listings, total_listings = load_listings()
except FileNotFoundError:
    st.error(
        "Could not find airbnb_camb_listings.csv. Put it in the same "
        "folder as final.py and restart the app."
    )
    st.stop()

page = st.sidebar.radio(
    "Go to",
    ["Home", "Q1: Matching listings", "Q2: Room type prices",
     "Q3: In-demand map"],
)

st.sidebar.header("Your stay")
max_price = st.sidebar.slider(
    "Maximum price per night ($)", 25, 1000, 250, step=25
)
stay_nights = st.sidebar.slider(
    "Length of stay (nights)", 1, 365, 60
)
keyword_options = ["Any"] + list(NAME_KEYWORDS.keys())
keyword = st.sidebar.selectbox(
    "Listing title must mention",
    keyword_options,
    format_func=keyword_label,
)

st.sidebar.caption(
    f"{len(listings)} of {total_listings} listings have a valid price and "
    "minimum stay; the rest are left out."
)

matches = filter_listings(listings, max_price, stay_nights, keyword)

if page == "Home":
    show_home(listings, total_listings)
elif page == "Q1: Matching listings":
    show_q1(matches, max_price, stay_nights)
elif page == "Q2: Room type prices":
    show_q2(matches, max_price, stay_nights)
else:
    show_q3(matches, max_price)
