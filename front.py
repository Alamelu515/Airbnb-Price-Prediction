import streamlit as st
import pandas as pd
import numpy as np
import pickle
from xgboost import XGBRegressor
from geopy.distance import geodesic
import requests
import folium
import base64

@st.cache_resource
def load_artifacts():
    with open("airbnb_price_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_features.pkl", "rb") as f:
        features = pickle.load(f)
    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, features, encoders

model, features, encoders = load_artifacts()


AMENITY_GROUPS = {
    "essentials": ["amenity_kitchen", "amenity_heating", "amenity_tv"],
    "safety": ["amenity_fire_extinguisher"],
    "family": ["amenity_family/kid_friendly", "amenity_washer", "amenity_dryer"],
    "luxury": ["amenity_pool", "amenity_hot_tub", "amenity_gym", "amenity_doorman"],
    "business": ["amenity_laptop_friendly_workspace"],
}
PROPERTY_TYPES = [
    "Apartment","House","Condominium","Townhouse","Loft","Other",
    "Guesthouse","Bed & Breakfast","Bungalow","Villa",
]
CITIES = ["NYC","LA","SF","DC","Boston","Chicago"]
ROOM_MAP = {"Shared room":0,"Private room":1,"Entire home/apt":2}
BED_MAP = {"Couch":0,"Airbed":1,"Futon":2,"Pull‑out Sofa":3,"Real Bed":4}
CANCEL_MAP = {"flexible":0,"moderate":1,"strict":2,"super_strict_30":3,"super_strict_60":4}


def preprocess_input(raw, enc):
    raw["nhood_encoded"] = enc["nhood_mean"].get(raw["neighbourhood"], raw["price_mean_fallback"])
    raw["prop_encoded"]  = enc["prop_mean"].get(raw["property_type"], raw["price_mean_fallback"])
    raw["city_encoded"]  = enc["city_freq"].get(raw["city"], 0)
    for f in features:
        raw.setdefault(f, 0)
    return pd.DataFrame([raw])[features]


def get_user_location_from_ip():
    try:
        data = requests.get("http://ip-api.com/json/").json()
        return data["lat"], data["lon"]
    except Exception:
        return None, None

def haversine_distance(lat1, lon1, lat2, lon2):
    return geodesic((lat1,lon1),(lat2,lon2)).miles

def filter_nearby(df, lat, lon, radius=100):
    df = df.copy()
    df["distance"] = df.apply(lambda r: haversine_distance(lat,lon,r["latitude"],r["longitude"]), axis=1)
    return df[df["distance"]<=radius]

st.title("Airbnb Toolkit")

tab1, tab2, tab3 = st.tabs(
    ["🏷️  Price Predictor", "📍  Nearby Listings", "📊  Visualizations"]
)


with tab1:
    st.write("Estimate nightly price by adjusting the inputs below.")
    with st.sidebar:
        st.header("Property Details")
        city = st.selectbox("City", CITIES)
        neighbourhood = st.text_input("Neighbourhood", "Williamsburg")
        property_type = st.selectbox("Property Type", PROPERTY_TYPES)
        accommodates = st.slider("Accommodates",1,10,2)
        bedrooms  = st.slider("Bedrooms",0,5,1)
        bathrooms = st.slider("Bathrooms",1,5,1)
        beds      = st.slider("Beds",1,8,1)
        room_type = st.selectbox("Room Type", list(ROOM_MAP))
        bed_type  = st.selectbox("Bed Type", list(BED_MAP))
        cancel_policy = st.selectbox("Cancellation Policy", list(CANCEL_MAP))
        host_tenure = st.slider("Host Tenure (months)",0,120,24)
        host_response_rate = st.slider("Host Response Rate (%)",0,100,90)/100
        host_has_pic = st.checkbox("Host has profile picture",True)
        host_verified = st.checkbox("Host identity verified",True)
        review_scores = st.slider("Review Rating",0,100,90)
        n_reviews = st.slider("Number of Reviews",0,500,10)
        days_since = st.slider("Days Since Last Review",0,365,30)
        latitude  = st.number_input("Latitude", value=40.7128)
        longitude = st.number_input("Longitude",value=-74.0060)
        cleaning_fee = st.number_input("Cleaning Fee ($)",0,200,50)
        instant_book = st.checkbox("Instant Bookable",True)

    st.subheader("Amenities")
    cols = st.columns(2)
    selected_amens = []
    for idx,(grp,amens) in enumerate(AMENITY_GROUPS.items()):
        with cols[idx%2]:
            st.markdown(f"**{grp.capitalize()}**")
            for a in amens:
                label = a.replace("amenity_","").replace("_"," ").title()
                if st.checkbox(label,key=a):
                    selected_amens.append(a)

    # assemble input
    raw = dict(
        city=city, neighbourhood=neighbourhood, property_type=property_type,
        accommodates=accommodates, bedrooms=bedrooms, bathrooms=bathrooms, beds=beds,
        room_type=ROOM_MAP[room_type], bed_type=BED_MAP[bed_type],
        cancellation_policy=CANCEL_MAP[cancel_policy],
        host_tenure_months=host_tenure, host_response_rate=host_response_rate,
        host_has_profile_pic=int(host_has_pic), host_identity_verified=int(host_verified),
        review_scores_rating=review_scores, number_of_reviews=n_reviews,
        days_since_last_review=days_since, latitude=latitude, longitude=longitude,
        cleaning_fee=cleaning_fee, instant_bookable=int(instant_book),
        price_mean_fallback=150
    )
    for grp,amens in AMENITY_GROUPS.items():
        for a in amens:
            raw[a]=1 if a in selected_amens else 0
        raw[f"amenity_{grp}_count"]=sum(a in selected_amens for a in amens)
    raw["total_amenities"]=len(selected_amens)

    if st.button("Predict Price"):
        inp = preprocess_input(raw, encoders)
        try:
            price = model.predict(inp)[0]
            st.success(f"Estimated Price: **${price:.2f}** per night")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.write(inp)

# ===== TAB 2 – NEARBY LISTINGS =====
with tab2:
    st.write("Find Airbnb listings near your current IP‑based location.")
    if st.button("📍 Get my location"):
        lat,lon = get_user_location_from_ip()
        if lat is None:
            st.error("Couldn’t fetch location.")
        else:
            st.success(f"Your location: {lat:.4f}, {lon:.4f}")
            df = pd.read_csv("Airbnb_train.csv").astype({"latitude":float,"longitude":float})
            nearby = filter_nearby(df, lat, lon, 100)
            st.write(f"{len(nearby)} listings within 100 miles:")
            for _,row in nearby.iterrows():
                st.markdown(
                    f"""
                    <div style="font-size:18px; line-height:1.4; margin-bottom:15px;">
                    <strong>Property:</strong> {row['name']}<br>
                    <strong>Price:</strong> ${row['price']}<br>
                    <strong>Location:</strong> {row['neighbourhood']}, {row['city']}<br>
                    <strong>Distance:</strong> {row['distance']:.2f} miles
                    </div>
                    """, unsafe_allow_html=True
                )
                st.markdown("---")

            # map
            fmap = folium.Map(location=[lat,lon], zoom_start=12)
            folium.Marker([lat,lon],tooltip="You",icon=folium.Icon(color="red")).add_to(fmap)
            for _,r in nearby.iterrows():
                folium.Marker(
                    [r["latitude"],r["longitude"]],
                    tooltip=r["neighbourhood"],
                    popup=f"{r['name']} – ${r['price']}/night"
                ).add_to(fmap)
            html = fmap._repr_html_()
            st.components.v1.html(html,height=500)
            # link
            b64 = base64.b64encode(html.encode()).decode()
            st.markdown(f'<a href="data:text/html;base64,{b64}" target="_blank">Click here to view Full Map</a>', unsafe_allow_html=True)
            st.button("Happy Journey!! Enjoy you Day!!")
    else:
        st.info("Click the button to detect your location and list nearby properties.")
# ===== TAB 3 – VISUALIZATIONS =====
with tab3:
    st.write("### Data Visualization")

    @st.cache_data
    def load_raw_data():
        return pd.read_csv("Airbnb_train.csv")

    df_raw = load_raw_data()

    st.write("Data sample:")
    st.dataframe(df_raw.head())

    import seaborn as sns
    import matplotlib.pyplot as plt
    import plotly.express as px

    # Numeric columns for plots
    numeric_cols = df_raw.select_dtypes(include=["number"]).columns.tolist()

    # Categorical columns of interest (adjust if needed)
    cat_cols = ["city", "property_type", "room_type"]

    # 1. Histogram (numeric)
    st.write("**Histogram**")
    hist_col = st.selectbox("Select numeric column for histogram", numeric_cols, key="hist")
    fig_hist = px.histogram(df_raw, x=hist_col, nbins=30, title=f"Histogram of {hist_col}")
    st.plotly_chart(fig_hist, use_container_width=True)

    # 2. Scatter plot (numeric vs numeric)
    st.write("**Scatter plot**")
    scatter_x = st.selectbox("X axis", numeric_cols, index=0, key="scatter_x")
    scatter_y = st.selectbox("Y axis", numeric_cols, index=1, key="scatter_y")
    fig_scatter = px.scatter(df_raw, x=scatter_x, y=scatter_y, 
                             title=f"Scatter plot: {scatter_x} vs {scatter_y}",
                             opacity=0.6)
    st.plotly_chart(fig_scatter, use_container_width=True)

    # 3. Pair plot (up to 5 numeric columns)
    st.write("**Pair Plot** (Seaborn)")
    pair_cols = st.multiselect(
        "Select up to 5 numeric columns for pair plot", 
        numeric_cols, 
        default=["price", "accommodates", "bedrooms", "review_scores_rating"], 
        max_selections=5,
        key="pairplot"
    )
    if pair_cols:
        sns.set_style("whitegrid")
        fig_pair = sns.pairplot(df_raw[pair_cols].dropna())
        st.pyplot(fig_pair)

    # 4. Boxplot price by category
    st.write("**Boxplot of Price by Category**")
    box_cat = st.selectbox("Select categorical variable for boxplot", cat_cols, key="boxplot_cat")
    fig_box, ax_box = plt.subplots(figsize=(10, 5))
    sns.boxplot(x=box_cat, y="price", data=df_raw, ax=ax_box)
    ax_box.set_title(f"Price distribution by {box_cat}")
    ax_box.set_xticklabels(ax_box.get_xticklabels(), rotation=45, ha="right")
    st.pyplot(fig_box)

    # 5. Correlation heatmap of numeric features
    st.write("**Correlation Heatmap (numeric features)**")
    corr = df_raw[numeric_cols].corr()
    fig_corr, ax_corr = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", annot=True, fmt=".2f", ax=ax_corr)
    st.pyplot(fig_corr)

    # 6. Countplot for a categorical variable
    st.write("**Countplot of Categorical Variable**")
    count_cat = st.selectbox("Select categorical variable for countplot", cat_cols, key="countplot_cat")
    fig_count, ax_count = plt.subplots(figsize=(8, 4))
    sns.countplot(x=count_cat, data=df_raw, ax=ax_count)
    ax_count.set_xticklabels(ax_count.get_xticklabels(), rotation=45, ha="right")
    st.pyplot(fig_count)


