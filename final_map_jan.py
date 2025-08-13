import streamlit as st
import pandas as pd
from geopy.distance import geodesic
import requests
import folium
import base64

st.title("Airbnb Nearby Listings Based on Your Location")

def get_user_location_from_ip():
    url = "http://ip-api.com/json/"
    response = requests.get(url)
    data = response.json()
    return data['lat'], data['lon']

def haversine_distance(lat1, lon1, lat2, lon2):
    return geodesic((lat1, lon1), (lat2, lon2)).miles

def get_nearby_listings(df, user_lat, user_lon, radius=100):
    df['distance'] = df.apply(
        lambda row: haversine_distance(user_lat, user_lon,
                                       row['latitude'], row['longitude']),
        axis=1
    )
    return df[df['distance'] <= radius]

if st.button("Get my location based on IP"):
    # 1. Get location
    user_lat, user_lon = get_user_location_from_ip()
    st.success(f"Your location: Latitude {user_lat}, Longitude {user_lon}")

    # 2. Load data
    df = pd.read_csv("Airbnb_train.csv")
    df['latitude'] = df['latitude'].astype(float)
    df['longitude'] = df['longitude'].astype(float)

    # 3. Filter nearby listings
    nearby_listings = get_nearby_listings(df, user_lat, user_lon, radius=100)
    st.write(f"Found {len(nearby_listings)} listings within 100 miles.")

    # 4. Display listings with bigger fonts
    for _, listing in nearby_listings.iterrows():
        st.markdown(
            f"""
            <div style="font-size:18px; line-height:1.4; margin-bottom:15px;">
                <strong>Property:</strong> {listing['name']}<br>
                <strong>Price:</strong> ${listing['price']}<br>
                <strong>Location:</strong> {listing['neighbourhood']}, {listing['city']}<br>
                <strong>Distance:</strong> {listing['distance']:.2f} miles
            </div>
            """, unsafe_allow_html=True
        )
        st.markdown("---")

    # 5. Create folium map
    m = folium.Map(location=[user_lat, user_lon], zoom_start=12)

    # User marker
    folium.Marker(
        [user_lat, user_lon],
        popup="You are here",
        tooltip="Your location",
        icon=folium.Icon(color="red", icon="user")
    ).add_to(m)

    # Listing markers
    for _, listing in nearby_listings.iterrows():
        folium.Marker(
            [listing['latitude'], listing['longitude']],
            popup=f"{listing['name']} – ${listing['price']}/night",
            tooltip=listing['neighbourhood'],
            icon=folium.Icon(color="blue", icon="home")
        ).add_to(m)

    # Save map to HTML
    map_path = "airbnb_map.html"
    m.save(map_path)

    # Read the map HTML and encode for link
    with open(map_path, 'r', encoding='utf-8') as f:
        html_data = f.read()
    b64 = base64.b64encode(html_data.encode()).decode()
    href = f'<a href="data:text/html;base64,{b64}" target="_blank">Open the full map in a new tab</a>'

    # Show embedded map
    st.markdown("### Map with your location and nearby listings")
    st.components.v1.html(html_data, height=500)

    # Show clickable link to open map in new tab
    st.markdown(href, unsafe_allow_html=True)

else:
    st.info("Click the button to get your location based on IP")

