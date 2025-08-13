import pandas as pd
from geopy.distance import geodesic
import requests

# Function to get user location based on their IP address
def get_user_location_from_ip():
    url = "http://ip-api.com/json/"
    response = requests.get(url)
    data = response.json()
    user_latitude = data['lat']
    user_longitude = data['lon']
    return user_latitude, user_longitude

# Function to calculate the distance between two geographical points
def haversine_distance(lat1, lon1, lat2, lon2):
    return geodesic((lat1, lon1), (lat2, lon2)).miles

# Function to get listings within a specified radius
def get_nearby_listings(df, user_latitude, user_longitude, radius=100):
    # Calculate the distance for each listing and add it as a new column
    df['distance'] = df.apply(lambda row: haversine_distance(user_latitude, user_longitude, row['latitude'], row['longitude']), axis=1)
    
    # Filter the listings within the specified radius
    nearby_listings = df[df['distance'] <= radius]
    
    return nearby_listings

# Load the data
df = pd.read_csv("Airbnb_train.csv")
df['latitude'] = df['latitude'].astype(float)
df['longitude'] = df['longitude'].astype(float)

# Get user location using IP-based geolocation
user_latitude, user_longitude = get_user_location_from_ip()
print(f"User's Location: Latitude: {user_latitude}, Longitude: {user_longitude}")

# Get nearby listings within a 100-mile radius
nearby_listings = get_nearby_listings(df, user_latitude, user_longitude, radius=100)

# Display the nearby listings' details
print(f"Found {len(nearby_listings)} listings within 100 miles of your location.")
for _, listing in nearby_listings.iterrows():
    print(f"Property: {listing['name']}")
    print(f"Price: ${listing['price']}")
    print(f"Location: {listing['neighbourhood']}, {listing['city']}")
    print(f"Distance: {listing['distance']} miles")
    print()
