import streamlit as st
import pandas as pd
import numpy as np
import pickle
from xgboost import XGBRegressor

# Load pre-trained model and encoders
@st.cache_resource
def load_artifacts():
    with open('airbnb_price_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open('model_features.pkl', 'rb') as f:
        features = pickle.load(f)
    
    with open('encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    
    return model, features, encoders

model, features, encoders = load_artifacts()

# Amenity groups from the analysis
AMENITY_GROUPS = {
    'essentials': ['amenity_kitchen', 'amenity_heating', 'amenity_tv'],
    'safety': ['amenity_fire_extinguisher'],
    'family': ['amenity_family/kid_friendly', 'amenity_washer', 'amenity_dryer'],
    'luxury': ['amenity_pool', 'amenity_hot_tub', 'amenity_gym', 'amenity_doorman'],
    'business': ['amenity_laptop_friendly_workspace']
}

# Property types from the data
PROPERTY_TYPES = [
    'Apartment', 'House', 'Condominium', 'Townhouse', 'Loft', 'Other',
    'Guesthouse', 'Bed & Breakfast', 'Bungalow', 'Villa'
]

CITIES = ['NYC', 'LA', 'SF', 'DC', 'Boston', 'Chicago']

def preprocess_input(input_data, encoders):
    """Apply the same preprocessing as during training"""
    # Apply encodings
    input_data['nhood_encoded'] = encoders['nhood_mean'].get(input_data['neighbourhood'], input_data['price_mean_fallback'])
    input_data['prop_encoded'] = encoders['prop_mean'].get(input_data['property_type'], input_data['price_mean_fallback'])
    input_data['city_encoded'] = encoders['city_freq'].get(input_data['city'], 0)
    
    # Ensure all features are present (fill missing with 0)
    for feature in features:
        if feature not in input_data:
            input_data[feature] = 0
    
    # Convert to DataFrame with correct column order
    input_df = pd.DataFrame([input_data])[features]
    
    return input_df

def main():
    st.title('Airbnb Price Predictor')
    st.write("""
    This app predicts Airbnb listing prices based on property characteristics.
    Adjust the inputs below and click 'Predict Price' to see the estimated value.
    """)
    
    # Sidebar for inputs
    with st.sidebar:
        st.header('Property Details')
        
        # Basic property info
        city = st.selectbox('City', CITIES)
        neighbourhood = st.text_input('Neighborhood (for encoding)', 'Williamsburg')
        property_type = st.selectbox('Property Type', PROPERTY_TYPES)
        accommodates = st.slider('Accommodates', 1, 10, 2)
        bedrooms = st.slider('Bedrooms', 0, 5, 1)
        bathrooms = st.slider('Bathrooms', 1, 5, 1)
        beds = st.slider('Beds', 1, 8, 1)
        
        # Room type mapping
        room_type = st.selectbox('Room Type', ['Entire home/apt', 'Private room', 'Shared room'])
        room_type_map = {'Shared room': 0, 'Private room': 1, 'Entire home/apt': 2}
        
        # Bed type mapping
        bed_type = st.selectbox('Bed Type', ['Real Bed', 'Pull-out Sofa', 'Futon', 'Couch', 'Airbed'])
        bed_type_map = {'Couch': 0, 'Airbed': 1, 'Futon': 2, 'Pull-out Sofa': 3, 'Real Bed': 4}
        
        # Cancellation policy
        cancel_policy = st.selectbox('Cancellation Policy', 
                                   ['flexible', 'moderate', 'strict', 'super_strict_30', 'super_strict_60'])
        cancel_map = {'flexible': 0, 'moderate': 1, 'strict': 2, 'super_strict_30': 3, 'super_strict_60': 4}
        
        # Host info
        host_tenure = st.slider('Host Tenure (months)', 0, 120, 24)
        host_response_rate = st.slider('Host Response Rate (%)', 0, 100, 90) / 100
        host_has_profile_pic = st.checkbox('Host has profile picture', value=True)
        host_identity_verified = st.checkbox('Host identity verified', value=True)
        
        # Review info
        review_scores_rating = st.slider('Review Rating', 0, 100, 90)
        number_of_reviews = st.slider('Number of Reviews', 0, 500, 10)
        days_since_last_review = st.slider('Days Since Last Review', 0, 365, 30)
        
        # Location
        latitude = st.number_input('Latitude', value=40.7128)
        longitude = st.number_input('Longitude', value=-74.0060)
        
        # Fees
        cleaning_fee = st.number_input('Cleaning Fee ($)', 0, 200, 50)
        instant_bookable = st.checkbox('Instant Bookable', value=True)
    
    # Amenities section
    st.header('Amenities')
    cols = st.columns(2)
    
    amenities_selected = []
    for group, amenities in AMENITY_GROUPS.items():
        with cols[0]:
            st.subheader(group.capitalize())
            for amenity in amenities:
                # Clean up amenity name for display
                display_name = amenity.replace('amenity_', '').replace('_', ' ').title()
                if st.checkbox(display_name):
                    amenities_selected.append(amenity)
    
    # Create input dictionary
    input_data = {
        'city': city,
        'neighbourhood': neighbourhood,
        'property_type': property_type,
        'accommodates': accommodates,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'beds': beds,
        'room_type': room_type_map[room_type],
        'bed_type': bed_type_map[bed_type],
        'cancellation_policy': cancel_map[cancel_policy],
        'host_tenure_months': host_tenure,
        'host_response_rate': host_response_rate,
        'host_has_profile_pic': int(host_has_profile_pic),
        'host_identity_verified': int(host_identity_verified),
        'review_scores_rating': review_scores_rating,
        'number_of_reviews': number_of_reviews,
        'days_since_last_review': days_since_last_review,
        'latitude': latitude,
        'longitude': longitude,
        'cleaning_fee': cleaning_fee,
        'instant_bookable': int(instant_bookable),
        'price_mean_fallback': 150  # Fallback value for encodings
    }
    
    # Add amenities (all start as 0, then set selected to 1)
    for group, amenities in AMENITY_GROUPS.items():
        for amenity in amenities:
            input_data[amenity] = 1 if amenity in amenities_selected else 0
    
    # Calculate amenity group counts
    for group, amenities in AMENITY_GROUPS.items():
        input_data[f'amenity_{group}_count'] = sum(1 for amenity in amenities if amenity in amenities_selected)
    
    # Total amenities count
    input_data['total_amenities'] = len(amenities_selected)
    
    # Preprocess input (apply encodings)
    input_df = preprocess_input(input_data, encoders)
    
    # Prediction button
    if st.button('Predict Price'):
        try:
            # Make prediction
            prediction = model.predict(input_df)
            
            # Display results
            st.subheader('Prediction Result')
            st.success(f'Estimated Price: ${prediction[0]:.2f} per night')
            
            # Show feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                st.subheader('Top Influencing Factors')
                importance_df = pd.DataFrame({
                    'Feature': features,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False).head(10)
                
                st.bar_chart(importance_df.set_index('Feature'))
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.write("Debug Info - Input DataFrame:")
            st.write(input_df)

if __name__ == '__main__':
    main()