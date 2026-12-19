from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='House Price Predictor', page_icon='🏠', layout='centered')
MODEL_PATH = Path(__file__).with_name('house_model.pkl')

st.title('🏠 House Price Prediction System')
st.write('Enter the property details to estimate its price using a trained Linear Regression model.')
if not MODEL_PATH.exists():
    st.error('Model file not found. Run `python train_model.py` first, then restart the app.')
    st.stop()
model = joblib.load(MODEL_PATH)

with st.form('prediction_form'):
    st.subheader('Property details')
    area = st.number_input('Area (square feet)', min_value=100, max_value=50000, value=5000, step=100)
    bedrooms = st.number_input('Bedrooms', min_value=1, max_value=10, value=3)
    bathrooms = st.number_input('Bathrooms', min_value=1, max_value=10, value=1)
    stories = st.number_input('Stories', min_value=1, max_value=10, value=2)
    mainroad = st.selectbox('Main road access', ['yes', 'no'])
    guestroom = st.selectbox('Guest room', ['yes', 'no'])
    basement = st.selectbox('Basement', ['yes', 'no'])
    hotwaterheating = st.selectbox('Hot water heating', ['yes', 'no'])
    airconditioning = st.selectbox('Air conditioning', ['yes', 'no'])
    parking = st.number_input('Parking spaces', min_value=0, max_value=10, value=1)
    prefarea = st.selectbox('Preferred area', ['yes', 'no'])
    furnishingstatus = st.selectbox('Furnishing status', ['furnished', 'semi-furnished', 'unfurnished'])
    submitted = st.form_submit_button('Predict house price')

if submitted:
    row = pd.DataFrame([{
        'area': area, 'bedrooms': bedrooms, 'bathrooms': bathrooms, 'stories': stories,
        'mainroad': mainroad, 'guestroom': guestroom, 'basement': basement,
        'hotwaterheating': hotwaterheating, 'airconditioning': airconditioning,
        'parking': parking, 'prefarea': prefarea, 'furnishingstatus': furnishingstatus
    }])
    try:
        estimate = float(model.predict(row)[0])
        st.success(f'Estimated price: {estimate:,.0f}')
        st.caption('This is a model estimate based on the training dataset, not a formal property valuation.')
    except Exception as exc:
        st.error(f'Prediction failed: {exc}. Check that the model was trained on the matching Housing.csv columns.')
