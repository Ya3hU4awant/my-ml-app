import streamlit as st
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="PromptML Deployed App", page_icon="🚀", layout="centered")

# Hide Streamlit branding
st.markdown("""<style>
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
[data-testid="stToolbarActions"] {display:none;}
</style>""", unsafe_allow_html=True)

st.title("PromptML Deployed Model")
st.caption("Task type: regression")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error("Model loading failed: " + str(e))
    st.stop()

features = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'waterfront', 'view', 'condition', 'grade', 'sqft_above', 'sqft_basement', 'yr_built', 'yr_renovated', 'zipcode', 'lat', 'long', 'sqft_living15', 'sqft_lot15']
task_type = "regression"

st.subheader("Enter Input Values")
inputs = {}
inputs['bedrooms'] = st.number_input('bedrooms', value=0.0)
inputs['bathrooms'] = st.number_input('bathrooms', value=0.0)
inputs['sqft_living'] = st.number_input('sqft_living', value=0.0)
inputs['sqft_lot'] = st.number_input('sqft_lot', value=0.0)
inputs['floors'] = st.number_input('floors', value=0.0)
inputs['waterfront'] = st.number_input('waterfront', value=0.0)
inputs['view'] = st.number_input('view', value=0.0)
inputs['condition'] = st.number_input('condition', value=0.0)
inputs['grade'] = st.number_input('grade', value=0.0)
inputs['sqft_above'] = st.number_input('sqft_above', value=0.0)
inputs['sqft_basement'] = st.number_input('sqft_basement', value=0.0)
inputs['yr_built'] = st.number_input('yr_built', value=0.0)
inputs['yr_renovated'] = st.number_input('yr_renovated', value=0.0)
inputs['zipcode'] = st.number_input('zipcode', value=0.0)
inputs['lat'] = st.number_input('lat', value=0.0)
inputs['long'] = st.number_input('long', value=0.0)
inputs['sqft_living15'] = st.number_input('sqft_living15', value=0.0)
inputs['sqft_lot15'] = st.number_input('sqft_lot15', value=0.0)


df = pd.DataFrame([inputs])

if st.button("Predict", type="primary"):
    try:
        pred = model.predict(df)
        st.success("Prediction: " + str(pred[0]))
    except Exception:
        try:
            if task_type == "classification":
                from pycaret.classification import predict_model
                preds = predict_model(model, data=df)
                label = preds.get('prediction_label', preds.iloc[:, -1]).iloc[0]
                st.success("Prediction: " + str(label))
            else:
                from pycaret.regression import predict_model
                preds = predict_model(model, data=df)
                label = preds.get('prediction_label', preds.get('Label', preds.iloc[:, -1])).iloc[0]
                st.success("Prediction: " + str(label))
        except Exception as e:
            st.error("Prediction failed: " + str(e))
