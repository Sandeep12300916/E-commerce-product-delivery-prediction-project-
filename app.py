import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import altair as alt
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Streamlit page config
st.set_page_config(page_title="E-Commerce Delivery Dashboard", layout="wide")

# =================== Load Data ===================
@st.cache_data
def load_data():
    df = pd.read_csv("E_Commerce.csv")
    df.dropna(inplace=True)
    return df

df = load_data()

# =================== Preprocessing ===================
le_dict = {}
encoded_df = df.copy()
categorical_cols = ['Warehouse_block', 'Mode_of_Shipment', 'Product_importance', 'Gender']
for col in categorical_cols:
    le = LabelEncoder()
    encoded_df[col] = le.fit_transform(encoded_df[col])
    le_dict[col] = le

X = encoded_df.drop(['Reached.on.Time_Y.N', 'ID'], axis=1)
y = encoded_df['Reached.on.Time_Y.N']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
rfc = RandomForestClassifier(random_state=42)
rfc.fit(X_train, y_train)
rfc_pred = rfc.predict(X_test)

dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(X_train, y_train)
dtc_pred = dtc.predict(X_test)

lr = LogisticRegression(max_iter=500, random_state=42)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# Calculate accuracy for each model
rfc_acc = accuracy_score(y_test, rfc_pred)
dtc_acc = accuracy_score(y_test, dtc_pred)
lr_acc = accuracy_score(y_test, lr_pred)
knn_acc = accuracy_score(y_test, knn_pred)

# =================== Tabs ===================
tab1, tab2 = st.tabs(["📈 Dashboard", "🧠 Predict Delivery Status"])

# =================== TAB 1: Dashboard ===================
with tab1:
    st.title("📊 E-Commerce Delivery Analytics")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🚚 Shipment Mode Distribution")
        fig1 = px.pie(df, names="Mode_of_Shipment", title="Shipment Mode Share")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("🎯 Product Importance Levels")
        fig2 = px.histogram(df, x="Product_importance", color="Product_importance", title="Product Importance Count")
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("⏱️ Delivery Status Distribution")
        fig3 = px.histogram(
            df,
            x=df['Reached.on.Time_Y.N'].astype(str),
            color=df['Reached.on.Time_Y.N'].astype(str),
            labels={"x": "Delivery Status (0=On time, 1=Late)"},
            title="Delivery Status Count"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("🔗 Feature Correlation Heatmap")
        corr = encoded_df.corr().reset_index().melt(id_vars='index')
        corr.columns = ['Feature1', 'Feature2', 'Correlation']
        heatmap = (
            alt.Chart(corr)
            .mark_rect()
            .encode(
                x=alt.X('Feature1:N', sort=None),
                y=alt.Y('Feature2:N', sort=None),
                color=alt.Color('Correlation:Q', scale=alt.Scale(scheme='redblue', domain=(-1,1))),
                tooltip=['Feature1', 'Feature2', alt.Tooltip('Correlation:Q', format='.2f')]
            )
            .properties(width=350, height=350)
        )
        text = (
            alt.Chart(corr)
            .mark_text(baseline='middle')
            .encode(
                x='Feature1:N',
                y='Feature2:N',
                text=alt.Text('Correlation:Q', format='.2f'),
                color=alt.condition(
                    alt.datum.Correlation > 0.5, 
                    alt.value('black'), 
                    alt.value('white')
                )
            )
        )
        st.altair_chart(heatmap + text, use_container_width=True)

    st.subheader("📊 Customer Calls, Ratings, Purchases and Discount Distribution")
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))

    sns.countplot(x='Customer_care_calls', data=df, hue='Reached.on.Time_Y.N', ax=ax[0, 0])
    ax[0, 0].set_title('Customer Care Calls')

    sns.countplot(x='Customer_rating', data=df, hue='Reached.on.Time_Y.N', ax=ax[0, 1])
    ax[0, 1].set_title('Customer Rating')

    sns.countplot(x='Prior_purchases', data=df, hue='Reached.on.Time_Y.N', ax=ax[1, 0])
    ax[1, 0].set_title('Prior Purchases')

    sns.violinplot(x='Reached.on.Time_Y.N', y='Discount_offered', data=df, ax=ax[1, 1])
    ax[1, 1].set_title('Discount Offered')

    plt.tight_layout()
    st.pyplot(fig)

    # Model Accuracy Comparison Bar Chart
    models = ['Random Forest', 'Decision Tree', 'Logistic Regression', 'KNN']
    accuracy = [rfc_acc, dtc_acc, lr_acc, knn_acc]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=models, y=accuracy, palette='magma', ax=ax)
    ax.set_title('Model Accuracy Comparison')
    ax.set_ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    st.pyplot(fig)

# =================== TAB 2: Predictor ===================
with tab2:
    st.title("🧠 Product Delivery Time Predictor")
    st.markdown("Fill in the details to predict whether the product will be delivered on time.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            warehouse_block = st.selectbox("Warehouse Block", df['Warehouse_block'].unique())
            mode_of_shipment = st.selectbox("Mode of Shipment", df['Mode_of_Shipment'].unique())
            product_importance = st.selectbox("Product Importance", df['Product_importance'].unique())

        with col2:
            gender = st.selectbox("Gender", df['Gender'].unique())
            customer_rating = st.slider("Customer Rating", 1, 5, 3)
            customer_care_calls = st.slider("Customer Care Calls", 0, 10, 2)

        with col3:
            cost_of_product = st.number_input("Cost of the Product", min_value=10, max_value=500, value=100)
            prior_purchases = st.slider("Prior Purchases", 0, 20, 5)
            discount_offered = st.slider("Discount Offered", 0, 70, 5)
            weight_in_gms = st.slider("Weight in grams", 100, 10000, 2000)

        submitted = st.form_submit_button("Predict Delivery")

        if submitted:
            input_dict = {
                'Warehouse_block': le_dict['Warehouse_block'].transform([warehouse_block])[0],
                'Mode_of_Shipment': le_dict['Mode_of_Shipment'].transform([mode_of_shipment])[0],
                'Customer_care_calls': customer_care_calls,
                'Customer_rating': customer_rating,
                'Cost_of_the_Product': cost_of_product,
                'Prior_purchases': prior_purchases,
                'Product_importance': le_dict['Product_importance'].transform([product_importance])[0],
                'Gender': le_dict['Gender'].transform([gender])[0],
                'Discount_offered': discount_offered,
                'Weight_in_gms': weight_in_gms
            }

            input_df = pd.DataFrame([input_dict])
            prediction = rfc.predict(input_df)[0]

            if prediction == 0:
                st.success("✅ Product will be delivered on time!")
            else:
                st.error("❌ Product will NOT be delivered on time!")

    st.divider()
    st.subheader("📋 Model Performance Summary")
    y_pred = rfc.predict(X_test)
    st.metric("Random Forest Accuracy", f"{round(accuracy_score(y_test, y_pred)*100, 2)}%")
    st.text("Classification Report:")
    st.code(classification_report(y_test, y_pred), language='text')
