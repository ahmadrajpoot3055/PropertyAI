import os
import sys
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash

# Import the database instance and models
from models import db, User, PredictionLog

# Initialize the Flask Application
app = Flask(__name__)

# Configure application secrets and SQLite database filepath
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'smart_predictor_dev_secret_key_9918')
# Use absolute path to place the database inside the project's root 'data/' directory
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{os.path.join(BASE_DIR, 'data', 'database.db')}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Bind the SQLAlchemy instance to the Flask app
db.init_app(app)

# Global variables for the ML model and scaler
model = None
scaler = None

def load_ml_resources():
    """
    Loads the trained model and scaler on startup.
    If the model assets do not exist, runs the training script automatically.
    """
    global model, scaler
    model_path = 'data/model.joblib'
    scaler_path = 'data/scaler.joblib'
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("ML resources not found. Automatically triggering train_model.py...")
        try:
            # Inline execution of training pipeline if files are missing
            import train_model
            print("Auto-training completed successfully.")
        except Exception as e:
            print(f"Error training model on startup: {e}")
            sys.exit(1)
            
    # Load serialized scikit-learn artifacts
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("Successfully loaded Random Forest model and standard scaler resources.")


# Create database tables and load model assets within the app context
with app.app_context():
    # Ensure data folder exists
    os.makedirs('data', exist_ok=True)
    db.create_all()
    print("Database tables initialized.")
    load_ml_resources()


# --- ROUTES ---

@app.route('/')
def home():
    """
    Home page. Renders the property input form if the user is authenticated;
    otherwise, redirects to the login screen.
    """
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """
    Authentication route. Handles both logging in and registering new users.
    Distinguishes actions using a hidden input value ('action').
    """
    if 'user_id' in session:
        return redirect(url_for('home'))
        
    if request.method == 'POST':
        action = request.form.get('action')
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if not username or not password:
            flash("Username and password are required.", "error")
            return redirect(url_for('login'))
            
        if action == 'register':
            confirm_password = request.form.get('confirm_password', '')
            if password != confirm_password:
                flash("Passwords do not match.", "error")
                return render_template('login.html')
                
            # Check if user already exists
            existing_user = User.query.filter_by(username=username).first()
            if existing_user:
                flash("Username is already taken.", "error")
                return render_template('login.html')
                
            # Create user with hashed password
            hashed_pw = generate_password_hash(password)
            new_user = User(username=username, password_hash=hashed_pw)
            db.session.add(new_user)
            db.session.commit()
            
            # Log the user in immediately
            session['user_id'] = new_user.id
            session['username'] = new_user.username
            flash("Registration successful! Welcome to SmartPredict.", "success")
            return redirect(url_for('home'))
            
        elif action == 'login':
            # Retrieve user from database
            user = User.query.filter_by(username=username).first()
            
            # Verify credentials
            if user and check_password_hash(user.password_hash, password):
                session['user_id'] = user.id
                session['username'] = user.username
                flash("Logged in successfully.", "success")
                return redirect(url_for('home'))
            else:
                flash("Invalid username or password.", "error")
                return render_template('login.html')
                
    return render_template('login.html')


@app.route('/logout')
def logout():
    """
    Clears the user session and logs the user out.
    """
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict route. Accepts POST data, feeds metrics into the ML model,
    saves the prediction logs in SQLAlchemy, and renders result.html.
    """
    if 'user_id' not in session:
        return redirect(url_for('login'))
        
    try:
        # 1. RETRIEVE FORM DATA:
        # Form values are extracted from request.form and converted to numerical types.
        location_score = float(request.form.get('location_score'))
        square_footage = float(request.form.get('square_footage'))
        crime_rate = float(request.form.get('crime_rate'))
        price_per_sqft = float(request.form.get('price_per_sqft'))
        macroeconomic_index = float(request.form.get('macroeconomic_index'))
        
        # Dictionary of inputs to pass back to the frontend result template
        inputs = {
            'location_score': location_score,
            'square_footage': square_footage,
            'crime_rate': crime_rate,
            'price_per_sqft': price_per_sqft,
            'macroeconomic_index': macroeconomic_index
        }
        
        # 2. CONVERT TO DATAFRAME:
        # We build a Pandas DataFrame matching the exact feature column names used during training.
        # This preserves the model's feature structure and avoids Scikit-Learn feature names mismatch warnings.
        feature_names = ['location_score', 'square_footage', 'crime_rate', 'price_per_sqft', 'macroeconomic_index']
        input_data = pd.DataFrame([[location_score, square_footage, crime_rate, price_per_sqft, macroeconomic_index]], 
                                   columns=feature_names)
        
        # 3. PREPROCESS / SCALE DATA:
        # Use the pre-loaded scaler fitted during model training to standardize the features.
        scaled_features = scaler.transform(input_data)
        
        # 4. PERFORM PREDICTION:
        # Feed the scaled feature array into the Random Forest Classifier.
        # [0] retrieves the string label prediction (e.g. 'Good', 'Fair', 'Poor') directly.
        prediction = model.predict(scaled_features)[0]
        
        # 5. LOG TO SQLite DATABASE:
        # Create a new PredictionLog instance and persist it using Flask-SQLAlchemy.
        log_entry = PredictionLog(
            user_id=session['user_id'],
            location_score=location_score,
            square_footage=square_footage,
            crime_rate=crime_rate,
            price_per_sqft=price_per_sqft,
            macroeconomic_index=macroeconomic_index,
            predicted_rating=prediction
        )
        db.session.add(log_entry)
        db.session.commit()
        
        return render_template('result.html', prediction=prediction, inputs=inputs)
        
    except (ValueError, TypeError) as e:
        flash("Invalid input values. Please review the form requirements and try again.", "error")
        return redirect(url_for('home'))
    except Exception as e:
        flash(f"An unexpected error occurred during prediction: {str(e)}", "error")
        return redirect(url_for('home'))


@app.route('/dashboard')
def dashboard():
    """
    User dashboard. Fetches all historical prediction records saved for the logged-in user
    and calculates descriptive statistics (e.g. number of good, fair, poor investments).
    """
    if 'user_id' not in session:
        return redirect(url_for('login'))
        
    # Fetch log items sorted by timestamp descending
    logs = PredictionLog.query.filter_by(user_id=session['user_id']).order_by(PredictionLog.timestamp.desc()).all()
    
    # Calculate stats for the dashboard info cards
    stats = {
        'total': len(logs),
        'good': sum(1 for log in logs if log.predicted_rating == 'Good'),
        'fair': sum(1 for log in logs if log.predicted_rating == 'Fair'),
        'poor': sum(1 for log in logs if log.predicted_rating == 'Poor')
    }
    
    return render_template('dashboard.html', logs=logs, stats=stats)


# Run the application
if __name__ == '__main__':
    app.run(debug=True, port=5000)
