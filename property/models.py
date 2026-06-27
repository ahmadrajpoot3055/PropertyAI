from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

# Initialize SQLAlchemy instance to be bound to the Flask application later
db = SQLAlchemy()

class User(db.Model):
    """
    Model representing user accounts. Handles basic credentials verification.
    """
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    
    # Establish relationship to user's prediction history (one-to-many)
    predictions = db.relationship('PredictionLog', backref='user', lazy=True, cascade="all, delete-orphan")

    def __repr__(self):
        return f"<User {self.username}>"


class PredictionLog(db.Model):
    """
    Model representing historical records of ML prediction requests made by users.
    """
    __tablename__ = 'prediction_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    
    # Input features passed to the Machine Learning model
    location_score = db.Column(db.Float, nullable=False)
    square_footage = db.Column(db.Float, nullable=False)
    crime_rate = db.Column(db.Float, nullable=False)
    price_per_sqft = db.Column(db.Float, nullable=False)
    macroeconomic_index = db.Column(db.Float, nullable=False)
    
    # Output classification result from the Random Forest model ('Good', 'Fair', 'Poor')
    predicted_rating = db.Column(db.String(10), nullable=False)
    
    # Timestamp log
    timestamp = db.Column(db.DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))

    def __repr__(self):
        return f"<PredictionLog UserID:{self.user_id} Rating:{self.predicted_rating}>"
