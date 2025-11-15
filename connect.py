


REQUIREMENTS = """
Flask==3.0.0
Flask-SQLAlchemy==3.1.1
Flask-Login==0.6.3
Flask-Migrate==4.0.5
Flask-WTF==1.2.1
Flask-CORS==4.0.0
Flask-Limiter==3.5.0
Werkzeug==3.0.1
SQLAlchemy==2.0.23
pandas==2.1.4
numpy==1.26.2
scikit-learn==1.3.2
xgboost==2.0.3
tensorflow==2.15.0
prophet==1.1.5
networkx==3.2.1
shap==0.44.0
plotly==5.18.0
python-dotenv==1.0.0
bcrypt==4.1.2
WTForms==3.1.1
gunicorn==21.2.0
pytest==7.4.3
"""


import os
import sys
import json
import random
from datetime import datetime, timedelta
from functools import wraps
from collections import defaultdict, Counter

if '--requirements' in sys.argv:
    print(REQUIREMENTS)
    sys.exit(0)

from flask import Flask, render_template_string, request, jsonify, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import io
import csv

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# Security and performance imports
import time
import logging
from flask_wtf.csrf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_caching import Cache


class Config:
    # Security: Require environment variables for production
    SECRET_KEY = os.environ.get('SECRET_KEY')
    if not SECRET_KEY:
        print("SECURITY ERROR: SECRET_KEY environment variable is required!")
        print("Set it with: export SECRET_KEY='your-very-long-random-secret-key'")
        sys.exit(1)
    
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL', 'sqlite:///connect.db')
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Performance: Connection pooling
    SQLALCHEMY_POOL_SIZE = 10
    SQLALCHEMY_POOL_RECYCLE = 3600
    SQLALCHEMY_POOL_PRE_PING = True
    SQLALCHEMY_ENGINE_OPTIONS = {'pool_pre_ping': True}
    
    # Performance: Caching configuration
    CACHE_TYPE = 'SimpleCache'
    CACHE_DEFAULT_TIMEOUT = 60
    
    # Security: File upload configuration
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 32 MB max request size
    UPLOAD_MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB max file size
    
    # Admin credentials - MUST be set via environment variables
    ADMIN_EMAIL = os.environ.get('ADMIN_EMAIL')
    ADMIN_PASSWORD = os.environ.get('ADMIN_PASSWORD')
    
    if not ADMIN_EMAIL or not ADMIN_PASSWORD:
        print("SECURITY ERROR: ADMIN_EMAIL and ADMIN_PASSWORD environment variables are required!")
        print("Set them with:")
        print("export ADMIN_EMAIL='your-admin@email.com'")
        print("export ADMIN_PASSWORD='your-strong-password'")
        sys.exit(1)
    
    MODEL_VERSION = '1.0.0'
    CONVERSION_THRESHOLD = 0.6
    CLV_DISCOUNT_RATE = 0.1
    
    THEME = {
        'bg_primary': '#0A0E27',      # Deep Navy
        'bg_secondary': '#1A1F3A',    # Dark Slate Blue
        'text_primary': '#F8F9FA',    # Crisp White
        'text_secondary': '#B8C5D0',  # Steel Blue
        'accent': '#D4AF37',          # Luxe Gold
        'primary': '#7C3AED',         # Royal Purple
        'success': '#10B981',         # Emerald
        'warning': '#F59E0B',         # Amber
        'danger': '#EF4444'           # Ruby
    }


app = Flask(__name__)
app.config.from_object(Config)

# Security: Disable debug in production
app.config['DEBUG'] = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'

# Performance: Configure logging
logging.basicConfig(
    level=logging.INFO if not app.config['DEBUG'] else logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Security: CSRF Protection
csrf = CSRFProtect(app)

# Performance: Caching
cache = Cache(app)

# Security: Rate Limiting
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"]
)
limiter.init_app(app)

# Security: Login attempt tracking
login_attempts = {}

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Security: Session configuration
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=1)  # 1 hour timeout
app.config['SESSION_COOKIE_SECURE'] = not app.config['DEBUG']  # HTTPS only in production
app.config['SESSION_COOKIE_HTTPONLY'] = True  # Prevent XSS
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'  # CSRF protection

# Security: Add security headers
@app.after_request
def add_security_headers(response):
    # Prevent clickjacking
    response.headers['X-Frame-Options'] = 'DENY'
    # Prevent MIME type sniffing
    response.headers['X-Content-Type-Options'] = 'nosniff'
    # XSS protection
    response.headers['X-XSS-Protection'] = '1; mode=block'
    # Strict referrer policy
    response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
    # Content Security Policy
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' 'unsafe-inline' cdn.jsdelivr.net; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self' cdn.jsdelivr.net;"
    # Permissions Policy
    response.headers['Permissions-Policy'] = 'geolocation=(), microphone=(), camera=()'
    return response

# Security: Login attempt tracking decorator
def check_login_attempts(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        ip = request.remote_addr
        now = time.time()
        
        # Clean old attempts (older than 15 minutes)
        if ip in login_attempts:
            login_attempts[ip] = [attempt for attempt in login_attempts[ip] if now - attempt < 900]
        
        # Check if IP is locked out (5 failed attempts in 15 minutes)
        if ip in login_attempts and len(login_attempts[ip]) >= 5:
            return jsonify({'error': 'Too many failed login attempts. Please try again in 15 minutes.'}), 429
        
        result = func(*args, **kwargs)
        
        # If login failed, record the attempt
        if hasattr(result, 'status_code') and result.status_code == 401:
            if ip not in login_attempts:
                login_attempts[ip] = []
            login_attempts[ip].append(now)
        
        return result
    return wrapper

# Security: HTML escaping function
def escape_html(text):
    """Escape HTML characters to prevent XSS"""
    if not text:
        return ''
    return (str(text)
            .replace('&', '&amp;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
            .replace('"', '&quot;')
            .replace("'", '&#x27;'))


class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default='viewer')  # admin, analyst, viewer
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)
    is_new_user = db.Column(db.Boolean, default=False)
    
    profile = db.relationship('Profile', backref='user', uselist=False, cascade='all, delete-orphan')
    sessions = db.relationship('Session', backref='user', cascade='all, delete-orphan')
    orders = db.relationship('Order', backref='user', cascade='all, delete-orphan')
    expenses = db.relationship('Expense', backref='user', cascade='all, delete-orphan')
    prediction = db.relationship('Prediction', backref='user', uselist=False, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def to_dict(self):
        return {
            'id': self.id,
            'email': self.email,
            'role': self.role,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_login': self.last_login.isoformat() if self.last_login else None
        }

class Profile(db.Model):
    __tablename__ = 'profiles'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), unique=True, nullable=False)
    first_seen = db.Column(db.DateTime)
    channel_first = db.Column(db.String(50))
    segment = db.Column(db.String(50))
    clv = db.Column(db.Float, default=0.0)
    churn_risk = db.Column(db.Float, default=0.0)
    
    def to_dict(self):
        return {
            'user_id': self.user_id,
            'first_seen': self.first_seen.isoformat() if self.first_seen else None,
            'channel_first': self.channel_first,
            'segment': self.segment,
            'clv': self.clv,
            'churn_risk': self.churn_risk
        }

class Session(db.Model):
    __tablename__ = 'sessions'
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.String(100), index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    page = db.Column(db.String(100))
    stage = db.Column(db.String(50), index=True)  # Used in funnel analytics
    channel = db.Column(db.String(50), index=True)  # Used in channel performance
    dwell_time = db.Column(db.Integer, default=0)
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'page': self.page,
            'stage': self.stage,
            'channel': self.channel,
            'dwell_time': self.dwell_time
        }

class Order(db.Model):
    __tablename__ = 'orders'
    id = db.Column(db.Integer, primary_key=True)
    order_id = db.Column(db.String(100), unique=True, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    total = db.Column(db.Float, nullable=False)
    aov_snapshot = db.Column(db.Float)
    days_since_prior = db.Column(db.Integer)
    
    items = db.relationship('OrderItem', backref='order', cascade='all, delete-orphan')
    
    def to_dict(self):
        return {
            'id': self.id,
            'order_id': self.order_id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'total': self.total,
            'aov_snapshot': self.aov_snapshot,
            'days_since_prior': self.days_since_prior,
            'items': [item.to_dict() for item in self.items]
        }

class OrderItem(db.Model):
    __tablename__ = 'order_items'
    id = db.Column(db.Integer, primary_key=True)
    order_id = db.Column(db.Integer, db.ForeignKey('orders.id'), nullable=False)
    product_id = db.Column(db.String(50))
    qty = db.Column(db.Integer, default=1)
    price = db.Column(db.Float, nullable=False)
    category = db.Column(db.String(50))
    
    def to_dict(self):
        return {
            'product_id': self.product_id,
            'qty': self.qty,
            'price': self.price,
            'category': self.category
        }

class Expense(db.Model):
    __tablename__ = 'expenses'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    amount = db.Column(db.Float, nullable=False)
    category = db.Column(db.String(50))
    method = db.Column(db.String(50))
    note = db.Column(db.Text)
    anomaly_flag = db.Column(db.Boolean, default=False)
    
    def to_dict(self):
        return {
            'id': self.id,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'amount': self.amount,
            'category': self.category,
            'method': self.method,
            'anomaly_flag': self.anomaly_flag
        }

class Prediction(db.Model):
    __tablename__ = 'predictions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), unique=True, nullable=False)
    next_order_date = db.Column(db.DateTime)
    window_days = db.Column(db.Integer)
    confidence = db.Column(db.Float)
    model_version = db.Column(db.String(20))
    updated_at = db.Column(db.DateTime, default=datetime.utcnow)
    feature_drivers = db.Column(db.Text)
    
    def to_dict(self):
        return {
            'next_order_date': self.next_order_date.isoformat() if self.next_order_date else None,
            'window_days': self.window_days,
            'confidence': self.confidence,
            'model_version': self.model_version,
            'feature_drivers': json.loads(self.feature_drivers) if self.feature_drivers else {}
        }

class AttributionEdge(db.Model):
    __tablename__ = 'attribution_edges'
    id = db.Column(db.Integer, primary_key=True)
    from_stage = db.Column(db.String(50), nullable=False)
    to_stage = db.Column(db.String(50), nullable=False)
    weight = db.Column(db.Float, default=0.0)
    channel = db.Column(db.String(50))
    
    def to_dict(self):
        return {
            'from_stage': self.from_stage,
            'to_stage': self.to_stage,
            'weight': self.weight,
            'channel': self.channel
        }

class AuditLog(db.Model):
    __tablename__ = 'audit_log'
    id = db.Column(db.Integer, primary_key=True)
    actor_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    action = db.Column(db.String(100), nullable=False)
    entity = db.Column(db.String(100))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    meta = db.Column(db.Text)
    
    def to_dict(self):
        return {
            'id': self.id,
            'actor_id': self.actor_id,
            'action': self.action,
            'entity': self.entity,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'meta': json.loads(self.meta) if self.meta else {}
        }

class Dataset(db.Model):
    __tablename__ = 'datasets'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), nullable=False)
    dataset_type = db.Column(db.String(50), nullable=False, index=True)  # 'synthetic', 'custom', 'archive_olist', ...
    uploaded_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    file_data = db.Column(db.Text)  # JSON-serialized data
    row_count = db.Column(db.Integer, default=0)
    is_active = db.Column(db.Boolean, default=False, index=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'dataset_type': self.dataset_type,
            'uploaded_by': self.uploaded_by,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None,
            'row_count': self.row_count,
            'is_active': self.is_active
        }


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def roles_required(*roles):
    """Decorator to check if user has required role"""
    def decorator(f):
        @wraps(f)
        @login_required
        def decorated_function(*args, **kwargs):
            if current_user.role not in roles:
                return jsonify({'error': 'Unauthorized', 'message': 'Insufficient permissions'}), 403
            return f(*args, **kwargs)
        return decorated_function
    return decorator

def log_action(action, entity=None, meta=None):
    """Log admin actions to audit trail"""
    if current_user.is_authenticated:
        log = AuditLog(
            actor_id=current_user.id,
            action=action,
            entity=entity,
            meta=json.dumps(meta) if meta else None
        )
        db.session.add(log)
        db.session.commit()

def get_active_dataset():
    """Get the currently active dataset"""
    active = Dataset.query.filter_by(is_active=True).first()
    if not active or active.dataset_type == 'olist':
        if active and active.dataset_type == 'olist':
            active.is_active = False
            db.session.commit()
        # Default to synthetic if nothing is active
        return {'type': 'synthetic', 'id': None}
    return {'type': active.dataset_type, 'id': active.id, 'data': active}

def set_active_dataset(dataset_id):
    """Set a dataset as active"""
    # Deactivate all datasets
    Dataset.query.update({Dataset.is_active: False})
    # Activate selected dataset
    if dataset_id:
        dataset = Dataset.query.get(dataset_id)
        if dataset and dataset.dataset_type != 'olist':
            dataset.is_active = True
    db.session.commit()


# Dataset analysis helpers and constants
DATASET_STORAGE_ROOT = os.path.join(
    app.root_path,
    'artifacts',
    '__app_id',
    'users'
)

DATASET_BOOL_TRUTHY = {'true', '1', 'yes', 'y', 't', 'converted', 'paid'}
DATASET_BOOL_FALSY = {'false', '0', 'no', 'n', 'f', 'cancelled'}

USER_COLUMN_KEYWORDS = ['customer', 'user', 'client', 'buyer', 'email', 'account']
ORDER_COLUMN_KEYWORDS = ['order', 'purchase', 'sale', 'transaction']
REVENUE_COLUMN_KEYWORDS = ['revenue', 'payment', 'total', 'amount', 'value', 'price']
CONVERSION_COLUMN_KEYWORDS = ['converted', 'conversion', 'purchase_made', 'is_customer']
STAGE_COLUMN_KEYWORDS = ['stage', 'funnel', 'lifecycle', 'status', 'phase']
CHANNEL_COLUMN_KEYWORDS = ['channel', 'source', 'utm', 'campaign', 'origin']

ARCHIVE_OLIST_DIR = os.environ.get(
    'ARCHIVE_OLIST_DIR',
    os.path.join(os.path.expanduser('~'), 'Desktop', 'archive (4)')
)
REQUIRED_CUSTOMER_COLUMNS = ['customer_unique_id', 'user_id', 'email', 'customer_id']
REQUIRED_REVENUE_COLUMNS = ['payment_value', 'price', 'total', 'amount', 'value']
REQUIRED_CONVERSION_COLUMNS = ['order_status', 'converted', 'purchase_made', 'funnel_stage']
REQUIRED_ORDER_COLUMNS = ['order_id', 'order_identifier']

FUNNEL_STAGE_PRIORITY = {
    'awareness': 1,
    'consideration': 2,
    'interest': 3,
    'intent': 4,
    'cart': 5,
    'checkout': 6,
    'purchase': 7,
    'loyalty': 8,
    'retention': 9
}

def sanitize_dataset_name(name: str) -> str:
    if not name:
        return ''
    cleaned = ''.join(ch for ch in name.strip() if ch.isalnum() or ch in (' ', '-', '_'))
    return cleaned[:200]


def ensure_dataset_storage_path(user_id: int) -> str:
    """Ensure the local artifact path that simulates Firestore storage exists"""
    user_dir = os.path.join(DATASET_STORAGE_ROOT, str(user_id), 'uploaded_datasets')
    os.makedirs(user_dir, exist_ok=True)
    return user_dir


def persist_dataset_artifact(user_id: int, dataset_id: int, payload: dict) -> str:
    """Persist dataset summary payload to simulated Firestore path"""
    storage_dir = ensure_dataset_storage_path(user_id)
    storage_path = os.path.join(storage_dir, f'{dataset_id}.json')
    with open(storage_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, default=str, ensure_ascii=False, indent=2)
    return storage_path


def detect_column(columns, keywords):
    for column in columns:
        lower_col = column.lower()
        for keyword in keywords:
            if keyword in lower_col:
                return column
    return None


def coerce_numeric(value):
    if value is None or value == '':
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        cleaned = str(value).replace(',', '').replace('$', '').strip()
        if cleaned == '':
            return None
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def coerce_boolean(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    string_value = str(value).strip().lower()
    if string_value in DATASET_BOOL_TRUTHY:
        return True
    if string_value in DATASET_BOOL_FALSY:
        return False
    return None


def infer_dataset_schema(rows):
    schema = {}
    sample_rows = rows[:250]
    for row in sample_rows:
        for key, value in row.items():
            if key not in schema:
                schema[key] = {'type': None, 'examples': []}
            entry = schema[key]
            if len(entry['examples']) < 5 and value not in entry['examples']:
                entry['examples'].append(value)
            if entry['type'] == 'string':
                continue
            if isinstance(value, (int, float)):
                entry['type'] = 'number'
            elif isinstance(value, bool):
                entry['type'] = 'boolean'
            else:
                numeric_val = coerce_numeric(value)
                bool_val = coerce_boolean(value)
                if numeric_val is not None:
                    entry['type'] = 'number'
                elif bool_val is not None:
                    entry['type'] = 'boolean'
                else:
                    entry['type'] = 'string'
    return schema


def summarize_metric(value, formatter=None):
    if value is None:
        return None
    if formatter:
        return formatter(value)
    if isinstance(value, float):
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def build_metric(label, value=None, available=False, message=None, formatter=None, required_columns=None):
    return {
        'label': label,
        'value': value,
        'formatted': summarize_metric(value, formatter=formatter) if available else None,
        'available': available,
        'message': message if not available else None,
        'required_columns': required_columns or []
    }


def analyze_tabular_dataset(rows, dataset_metadata=None):
    total_rows = len(rows)
    columns = set()
    for row in rows:
        columns.update(row.keys())
    schema = infer_dataset_schema(rows) if rows else {}

    def format_column_list(columns, limit=5):
        return ", ".join(f"'{col}'" for col in columns[:limit])

    user_column = detect_column(columns, USER_COLUMN_KEYWORDS)
    revenue_column = detect_column(columns, REVENUE_COLUMN_KEYWORDS)
    conversion_column = detect_column(columns, CONVERSION_COLUMN_KEYWORDS)
    orders_column = detect_column(columns, ORDER_COLUMN_KEYWORDS)
    stage_column = detect_column(columns, STAGE_COLUMN_KEYWORDS)
    channel_column = detect_column(columns, CHANNEL_COLUMN_KEYWORDS)

    unique_users = set()
    total_revenue = None
    conversions = 0
    stage_conversions = 0
    order_counts = []
    order_by_user = defaultdict(int)
    reorder_users = 0

    if rows and user_column:
        for row in rows:
            user_value = row.get(user_column)
            if user_value:
                unique_users.add(user_value)

    if rows and revenue_column:
        total_revenue = 0.0
        for row in rows:
            numeric_value = coerce_numeric(row.get(revenue_column))
            if numeric_value is not None:
                total_revenue += numeric_value

    if rows and conversion_column:
        for row in rows:
            bool_value = coerce_boolean(row.get(conversion_column))
            if bool_value:
                conversions += 1

    purchase_statuses = {'delivered', 'purchase', 'purchased', 'completed', 'approved'}
    if rows and stage_column:
        for row in rows:
            stage_value = row.get(stage_column)
            if not stage_value:
                continue
            normalized_stage = str(stage_value).strip().lower()
            if normalized_stage in purchase_statuses:
                stage_conversions += 1

    if rows and user_column and orders_column:
        for row in rows:
            user_key = row.get(user_column)
            order_identifier = row.get(orders_column)
            if user_key is not None and order_identifier is not None:
                order_by_user[user_key] += 1
        order_counts = list(order_by_user.values())
        reorder_users = sum(1 for count in order_by_user.values() if count > 1)

    if conversions == 0 and stage_conversions > 0:
        conversions = stage_conversions

    has_user_column = user_column is not None
    has_revenue_column = revenue_column is not None
    has_orders_column = orders_column is not None
    has_conversion_column = conversion_column is not None
    has_stage_column = stage_column is not None

    total_users = len(unique_users) if unique_users else (0 if has_user_column and rows else None)
    total_orders = (
        sum(order_counts) if order_counts
        else (total_rows if (has_orders_column or has_conversion_column or has_stage_column) else None)
    )
    conversion_rate = None
    avg_order_value = None
    reorder_rate = None

    if has_user_column and total_users is not None:
        conversion_rate = round((conversions / max(total_users, 1)) * 100, 2) if conversions else 0.0
    elif total_rows and (has_conversion_column or has_stage_column):
        conversion_rate = round((conversions / total_rows) * 100, 2) if conversions else 0.0

    if has_revenue_column and total_revenue is not None and total_orders is not None:
        avg_order_value = round(total_revenue / max(total_orders, 1), 2)
    elif has_revenue_column and total_orders == 0:
        avg_order_value = 0.0

    if order_counts:
        denominator = len(order_counts)
        reorder_rate = round((reorder_users / denominator) * 100, 2) if denominator > 0 else 0.0
    elif has_orders_column and total_users is not None:
        reorder_rate = 0.0

    total_revenue_value = round(total_revenue, 2) if isinstance(total_revenue, (int, float)) else None
    customer_message = None if total_users is not None else (
        f"Analysis Blocked: Missing required customer identifier columns (e.g., {format_column_list(REQUIRED_CUSTOMER_COLUMNS)})."
    )
    revenue_message = None if has_revenue_column else (
        f"Analysis Blocked: Missing revenue columns (e.g., {format_column_list(REQUIRED_REVENUE_COLUMNS)})."
    )
    conversion_message = None
    if conversion_rate is None:
        if not has_conversion_column and not has_stage_column:
            conversion_message = (
                f"Analysis Blocked: Missing conversion or funnel stage columns (e.g., {format_column_list(REQUIRED_CONVERSION_COLUMNS)})."
            )
        elif not has_stage_column:
            conversion_message = (
                f"Analysis Blocked: Missing funnel stage column (e.g., {format_column_list(['order_status', 'funnel_stage'])})."
            )
        else:
            conversion_message = "Analysis Blocked: Unable to derive conversions from supplied data."
    avg_order_message = None
    if avg_order_value is None and has_revenue_column:
        avg_order_message = (
            f"Analysis Blocked: Missing order identifier columns (e.g., {format_column_list(REQUIRED_ORDER_COLUMNS)})."
        )
    reorder_message = None
    if reorder_rate is None and has_orders_column:
        reorder_message = (
            f"Analysis Blocked: Missing order identifier columns to evaluate repeat purchases (e.g., {format_column_list(REQUIRED_ORDER_COLUMNS)})."
        )

    metrics = {
        'total_users': build_metric(
            'Total Users',
            total_users,
            available=total_users is not None,
            message=customer_message,
            required_columns=REQUIRED_CUSTOMER_COLUMNS
        ),
        'total_revenue': build_metric(
            'Total Revenue',
            total_revenue_value,
            available=has_revenue_column,
            formatter=lambda v: f"${v:,.2f}",
            message=revenue_message,
            required_columns=REQUIRED_REVENUE_COLUMNS
        ),
        'conversion_rate': build_metric(
            'Conversion Rate',
            conversion_rate,
            available=conversion_rate is not None,
            formatter=lambda v: f"{v:.2f}%",
            message=conversion_message,
            required_columns=REQUIRED_CONVERSION_COLUMNS
        ),
        'avg_order_value': build_metric(
            'Average Order Value',
            avg_order_value,
            available=avg_order_value is not None,
            formatter=lambda v: f"${v:,.2f}",
            message=avg_order_message,
            required_columns=REQUIRED_REVENUE_COLUMNS + REQUIRED_ORDER_COLUMNS
        ),
        'reorder_rate': build_metric(
            'Reorder Rate',
            reorder_rate,
            available=reorder_rate is not None,
            formatter=lambda v: f"{v:.2f}%",
            message=reorder_message,
            required_columns=REQUIRED_ORDER_COLUMNS + REQUIRED_CUSTOMER_COLUMNS
        )
    }

    funnel_data = {
        'available': False,
        'stages': {},
        'conversion_rate': conversion_rate,
        'message': f"Analysis Blocked: Missing funnel stage column (e.g., {format_column_list(['order_status', 'funnel_stage'])}).",
        'column': stage_column
    }

    if rows and stage_column:
        stage_counts = defaultdict(int)
        for row in rows:
            stage_value = row.get(stage_column)
            if stage_value is None:
                continue
            if isinstance(stage_value, str):
                normalized = stage_value.strip().lower()
            else:
                normalized = str(stage_value).strip().lower()
            stage_counts[normalized] += 1

        if stage_counts:
            ordered_stages = dict(sorted(
                stage_counts.items(),
                key=lambda item: FUNNEL_STAGE_PRIORITY.get(item[0], 99)
            ))
            funnel_data.update({
                'available': True,
                'stages': ordered_stages,
                'message': None
            })
        else:
            funnel_data['message'] = 'Analysis Blocked: Funnel stage values were not detected in the dataset.'

    channel_data = {
        'available': False,
        'channels': {},
        'message': "Analysis Blocked: Missing channel/source column (e.g., 'channel', 'source', 'utm').",
        'column': channel_column
    }

    if rows and channel_column:
        channel_counts = defaultdict(int)
        for row in rows:
            channel_value = row.get(channel_column)
            if not channel_value:
                continue
            channel_counts[str(channel_value).strip().title()] += 1
        if channel_counts:
            channel_data.update({
                'available': True,
                'channels': channel_counts,
                'message': None
            })
        else:
            channel_data['message'] = 'Analysis Blocked: Channel information is empty for this dataset.'

    blocking_messages = [
        metric['message']
        for metric in metrics.values()
        if metric and not metric['available'] and metric.get('message')
    ]
    for chart_info in (funnel_data, channel_data):
        if chart_info and not chart_info.get('available') and chart_info.get('message'):
            blocking_messages.append(chart_info['message'])
    blocking_messages = list(dict.fromkeys(filter(None, blocking_messages)))

    critical_blocker = (
        not metrics['total_users']['available'] or
        not metrics['total_revenue']['available']
    )

    analysis = {
        'metadata': dataset_metadata or {},
        'metrics': metrics,
        'charts': {
            'funnel': funnel_data,
            'channel': channel_data
        },
        'schema': schema,
        'row_count': total_rows,
        'columns': list(columns),
        'blocking_messages': blocking_messages,
        'critical_blocker': critical_blocker
    }
    return analysis


def build_synthetic_dataset_rows():
    """Construct a synthetic dataset from existing relational tables for analysis"""
    users = User.query.all()
    if not users:
        return []

    user_ids = [user.id for user in users]

    profiles = {
        profile.user_id: profile
        for profile in Profile.query.filter(Profile.user_id.in_(user_ids)).all()
    }

    orders = Order.query.filter(Order.user_id.in_(user_ids)).all()
    sessions = Session.query.filter(Session.user_id.in_(user_ids)).all()

    order_stats = defaultdict(lambda: {'count': 0, 'revenue': 0.0, 'last_order': None})
    for order in orders:
        stats = order_stats[order.user_id]
        stats['count'] += 1
        stats['revenue'] += order.total or 0.0
        order_time = order.timestamp or datetime.utcnow()
        stats['last_order'] = max(stats['last_order'], order_time) if stats['last_order'] else order_time

    session_map = defaultdict(list)
    for session in sessions:
        session_map[session.user_id].append(session)

    rows = []
    for user in users:
        stats = order_stats[user.id]
        user_sessions = session_map.get(user.id, [])
        profile = profiles.get(user.id)

        if user_sessions:
            user_sessions.sort(key=lambda s: s.timestamp or datetime.utcnow())
            primary_channel = user_sessions[0].channel or 'Unknown'
            latest_session = user_sessions[-1].timestamp or None
            average_dwell = sum(s.dwell_time or 0 for s in user_sessions) / max(len(user_sessions), 1)
            highest_stage = max(
                (s.stage for s in user_sessions if s.stage),
                key=lambda stage: FUNNEL_STAGE_PRIORITY.get(stage.lower(), 0),
                default='awareness'
            )
        else:
            primary_channel = 'Unknown'
            latest_session = None
            average_dwell = 0
            highest_stage = 'awareness'

        row = {
            'user_id': user.id,
            'email': user.email,
            'segment': profile.segment if profile else None,
            'total_orders': stats['count'],
            'total_revenue': round(stats['revenue'], 2),
            'converted': stats['count'] > 0,
            'funnel_stage': highest_stage,
            'primary_channel': primary_channel,
            'average_dwell_time': round(average_dwell, 2),
            'last_activity': latest_session.isoformat() if latest_session else None,
            'clv_snapshot': profile.clv if profile else None
        }
        rows.append(row)

    return rows


def build_archive_olist_dataset_rows(max_rows=60000):
    """Load and merge archived Olist CSVs into a flattened summary dataset."""
    required_files = {
        'orders': 'olist_orders_dataset.csv',
        'customers': 'olist_customers_dataset.csv',
        'items': 'olist_order_items_dataset.csv',
        'payments': 'olist_order_payments_dataset.csv'
    }
    missing_files = [
        filename for filename in required_files.values()
        if not os.path.exists(os.path.join(ARCHIVE_OLIST_DIR, filename))
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Archive dataset missing files: {', '.join(missing_files)} "
            f"(expected in {ARCHIVE_OLIST_DIR})"
        )

    orders = pd.read_csv(
        os.path.join(ARCHIVE_OLIST_DIR, required_files['orders']),
        dtype={'order_id': str, 'customer_id': str},
        parse_dates=['order_purchase_timestamp'],
        infer_datetime_format=True
    )
    customers = pd.read_csv(
        os.path.join(ARCHIVE_OLIST_DIR, required_files['customers']),
        dtype={'customer_id': str, 'customer_unique_id': str}
    )[['customer_id', 'customer_unique_id']]
    order_items = pd.read_csv(
        os.path.join(ARCHIVE_OLIST_DIR, required_files['items']),
        dtype={'order_id': str},
        usecols=['order_id', 'price', 'freight_value']
    )
    payments = pd.read_csv(
        os.path.join(ARCHIVE_OLIST_DIR, required_files['payments']),
        dtype={'order_id': str},
        usecols=['order_id', 'payment_value']
    )

    items_agg = order_items.groupby('order_id', as_index=False)[['price', 'freight_value']].sum()
    payments_agg = payments.groupby('order_id', as_index=False)['payment_value'].sum()

    summary = (
        orders
        .merge(customers, on='customer_id', how='left', validate='many_to_one')
        .merge(items_agg, on='order_id', how='left', validate='one_to_one')
        .merge(payments_agg, on='order_id', how='left', validate='one_to_one')
    )

    summary['payment_value'] = pd.to_numeric(summary['payment_value'], errors='coerce')
    summary['price'] = pd.to_numeric(summary['price'], errors='coerce')
    summary['freight_value'] = pd.to_numeric(summary['freight_value'], errors='coerce')

    summary['payment_value'] = summary['payment_value'].fillna(0.0)
    summary['items_total'] = summary['price'].fillna(0.0) + summary['freight_value'].fillna(0.0)
    summary['order_amount'] = summary[['payment_value', 'items_total']].max(axis=1)

    summary['customer_unique_id'] = summary['customer_unique_id'].fillna(summary['customer_id'])
    summary = summary.dropna(subset=['customer_unique_id'])

    status_map = {
        'created': 'awareness',
        'approved': 'consideration',
        'processing': 'consideration',
        'invoiced': 'checkout',
        'shipped': 'checkout',
        'delivered': 'purchase',
        'canceled': 'cancelled',
        'unavailable': 'cancelled'
    }
    purchase_statuses = {'delivered', 'shipped', 'completed'}
    summary['order_status'] = summary['order_status'].fillna('unknown')
    summary['funnel_stage'] = summary['order_status'].astype(str).str.lower().map(status_map).fillna('awareness')
    summary['converted'] = summary['order_status'].astype(str).str.lower().isin(purchase_statuses)

    summary = summary.sort_values('order_purchase_timestamp')
    if max_rows:
        summary = summary.head(max_rows)

    summary['order_purchase_timestamp'] = summary['order_purchase_timestamp'].apply(
        lambda ts: ts.isoformat() if hasattr(ts, 'isoformat') else str(ts)
    )
    summary['payment_value'] = summary['order_amount'].fillna(0.0).round(2)
    summary['price'] = summary['items_total'].fillna(summary['payment_value']).round(2)

    final_columns = [
        'order_id',
        'customer_unique_id',
        'order_status',
        'order_purchase_timestamp',
        'payment_value',
        'price',
        'funnel_stage',
        'converted'
    ]
    summary = summary[final_columns]
    summary = summary.replace({np.nan: None})
    return summary.to_dict(orient='records')


def ensure_archive_dataset(uploader_id=None):
    """Ensure the archive Olist dataset is available as a built-in option."""
    existing = Dataset.query.filter_by(dataset_type='archive_olist').first()
    try:
        rows = build_archive_olist_dataset_rows()
    except FileNotFoundError as exc:
        logger.warning(f"Archive dataset not available: {exc}")
        return existing
    except Exception:
        logger.exception("Failed to build archive dataset")
        return existing

    if not rows:
        logger.warning("Archive dataset build returned no rows; skipping creation.")
        return existing

    schema = infer_dataset_schema(rows)
    dataset_record = existing
    if not dataset_record:
        dataset_record = Dataset(
            name='Archive Olist Dataset',
            dataset_type='archive_olist',
            uploaded_by=uploader_id,
            row_count=len(rows),
            is_active=False
        )
        db.session.add(dataset_record)
        db.session.flush()
    else:
        dataset_record.row_count = len(rows)
        if uploader_id and not dataset_record.uploaded_by:
            dataset_record.uploaded_by = uploader_id

    artifact_payload = {
        'rows': rows,
        'schema': schema,
        'row_count': len(rows),
        'original_filename': 'archive_olist_join_summary.json',
        'generated_at': datetime.utcnow().isoformat()
    }
    storage_path = persist_dataset_artifact(
        dataset_record.uploaded_by or uploader_id or 0,
        dataset_record.id,
        artifact_payload
    )
    dataset_record.file_data = json.dumps({
        'storage_path': storage_path,
        'schema': schema,
        'row_count': len(rows),
        'original_filename': 'archive_olist_join_summary.json'
    })
    dataset_record.row_count = len(rows)
    db.session.commit()
    return dataset_record


def load_dataset_rows(dataset: Dataset):
    """Load rows for a dataset from storage or inline data"""
    if not dataset:
        return [], {}

    metadata = {
        'dataset_id': dataset.id,
        'name': dataset.name,
        'dataset_type': dataset.dataset_type,
        'row_count': dataset.row_count,
        'uploaded_at': dataset.uploaded_at.isoformat() if dataset.uploaded_at else None
    }

    payload = {}
    if dataset.file_data:
        try:
            payload = json.loads(dataset.file_data)
        except json.JSONDecodeError:
            payload = {'rows': []}

    rows = []

    if isinstance(payload, dict):
        storage_path = payload.get('storage_path')
        if storage_path and os.path.exists(storage_path):
            try:
                with open(storage_path, 'r', encoding='utf-8') as f:
                    stored_payload = json.load(f)
                    rows = stored_payload.get('rows', [])
                    if not rows and isinstance(stored_payload, list):
                        rows = stored_payload
            except Exception as exc:
                logger.error(f"Failed to read dataset artifact {storage_path}: {exc}")
        elif 'rows' in payload and isinstance(payload['rows'], list):
            rows = payload['rows']

        if 'schema' in payload:
            metadata['schema'] = payload['schema']
    elif isinstance(payload, list):
        rows = payload

    return rows, metadata


def get_dataset_analysis(dataset_id=None):
    """Return dataset analysis for the active or specified dataset"""
    if dataset_id in (None, '', 'synthetic'):
        rows = build_synthetic_dataset_rows()
        metadata = {
            'dataset_id': None,
            'name': 'Default Data',
            'dataset_type': 'synthetic',
            'row_count': len(rows)
        }
        return analyze_tabular_dataset(rows, dataset_metadata=metadata)

    dataset = Dataset.query.get(dataset_id)
    if not dataset:
        return analyze_tabular_dataset([], dataset_metadata={
            'dataset_id': dataset_id,
            'name': 'Unknown Dataset',
            'dataset_type': 'unknown',
            'row_count': 0
        })

    rows, metadata = load_dataset_rows(dataset)
    metadata['row_count'] = len(rows) if rows else metadata.get('row_count', 0)
    return analyze_tabular_dataset(rows, dataset_metadata=metadata)


class FunnelAnalytics:
    """Marketing funnel analysis and conversion metrics"""
    
    @staticmethod
    def compute_funnel(user_id=None):
        """Compute funnel stages and drop-off rates"""
        query = Session.query
        if user_id:
            query = query.filter_by(user_id=user_id)
        
        stages = ['awareness', 'consideration', 'cart', 'checkout', 'purchase']
        funnel_data = {}
        
        for stage in stages:
            count = query.filter_by(stage=stage).count()
            funnel_data[stage] = count
        
        drop_off = {}
        for i in range(len(stages) - 1):
            current_stage = stages[i]
            next_stage = stages[i + 1]
            if funnel_data[current_stage] > 0:
                drop_off[f"{current_stage}_to_{next_stage}"] = round(
                    (1 - funnel_data[next_stage] / funnel_data[current_stage]) * 100, 2
                )
        
        conversion_rate = 0
        if funnel_data['awareness'] > 0:
            conversion_rate = round((funnel_data['purchase'] / funnel_data['awareness']) * 100, 2)
        
        return {
            'stages': funnel_data,
            'drop_off': drop_off,
            'conversion_rate': conversion_rate
        }
    
    @staticmethod
    def funnel_by_channel():
        """Compute conversion rate by marketing channel"""
        channels = {}
        all_channels = db.session.query(Session.channel).distinct().all()
        
        for (channel,) in all_channels:
            if not channel:
                continue
            total = Session.query.filter_by(channel=channel, stage='awareness').count()
            converted = Session.query.filter_by(channel=channel, stage='purchase').count()
            channels[channel] = {
                'total': total,
                'converted': converted,
                'rate': round((converted / total * 100) if total > 0 else 0, 2)
            }
        
        return channels

class AttributionModel:
    """Markov Chain attribution modeling"""
    
    @staticmethod
    def build_transition_matrix():
        """Build Markov transition probabilities from attribution edges"""
        edges = AttributionEdge.query.all()
        
        transitions = defaultdict(lambda: defaultdict(float))
        for edge in edges:
            transitions[edge.from_stage][edge.to_stage] += edge.weight
        
        for from_stage in transitions:
            total = sum(transitions[from_stage].values())
            if total > 0:
                for to_stage in transitions[from_stage]:
                    transitions[from_stage][to_stage] /= total
        
        return dict(transitions)
    
    @staticmethod
    def channel_contribution():
        """Calculate each channel's contribution to conversions"""
        channels = db.session.query(Session.channel).distinct().all()
        contributions = {}
        
        total_conversions = Session.query.filter_by(stage='purchase').count()
        if total_conversions == 0:
            return {}
        
        for (channel,) in channels:
            if not channel:
                continue
            conversions = Session.query.filter_by(channel=channel, stage='purchase').count()
            contributions[channel] = round(conversions / total_conversions, 3)
        
        return contributions

class ForecastingEngine:
    """ML models for conversion, reorder, and spend prediction"""
    
    @staticmethod
    def predict_conversion(user_id):
        """Predict conversion probability using feature-based model"""
        user = User.query.get(user_id)
        if not user:
            return {'probability': 0, 'confidence': 0}
        
        total_sessions = Session.query.filter_by(user_id=user_id).count()
        cart_sessions = Session.query.filter_by(user_id=user_id, stage='cart').count()
        avg_dwell = db.session.query(db.func.avg(Session.dwell_time)).filter_by(user_id=user_id).scalar() or 0
        
        score = 0
        score += min(total_sessions * 0.1, 0.3)
        score += min(cart_sessions * 0.15, 0.4)
        score += min(avg_dwell / 600 * 0.3, 0.3)
        
        probability = min(score, 1.0)
        confidence = 0.75 if total_sessions > 5 else 0.5
        
        return {
            'probability': round(probability, 3),
            'confidence': round(confidence, 3),
            'features': {
                'total_sessions': total_sessions,
                'cart_sessions': cart_sessions,
                'avg_dwell_time': round(avg_dwell, 1)
            }
        }
    
    @staticmethod
    def predict_next_order(user_id):
        """Predict next order date based on purchase history"""
        orders = Order.query.filter_by(user_id=user_id).order_by(Order.timestamp).all()
        
        if len(orders) < 2:
            return {
                'next_order_date': None,
                'window_days': None,
                'confidence': 0
            }
        
        intervals = []
        for i in range(1, len(orders)):
            days = (orders[i].timestamp - orders[i-1].timestamp).days
            intervals.append(days)
        
        avg_interval = np.mean(intervals)
        std_interval = np.std(intervals) if len(intervals) > 1 else avg_interval * 0.2
        
        last_order = orders[-1].timestamp
        next_order = last_order + timedelta(days=int(avg_interval))
        window = int(std_interval * 2)
        confidence = 1 / (1 + std_interval / avg_interval) if avg_interval > 0 else 0
        
        return {
            'next_order_date': next_order.isoformat(),
            'window_days': window,
            'confidence': round(min(confidence, 0.95), 3)
        }

class SegmentationEngine:
    """Customer segmentation using RFM and clustering"""
    
    @staticmethod
    def compute_rfm():
        """Calculate RFM (Recency, Frequency, Monetary) scores"""
        users_data = []
        all_users = User.query.all()
        
        for user in all_users:
            orders = Order.query.filter_by(user_id=user.id).all()
            if not orders:
                continue
            
            last_order = max([o.timestamp for o in orders])
            recency = (datetime.utcnow() - last_order).days
            
            frequency = len(orders)
            
            monetary = sum([o.total for o in orders])
            
            users_data.append({
                'user_id': user.id,
                'recency': recency,
                'frequency': frequency,
                'monetary': monetary
            })
        
        return users_data
    
    @staticmethod
    def segment_customers():
        """Segment customers using KMeans clustering"""
        rfm_data = SegmentationEngine.compute_rfm()
        if len(rfm_data) < 4:
            return {}
        
        df = pd.DataFrame(rfm_data)
        features = df[['recency', 'frequency', 'monetary']].fillna(0)
        
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        n_clusters = min(4, len(df))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        df['cluster'] = kmeans.fit_predict(features_scaled)
        
        segment_map = {0: 'high-value', 1: 'loyal', 2: 'seasonal', 3: 'one-time'}
        df['segment'] = df['cluster'].map(lambda x: segment_map.get(x, 'standard'))
        
        for _, row in df.iterrows():
            profile = Profile.query.filter_by(user_id=row['user_id']).first()
            if profile:
                profile.segment = row['segment']
        
        db.session.commit()
        
        return df.groupby('segment').size().to_dict()

class CLVCalculator:
    """Customer Lifetime Value calculation"""
    
    @staticmethod
    def calculate_clv(user_id):
        """Calculate CLV for a specific user"""
        orders = Order.query.filter_by(user_id=user_id).all()
        if not orders:
            return 0.0
        
        total_spend = sum([o.total for o in orders])
        
        if len(orders) >= 2:
            avg_order_value = total_spend / len(orders)
            days_active = (max([o.timestamp for o in orders]) - min([o.timestamp for o in orders])).days
            if days_active > 0:
                orders_per_year = (len(orders) / days_active) * 365
                predicted_years = 3
                future_value = avg_order_value * orders_per_year * predicted_years
                
                discount_rate = Config.CLV_DISCOUNT_RATE
                clv = total_spend + (future_value / ((1 + discount_rate) ** predicted_years))
            else:
                clv = total_spend
        else:
            clv = total_spend
        
        return round(clv, 2)
    
    @staticmethod
    def update_all_clv():
        """Update CLV for all users"""
        users = User.query.all()
        for user in users:
            profile = Profile.query.filter_by(user_id=user.id).first()
            if profile:
                profile.clv = CLVCalculator.calculate_clv(user.id)
        db.session.commit()


@app.route('/auth/login', methods=['GET', 'POST'])
@limiter.limit("5 per minute")  # Rate limit login attempts
@check_login_attempts
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        data = request.get_json() if request.is_json else request.form
        email = data.get('email')
        password = data.get('password')
        
        user = User.query.filter_by(email=email).first()
        
        if user and user.check_password(password):
            login_user(user, remember=True)
            user.last_login = datetime.utcnow()
            db.session.commit()
            log_action('login', entity=f"user_{user.id}")
            
            if request.is_json:
                return jsonify({'success': True, 'redirect': url_for('dashboard')})
            return redirect(url_for('dashboard'))
        
        if request.is_json:
            return jsonify({'success': False, 'message': 'Invalid credentials'}), 401
        flash('Invalid email or password', 'error')
        return redirect(url_for('login'))
    
    return render_template_string(LOGIN_TEMPLATE)

@app.route('/auth/logout')
@login_required
def logout():
    log_action('logout', entity=f"user_{current_user.id}")
    logout_user()
    return redirect(url_for('login'))


@app.route('/api/kpis')
@login_required
@cache.cached(timeout=60, query_string=True)
def api_kpis():
    """Global KPIs derived from the currently selected dataset"""
    dataset_id = request.args.get('dataset_id')
    if dataset_id in (None, '', 'null', 'undefined'):
        dataset_id = None
    elif dataset_id == 'synthetic':
        dataset_id = None
    else:
        try:
            dataset_id = int(dataset_id)
        except (TypeError, ValueError):
            dataset_id = None

    analysis = get_dataset_analysis(dataset_id)
    metrics = analysis.get('metrics', {})

    total_users = metrics.get('total_users', {}).get('value') or 0
    total_revenue = metrics.get('total_revenue', {}).get('value') or 0.0
    conversion_rate = metrics.get('conversion_rate', {}).get('value') or 0.0
    avg_aov = metrics.get('avg_order_value', {}).get('value') or 0.0
    reorder_rate = metrics.get('reorder_rate', {}).get('value') or 0.0
    
    return jsonify({
        'conversion_rate': conversion_rate,
        'avg_aov': round(avg_aov, 2) if isinstance(avg_aov, (int, float)) else avg_aov,
        'reorder_rate': reorder_rate,
        'total_revenue': round(total_revenue, 2) if isinstance(total_revenue, (int, float)) else total_revenue,
        'total_users': total_users,
        'total_orders': analysis.get('row_count', 0),
        'metrics': metrics,
        'metadata': analysis.get('metadata', {})
    })

@app.route('/api/users')
@login_required
@roles_required('admin', 'analyst')
def api_users():
    """Get list of all users with summary data - Optimized with eager loading"""
    from sqlalchemy.orm import joinedload
    
    page = request.args.get('page', 1, type=int)
    per_page = min(request.args.get('per_page', 25, type=int), 100)
    search = request.args.get('search', '')
    
    # Security: Sanitize and limit search input
    if search:
        search = search[:100]
        search = ''.join(c for c in search if c.isalnum() or c in '@.-_')
    
    # Optimized query with eager loading to prevent N+1
    query = User.query.options(joinedload(User.profile))
    
    if search:
        query = query.filter(User.email.contains(search))
    
    query = query.order_by(User.created_at.desc())
    
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    
    # Pre-fetch order counts for all users on this page to avoid N+1
    user_ids = [user.id for user in pagination.items]
    order_counts = dict(
        db.session.query(Order.user_id, db.func.count(Order.id))
        .filter(Order.user_id.in_(user_ids))
        .group_by(Order.user_id)
        .all()
    ) if user_ids else {}
    
    users_data = []
    for user in pagination.items:
        profile = user.profile  # Already loaded via joinedload
        orders_count = order_counts.get(user.id, 0)  # From pre-fetched dict
        
        badges = []
        if profile:
            if profile.clv > 1000:
                badges.append('High-Value')
            if profile.churn_risk < 0.3:
                badges.append('Loyal')
            if profile.churn_risk > 0.7:
                badges.append('Churn-Risk')
            if orders_count <= 1:
                badges.append('One-Time')
        
        if user.is_new_user:
            badges.append('NEW')
            
        users_data.append({
            'id': user.id,
            'email': user.email,
            'segment': profile.segment if profile else 'unknown',
            'clv': profile.clv if profile else 0,
            'churn_risk': profile.churn_risk if profile else 0,
            'orders_count': orders_count,
            'badges': badges,
            'is_new_user': user.is_new_user
        })
    
    return jsonify({
        'users': users_data,
        'total': pagination.total,
        'pages': pagination.pages,
        'current_page': page,
        'per_page': per_page
    })

@app.route('/api/users/<int:user_id>')
@login_required
@roles_required('admin', 'analyst')
def api_user_detail(user_id):
    """Get full user profile"""
    user = User.query.get_or_404(user_id)
    profile = Profile.query.filter_by(user_id=user_id).first()
    orders = Order.query.filter_by(user_id=user_id).count()
    total_spend = db.session.query(db.func.sum(Order.total)).filter_by(user_id=user_id).scalar() or 0
    
    return jsonify({
        'user': user.to_dict(),
        'profile': profile.to_dict() if profile else {},
        'orders_count': orders,
        'total_spend': round(total_spend, 2)
    })

@app.route('/api/users/<int:user_id>/journey')
@login_required
@roles_required('admin', 'analyst')
def api_user_journey(user_id):
    """Get user's full customer journey"""
    sessions = Session.query.filter_by(user_id=user_id).order_by(Session.timestamp).all()
    funnel = FunnelAnalytics.compute_funnel(user_id)
    
    journey = [s.to_dict() for s in sessions]
    
    return jsonify({
        'journey': journey,
        'funnel_summary': funnel,
        'total_touchpoints': len(journey)
    })

@app.route('/api/users/<int:user_id>/orders')
@login_required
@roles_required('admin', 'analyst')
def api_user_orders(user_id):
    """Get user's order history with items"""
    orders = Order.query.filter_by(user_id=user_id).order_by(Order.timestamp.desc()).all()
    
    orders_data = []
    for order in orders:
        items = OrderItem.query.filter_by(order_id=order.id).all()
        orders_data.append({
            'order_id': order.order_id,
            'timestamp': order.timestamp.isoformat(),
            'total': order.total,
            'aov_snapshot': order.aov_snapshot,
            'days_since_prior': order.days_since_prior,
            'items': [{
                'product_id': item.product_id,
                'qty': item.qty,
                'price': item.price,
                'category': item.category
            } for item in items]
        })
    
    return jsonify({
        'orders': orders_data,
        'total_orders': len(orders_data)
    })

@app.route('/api/users/<int:user_id>/predictions')
@login_required
@roles_required('admin', 'analyst')
def api_user_predictions(user_id):
    """Get user's prediction data"""
    prediction = Prediction.query.filter_by(user_id=user_id).first()
    conversion_pred = ForecastingEngine.predict_conversion(user_id)
    reorder_pred = ForecastingEngine.predict_next_order(user_id)
    
    return jsonify({
        'conversion': conversion_pred,
        'next_order': reorder_pred,
        'stored_prediction': prediction.to_dict() if prediction else {}
    })

@app.route('/api/users/<int:user_id>/expenses')
@login_required
@roles_required('admin', 'analyst')
def api_user_expenses(user_id):
    """Get user's expense analytics"""
    expenses = Expense.query.filter_by(user_id=user_id).all()
    
    total_expenses = sum([e.amount for e in expenses])
    by_category = defaultdict(float)
    by_month = defaultdict(float)
    
    for expense in expenses:
        by_category[expense.category or 'Uncategorized'] += expense.amount
        month_key = expense.timestamp.strftime('%Y-%m') if expense.timestamp else 'Unknown'
        by_month[month_key] += expense.amount
    
    return jsonify({
        'total': round(total_expenses, 2),
        'by_category': {k: round(v, 2) for k, v in by_category.items()},
        'by_month': {k: round(v, 2) for k, v in sorted(by_month.items())},
        'expenses': [e.to_dict() for e in expenses[-50:]]  # Last 50
    })

@app.route('/api/attribution')
@login_required
@roles_required('admin', 'analyst')
def api_attribution():
    """Get attribution model data"""
    contributions = AttributionModel.channel_contribution()
    transitions = AttributionModel.build_transition_matrix()
    
    return jsonify({
        'channel_contributions': contributions,
        'transition_matrix': transitions
    })

@app.route('/api/funnel')
@login_required
def api_funnel():
    """Get funnel data for chart"""
    dataset_id = request.args.get('dataset_id')
    if dataset_id in (None, '', 'null', 'undefined'):
        dataset_id = None
    elif dataset_id == 'synthetic':
        dataset_id = None
    else:
        try:
            dataset_id = int(dataset_id)
        except (TypeError, ValueError):
            dataset_id = None

    analysis = get_dataset_analysis(dataset_id)
    funnel_chart = analysis.get('charts', {}).get('funnel', {})
    stages = funnel_chart.get('stages', {})
    ordered_items = list(stages.items())

    drop_off = {}
    for idx in range(len(ordered_items) - 1):
        current_stage, current_value = ordered_items[idx]
        next_stage, next_value = ordered_items[idx + 1]
        if current_value and current_value > 0:
            drop_percentage = round((1 - (next_value / current_value)) * 100, 2) if next_value is not None else 0
            drop_off[f'{current_stage}_to_{next_stage}'] = drop_percentage

    response = {
        'available': funnel_chart.get('available', False),
        'message': funnel_chart.get('message'),
        'stages': stages,
        'drop_off': drop_off,
        'conversion_rate': analysis.get('metrics', {}).get('conversion_rate', {}).get('value') or 0.0
    }
    return jsonify(response)

@app.route('/api/channel_performance')
@login_required
def api_channel_performance():
    """Get channel performance data"""
    dataset_id = request.args.get('dataset_id')
    if dataset_id in (None, '', 'null', 'undefined'):
        dataset_id = None
    elif dataset_id == 'synthetic':
        dataset_id = None
    else:
        try:
            dataset_id = int(dataset_id)
        except (TypeError, ValueError):
            dataset_id = None

    analysis = get_dataset_analysis(dataset_id)
    channel_chart = analysis.get('charts', {}).get('channel', {})
    response = {
        'available': channel_chart.get('available', False),
        'message': channel_chart.get('message'),
        'channels': channel_chart.get('channels', {})
    }
    return jsonify(response)

@app.route('/api/add_random_user', methods=['POST'])
@login_required
@roles_required('admin', 'analyst')  # Restrict to admin/analyst only
@limiter.limit("10 per hour")  # Rate limit user creation
def api_add_random_user():
    """Generate and add a random user with complete profile"""
    try:
        import random
        from datetime import datetime, timedelta
        
        channels = ['google', 'facebook', 'email', 'direct', 'organic', 'instagram', 'twitter']
        stages = ['awareness', 'consideration', 'cart', 'checkout', 'purchase']
        categories = ['Electronics', 'Clothing', 'Home', 'Books', 'Sports', 'Beauty', 'Toys']
        segments = ['loyal', 'seasonal', 'one-time', 'high-value']
        
        user_count = User.query.count()
        email = f"customer{user_count + 1}@example.com"
        
        user = User(email=email, role='viewer', is_new_user=True)
        user.set_password('password123')
        db.session.add(user)
        db.session.flush()
        
        segment = random.choice(segments)
        first_seen = datetime.utcnow() - timedelta(days=random.randint(1, 365))
        channel_first = random.choice(channels)
        
        profile = Profile(
            user_id=user.id,
            first_seen=first_seen,
            channel_first=channel_first,
            segment=segment,
            clv=0,
            churn_risk=random.uniform(0, 1)
        )
        db.session.add(profile)
        
        num_sessions = random.randint(1, 15)
        session_id_base = f"sess_{user.id}_{random.randint(1000, 9999)}"
        
        for j in range(num_sessions):
            max_stage_idx = min(j, len(stages) - 1)
            stage = stages[random.randint(0, max_stage_idx)]
            
            session_obj = Session(
                session_id=f"{session_id_base}_{j}",
                user_id=user.id,
                timestamp=first_seen + timedelta(days=random.randint(0, 350)),
                page=f"/{stage}",
                stage=stage,
                channel=random.choice(channels),
                dwell_time=random.randint(10, 600)
            )
            db.session.add(session_obj)
        
        if segment == 'loyal':
            num_orders = random.randint(3, 10)
        elif segment == 'seasonal':
            num_orders = random.randint(1, 4)
        elif segment == 'high-value':
            num_orders = random.randint(2, 8)
        else:
            num_orders = random.randint(0, 1)
        
        prev_order_date = first_seen
        for k in range(num_orders):
            days_gap = random.randint(7, 90)
            order_date = prev_order_date + timedelta(days=days_gap)
            
            order = Order(
                order_id=f"ORD_{user.id}_{k+1}_{random.randint(1000, 9999)}",
                user_id=user.id,
                timestamp=order_date,
                total=round(random.uniform(20, 500), 2),
                aov_snapshot=round(random.uniform(50, 300), 2),
                days_since_prior=days_gap if k > 0 else None
            )
            db.session.add(order)
            db.session.flush()
            
            num_items = random.randint(1, 4)
            for _ in range(num_items):
                item = OrderItem(
                    order_id=order.id,
                    product_id=f"PROD_{random.randint(1, 100)}",
                    qty=random.randint(1, 3),
                    price=round(random.uniform(10, 200), 2),
                    category=random.choice(categories)
                )
                db.session.add(item)
            
            expense = Expense(
                user_id=user.id,
                timestamp=order_date,
                amount=order.total,
                category=random.choice(categories),
                method=random.choice(['credit_card', 'paypal', 'stripe']),
                note=f"Order {order.order_id}",
                anomaly_flag=random.random() > 0.95
            )
            db.session.add(expense)
            
            prev_order_date = order_date
        
        pred_data = ForecastingEngine.predict_next_order(user.id)
        if pred_data['next_order_date']:
            prediction = Prediction(
                user_id=user.id,
                next_order_date=datetime.fromisoformat(pred_data['next_order_date']),
                window_days=pred_data['window_days'],
                confidence=pred_data['confidence'],
                model_version=Config.MODEL_VERSION,
                feature_drivers=json.dumps({'avg_interval': 'primary driver'})
            )
            db.session.add(prediction)
        
        profile.clv = CLVCalculator.calculate_clv(user.id)
        
        db.session.commit()
        
        log_action('add_random_user', entity=f"user_{user.id}", meta={'email': email, 'segment': segment})
        
        return jsonify({
            'success': True,
            'user_id': user.id,
            'email': email,
            'segment': segment,
            'orders': num_orders,
            'sessions': num_sessions,
            'clv': profile.clv
        })
        
    except Exception as e:
        logger.error(f"Error adding random user: {str(e)}")
        db.session.rollback()
        return jsonify({'success': False, 'error': 'Failed to add user. Please try again'}), 500


@app.route('/api/datasets')
@login_required
@roles_required('admin', 'analyst')
def api_datasets():
    """Get list of all available datasets"""
    datasets = (
        Dataset.query
        .filter(Dataset.dataset_type != 'olist')
        .order_by(Dataset.uploaded_at.desc())
        .all()
    )
    active_dataset = get_active_dataset()
    
    return jsonify({
        'datasets': [d.to_dict() for d in datasets],
        'active': active_dataset
    })

@app.route('/api/datasets/analysis')
@login_required
def api_dataset_analysis():
    """Return processed analytics for the requested or active dataset"""
    dataset_id = request.args.get('dataset_id')
    if dataset_id in (None, '', 'null', 'undefined'):
        dataset_id = None
    elif dataset_id == 'synthetic':
        dataset_id = None
    else:
        try:
            dataset_id = int(dataset_id)
        except (TypeError, ValueError):
            return jsonify({'error': 'Invalid dataset identifier'}), 400

    analysis = get_dataset_analysis(dataset_id)
    return jsonify({'analysis': analysis})

@app.route('/api/datasets/activate', methods=['POST'])
@login_required
@roles_required('admin', 'analyst')
def api_activate_dataset():
    """Set a dataset as active"""
    data = request.get_json()
    dataset_id = data.get('dataset_id')
    
    if dataset_id == 'synthetic' or dataset_id is None:
        # Use synthetic data
        set_active_dataset(None)
        log_action('activate_dataset', entity='synthetic')
        cache.clear()
        analysis = get_dataset_analysis(None)
        return jsonify({'success': True, 'active': 'synthetic', 'analysis': analysis})
    
    dataset = Dataset.query.get(dataset_id)
    if not dataset or dataset.dataset_type == 'olist':
        return jsonify({'error': 'Dataset not found'}), 404
    
    set_active_dataset(dataset_id)
    cache.clear()
    log_action('activate_dataset', entity=f"dataset_{dataset_id}", meta={'name': dataset.name})
    
    analysis = get_dataset_analysis(dataset_id)
    
    return jsonify({'success': True, 'active': dataset.to_dict(), 'analysis': analysis})

@app.route('/api/datasets/upload', methods=['POST'])
@login_required
@roles_required('admin', 'analyst')
@limiter.limit("5 per hour")
def api_upload_dataset():
    """Upload a custom CSV dataset with validation and error handling"""
    try:
        dataset_name = sanitize_dataset_name(request.form.get('dataset_name', ''))
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are allowed'}), 400
        
        # Validate file size before reading
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        
        max_file_size = app.config.get('UPLOAD_MAX_FILE_SIZE', 25 * 1024 * 1024)
        if file_size > max_file_size:
            return jsonify({'error': 'File too large. Maximum size is 25 MB'}), 400
        
        if file_size == 0:
            return jsonify({'error': 'File is empty'}), 400
        
        if not dataset_name:
            dataset_name = sanitize_dataset_name(os.path.splitext(file.filename)[0])
        if not dataset_name:
            dataset_name = f"Uploaded Dataset {datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        
        # Read and parse CSV with encoding error handling
        try:
            content = file.stream.read().decode("UTF-8")
        except UnicodeDecodeError:
            try:
                file.seek(0)
                content = file.stream.read().decode("latin-1")
            except Exception:
                logger.error(f"Encoding error in file: {file.filename}")
                return jsonify({'error': 'Invalid file encoding. Please use UTF-8'}), 400
        
        stream = io.StringIO(content, newline=None)
        csv_reader = csv.DictReader(stream)
        if csv_reader.fieldnames is None:
            return jsonify({'error': 'CSV file must include a header row'}), 400

        data_rows = list(csv_reader)
        
        if len(data_rows) == 0:
            return jsonify({'error': 'CSV file contains no data rows'}), 400
        
        # Limit data size to prevent abuse
        original_count = len(data_rows)
        if len(data_rows) > 10000:
            data_rows = data_rows[:10000]
            logger.warning(f"CSV truncated from {original_count} to 10000 rows")
        numeric_hints = set(col.lower() for col in (REQUIRED_REVENUE_COLUMNS + ['quantity', 'qty', 'count']))
        for row in data_rows:
            for key, value in list(row.items()):
                if value is None:
                    continue
                if isinstance(value, str):
                    stripped = value.strip()
                    if stripped == '':
                        row[key] = None
                        continue
                    bool_val = coerce_boolean(stripped)
                    if bool_val is not None:
                        row[key] = bool_val
                        continue
                    lowered_key = key.lower()
                    if lowered_key in numeric_hints or any(hint in lowered_key for hint in ('value', 'amount', 'price', 'total', 'revenue')):
                        numeric_val = coerce_numeric(stripped)
                        if numeric_val is not None:
                            row[key] = numeric_val
        
        schema = infer_dataset_schema(data_rows)

        # Temporary dataset creation to get ID for artifact persistence
        dataset = Dataset(
            name=dataset_name,
            dataset_type='custom',
            uploaded_by=current_user.id,
            row_count=len(data_rows),
            is_active=False
        )
        db.session.add(dataset)
        db.session.commit()

        artifact_payload = {
            'rows': data_rows,
            'schema': schema,
            'row_count': len(data_rows),
            'original_filename': file.filename,
            'uploaded_at': datetime.utcnow().isoformat()
        }

        storage_path = persist_dataset_artifact(current_user.id, dataset.id, artifact_payload)

        dataset.file_data = json.dumps({
            'storage_path': storage_path,
            'schema': schema,
            'row_count': len(data_rows),
            'original_filename': file.filename
        })
        db.session.commit()

        set_active_dataset(dataset.id)
        cache.clear()
        
        log_action('upload_dataset', entity=f"dataset_{dataset.id}", meta={'name': dataset.name, 'rows': len(data_rows)})
        logger.info(f"Dataset uploaded: {dataset.name} ({len(data_rows)} rows) by user {current_user.id}")

        return jsonify({
            'success': True,
            'dataset': dataset.to_dict(),
            'message': f'Successfully uploaded {len(data_rows)} rows'
        })
        
    except csv.Error as e:
        logger.error(f"CSV parsing error: {str(e)}")
        return jsonify({'error': 'Invalid CSV format. Please check your file'}), 400
    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        db.session.rollback()
        return jsonify({'error': 'Upload failed. Please try again later'}), 500

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    log_action('view_dashboard')
    return render_template_string(DASHBOARD_TEMPLATE)

@app.route('/users')
@login_required
@roles_required('admin', 'analyst')
def users_list():
    log_action('view_users_list')
    return render_template_string(USERS_LIST_TEMPLATE)

@app.route('/users/<int:user_id>')
@login_required
@roles_required('admin', 'analyst')
def user_detail(user_id):
    user = User.query.get_or_404(user_id)
    log_action('view_user_profile', entity=f"user_{user_id}")
    return render_template_string(USER_DETAIL_TEMPLATE, user_id=user_id, user_email=user.email)


def get_user_badges(user_id):
    """Get user badges for quick identification"""
    badges = []
    profile = Profile.query.filter_by(user_id=user_id).first()
    orders_count = Order.query.filter_by(user_id=user_id).count()
    
    if profile:
        if profile.clv > 1000:
            badges.append('High Value')
        if profile.churn_risk > 0.7:
            badges.append('Churn Risk')
    
    if orders_count > 10:
        badges.append('Loyal')
    elif orders_count == 1:
        badges.append('One-Time')
    
    return badges


def seed_database():
    """Generate synthetic data for 2000 users"""
    print("Seeding database with synthetic data...")
    
    db.drop_all()
    db.create_all()
    
    admin = User(email=Config.ADMIN_EMAIL, role='admin')
    admin.set_password(Config.ADMIN_PASSWORD)
    db.session.add(admin)
    db.session.commit()
    print(f"[OK] Created admin user: {Config.ADMIN_EMAIL}")
    
    num_users = 2000
    channels = ['google', 'facebook', 'email', 'direct', 'organic', 'instagram', 'twitter']
    stages = ['awareness', 'consideration', 'cart', 'checkout', 'purchase']
    categories = ['Electronics', 'Clothing', 'Home', 'Books', 'Sports', 'Beauty', 'Toys']
    segments = ['loyal', 'seasonal', 'one-time', 'high-value']
    
    random.seed(42)
    np.random.seed(42)
    
    print(f"Generating {num_users} customers...")
    
    for i in range(num_users):
        email = f"customer{i+1}@example.com"
        user = User(email=email, role='viewer')
        user.set_password('password123')
        db.session.add(user)
        db.session.flush()
        
        segment = random.choice(segments)
        first_seen = datetime.utcnow() - timedelta(days=random.randint(30, 730))
        channel_first = random.choice(channels)
        
        profile = Profile(
            user_id=user.id,
            first_seen=first_seen,
            channel_first=channel_first,
            segment=segment,
            clv=0,
            churn_risk=random.uniform(0, 1)
        )
        db.session.add(profile)
        
        num_sessions = random.randint(1, 20)
        session_id_base = f"sess_{user.id}_{random.randint(1000, 9999)}"
        
        for j in range(num_sessions):
            max_stage_idx = min(j, len(stages) - 1)
            stage = stages[random.randint(0, max_stage_idx)]
            
            session_obj = Session(
                session_id=f"{session_id_base}_{j}",
                user_id=user.id,
                timestamp=first_seen + timedelta(days=random.randint(0, 700)),
                page=f"/{stage}",
                stage=stage,
                channel=random.choice(channels),
                dwell_time=random.randint(10, 600)
            )
            db.session.add(session_obj)
        
        if segment == 'loyal':
            num_orders = random.randint(5, 20)
        elif segment == 'seasonal':
            num_orders = random.randint(2, 6)
        elif segment == 'high-value':
            num_orders = random.randint(3, 15)
        else:
            num_orders = random.randint(0, 2)
        
        prev_order_date = first_seen
        for k in range(num_orders):
            days_gap = random.randint(7, 90)
            order_date = prev_order_date + timedelta(days=days_gap)
            
            order = Order(
                order_id=f"ORD_{user.id}_{k+1}_{random.randint(1000, 9999)}",
                user_id=user.id,
                timestamp=order_date,
                total=round(random.uniform(20, 500), 2),
                aov_snapshot=round(random.uniform(50, 300), 2),
                days_since_prior=days_gap if k > 0 else None
            )
            db.session.add(order)
            db.session.flush()
            
            num_items = random.randint(1, 5)
            for _ in range(num_items):
                item = OrderItem(
                    order_id=order.id,
                    product_id=f"PROD_{random.randint(1, 100)}",
                    qty=random.randint(1, 3),
                    price=round(random.uniform(10, 200), 2),
                    category=random.choice(categories)
                )
                db.session.add(item)
            
            expense = Expense(
                user_id=user.id,
                timestamp=order_date,
                amount=order.total,
                category=random.choice(categories),
                method=random.choice(['credit_card', 'paypal', 'stripe']),
                note=f"Order {order.order_id}",
                anomaly_flag=random.random() > 0.95
            )
            db.session.add(expense)
            
            prev_order_date = order_date
        
        pred_data = ForecastingEngine.predict_next_order(user.id)
        if pred_data['next_order_date']:
            prediction = Prediction(
                user_id=user.id,
                next_order_date=datetime.fromisoformat(pred_data['next_order_date']),
                window_days=pred_data['window_days'],
                confidence=pred_data['confidence'],
                model_version=Config.MODEL_VERSION,
                feature_drivers=json.dumps({'avg_interval': 'primary driver'})
            )
            db.session.add(prediction)
        
        if (i + 1) % 200 == 0:
            db.session.commit()
            print(f"[OK] Generated {i+1}/{num_users} customers")
    
    db.session.commit()
    print(f"[OK] Created {num_users} customers with full journeys")
    
    print("Generating attribution edges...")
    for i, from_stage in enumerate(stages[:-1]):
        to_stage = stages[i + 1]
        for channel in channels:
            weight = random.uniform(0.5, 2.0)
            edge = AttributionEdge(
                from_stage=from_stage,
                to_stage=to_stage,
                weight=weight,
                channel=channel
            )
            db.session.add(edge)
    db.session.commit()
    print("[OK] Created attribution edges")
    
    print("Calculating CLV for all users...")
    CLVCalculator.update_all_clv()
    print("[OK] CLV calculated")
    
    print("Segmenting customers...")
    segment_counts = SegmentationEngine.segment_customers()
    print(f"[OK] Customers segmented: {segment_counts}")
    
    print("\n[SUCCESS] Database seeded successfully!")
    print(f"   Total users: {User.query.count()}")
    print(f"   Total sessions: {Session.query.count()}")
    print(f"   Total orders: {Order.query.count()}")
    print(f"   Total expenses: {Expense.query.count()}")
    print(f"\n   Admin login: {Config.ADMIN_EMAIL} / {Config.ADMIN_PASSWORD}")


LOGIN_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>C.O.N.N.E.C.T - Login</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif; 
            background: #000000;
            color: #ffffff;
            display: flex; 
            justify-content: center; 
            align-items: center; 
            min-height: 100vh; 
            position: relative;
            overflow: hidden;
        }
        
        /* Rotating Gradient Background with Curved Radial Bloom */
        body::before {
            content: '';
            position: fixed;
            top: 50%;
            left: 50%;
            width: 200vw;
            height: 200vh;
            transform: translate(-50%, -50%);
            background: radial-gradient(circle at center, #1F90F2 10%, #03033D 30%, #4A004B 60%, #000000 80%);
            background-size: 400% 400%;
            animation: swirlEffect 30s linear infinite;
            z-index: 0;
        }
        
        @keyframes swirlEffect {
            0% { transform: translate(-50%, -50%) rotate(0deg); }
            100% { transform: translate(-50%, -50%) rotate(360deg); }
        }
        
        /* Watermark Text */
        body::after {
            content: 'C.O.N.N.E.C.T';
            position: fixed;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            font-size: 16rem;
            font-weight: 900;
            color: rgba(255, 255, 255, 0.05);
            z-index: 1;
            letter-spacing: 1.2rem;
            pointer-events: none;
            white-space: nowrap;
            text-align: center;
        }
        
        
        .login-container { 
            background: rgba(0, 0, 0, 0.4); 
            padding: 3rem; 
            border-radius: 20px; 
            box-shadow: 0 25px 50px rgba(0, 0, 0, 0.3); 
            width: 100%; 
            max-width: 400px; 
            position: relative;
            z-index: 10;
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        
        h1 { 
            color: #ffffff;
            font-size: 2.2rem; 
            margin-bottom: 0.5rem; 
            text-align: center; 
            font-weight: 700;
            letter-spacing: 0.1rem;
            text-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
        }
        .subtitle { color: rgba(255, 255, 255, 0.8); margin-bottom: 2rem; font-size: 0.95rem; font-weight: 500; text-align: center; }
        .form-group { margin-bottom: 1.5rem; }
        label { display: block; margin-bottom: 0.5rem; color: #ffffff; font-weight: 600; font-size: 0.9rem; }
        input { 
            width: 100%; 
            padding: 0.875rem 1rem; 
            background: rgba(255, 255, 255, 0.9); 
            border: 2px solid rgba(255, 255, 255, 0.3); 
            border-radius: 10px; 
            color: #1f2937;
            font-size: 1rem; 
            transition: all 0.3s ease;
        }
        input:focus { 
            outline: none; 
            border-color: #f093fb;
            box-shadow: 0 0 0 3px rgba(240, 147, 251, 0.3); 
            background: rgba(255, 255, 255, 1);
        }
        input::placeholder { color: #6b7280; }
        button { 
            width: 100%; 
            padding: 0.875rem 1.5rem; 
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            border: none; 
            border-radius: 10px; 
            color: white; 
            font-size: 1rem; 
            font-weight: 600; 
            cursor: pointer; 
            margin-top: 1rem; 
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(240, 147, 251, 0.4);
        }
        button:hover { 
            transform: translateY(-2px); 
            box-shadow: 0 8px 25px rgba(240, 147, 251, 0.5);
            background: linear-gradient(135deg, #f5576c 0%, #f093fb 100%);
        }
        .error { background: rgba(239, 68, 68, 0.2); border: 1px solid rgba(239, 68, 68, 0.4); color: #fca5a5; padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1rem; font-size: 0.9rem; }
    </style>
</head>
<body>
    
    <div class="login-container">
        <h1>C.O.N.N.E.C.T</h1>
        <p class="subtitle">Customer Analytics & Intelligence Platform</p>
        
        {% if get_flashed_messages() %}
            <div class="error">{{ get_flashed_messages()[0] }}</div>
        {% endif %}
        
        <form method="POST">
            <input type="hidden" name="csrf_token" value="{{ csrf_token() }}"/>
            <div class="form-group">
                <label>Email Address</label>
                <input type="email" name="email" required autofocus>
            </div>
            <div class="form-group">
                <label>Password</label>
                <input type="password" name="password" required>
            </div>
            <button type="submit">Sign In</button>
        </form>
    </div>
</body>
</html>
"""

DASHBOARD_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard - C.O.N.N.E.C.T</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        /* Dark Animated Gradient - Curved Radial Bloom Effect */
        body { 
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
            background: #000000;
            color: #ffffff;
            position: relative;
            overflow-x: hidden;
            overflow-y: auto;
            min-height: 100vh;
        }
        
        body::before {
            content: '';
            position: fixed;
            top: 50%;
            left: 50%;
            width: 200vw;
            height: 200vh;
            transform: translate(-50%, -50%);
            background: radial-gradient(circle at center, #1F90F2 10%, #03033D 30%, #4A004B 60%, #000000 80%);
            background-size: 400% 400%;
            animation: swirlEffect 30s linear infinite;
            z-index: 0;
        }
        
        @keyframes swirlEffect {
            0% { transform: translate(-50%, -50%) rotate(0deg); }
            100% { transform: translate(-50%, -50%) rotate(360deg); }
        }
        
        .navbar { 
            padding: 1.5rem 2rem; 
            display: flex; 
            flex-direction: column;
            align-items: center; 
            position: relative;
            z-index: 100;
        }
        .navbar h1 { 
            background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-size: 3rem; 
            font-weight: 900;
            margin-bottom: 1rem;
            letter-spacing: 0.1rem;
        }
        .navbar nav { 
            display: flex;
            gap: 2.5rem;
        }
        .navbar nav a { color: #cbd5e1; text-decoration: none; transition: all 0.3s; font-weight: 500; font-size: 1.05rem; }
        .navbar nav a:hover { color: #3b82f6; transform: translateY(-2px); }
        .container { max-width: 1400px; margin: 2rem auto; padding: 0 2rem; position: relative; z-index: 10; }
        .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }
        .kpi-card { 
            background: rgba(255, 255, 255, 0.05); 
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            padding: 1.75rem; 
            border-radius: 16px; 
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            border: 1px solid rgba(255, 255, 255, 0.18);
            transition: transform 0.3s, box-shadow 0.3s;
        }
        .kpi-card:hover { 
            transform: translateY(-4px); 
            box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.25);
        }
        .kpi-label { color: #cbd5e1; font-size: 0.875rem; margin-bottom: 0.5rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
        .kpi-value { 
            color: #ffffff;
            font-size: 2.5rem; 
            font-weight: 700; 
            text-shadow: 0 2px 8px rgba(255, 255, 255, 0.3);
        }
        .kpi-change { color: #10b981; font-size: 0.875rem; margin-top: 0.5rem; }
        .chart-container { 
            background: rgba(255, 255, 255, 0.05); 
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            padding: 2rem; 
            border-radius: 16px; 
            margin-bottom: 2rem; 
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .chart-title { color: #f1f5f9; font-size: 1.25rem; margin-bottom: 1.5rem; font-weight: 600; }
        canvas { max-height: 300px; }
        .btn-primary { 
            background: linear-gradient(135deg, #7C3AED 0%, #A855F7 100%);
            color: white; 
            padding: 0.75rem 1.5rem; 
            border: none; 
            border-radius: 8px; 
            cursor: pointer; 
            font-weight: 600; 
            text-decoration: none; 
            display: inline-block;
            transition: all 0.3s;
            box-shadow: 0 4px 12px rgba(124, 58, 237, 0.3);
        }
        .btn-primary:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(124, 58, 237, 0.5); }
        .add-user-btn {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            border: 1px solid rgba(255, 255, 255, 0.18);
            padding: 1.5rem 2rem;
            border-radius: 16px;
            font-size: 1.5rem;
            font-weight: 700;
            cursor: pointer;
            transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            white-space: nowrap;
            width: 100%;
            height: 100%;
            letter-spacing: 0.05em;
            display: flex;
            align-items: center;
            justify-content: center;
            min-height: 120px;
            color: #ffffff;
        }
        .add-user-btn:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.5);
            border-color: rgba(255, 255, 255, 0.25);
        }
        .about-section {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            padding: 3rem;
            border-radius: 16px;
            margin-top: 2rem;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            border: 1px solid rgba(255, 255, 255, 0.18);
            max-width: 1200px;
            margin-left: auto;
            margin-right: auto;
        }
        .about-title {
            background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 1.5rem;
            text-align: center;
        }
        .about-description {
            color: #cbd5e1;
            font-size: 1.1rem;
            line-height: 1.6;
            margin-bottom: 2rem;
            text-align: center;
            max-width: 800px;
            margin-left: auto;
            margin-right: auto;
        }
        .features-heading {
            background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 1.5rem;
            margin-top: 2.5rem;
            text-align: center;
        }
        .features-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 1.5rem;
            margin-top: 1.5rem;
        }
        .feature-card {
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(25px) saturate(180%);
            -webkit-backdrop-filter: blur(25px) saturate(180%);
            padding: 1.5rem;
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 4px 16px 0 rgba(31, 38, 135, 0.3);
            transition: all 0.3s ease;
        }
        .feature-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.4);
            border-color: rgba(255, 255, 255, 0.22);
        }
        .feature-card h5 {
            color: #3b82f6;
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }
        .feature-card p {
            color: #94a3b8;
            font-size: 0.95rem;
            line-height: 1.5;
            margin: 0;
        }
        .add-user-btn:active {
            transform: translateY(0);
        }
        .add-user-btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .hidden { display: none !important; }
        .loading-overlay {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(2, 6, 23, 0.55);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 999;
        }
        .loading-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.35);
            padding: 2rem 2.5rem;
            border-radius: 18px;
            text-align: center;
            box-shadow: 0 20px 60px rgba(15, 23, 42, 0.55);
            color: #E2E8F0;
            min-width: 260px;
        }
        .loading-spinner {
            width: 48px;
            height: 48px;
            border: 4px solid rgba(148, 163, 184, 0.25);
            border-top-color: #38BDF8;
            border-radius: 50%;
            margin: 0 auto 1rem;
            animation: spin 1s linear infinite;
        }
        @keyframes spin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }
        .glass-toast {
            position: fixed;
            top: 2rem;
            right: 2rem;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.35);
            padding: 1rem 1.5rem;
            border-radius: 12px;
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            box-shadow: 0 18px 45px rgba(2, 6, 23, 0.5);
            color: #F8FAFC;
            z-index: 998;
            transition: opacity 0.3s ease, transform 0.3s ease;
        }
        .glass-toast.hidden {
            opacity: 0;
            pointer-events: none;
            transform: translateY(-20px);
        }
        .analysis-message {
            margin-top: 1rem;
            background: rgba(15, 23, 42, 0.45);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            padding: 1rem 1.25rem;
            color: #E2E8F0;
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            font-size: 0.95rem;
        }
        .analysis-message.status-success {
            border-color: rgba(34, 197, 94, 0.35);
            color: #BBF7D0;
        }
        .analysis-message.status-error {
            border-color: rgba(239, 68, 68, 0.35);
            color: #FECACA;
        }
        .analysis-message.status-warning {
            border-color: rgba(251, 191, 36, 0.35);
            color: #FDE68A;
        }
        .analysis-blocked-message {
            display: block;
            margin-top: 0.5rem;
            background: rgba(30, 41, 59, 0.6);
            border: 1px solid rgba(250, 204, 21, 0.4);
            border-radius: 10px;
            padding: 0.6rem 0.75rem;
            color: #FACC15;
            font-size: 0.9rem;
            line-height: 1.4;
        }
        .metric-blocked {
            font-size: 1rem !important;
            font-weight: 600 !important;
            text-shadow: none !important;
            color: #FACC15 !important;
        }
        .dataset-panel-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1.5rem;
            align-items: stretch;
        }
        .dataset-select,
        .dataset-input {
            width: 100%;
            padding: 0.75rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15, 23, 42, 0.45);
            color: #F8FAFC;
            font-size: 1rem;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
        }
        .dataset-select:focus,
        .dataset-input:focus {
            outline: none;
            border-color: rgba(56, 189, 248, 0.6);
            box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.2);
        }
        .dataset-info {
            margin-top: 0.75rem;
            color: #A5B4FC;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .dataset-name {
            font-weight: 600;
            font-size: 1rem;
            color: #F8FAFC;
        }
        .dataset-meta-line {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-top: 0.35rem;
            color: #94A3B8;
        }
        .dataset-actions {
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
            justify-content: flex-end;
        }
        .dataset-upload-button {
            cursor: pointer;
            text-align: center;
        }
        .dataset-hint {
            color: #94A3B8;
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }
    </style>
</head>
<body>
    <div id="loadingOverlay" class="loading-overlay hidden">
        <div class="loading-card">
            <div class="loading-spinner"></div>
            <div id="loadingMessage">Processing dataset...</div>
        </div>
    </div>
    <div id="datasetToast" class="glass-toast hidden"></div>
    <div class="navbar">
        <h1>C.O.N.N.E.C.T</h1>
        <nav>
            <a href="/dashboard">Dashboard</a>
            <a href="/users">Customers</a>
            <a href="/auth/logout">Logout</a>
        </nav>
    </div>
    
    <div class="container">
        <h2 style="margin-bottom: 2rem; font-size: 2rem;">Analytics Dashboard</h2>
        
        <!-- Dataset Selection Panel -->
        <div class="chart-container dataset-management-card" style="margin-bottom: 2rem;">
            <h3 class="chart-title">📊 Dataset Management</h3>
            <div class="dataset-panel-grid">
                <div class="dataset-column">
                    <label style="color: #cbd5e1; display: block; margin-bottom: 0.5rem; font-weight: 500;">Active Dataset</label>
                    <select id="datasetSelect" class="dataset-select">
                        <option value="synthetic">Default Data (Synthetic)</option>
                    </select>
                    <div id="datasetInfo" class="dataset-info">
                        Using synthetic data with <span id="datasetRows">0</span> processed records
                    </div>
                </div>
                <div class="dataset-actions">
                    <label for="fileUpload" class="btn-primary dataset-upload-button">
                        📁 Upload CSV
                        <input type="file" id="fileUpload" accept=".csv" style="display: none;" onchange="handleFileUpload(event)">
                    </label>
                    <button id="applyDatasetBtn" onclick="activateDataset()" class="btn-primary" style="white-space: nowrap;">✓ Apply Dataset</button>
                    <div class="dataset-hint">Max file size 25&nbsp;MB · first 10k rows analyzed</div>
                </div>
            </div>
            <div id="datasetAnalysisStatus" class="analysis-message hidden"></div>
        </div>
        
        <div class="kpi-grid" id="kpiGrid">
            <div class="kpi-card"><div class="kpi-label">Total Users</div><div class="kpi-value" id="totalUsers">-</div></div>
            <div class="kpi-card"><div class="kpi-label">Conversion Rate</div><div class="kpi-value" id="conversionRate">-</div></div>
            <div class="kpi-card"><div class="kpi-label">Avg Order Value</div><div class="kpi-value" id="avgAOV">-</div></div>
            <div class="kpi-card"><div class="kpi-label">Reorder Rate</div><div class="kpi-value" id="reorderRate">-</div></div>
            <div class="kpi-card">
                <div class="kpi-label">Total Revenue</div>
                <div class="kpi-value" id="totalRevenue">-</div>
            </div>
            <button id="addUserBtn" class="add-user-btn" onclick="addRandomUser()">+ Add User</button>
        </div>
        
        <div class="chart-container">
            <h3 class="chart-title">Conversion Funnel</h3>
            <div id="funnelMessage" class="analysis-message hidden"></div>
            <canvas id="funnelChart"></canvas>
        </div>
        
        <div class="chart-container">
            <h3 class="chart-title">Channel Performance</h3>
            <div id="channelMessage" class="analysis-message hidden"></div>
            <canvas id="channelChart"></canvas>
        </div>
        
        <div class="about-section">
            <h3 class="about-title">About C.O.N.N.E.C.T</h3>
            <p class="about-description">
                C.O.N.N.E.C.T is a smart customer analytics platform that helps businesses understand their customers better. 
                Think of it as a digital assistant that watches how customers behave on your website, tracks their purchases, 
                and predicts what they might want to buy next. It's like having a crystal ball for your business that shows 
                you exactly how to keep customers happy and coming back for more.
            </p>
            
            <h4 class="features-heading">Features</h4>
            <div class="features-grid">
                <div class="feature-card">
                    <h5>Customer Tracking</h5>
                    <p>See exactly what your customers are doing on your website - what pages they visit, how long they stay, and what catches their attention.</p>
                </div>
                <div class="feature-card">
                    <h5>Smart Predictions</h5>
                    <p>Get early warnings about customers who might stop buying from you, so you can reach out and keep them happy.</p>
                </div>
                <div class="feature-card">
                    <h5>Purchase Forecasting</h5>
                    <p>Know when your best customers are likely to make their next purchase, so you can send them the right offers at the perfect time.</p>
                </div>
                <div class="feature-card">
                    <h5>Customer Value</h5>
                    <p>Calculate how much each customer is worth to your business over their lifetime, helping you focus on your most valuable customers.</p>
                </div>
                <div class="feature-card">
                    <h5>Marketing Insights</h5>
                    <p>Find out which marketing channels (like Google ads, Facebook, or email) are bringing you the most valuable customers.</p>
                </div>
                <div class="feature-card">
                    <h5>Sales Funnel</h5>
                    <p>Track how customers move from just browsing your website to actually making a purchase, and see where they might be getting stuck.</p>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        const csrfToken = '{{ csrf_token() }}';
        let funnelChart;
        let channelChart;
        let currentDatasetId = 'synthetic';
        let currentDatasetType = 'synthetic';
        let datasetAnalysis = null;
        let isDataLoading = false;
        let toastTimeout = null;

        const datasetSelect = document.getElementById('datasetSelect');
        const datasetStatusEl = document.getElementById('datasetAnalysisStatus');

        function setLoadingState(active, message = 'Processing dataset...') {
            const overlay = document.getElementById('loadingOverlay');
            if (!overlay) {
                return;
            }
            if (active) {
                isDataLoading = true;
                const messageEl = document.getElementById('loadingMessage');
                if (messageEl) {
                    messageEl.textContent = message;
                }
                overlay.classList.remove('hidden');
            } else {
                isDataLoading = false;
                overlay.classList.add('hidden');
            }
        }

        function showDatasetToast(message) {
            const toast = document.getElementById('datasetToast');
            if (!toast) {
                return;
            }
            toast.textContent = message;
            toast.classList.remove('hidden');
            if (toastTimeout) {
                clearTimeout(toastTimeout);
            }
            toastTimeout = setTimeout(() => {
                toast.classList.add('hidden');
            }, 4000);
        }

        function destroyChart(chartInstance) {
            if (chartInstance && typeof chartInstance.destroy === 'function') {
                chartInstance.destroy();
            }
        }

        function renderMetric(metricKey, elementId, metrics) {
            const element = document.getElementById(elementId);
            if (!element) {
                return;
            }
            element.classList.remove('metric-blocked');
            const metric = metrics[metricKey];
            if (!metric) {
                element.textContent = '-';
                return;
            }
            if (metric.available) {
                const formatted = metric.formatted ?? (metric.value !== null && metric.value !== undefined ? metric.value : '-');
                element.textContent = formatted;
            } else {
                const message = metric.message || 'Analysis Blocked: Not enough data or missing required columns for this metric.';
                element.innerHTML = `<span class="analysis-blocked-message">${message}</span>`;
                element.classList.add('metric-blocked');
            }
        }

        function updateDatasetInfoPanel(analysis) {
            const info = document.getElementById('datasetInfo');
            if (!info) {
                return;
            }
            if (!analysis || !analysis.metadata) {
                info.textContent = 'No dataset is currently active.';
                return;
            }
            const { name, row_count: rowCount, dataset_type: datasetType } = analysis.metadata;
            let typeLabel = 'User dataset';
            if (datasetType === 'synthetic') {
                typeLabel = 'Synthetic sample';
            } else if (datasetType === 'archive_olist') {
                typeLabel = 'Archive Olist dataset';
            }
            info.innerHTML = `
                <div class="dataset-name">${name || 'Untitled Dataset'}</div>
                <div class="dataset-meta-line">
                    <span>${typeLabel}</span>
                    <span>${rowCount ?? 0} rows processed</span>
                </div>
            `;
        }

        function setDatasetStatus(message, tone = 'info') {
            if (!datasetStatusEl) {
                return;
            }
            datasetStatusEl.classList.remove('status-success', 'status-error', 'status-warning');
            if (!message) {
                datasetStatusEl.classList.add('hidden');
                datasetStatusEl.textContent = '';
                return;
            }
            if (tone === 'success') {
                datasetStatusEl.classList.add('status-success');
            } else if (tone === 'error') {
                datasetStatusEl.classList.add('status-error');
            } else if (tone === 'warning') {
                datasetStatusEl.classList.add('status-warning');
            }
            datasetStatusEl.textContent = message;
            datasetStatusEl.classList.remove('hidden');
        }

        function renderFunnelChart(analysis) {
            const messageEl = document.getElementById('funnelMessage');
            const canvas = document.getElementById('funnelChart');
            destroyChart(funnelChart);
            if (!analysis || !analysis.charts || !analysis.charts.funnel || !analysis.charts.funnel.available) {
                if (canvas) {
                    canvas.classList.add('hidden');
                }
                if (messageEl) {
                    messageEl.textContent = analysis?.charts?.funnel?.message || 'Analysis Blocked: Not enough data or missing required columns for this chart.';
                    messageEl.classList.remove('hidden');
                }
                return;
            }
            if (messageEl) {
                messageEl.classList.add('hidden');
            }
            if (!canvas) {
                return;
            }
            canvas.classList.remove('hidden');
            const ctx = canvas.getContext('2d');
            const stages = analysis.charts.funnel.stages || {};
            const labels = Object.keys(stages).map(stage => stage.charAt(0).toUpperCase() + stage.slice(1));
            const values = Object.values(stages);
            const conversionLabel = analysis.metrics?.conversion_rate?.formatted;
            funnelChart = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels,
                    datasets: [{
                        label: 'Users',
                        data: values,
                        backgroundColor: 'rgba(59, 130, 246, 0.75)',
                        borderColor: '#3B82F6',
                        borderWidth: 2,
                        borderRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: {
                        legend: { labels: { color: '#E2E8F0' } },
                        title: conversionLabel ? {
                            display: true, 
                            text: `Conversion Rate: ${conversionLabel}`,
                            color: '#38BDF8',
                            font: { size: 14, weight: '600' }
                        } : { display: false }
                    },
                    scales: {
                        y: { 
                            ticks: { color: '#CBD5E1' },
                            grid: { color: 'rgba(59, 130, 246, 0.1)' }
                        },
                        x: { 
                            ticks: { color: '#CBD5E1' },
                            grid: { color: 'rgba(59, 130, 246, 0.1)' }
                        }
                    }
                }
            });
        }

        function renderChannelChart(analysis) {
            const messageEl = document.getElementById('channelMessage');
            const canvas = document.getElementById('channelChart');
            destroyChart(channelChart);
            if (!analysis || !analysis.charts || !analysis.charts.channel || !analysis.charts.channel.available) {
                if (canvas) {
                    canvas.classList.add('hidden');
                }
                if (messageEl) {
                    messageEl.textContent = analysis?.charts?.channel?.message || 'Analysis Blocked: Not enough data or missing required columns for this chart.';
                    messageEl.classList.remove('hidden');
                }
                return;
            }
            if (messageEl) {
                messageEl.classList.add('hidden');
            }
            if (!canvas) {
                return;
            }
            canvas.classList.remove('hidden');
            const ctx = canvas.getContext('2d');
            const channels = analysis.charts.channel.channels || {};
            const labels = Object.keys(channels);
            const values = Object.values(channels);
            channelChart = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: labels.map(label => label.charAt(0).toUpperCase() + label.slice(1)),
                    datasets: [{
                        label: 'Audience Volume',
                        data: values,
                        backgroundColor: 'rgba(6, 182, 212, 0.8)',
                        borderColor: '#06B6D4',
                        borderWidth: 2,
                        borderRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: {
                        legend: { labels: { color: '#E2E8F0' } }
                    },
                    scales: {
                        y: {
                            ticks: { color: '#CBD5E1' },
                            grid: { color: 'rgba(56, 189, 248, 0.12)' }
                        },
                        x: { 
                            ticks: { color: '#CBD5E1' },
                            grid: { color: 'rgba(56, 189, 248, 0.12)' }
                        }
                    }
                }
            });
        }

        function toggleAddUserButton(analysis) {
            const btn = document.getElementById('addUserBtn');
            if (!btn) {
                return;
            }
            if (!analysis || analysis.metadata?.dataset_type !== 'synthetic') {
                btn.classList.add('hidden');
            } else {
                btn.classList.remove('hidden');
                btn.disabled = false;
                btn.textContent = '+ Add User';
                btn.style.color = '';
            }
        }

        async function processAndAnalyzeData(datasetId, options = {}) {
            const resolvedId = datasetId ?? currentDatasetId ?? 'synthetic';
            const loadingMessage = options.loadingMessage || 'Processing dataset...';
            let latestAnalysis = null;
            const manageLoading = options.skipLoading !== true;
            try {
                if (manageLoading) {
                    setLoadingState(true, loadingMessage);
                }
                let analysis = options.prefetchedAnalysis || null;
                if (!analysis) {
                    const query = resolvedId && resolvedId !== 'synthetic'
                        ? `?dataset_id=${encodeURIComponent(resolvedId)}`
                        : '';
                    const response = await fetch(`/api/datasets/analysis${query}`);
                    if (!response.ok) {
                        throw new Error('Failed to analyze dataset.');
                    }
                    const payload = await response.json();
                    analysis = payload.analysis;
                }
                if (!analysis) {
                    throw new Error('Analysis payload was empty.');
                }
                datasetAnalysis = analysis;
                currentDatasetId = resolvedId;
                currentDatasetType = analysis.metadata?.dataset_type || 'synthetic';
                latestAnalysis = analysis;
                updateDatasetInfoPanel(analysis);
                const metrics = analysis.metrics || {};
                renderMetric('total_users', 'totalUsers', metrics);
                renderMetric('conversion_rate', 'conversionRate', metrics);
                renderMetric('avg_order_value', 'avgAOV', metrics);
                renderMetric('reorder_rate', 'reorderRate', metrics);
                renderMetric('total_revenue', 'totalRevenue', metrics);
                renderFunnelChart(analysis);
                renderChannelChart(analysis);
                toggleAddUserButton(analysis);
                const blockingMessages = analysis.blocking_messages || [];
                if (blockingMessages.length) {
                    setDatasetStatus(`Analysis Blocked: ${blockingMessages.join(' | ')}`, 'warning');
                } else {
                    setDatasetStatus(`Dataset analyzed successfully at ${new Date().toLocaleTimeString()}.`, 'success');
                    if (options.showToast && analysis.metadata?.name) {
                        showDatasetToast(`Dataset ${analysis.metadata.name} successfully saved and activated.`);
                    }
                }
                if (analysis.critical_blocker) {
                    return latestAnalysis;
                }
                return latestAnalysis;
            } catch (error) {
                console.error('Analysis error:', error);
                setDatasetStatus(error.message || 'Analysis failed. Please try again.', 'error');
                return null;
            } finally {
                if (manageLoading) {
                    setLoadingState(false);
                }
            }
        }

        async function loadAvailableDatasets() {
            if (!datasetSelect) {
                return;
            }
            try {
                const response = await fetch('/api/datasets');
                const payload = await response.json();
                datasetSelect.innerHTML = '';
                const syntheticOption = document.createElement('option');
                syntheticOption.value = 'synthetic';
                syntheticOption.textContent = 'Default Data (Synthetic)';
                datasetSelect.appendChild(syntheticOption);
                (payload.datasets || []).forEach(dataset => {
                    const option = document.createElement('option');
                    option.value = dataset.id;
                    option.textContent = `${dataset.name} (${dataset.row_count || 0} rows)`;
                    datasetSelect.appendChild(option);
                });
                if (payload.active && payload.active.id) {
                    datasetSelect.value = payload.active.id;
                    currentDatasetId = String(payload.active.id);
                } else {
                    datasetSelect.value = 'synthetic';
                    currentDatasetId = 'synthetic';
                }
            } catch (error) {
                console.error('Error loading datasets:', error);
                setDatasetStatus('Unable to load datasets. Please refresh later.', 'error');
            }
        }

        if (datasetSelect) {
            datasetSelect.addEventListener('change', event => {
                const value = event.target.value;
                if ((value === 'synthetic' && currentDatasetId === 'synthetic') || value === currentDatasetId) {
                    setDatasetStatus('This dataset is already active.', 'info');
                } else {
                    const label = event.target.options[event.target.selectedIndex]?.text || 'selected dataset';
                    setDatasetStatus(`Ready to activate ${label}. Click "Apply Dataset" to proceed.`, 'info');
                }
            });
        }

        async function handleFileUpload(event) {
            const file = event.target.files[0];
            if (!file) {
                return;
            }
            const datasetName = (file.name ? file.name.replace(/\.[^/.]+$/, '') : '').trim() || `Uploaded Dataset ${new Date().toISOString()}`;
            const formData = new FormData();
            formData.append('file', file);
            formData.append('dataset_name', datasetName);
            try {
                setDatasetStatus('Uploading dataset...', 'info');
                setLoadingState(true, 'Uploading dataset...');
                const response = await fetch('/api/datasets/upload', {
                    method: 'POST',
                    headers: { 'X-CSRFToken': csrfToken },
                    body: formData
                });
                const result = await response.json();
                if (!response.ok || !result.success) {
                    throw new Error(result.error || 'Upload failed. Please ensure your CSV is valid.');
                }
                await loadAvailableDatasets();
                currentDatasetId = String(result.dataset.id);
                if (datasetSelect) {
                    datasetSelect.value = currentDatasetId;
                }
                await processAndAnalyzeData(currentDatasetId, { showToast: true, loadingMessage: 'Processing uploaded dataset...' });
            } catch (error) {
                console.error('Upload error:', error);
                setDatasetStatus(error.message || 'Upload failed. Please try again.', 'error');
            } finally {
                setLoadingState(false);
                event.target.value = '';
            }
        }

        async function activateDataset() {
            if (!datasetSelect) {
                return;
            }
            const selectedValue = datasetSelect.value;
            try {
                setDatasetStatus('Activating dataset...', 'info');
                setLoadingState(true, 'Activating dataset...');
                const response = await fetch('/api/datasets/activate', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        'X-CSRFToken': csrfToken
                    },
                    body: JSON.stringify({ dataset_id: selectedValue === 'synthetic' ? null : selectedValue })
                });
                const result = await response.json();
                if (!response.ok || !result.success) {
                    throw new Error(result.error || 'Activation failed. Please try again.');
                }
                const analysis = result.analysis;
                currentDatasetId = selectedValue === 'synthetic'
                    ? 'synthetic'
                    : String(result.active?.id || selectedValue);
                if (datasetSelect.value !== currentDatasetId) {
                    datasetSelect.value = currentDatasetId;
                }
                await processAndAnalyzeData(currentDatasetId, {
                    prefetchedAnalysis: analysis,
                    loadingMessage: 'Adapting dashboard...',
                    showToast: true
                });
            } catch (error) {
                console.error('Activation error:', error);
                setDatasetStatus(error.message || 'Dataset activation failed.', 'error');
            } finally {
                setLoadingState(false);
            }
        }
        
        async function addRandomUser() {
            const btn = document.getElementById('addUserBtn');
            if (!btn) {
                return;
            }
            btn.disabled = true;
            btn.textContent = 'Adding...';
            btn.style.color = '';
            try {
                const response = await fetch('/api/add_random_user', {
                    method: 'POST',
                    headers: { 
                        'Content-Type': 'application/json',
                        'X-CSRFToken': csrfToken
                    }
                });
                const result = await response.json();
                if (!response.ok || !result.success) {
                    throw new Error(result.error || 'Failed to add user.');
                }
                    btn.textContent = '✓ Added!';
                btn.style.color = '#10B981';
                if (currentDatasetType === 'synthetic') {
                    await processAndAnalyzeData('synthetic', { loadingMessage: 'Refreshing synthetic dataset...' });
                }
            } catch (error) {
                console.error('Error adding user:', error);
                btn.textContent = '✗ Failed';
                btn.style.color = '#EF4444';
            } finally {
                setTimeout(() => {
                    btn.disabled = false;
                    btn.textContent = '+ Add User';
                    btn.style.color = '';
                }, 1600);
            }
        }

        async function initializeDashboard() {
            await loadAvailableDatasets();
            await processAndAnalyzeData(currentDatasetId, { loadingMessage: 'Loading dashboard...' });
        }

        initializeDashboard();
    </script>
</body>
</html>
"""

USERS_LIST_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Customers - C.O.N.N.E.C.T</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        /* Dark Animated Gradient - Curved Radial Bloom Effect */
        body { 
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
            background: #000000;
            color: #ffffff;
            position: relative;
            overflow-x: hidden;
            overflow-y: auto;
            min-height: 100vh;
        }
        
        body::before {
            content: '';
            position: fixed;
            top: 50%;
            left: 50%;
            width: 200vw;
            height: 200vh;
            transform: translate(-50%, -50%);
            background: radial-gradient(circle at center, #1F90F2 10%, #03033D 30%, #4A004B 60%, #000000 80%);
            background-size: 400% 400%;
            animation: swirlEffect 30s linear infinite;
            z-index: 0;
        }
        
        @keyframes swirlEffect {
            0% { transform: translate(-50%, -50%) rotate(0deg); }
            100% { transform: translate(-50%, -50%) rotate(360deg); }
        }
        
        .navbar { 
            padding: 1.5rem 2rem; 
            display: flex; 
            flex-direction: column;
            align-items: center; 
            position: relative;
            z-index: 100;
        }
        .navbar h1 { 
            background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            font-size: 3rem; 
            font-weight: 900;
            margin-bottom: 1rem;
            letter-spacing: 0.1rem;
        }
        .navbar nav { 
            display: flex;
            gap: 2.5rem;
        }
        .navbar nav a { color: #cbd5e1; text-decoration: none; transition: all 0.3s; font-weight: 500; font-size: 1.05rem; }
        .navbar nav a:hover { color: #3b82f6; transform: translateY(-2px); }
        .container { max-width: 1400px; margin: 2rem auto; padding: 0 2rem; position: relative; z-index: 10; }
        .search-bar { 
            background: rgba(255, 255, 255, 0.05); 
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            padding: 1.5rem; 
            border-radius: 16px; 
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .search-bar input { 
            background: rgba(15, 23, 42, 0.8); 
            border: 1.5px solid rgba(59, 130, 246, 0.3); 
            color: #f1f5f9;
            padding: 0.875rem; 
            border-radius: 8px; 
            width: 100%; 
            max-width: 450px;
            font-size: 1rem;
            transition: all 0.3s;
        }
        .search-bar input:focus {
            outline: none;
            border-color: #3b82f6;
            box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.15);
            background: rgba(15, 23, 42, 0.95);
        }
        table { 
            width: 100%; 
            background: rgba(255, 255, 255, 0.05); 
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            border-radius: 16px; 
            overflow: hidden;
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        thead { background: rgba(15, 23, 42, 0.95); }
        th, td { padding: 1rem; text-align: left; border-bottom: 1px solid rgba(59, 130, 246, 0.2); }
        th { color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; font-size: 0.875rem; }
        td { color: #cbd5e1; }
        tbody tr { transition: all 0.3s ease; }
        tbody tr:hover { 
            background: linear-gradient(90deg, rgba(59, 130, 246, 0.25) 0%, rgba(6, 182, 212, 0.2) 100%);
            cursor: pointer;
            transform: translateX(8px) scale(1.01);
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
            border-left: 3px solid #3b82f6;
        }
        .badge { display: inline-block; padding: 0.35rem 0.85rem; border-radius: 12px; font-size: 0.75rem; font-weight: 600; margin-right: 0.5rem; }
        .badge-high-value { background: rgba(6, 182, 212, 0.3); color: #f1f5f9; border: 1px solid rgba(6, 182, 212, 0.5); }
        .badge-loyal { background: rgba(59, 130, 246, 0.3); color: #f1f5f9; border: 1px solid rgba(59, 130, 246, 0.5); }
        .badge-churn-risk { background: rgba(239, 68, 68, 0.3); color: #f1f5f9; border: 1px solid rgba(239, 68, 68, 0.5); }
        .badge-new { 
            background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
            color: #ffffff; 
            border: 1px solid rgba(16, 185, 129, 0.8); 
            font-weight: 700;
            animation: pulse 2s ease-in-out infinite;
            box-shadow: 0 2px 8px rgba(16, 185, 129, 0.4);
        }
        @keyframes pulse {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.05); opacity: 0.9; }
        }
        .badge-one-time { background: rgba(100, 116, 139, 0.3); color: #f1f5f9; border: 1px solid rgba(100, 116, 139, 0.5); }
    </style>
</head>
<body>
    <div class="navbar">
        <h1>C.O.N.N.E.C.T</h1>
        <nav>
            <a href="/dashboard">Dashboard</a>
            <a href="/users">Customers</a>
            <a href="/auth/logout">Logout</a>
        </nav>
    </div>
    
    <div class="container">
        <h2 style="margin-bottom: 1.5rem; font-size: 2rem;">Customer Directory</h2>
        
        <div class="search-bar">
            <input type="text" id="searchInput" placeholder="Search customers by email...">
        </div>
        
        <table id="usersTable">
            <thead>
                <tr><th>Email</th><th>Segment</th><th>CLV</th><th>Orders</th><th>Risk</th><th>Badges</th></tr>
            </thead>
            <tbody id="usersBody">
                <tr><td colspan="6" style="text-align: center; padding: 2rem;">Loading...</td></tr>
            </tbody>
        </table>
        
        <div id="pagination" style="margin-top: 2rem; text-align: center; color: #cbd5e1;">
            <button id="prevBtn" onclick="changePage(-1)" disabled style="background: rgba(30, 41, 59, 0.9); color: #cbd5e1; border: 1px solid rgba(59, 130, 246, 0.3); padding: 0.5rem 1rem; border-radius: 8px; margin: 0 0.5rem; cursor: pointer;">Previous</button>
            <span id="pageInfo">Page 1 of 1</span>
            <button id="nextBtn" onclick="changePage(1)" disabled style="background: rgba(30, 41, 59, 0.9); color: #cbd5e1; border: 1px solid rgba(59, 130, 246, 0.3); padding: 0.5rem 1rem; border-radius: 8px; margin: 0 0.5rem; cursor: pointer;">Next</button>
        </div>
    </div>
    
    <script>
        function escapeHtml(text) {
            const map = {
                '&': '&amp;',
                '<': '&lt;',
                '>': '&gt;',
                '"': '&quot;',
                "'": '&#039;'
            };
            return text.replace(/[&<>"']/g, m => map[m]);
        }
        
        let currentPage = 1;
        let totalPages = 1;
        
        async function loadUsers(page = 1) {
            const search = document.getElementById('searchInput').value;
            const tbody = document.getElementById('usersBody');
            
            // Show loading state
            tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; padding: 2rem;">Loading...</td></tr>';
            
            try {
                const data = await (await fetch(`/api/users?search=${search}&page=${page}&per_page=25`)).json();
                
                if (data.users.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; padding: 2rem; color: #94a3b8;">No users found</td></tr>';
                } else {
                    tbody.innerHTML = data.users.map(u => `
                        <tr onclick="window.location='/users/${u.id}'">
                            <td>${escapeHtml(u.email)}</td>
                            <td>${escapeHtml(u.segment)}</td>
                            <td>$${u.clv.toFixed(2)}</td>
                            <td>${u.orders_count}</td>
                            <td>${(u.churn_risk * 100).toFixed(0)}%</td>
                            <td>${u.badges.map(b => `<span class="badge badge-${escapeHtml(b.toLowerCase().replace(/\\s/g,'-'))}">${escapeHtml(b)}</span>`).join('')}</td>
                        </tr>
                    `).join('');
                }
                
                // Update pagination
                currentPage = data.current_page;
                totalPages = data.pages;
                updatePagination();
                
            } catch (error) {
                console.error('Error loading users:', error);
                tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; padding: 2rem; color: #ef4444;">Error loading users</td></tr>';
            }
        }
        
        function updatePagination() {
            document.getElementById('pageInfo').textContent = `Page ${currentPage} of ${totalPages}`;
            document.getElementById('prevBtn').disabled = currentPage <= 1;
            document.getElementById('nextBtn').disabled = currentPage >= totalPages;
        }
        
        function changePage(direction) {
            const newPage = currentPage + direction;
            if (newPage >= 1 && newPage <= totalPages) {
                loadUsers(newPage);
            }
        }
        
        // Add search functionality
        document.getElementById('searchInput').addEventListener('input', function() {
            clearTimeout(this.searchTimeout);
            this.searchTimeout = setTimeout(() => {
                loadUsers(1); // Reset to first page on search
            }, 300); // Debounce search by 300ms
        });
        
        loadUsers();
    </script>
</body>
</html>
"""

USER_DETAIL_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>{{ user_email }} - C.O.N.N.E.C.T</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        /* Dark Animated Gradient - Curved Radial Bloom Effect */
        body { 
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
            background: #000000;
            color: #ffffff;
            position: relative;
            overflow-x: hidden;
            overflow-y: auto;
            min-height: 100vh;
        }
        
        body::before {
            content: '';
            position: fixed;
            top: 50%;
            left: 50%;
            width: 200vw;
            height: 200vh;
            transform: translate(-50%, -50%);
            background: radial-gradient(circle at center, #1F90F2 10%, #03033D 30%, #4A004B 60%, #000000 80%);
            background-size: 400% 400%;
            animation: swirlEffect 30s linear infinite;
            z-index: 0;
        }
        
        @keyframes swirlEffect {
            0% { transform: translate(-50%, -50%) rotate(0deg); }
            100% { transform: translate(-50%, -50%) rotate(360deg); }
        }
        
        .navbar { 
            padding: 1rem 2rem;
            position: relative;
            z-index: 100;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .navbar h1 { 
            color: #f1f5f9; 
            font-size: 3rem;
            font-weight: 900;
            margin-bottom: 1rem;
            letter-spacing: 0.1rem;
            background: linear-gradient(135deg, #3b82f6 0%, #06b6d4 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .navbar nav a { 
            color: #cbd5e1; 
            text-decoration: none; 
            transition: all 0.3s; 
            font-weight: 500; 
            font-size: 1.05rem; 
            margin: 0 1rem;
        }
        .navbar nav a:hover { color: #3b82f6; }
        .container { 
            max-width: 1400px; 
            margin: 2rem auto; 
            padding: 0 2rem; 
            position: relative;
            z-index: 10;
        }
        .tabs { 
            display: flex; 
            gap: 1rem; 
            margin-bottom: 2rem; 
            border-bottom: 2px solid rgba(59, 130, 246, 0.3);
        }
        .tab { 
            padding: 1rem 2rem; 
            cursor: pointer; 
            color: #cbd5e1; 
            border-bottom: 2px solid transparent;
            transition: all 0.3s;
        }
        .tab.active { 
            color: #3b82f6; 
            border-bottom-color: #3b82f6;
        }
        .tab:hover { color: #06b6d4; }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .card { 
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(30px) saturate(180%);
            -webkit-backdrop-filter: blur(30px) saturate(180%);
            padding: 2rem;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.18);
            box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        }
        .stat-grid { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
            gap: 1.5rem; 
        }
        .stat { 
            text-align: center; 
            padding: 1.5rem;
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(25px) saturate(180%);
            -webkit-backdrop-filter: blur(25px) saturate(180%);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 4px 16px 0 rgba(31, 38, 135, 0.3);
        }
        .stat-label { 
            color: #94a3b8; 
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .stat-value { 
            color: #ffffff; 
            font-size: 2rem;
            font-weight: 700;
            text-shadow: 0 2px 8px rgba(255, 255, 255, 0.3);
        }
        .timeline-item { 
            padding: 1rem; 
            background: rgba(255, 255, 255, 0.06);
            backdrop-filter: blur(25px) saturate(180%);
            -webkit-backdrop-filter: blur(25px) saturate(180%);
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-left: 3px solid #3b82f6;
            box-shadow: 0 4px 16px 0 rgba(31, 38, 135, 0.3);
            margin-bottom: 1rem;
        }
    </style>
</head>
<body>
    <div class="navbar">
        <h1>C.O.N.N.E.C.T</h1>
        <nav>
            <a href="/dashboard">Dashboard</a>
            <a href="/users">Customers</a>
            <a href="/auth/logout">Logout</a>
        </nav>
    </div>
    
    <div class="container">
        <h2 style="margin-bottom: 1.5rem;">{{ user_email }}</h2>
        
        <div class="tabs">
            <div class="tab active" onclick="switchTab('overview')">Overview</div>
            <div class="tab" onclick="switchTab('journey')">Journey</div>
            <div class="tab" onclick="switchTab('prediction')">Predictions</div>
            <div class="tab" onclick="switchTab('spend')">Spend Analytics</div>
        </div>
        
        <div id="overview-content" class="tab-content active">
            <div class="card">
                <h3 style="margin-bottom: 1.5rem;">Customer Summary</h3>
                <div class="stat-grid" id="overviewStats">Loading...</div>
            </div>
        </div>
        
        <div id="journey-content" class="tab-content">
            <div class="card">
                <h3 style="margin-bottom: 1.5rem;">Customer Journey</h3>
                <div id="journeyTimeline">Loading...</div>
            </div>
        </div>
        
        <div id="prediction-content" class="tab-content">
            <div class="card">
                <h3 style="margin-bottom: 1.5rem;">Behavioral Predictions</h3>
                <div id="predictions">Loading...</div>
            </div>
        </div>
        
        <div id="spend-content" class="tab-content">
            <div class="card">
                <h3 style="margin-bottom: 1.5rem;">Expense Analytics</h3>
                <div id="expenseAnalytics">Loading...</div>
                <canvas id="spendChart" style="margin-top: 2rem;"></canvas>
            </div>
        </div>
    </div>
    
    <script>
        const userId = {{ user_id }};
        
        function switchTab(tab) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            document.querySelector(`.tab:nth-child(${['overview','journey','prediction','spend'].indexOf(tab)+1})`).classList.add('active');
            document.getElementById(tab + '-content').classList.add('active');
            
            if (tab === 'overview') loadOverview();
            if (tab === 'journey') loadJourney();
            if (tab === 'prediction') loadPredictions();
            if (tab === 'spend') loadSpend();
        }
        
        async function loadOverview() {
            const data = await (await fetch(`/api/users/${userId}`)).json();
            document.getElementById('overviewStats').innerHTML = `
                <div class="stat"><div class="stat-label">Total Orders</div><div class="stat-value">${data.orders_count}</div></div>
                <div class="stat"><div class="stat-label">Total Spend</div><div class="stat-value">$${data.total_spend}</div></div>
                <div class="stat"><div class="stat-label">Segment</div><div class="stat-value">${data.profile.segment || 'Unknown'}</div></div>
                <div class="stat"><div class="stat-label">CLV</div><div class="stat-value">$${(data.profile.clv || 0).toFixed(2)}</div></div>
            `;
        }
        
        async function loadJourney() {
            const [journeyData, ordersData] = await Promise.all([
                fetch(`/api/users/${userId}/journey`).then(r => r.json()),
                fetch(`/api/users/${userId}/orders`).then(r => r.json())
            ]);
            
            document.getElementById('journeyTimeline').innerHTML = `
                <div style="margin-bottom: 2rem;">
                    <h4 style="color: #22D3EE; margin-bottom: 1rem; font-size: 1.2rem;">Order History (${ordersData.orders.length} orders)</h4>
                    <div style="display: grid; gap: 1rem;">
                        ${ordersData.orders.map(order => `
                            <div style="background: rgba(30, 41, 59, 0.6); padding: 1rem; border-radius: 8px; border-left: 3px solid #22D3EE;">
                                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                                    <strong style="color: #22D3EE;">${order.order_id}</strong>
                                    <strong style="color: #10b981;">$${order.total.toFixed(2)}</strong>
                                </div>
                                <div style="color: #9CA3AF; font-size: 0.875rem;">
                                    ${new Date(order.timestamp).toLocaleDateString()} ${new Date(order.timestamp).toLocaleTimeString()}
                                </div>
                                ${order.items ? `
                                    <div style="margin-top: 0.5rem; color: #cbd5e1; font-size: 0.875rem;">
                                        ${order.items.length} item(s) - ${order.items.map(item => `${item.product_id} (${item.category})`).join(', ')}
                                    </div>
                                ` : ''}
                            </div>
                        `).join('')}
                    </div>
                </div>
                
                <div style="margin-top: 2rem;">
                    <h4 style="color: #22D3EE; margin-bottom: 1rem; font-size: 1.2rem;">Website Sessions (${journeyData.total_touchpoints} touchpoints)</h4>
                    <div style="font-size: 0.875rem; color: #9CA3AF; margin-bottom: 1rem;">Showing recent 20 website visits</div>
                    ${journeyData.journey.slice(0, 20).map(j => `
                        <div class="timeline-item">
                            <strong>${j.stage}</strong> - ${j.channel} - ${new Date(j.timestamp).toLocaleString()}
                            <div style="color: #9CA3AF; font-size: 0.875rem; margin-top: 0.5rem;">${j.page} (${j.dwell_time}s)</div>
                        </div>
                    `).join('')}
                </div>
            `;
        }
        
        async function loadPredictions() {
            const data = await (await fetch(`/api/users/${userId}/predictions`)).json();
            document.getElementById('predictions').innerHTML = `
                <div style="margin-bottom: 2rem;">
                    <h4 style="color: #22D3EE; margin-bottom: 1rem;">Next Order Prediction</h4>
                    <p>Expected Date: <strong>${data.next_order.next_order_date ? new Date(data.next_order.next_order_date).toLocaleDateString() : 'N/A'}</strong></p>
                    <p>Confidence: <strong>${(data.next_order.confidence * 100).toFixed(1)}%</strong></p>
                </div>
                <div>
                    <h4 style="color: #22D3EE; margin-bottom: 1rem;">Conversion Probability</h4>
                    <p>Probability: <strong>${(data.conversion.probability * 100).toFixed(1)}%</strong></p>
                    <p>Confidence: <strong>${(data.conversion.confidence * 100).toFixed(1)}%</strong></p>
                </div>
            `;
        }
        
        async function loadSpend() {
            const data = await (await fetch(`/api/users/${userId}/expenses`)).json();
            document.getElementById('expenseAnalytics').innerHTML = `
                <div class="stat-grid">
                    <div class="stat"><div class="stat-label">Total Expenses</div><div class="stat-value">$${data.total}</div></div>
                    <div class="stat"><div class="stat-label">Categories</div><div class="stat-value">${Object.keys(data.by_category).length}</div></div>
                </div>
            `;
            
            // Spend chart
            const ctx = document.getElementById('spendChart').getContext('2d');
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: Object.keys(data.by_month),
                    datasets: [{
                        label: 'Monthly Spend',
                        data: Object.values(data.by_month),
                        borderColor: '#22D3EE',
                        backgroundColor: 'rgba(34, 211, 238, 0.1)',
                        tension: 0.4
                    }]
                },
                options: {
                    responsive: true,
                    plugins: { legend: { labels: { color: '#E5E7EB' } } },
                    scales: {
                        y: { ticks: { color: '#9CA3AF' }, grid: { color: '#374151' } },
                        x: { ticks: { color: '#9CA3AF' }, grid: { color: '#374151' } }
                    }
                }
            });
        }
        
        loadOverview();
    </script>
</body>
</html>
"""


def initialize_app():
    """Initialize database and create admin user"""
    with app.app_context():
        db.create_all()
        
        # Add is_new_user column if it doesn't exist (migration)
        try:
            from sqlalchemy import text
            with db.engine.connect() as connection:
                connection.execute(text("ALTER TABLE users ADD COLUMN is_new_user BOOLEAN DEFAULT FALSE"))
                connection.commit()
            print("Added is_new_user column to users table")
        except Exception as e:
            print(f"Column already exists or migration failed: {e}")
        
        # Add database indexes for performance optimization
        try:
            from sqlalchemy import text
            with db.engine.connect() as connection:
                # Index on users.email for faster search
                connection.execute(text("CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)"))
                # Index on users.created_at for sorting
                connection.execute(text("CREATE INDEX IF NOT EXISTS idx_users_created_at ON users(created_at)"))
                # Index on profiles.user_id for joins
                connection.execute(text("CREATE INDEX IF NOT EXISTS idx_profiles_user_id ON profiles(user_id)"))
                # Index on orders.user_id for joins
                connection.execute(text("CREATE INDEX IF NOT EXISTS idx_orders_user_id ON orders(user_id)"))
                connection.commit()
                print("Database indexes created for performance optimization")
        except Exception as e:
            print(f"Warning: Could not create database indexes: {e}")
        
        admin = User.query.filter_by(email=Config.ADMIN_EMAIL).first()
        if not admin:
            admin = User(email=Config.ADMIN_EMAIL, role='admin')
            admin.set_password(Config.ADMIN_PASSWORD)
            db.session.add(admin)
            db.session.commit()
            print(f"[OK] Admin user created: {Config.ADMIN_EMAIL}")
        ensure_archive_dataset(uploader_id=admin.id if admin else None)

if __name__ == '__main__':
    if '--seed' in sys.argv:
        with app.app_context():
            seed_database()
    elif '--init' in sys.argv:
        initialize_app()
        print("[OK] Database initialized")
    elif '--security-setup' in sys.argv:
        print("\n[SECURITY] Setup Required")
        print("="*50)
        print("Set these environment variables:")
        print("export SECRET_KEY='your-very-long-random-secret-key-here'")
        print("export ADMIN_EMAIL='your-admin@email.com'")
        print("export ADMIN_PASSWORD='your-strong-password'")
        print("export FLASK_DEBUG='False'  # For production")
        print("\nExample:")
        print("export SECRET_KEY='$(openssl rand -hex 32)'")
        print("export ADMIN_EMAIL='admin@yourcompany.com'")
        print("export ADMIN_PASSWORD='$(openssl rand -base64 32)'")
        print("="*50)
    else:
        initialize_app()
        
        # Security: Check if running in production mode
        if not app.config['DEBUG']:
            print("\n" + "="*60)
            print("[SECURITY] Production Mode Enabled")
            print("="*60)
            print("[OK] Debug mode: DISABLED")
            print("[OK] HTTPS required for cookies")
            print("[OK] Security headers enabled")
            print("[OK] Rate limiting active")
            print("[OK] CSRF protection enabled")
            print("="*60)
        
        print("\n" + "="*60)
        print("C.O.N.N.E.C.T - Customer Analytics Platform")
        print("="*60)
        print(f"\n[OK] Server starting on http://localhost:5002")
        print(f"[OK] Admin login: {Config.ADMIN_EMAIL}")
        print(f"\nCommands:")
        print(f"  python connect.py --seed           # Generate 2000 synthetic customers")
        print(f"  python connect.py --init           # Initialize database only")
        print(f"  python connect.py --security-setup # Show security configuration")
        print("="*60 + "\n")
        
        app.run(debug=app.config['DEBUG'], host='0.0.0.0', port=5002)



